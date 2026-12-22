// tmp-exl3fused/bench_fused.cu - the routed-expert prefill path at the model's shapes: the current tree's dequantizer +
// pinned cuBLAS GEMM (two streams, the way prefill/expert_fp16.cpp runs it) against the fused PAIR1 GEMM, and both
// against a double-precision reference (kernels::cpu::stq_dequant_inner + the two Hadamards).
//
// not part of the build: compiled by hand against build-opt-exl3fused (see run_bench.sh).
#include "basalt/kernels/exl3_fused_gemm.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;
// prefill/expert_fp16.cpp: the routed experts' products pin their algorithms at the width they run at
namespace basalt::prefill { void gemm_expert_pin(bool on); }

static constexpr int NE = 2048;     // n_embd (hidden)
static constexpr int NF = 512;      // n_ff (expert width)
static constexpr int T = 4096;      // the chunk
static constexpr int E = 256;       // experts
static constexpr int ROWS = T * 8 / E;   // 128 rows an expert at this chunk (every expert routed)
static constexpr int NTEST = 8;     // tokens the double reference checks

#define CK(x)                                                                                       \
    do {                                                                                            \
        const cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                                     \
            std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);            \
            std::exit(1);                                                                            \
        }                                                                                           \
    } while (0)

static void put_f16(uint8_t* p, float v) {
    const uint16_t b = k::f16_from_f32(v);
    std::memcpy(p, &b, 2);
}
static double get_f16(const uint8_t* p, int i) {
    uint16_t b;
    std::memcpy(&b, p + 2 * i, 2);
    return (double) k::f32_from_f16(b);
}

static void random_blob(const cpu::NativeFmt& f, uint8_t* blob, std::mt19937& rng) {
    const size_t tr = f.bytes - f.tail;
    for (size_t i = 0; i < tr; ++i) blob[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    uint8_t* v = blob + tr;
    const int n[6] = {NE, NF, NE, NF, NF, NE};
    for (int m = 0; m < 6; ++m)
        for (int i = 0; i < n[m]; ++i, v += 2) put_f16(v, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
}

static void hadamard_n(double* v, int n) {
    for (int b0 = 0; b0 < n; b0 += 128) {
        for (int len = 1; len < 128; len <<= 1)
            for (int i = 0; i < 128; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const double a = v[b0 + j], c = v[b0 + j + len];
                    v[b0 + j] = a + c;
                    v[b0 + j + len] = a - c;
                }
        for (int i = 0; i < 128; ++i) v[b0 + i] /= std::sqrt(128.0);
    }
}

// y = svh * H_n (inner^T (H_n (suh x))), inner [n_out][n_in] in double
static void mat_d(const std::vector<float>& inner, const uint8_t* suh, const uint8_t* svh, int n_in, int n_out,
                  const double* x, double* y) {
    std::vector<double> a((size_t) n_in);
    for (int i = 0; i < n_in; ++i) a[(size_t) i] = x[i] * get_f16(suh, i);
    hadamard_n(a.data(), n_in);
    for (int r = 0; r < n_out; ++r) {
        double s = 0;
        const float* w = inner.data() + (size_t) r * n_in;
        for (int i = 0; i < n_in; ++i) s += (double) w[i] * a[(size_t) i];
        y[r] = s;
    }
    hadamard_n(y, n_out);
    for (int r = 0; r < n_out; ++r) y[r] *= get_f16(svh, r);
}

struct Ref {
    std::vector<float> g, u, d;
    void decode(const cpu::NativeFmt& f, const uint8_t* blob) {
        g.resize((size_t) NE * NF);
        u.resize((size_t) NE * NF);
        d.resize((size_t) NF * NE);
        cpu::stq_dequant_inner(f.gu_type, blob, NE, NF, g.data());
        cpu::stq_dequant_inner(f.gu_type, blob + f.up_off, NE, NF, u.data());
        cpu::stq_dequant_inner(f.d_type, blob + f.down_off, NF, NE, d.data());
    }
    // one token: the whole expert (gate, up, SwiGLU, down)
    void run(const cpu::NativeFmt& f, const uint8_t* blob, const float* x, double* y) const {
        const uint8_t* v = blob + f.bytes - f.tail;
        std::vector<double> xd(x, x + NE), gg((size_t) NF), uu((size_t) NF), hh((size_t) NF);
        mat_d(g, v, v + 2 * NE, NE, NF, xd.data(), gg.data());
        mat_d(u, v + 2 * (NE + NF), v + 2 * (2 * NE + NF), NE, NF, xd.data(), uu.data());
        for (int r = 0; r < NF; ++r) hh[(size_t) r] = gg[(size_t) r] / (1.0 + std::exp(-gg[(size_t) r])) * uu[(size_t) r];
        mat_d(d, v + 4 * (NE + NF), v + 4 * (NE + NF) + 2 * NF, NF, NE, hh.data(), y);
    }
};

// swiglu_interleaved's values (kernels_body.inc), for the old path's timing and both paths' checks
__device__ __forceinline__ uint16_t hf_sat(float f) {
    f = isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f);
    return __half_as_ushort(__float2half_rn(f));
}
__global__ void swiglu_il(const float* __restrict__ gu, uint16_t* __restrict__ h16, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long r = i / NF, c = i % NF;
    const float g = gu[r * 2 * NF + 2 * c], u = gu[r * 2 * NF + 2 * c + 1];
    h16[i] = hf_sat(g / (1.0f + __expf(-g)) * u);
}

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

int main() {
    cpu::NativeFmt f;
    std::string err;
    const int gt = cpu::kStqPairTypeBase + (40 - 24) / 2;   // n = 40: 2.5 bpw
    const int dt = gt;
    if (!cpu::native_fmt(gt, dt, NE, NF, f, err)) {
        std::printf("native_fmt: %s\n", err.c_str());
        return 1;
    }
    const k::NativeExpertLayout L = k::exl3_expert_layout(gt, dt, NE, NF);
    std::printf("expert blob %.2f MiB (gu %.2f, up %.2f, down %.2f, vec %.1f KiB), up_off %zu down_off %zu vec_off %zu\n",
                f.bytes / 1048576.0, (double) L.up_off / 1048576, (double) L.up_off / 1048576,
                (double) (L.bytes - 2 * L.up_off - cpu::exl3_vec_bytes(NE, NF)) / 1048576,
                cpu::exl3_vec_bytes(NE, NF) / 1024.0, (size_t) L.up_off, (size_t) L.down_off,
                (size_t) (L.bytes - cpu::exl3_vec_bytes(NE, NF)));

    cudaStream_t s = nullptr, dq_s = nullptr;
    CK(cudaStreamCreate(&s));
    CK(cudaStreamCreate(&dq_s));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    // ---- one blob: the double reference and both paths at 8 tokens
    std::mt19937 rng(0xC0FFEE);
    std::vector<uint8_t> blob_h((size_t) f.bytes);
    random_blob(f, blob_h.data(), rng);
    Ref ref;
    ref.decode(f, blob_h.data());

    std::vector<float> xh((size_t) NE * 256);   // enough rows for the 200-row width-stability case
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : xh) v = nd(rng);
    std::vector<uint16_t> x16(xh.size());
    for (size_t i = 0; i < xh.size(); ++i) x16[i] = k::f16_from_f32(xh[i]);

    uint8_t* blob_d = nullptr;
    CK(cudaMalloc(&blob_d, (size_t) f.bytes));
    CK(cudaMemcpyAsync(blob_d, blob_h.data(), (size_t) f.bytes, cudaMemcpyHostToDevice, s));

    uint16_t* x_d = nullptr;
    float* gu_d = nullptr;
    uint16_t* hh_d = nullptr;
    float* dm_d = nullptr;
    uint16_t *dq_gu = nullptr, *dq_d = nullptr;
    CK(cudaMalloc(&x_d, x16.size() * 2));
    CK(cudaMalloc(&gu_d, (size_t) NE * 2 * NF * 4));
    CK(cudaMalloc(&hh_d, (size_t) NE * NF * 2));
    CK(cudaMalloc(&dm_d, (size_t) NE * NE * 4));
    CK(cudaMalloc(&dq_gu, (size_t) 2 * NF * NE * 2));
    CK(cudaMalloc(&dq_d, (size_t) NE * NF * 2));
    CK(cudaMemcpyAsync(x_d, x16.data(), x16.size() * 2, cudaMemcpyHostToDevice, s));

    // ---- the current tree's path for one expert: dequant + pinned cuBLAS
    basalt::prefill::Gemm gm;
    if (!gm.init(s, 0, err)) {
        std::printf("Gemm::init: %s\n", err.c_str());
        return 1;
    }
    auto old_expert = [&](const uint8_t* blob, const uint16_t* x, float* gu, uint16_t* hh, float* dm, int rows) {
        basalt::prefill::gemm_expert_pin(true);
        k::exl3_dequant_gu_f16(L, blob, dq_gu, s);
        gm.f16(x, dq_gu, gu, rows, 2 * NF, NE, 2 * NF);
        swiglu_il<<<(unsigned) ((rows * NF + 255) / 256), 256, 0, s>>>(gu, hh, (long long) rows * NF);
        k::exl3_dequant_down_f16(L, blob, dq_d, s);
        gm.f16(hh, dq_d, dm, rows, NE, NF, NE);
        basalt::prefill::gemm_expert_pin(false);
    };
    old_expert(blob_d, x_d, gu_d, hh_d, dm_d, ROWS);
    CK(cudaStreamSynchronize(s));

    // ---- the fused path for one expert
    k::Exl3FusedExpert fx{};
    {
        const cpu::StqPair& pg = cpu::stq_pair_row(40);
        auto mask1_rot3 = [](const cpu::StqPair& p) { return p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1; };
        fx.blob = blob_d;
        fx.rows = ROWS;
        fx.row0 = 0;
        fx.gu_n = 40;
        fx.d_n = 40;
        fx.gu_mult = pg.mult;
        fx.gu_mask0 = pg.mask0;
        fx.gu_mask1 = mask1_rot3(pg);
        fx.d_mult = pg.mult;
        fx.d_mask0 = pg.mask0;
        fx.d_mask1 = mask1_rot3(pg);
        fx.up_off = (uint32_t) L.up_off;
        fx.down_off = (uint32_t) L.down_off;
        fx.vec_off = (uint32_t) (L.bytes - cpu::exl3_vec_bytes(NE, NF));
    }
    float* gu_f = nullptr;
    uint16_t* hh_f = nullptr;
    float* dm_f = nullptr;
    CK(cudaMalloc(&gu_f, (size_t) NE * 2 * NF * 4));
    CK(cudaMalloc(&hh_f, (size_t) NE * NF * 2));
    CK(cudaMalloc(&dm_f, (size_t) NE * NE * 4));
    k::exl3_fused_gu(&fx, 1, x_d, gu_f, NE, NF, s);
    k::exl3_fused_swiglu(&fx, 1, gu_f, hh_f, NF, s);
    k::exl3_fused_down(&fx, 1, hh_f, dm_f, NE, NF, s);
    CK(cudaStreamSynchronize(s));

    // ---- both against the double reference, and against each other
    std::vector<float> gu_o((size_t) ROWS * 2 * NF), gu_n((size_t) ROWS * 2 * NF), dm_o((size_t) ROWS * NE),
        dm_n((size_t) ROWS * NE);
    std::vector<uint16_t> hh((size_t) ROWS * NF);
    CK(cudaMemcpy(gu_o.data(), gu_d, gu_o.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dm_o.data(), dm_d, dm_o.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gu_n.data(), gu_f, gu_n.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dm_n.data(), dm_f, dm_n.size() * 4, cudaMemcpyDeviceToHost));
    // the reference's hh from the reference gate/up, and its dm
    std::vector<double> dmd((size_t) ROWS * NE);
    const uint8_t* vv = blob_h.data() + f.bytes - f.tail;
    std::vector<float> xlast, hlast;
    for (int t = 0; t < NTEST; ++t) {
        std::vector<double> xd(xh.begin() + (size_t) t * NE, xh.begin() + (size_t) (t + 1) * NE), gg((size_t) NF),
            uu((size_t) NF);
        mat_d(ref.g, vv, vv + 2 * NE, NE, NF, xd.data(), gg.data());
        mat_d(ref.u, vv + 2 * (NE + NF), vv + 2 * (2 * NE + NF), NE, NF, xd.data(), uu.data());
        double worst_g = 0, worst_u = 0, scale_g = 0, scale_u = 0;
        for (int r = 0; r < NF; ++r) {
            worst_g = std::max(worst_g, std::fabs((double) gu_o[(size_t) t * 2 * NF + 2 * r] - gg[(size_t) r]));
            worst_u = std::max(worst_u, std::fabs((double) gu_o[(size_t) t * 2 * NF + 2 * r + 1] - uu[(size_t) r]));
            scale_g = std::max(scale_g, std::fabs(gg[(size_t) r]));
            scale_u = std::max(scale_u, std::fabs(uu[(size_t) r]));
        }
        std::vector<float> xf(xh.begin() + (size_t) t * NE, xh.begin() + (size_t) (t + 1) * NE);
        std::vector<double> yy((size_t) NE);
        ref.run(f, blob_h.data(), xf.data(), yy.data());
        double worst_d = 0, scale_d = 0;
        for (int r = 0; r < NE; ++r) {
            worst_d = std::max(worst_d, std::fabs((double) dm_o[(size_t) t * NE + r] - yy[(size_t) r]));
            scale_d = std::max(scale_d, std::fabs(yy[(size_t) r]));
        }
        std::printf("token %d: old vs double: gate %.2e up %.2e down %.2e (relative to %.2e / %.2e)\n", t,
                    worst_g / scale_g, worst_u / scale_u, worst_d / scale_d, scale_g, scale_d);
    }
    double wg = 0, wu = 0, wd = 0, sd = 0;
    for (size_t i = 0; i < gu_o.size(); ++i) {
        wg = std::max(wg, std::fabs((double) gu_n[i] - gu_o[i]));
    }
    for (size_t i = 0; i < dm_o.size(); ++i) {
        wu = std::max(wu, std::fabs((double) dm_n[i] - dm_o[i]));
        sd = std::max(sd, std::fabs((double) dm_o[i]));
    }
    std::printf("fused vs old: gate/up max abs %.3e, down max abs %.3e (down scale %.2e, relative %.2e)\n", wg, wu, sd,
                wu / sd);

    // ---- width stability (#132): the same expert over 200 rows and over 128 gives tokens 0..127 the same bits
    {
        float *gu2 = nullptr, *dm2 = nullptr;
        uint16_t* hh2 = nullptr;
        CK(cudaMalloc(&gu2, (size_t) 256 * 2 * NF * 4));
        CK(cudaMalloc(&hh2, (size_t) 256 * NF * 2));
        CK(cudaMalloc(&dm2, (size_t) 256 * NE * 4));
        k::Exl3FusedExpert wide = fx;
        wide.rows = 200;
        k::exl3_fused_gu(&wide, 1, x_d, gu2, NE, NF, s);
        k::exl3_fused_swiglu(&wide, 1, gu2, hh2, NF, s);
        k::exl3_fused_down(&wide, 1, hh2, dm2, NE, NF, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> g2((size_t) 200 * 2 * NF), d2((size_t) 200 * NE);
        CK(cudaMemcpy(g2.data(), gu2, g2.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(d2.data(), dm2, d2.size() * 4, cudaMemcpyDeviceToHost));
        std::printf("width stability: 128 rows vs 200 rows of the same expert: gate/up %s, down %s\n",
                    std::memcmp(g2.data(), gu_n.data(), gu_n.size() * 4) == 0 ? "bit-identical" : "DIFFER",
                    std::memcmp(d2.data(), dm_n.data(), dm_n.size() * 4) == 0 ? "bit-identical" : "DIFFER");
        cudaFree(gu2);
        cudaFree(hh2);
        cudaFree(dm2);
    }

    // ---- calibration: what cuBLAS reaches on a square FP16 x FP16 -> FP32 product on this card
    {
        const int S = 4096;
        uint16_t *A = nullptr, *B = nullptr;
        float* C = nullptr;
        CK(cudaMalloc(&A, (size_t) S * S * 2));
        CK(cudaMalloc(&B, (size_t) S * S * 2));
        CK(cudaMalloc(&C, (size_t) S * S * 4));
        CK(cudaMemset(A, 0, (size_t) S * S * 2));
        CK(cudaMemset(B, 0, (size_t) S * S * 2));
        const float alpha = 1.f, beta = 0.f;
        cublasHandle_t h;
        cublasCreate(&h);
        cublasSetStream(h, s);
        auto once = [&] {
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, S, S, S, &alpha, A, CUDA_R_16F, S, B, CUDA_R_16F, S, &beta, C,
                         CUDA_R_32F, S, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        };
        for (int i = 0; i < 3; ++i) once();
        CK(cudaStreamSynchronize(s));
        double best = 1e9;
        for (int r = 0; r < 10; ++r) {
            const double t0 = now_ms();
            for (int i = 0; i < 5; ++i) once();
            CK(cudaStreamSynchronize(s));
            best = std::min(best, (now_ms() - t0) / 5);
        }
        const double tms = best;
        std::printf("calibration: cuBLAS %d^3 fp16/f32acc: %.2f ms -> %.1f TFLOPS\n", S, tms, 2.0 * S * S * S / tms / 1e9);
        cudaFree(A);
        cudaFree(B);
        cudaFree(C);
        cublasDestroy(h);
    }

    // ---- timing: E experts of the chunk, real offsets
    const size_t blobs_bytes = (size_t) f.bytes * E;
    uint8_t* blobs = nullptr;
    CK(cudaMalloc(&blobs, blobs_bytes));
    for (int e = 0; e < E; ++e) CK(cudaMemcpy(blobs + (size_t) e * f.bytes, blob_h.data(), (size_t) f.bytes, cudaMemcpyHostToDevice));
    uint16_t* X = nullptr;
    float* GU = nullptr;
    uint16_t* HH = nullptr;
    float* DM = nullptr;
    const size_t TR = (size_t) T * 8;   // the expanded rows: each token once per routed expert
    CK(cudaMalloc(&X, TR * NE * 2));
    CK(cudaMalloc(&GU, TR * 2 * NF * 4));
    CK(cudaMalloc(&HH, TR * NF * 2));
    CK(cudaMalloc(&DM, TR * NE * 4));
    std::vector<uint16_t> xall(TR * NE);
    for (auto& v : xall) v = k::f16_from_f32(nd(rng));
    CK(cudaMemcpy(X, xall.data(), xall.size() * 2, cudaMemcpyHostToDevice));
    uint16_t* dq_gu_r[8] = {};
    uint16_t* dq_d_r[8] = {};
    for (int i = 0; i < 8; ++i) {
        CK(cudaMalloc(&dq_gu_r[i], (size_t) 2 * NF * NE * 2));
        CK(cudaMalloc(&dq_d_r[i], (size_t) NE * NF * 2));
    }
    cudaEvent_t done[8], free_e[8];
    for (int i = 0; i < 8; ++i) {
        CK(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&free_e[i], cudaEventDisableTiming));
    }

    auto time = [&](int iters, auto&& run) {
        std::vector<double> ms;
        for (int i = 0; i < iters; ++i) {
            CK(cudaStreamSynchronize(s));
            const double t0 = now_ms();
            run();
            CK(cudaStreamSynchronize(s));
            ms.push_back(now_ms() - t0);
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };

    // (a) the dequantizer alone, 4 experts a launch (kDqBatch), gate+up then down
    const double t_dq = time(20, [&] {
        for (int e = 0; e < E; e += 4) {
            const void* bp[4];
            uint16_t* gp[4];
            uint16_t* dp[4];
            for (int i = 0; i < 4; ++i) {
                bp[i] = blobs + (size_t) (e + i) * f.bytes;
                gp[i] = dq_gu_r[(e + i) % 8];
                dp[i] = dq_d_r[(e + i) % 8];
            }
            k::exl3_dequant_gu_f16_multi(L, bp, gp, 4, s);
            k::exl3_dequant_down_f16_multi(L, bp, dp, 4, s);
        }
        k::exl3_dequant_gu_f16(L, (const uint8_t*) blobs, dq_gu_r[0], s);   // keep it honest if E % 4
    });
    // (b) the products alone, one resident expert's fp16 weights reused (the algorithm is pinned at 128 rows)
    const double t_gemm = time(20, [&] {
        basalt::prefill::gemm_expert_pin(true);
        for (int e = 0; e < E; ++e) {
            gm.f16(X + (size_t) e * ROWS * NE, dq_gu_r[0], GU + (size_t) e * ROWS * 2 * NF, ROWS, 2 * NF, NE, 2 * NF);
            swiglu_il<<<(unsigned) ((ROWS * NF + 255) / 256), 256, 0, s>>>(GU + (size_t) e * ROWS * 2 * NF,
                                                                         HH + (size_t) e * ROWS * NF,
                                                                         (long long) ROWS * NF);
            gm.f16(HH + (size_t) e * ROWS * NF, dq_d_r[0], DM + (size_t) e * ROWS * NE, ROWS, NE, NF, NE);
        }
        basalt::prefill::gemm_expert_pin(false);
    });
    // (c) the current tree's path: the dequantizer on its own stream, 4 experts a batch, two batches deep
    const double t_old = time(20, [&] {
        for (int e = 0, b = 0; e < E; e += 4, ++b) {
            const int i0 = b % 2;   // four slots of the ring per batch
            for (int i = 0; i < 4; ++i) CK(cudaStreamWaitEvent(dq_s, free_e[4 * i0 + i], 0));
            const void* bp[4];
            uint16_t* gp[4];
            uint16_t* dp[4];
            for (int i = 0; i < 4; ++i) {
                bp[i] = blobs + (size_t) (e + i) * f.bytes;
                gp[i] = dq_gu_r[4 * i0 + i];
                dp[i] = dq_d_r[4 * i0 + i];
            }
            k::exl3_dequant_gu_f16_multi(L, bp, gp, 4, dq_s);
            k::exl3_dequant_down_f16_multi(L, bp, dp, 4, dq_s);
            for (int i = 0; i < 4; ++i) CK(cudaEventRecord(done[4 * i0 + i], dq_s));
            basalt::prefill::gemm_expert_pin(true);
            for (int i = 0; i < 4; ++i) {
                const int ex = e + i, sl = 4 * i0 + i;
                CK(cudaStreamWaitEvent(s, done[sl], 0));
                gm.f16(X + (size_t) ex * ROWS * NE, gp[i], GU + (size_t) ex * ROWS * 2 * NF, ROWS, 2 * NF, NE, 2 * NF);
                swiglu_il<<<(unsigned) ((ROWS * NF + 255) / 256), 256, 0, s>>>(GU + (size_t) ex * ROWS * 2 * NF,
                                                                             HH + (size_t) ex * ROWS * NF,
                                                                             (long long) ROWS * NF);
                gm.f16(HH + (size_t) ex * ROWS * NF, dp[i], DM + (size_t) ex * ROWS * NE, ROWS, NE, NF, NE);
                CK(cudaEventRecord(free_e[sl], s));
            }
            basalt::prefill::gemm_expert_pin(false);
        }
    });
    // (d) the fused path: 16 experts a launch, gate/up, one SwiGLU over the group, down
    std::vector<k::Exl3FusedExpert> fex((size_t) E);
    for (int e = 0; e < E; ++e) {
        fex[(size_t) e] = fx;
        fex[(size_t) e].blob = blobs + (size_t) e * f.bytes;
        fex[(size_t) e].row0 = e * ROWS;
    }
    const double t_fused = time(20, [&] {
        for (int e = 0; e < E; e += 16) {
            k::exl3_fused_gu(fex.data() + e, 16, X, GU, NE, NF, s);
            k::exl3_fused_swiglu(fex.data() + e, 16, GU, HH, NF, s);
            k::exl3_fused_down(fex.data() + e, 16, HH, DM, NE, NF, s);
        }
    });
    // diagnostics: the same launches with every expert reading the first rows (A stays in L2), and with every expert
    // reading the first blob (the trellis stays in L2), to see which stream the time goes to
    std::vector<k::Exl3FusedExpert> frow = fex, fblob = fex;
    for (int e = 0; e < E; ++e) { frow[(size_t) e].row0 = 0; fblob[(size_t) e].blob = blobs; }
    auto fused_run = [&](const std::vector<k::Exl3FusedExpert>& fe) {
        for (int e = 0; e < E; e += 16) {
            k::exl3_fused_gu(fe.data() + e, 16, X, GU, NE, NF, s);
            k::exl3_fused_swiglu(fe.data() + e, 16, GU, HH, NF, s);
            k::exl3_fused_down(fe.data() + e, 16, HH, DM, NE, NF, s);
        }
    };
    const double t_rows = time(20, [&] { fused_run(frow); });
    const double t_blobs = time(20, [&] { fused_run(fblob); });
    const double t_both = time(20, [&] {
        std::vector<k::Exl3FusedExpert> fb = frow;
        for (int e = 0; e < E; ++e) fb[(size_t) e].blob = blobs;
        fused_run(fb);
    });
    // the real routing's row counts: Binomial(T * 8, 1 / E), so half the experts get 129+ rows and a 64-row tile is
    // partly empty (the stored tiling this path has to live with)
    {
        std::mt19937 r2(11);
        std::binomial_distribution<int> bd(T * 8, 1.0 / E);
        std::vector<int> cnt((size_t) E);
        int sum = 0;
        for (int e = 0; e < E; ++e) sum += cnt[(size_t) e] = bd(r2);
        std::printf("  row counts: %d of %d rows, min %d max %d\n", sum, T * 8, *std::min_element(cnt.begin(), cnt.end()),
                    *std::max_element(cnt.begin(), cnt.end()));
        std::vector<k::Exl3FusedExpert> fin = fex;
        int r0 = 0;
        for (int e = 0; e < E; ++e) { fin[(size_t) e].row0 = r0; fin[(size_t) e].rows = cnt[(size_t) e]; r0 += cnt[(size_t) e]; }
        const double t = time(20, [&] {
            for (int e = 0; e < E; e += 16) {
                k::exl3_fused_gu(fin.data() + e, 16, X, GU, NE, NF, s);
                k::exl3_fused_swiglu(fin.data() + e, 16, GU, HH, NF, s);
                k::exl3_fused_down(fin.data() + e, 16, HH, DM, NE, NF, s);
            }
        });
        // the current tree at the same row counts
        const double t_old = time(20, [&] {
            for (int e = 0, b = 0; e < E; e += 4, ++b) {
                const int i0 = b % 2;
                for (int i = 0; i < 4; ++i) CK(cudaStreamWaitEvent(dq_s, free_e[4 * i0 + i], 0));
                const void* bp[4];
                uint16_t* gp[4];
                uint16_t* dp[4];
                for (int i = 0; i < 4; ++i) {
                    bp[i] = blobs + (size_t) (e + i) * f.bytes;
                    gp[i] = dq_gu_r[4 * i0 + i];
                    dp[i] = dq_d_r[4 * i0 + i];
                }
                k::exl3_dequant_gu_f16_multi(L, bp, gp, 4, dq_s);
                k::exl3_dequant_down_f16_multi(L, bp, dp, 4, dq_s);
                for (int i = 0; i < 4; ++i) CK(cudaEventRecord(done[4 * i0 + i], dq_s));
                basalt::prefill::gemm_expert_pin(true);
                for (int i = 0; i < 4; ++i) {
                    const int ex = e + i, sl = 4 * i0 + i, nr = cnt[(size_t) ex], o0 = fin[(size_t) ex].row0;
                    CK(cudaStreamWaitEvent(s, done[sl], 0));
                    gm.f16(X + (size_t) o0 * NE, gp[i], GU + (size_t) o0 * 2 * NF, nr, 2 * NF, NE, 2 * NF);
                    swiglu_il<<<(unsigned) ((nr * NF + 255) / 256), 256, 0, s>>>(GU + (size_t) o0 * 2 * NF,
                                                                                HH + (size_t) o0 * NF,
                                                                                (long long) nr * NF);
                    gm.f16(HH + (size_t) o0 * NF, dp[i], DM + (size_t) o0 * NE, nr, NE, NF, NE);
                    CK(cudaEventRecord(free_e[sl], s));
                }
                basalt::prefill::gemm_expert_pin(false);
            }
        });
        std::printf("  real row counts: current tree %.3f ms, fused %.3f ms (%.2fx)\n", t_old, t, t_old / t);
    }
    // the fused path with groups of 8, for a smaller launch
    const double t_fused8 = time(20, [&] {
        for (int e = 0; e < E; e += 8) {
            k::exl3_fused_gu(fex.data() + e, 8, X, GU, NE, NF, s);
            k::exl3_fused_swiglu(fex.data() + e, 8, GU, HH, NF, s);
            k::exl3_fused_down(fex.data() + e, 8, HH, DM, NE, NF, s);
        }
    });
    // A/B the two paths alternately in one process, so a neighbouring job's load hits both alike: the median of the
    // per-round ratios is the number to quote.
    auto old_run = [&](const std::vector<int>& cntv, const std::vector<k::Exl3FusedExpert>& fe) {
        for (int e = 0, b = 0; e < E; e += 4, ++b) {
            const int i0 = b % 2;
            for (int i = 0; i < 4; ++i) CK(cudaStreamWaitEvent(dq_s, free_e[4 * i0 + i], 0));
            const void* bp[4];
            uint16_t* gp[4];
            uint16_t* dp[4];
            for (int i = 0; i < 4; ++i) {
                bp[i] = blobs + (size_t) (e + i) * f.bytes;
                gp[i] = dq_gu_r[4 * i0 + i];
                dp[i] = dq_d_r[4 * i0 + i];
            }
            k::exl3_dequant_gu_f16_multi(L, bp, gp, 4, dq_s);
            k::exl3_dequant_down_f16_multi(L, bp, dp, 4, dq_s);
            for (int i = 0; i < 4; ++i) CK(cudaEventRecord(done[4 * i0 + i], dq_s));
            basalt::prefill::gemm_expert_pin(true);
            for (int i = 0; i < 4; ++i) {
                const int ex = e + i, sl = 4 * i0 + i, nr = cntv[(size_t) ex], o0 = fe[(size_t) ex].row0;
                CK(cudaStreamWaitEvent(s, done[sl], 0));
                gm.f16(X + (size_t) o0 * NE, gp[i], GU + (size_t) o0 * 2 * NF, nr, 2 * NF, NE, 2 * NF);
                swiglu_il<<<(unsigned) ((nr * NF + 255) / 256), 256, 0, s>>>(GU + (size_t) o0 * 2 * NF,
                                                                            HH + (size_t) o0 * NF, (long long) nr * NF);
                gm.f16(HH + (size_t) o0 * NF, dp[i], DM + (size_t) o0 * NE, nr, NE, NF, NE);
                CK(cudaEventRecord(free_e[sl], s));
            }
            basalt::prefill::gemm_expert_pin(false);
        }
    };
    auto new_run = [&](const std::vector<k::Exl3FusedExpert>& fe) {
        for (int e = 0; e < E; e += 16) {
            k::exl3_fused_gu(fe.data() + e, 16, X, GU, NE, NF, s);
            k::exl3_fused_swiglu(fe.data() + e, 16, GU, HH, NF, s);
            k::exl3_fused_down(fe.data() + e, 16, HH, DM, NE, NF, s);
        }
    };
    auto ab = [&](const char* what, const std::vector<int>& cntv, const std::vector<k::Exl3FusedExpert>& fe) {
        std::vector<double> ro, rn, rr;
        for (int i = 0; i < 15; ++i) {
            CK(cudaStreamSynchronize(s));
            double t = now_ms();
            old_run(cntv, fe);
            CK(cudaStreamSynchronize(s));
            ro.push_back(now_ms() - t);
            t = now_ms();
            new_run(fe);
            CK(cudaStreamSynchronize(s));
            rn.push_back(now_ms() - t);
            rr.push_back(ro.back() / rn.back());
        }
        std::sort(ro.begin(), ro.end());
        std::sort(rn.begin(), rn.end());
        std::sort(rr.begin(), rr.end());
        std::printf("  A/B %-22s old %7.3f ms  fused %7.3f ms  ratio %.2fx (median of %d rounds)\n", what, ro[7],
                    rn[7], rr[7], (int) rr.size());
        return rr[7];
    };
    std::vector<int> cntu((size_t) E, ROWS);
    const double r_uniform = ab("uniform 128 rows", cntu, fex);
    std::vector<int> cntv((size_t) E);
    {
        std::mt19937 r3(11);
        std::binomial_distribution<int> bd(T * 8, 1.0 / E);
        for (int e = 0; e < E; ++e) cntv[(size_t) e] = bd(r3);
    }
    std::vector<k::Exl3FusedExpert> fev = fex;
    {
        int r0 = 0;
        for (int e = 0; e < E; ++e) { fev[(size_t) e].row0 = r0; fev[(size_t) e].rows = cntv[(size_t) e]; r0 += cntv[(size_t) e]; }
    }
    const double r_real = ab("real row counts", cntv, fev);
    (void) r_uniform;
    (void) r_real;

    const double macs = (double) E * (2.0 * ROWS * 2 * NF * NE + 2.0 * ROWS * NE * NF);   // per layer
    std::printf("\nper layer (%d experts x %d rows, hidden %d, ff %d, chunk %d):\n", E, ROWS, NE, NF, T);
    std::printf("  dequantizer alone        %8.3f ms\n", t_dq);
    std::printf("  pinned cuBLAS alone      %8.3f ms\n", t_gemm);
    std::printf("  current tree (a+b, 2 streams) %8.3f ms\n", t_old);
    std::printf("  fused PAIR1 (groups of 16)    %8.3f ms  (%.2f TFLOP/s)\n", t_fused, 2 * macs / t_fused / 1e9);
    std::printf("  fused PAIR1 (groups of 8)     %8.3f ms  (%.2f TFLOP/s)\n", t_fused8, 2 * macs / t_fused8 / 1e9);
    std::printf("  diagnostics: rows in L2 %.3f ms, one blob %.3f ms, both %.3f ms\n", t_rows, t_blobs, t_both);
    std::printf("  41 layers: old %.1f ms, fused %.1f ms\n", 41 * t_old, 41 * t_fused);
    return 0;
}
