// tmp-exl3fused/dbg.cu - unit checks of the fused kernel's pieces, compiled in the kernel's own TU so the anonymous
// helpers are callable: (a) a pair-major tile's decode against stq_dequant_inner, (b) the A tile against a double
// Hadamard, (c) one mma against a double dot.
#include "../src/kernels/cuda/exl3_fused_gemm.cu"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include <algorithm>
#include <cmath>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;

static constexpr int NE = 2048, NF = 512;

#define CK(x)                                                                                       \
    do {                                                                                            \
        const cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                                     \
            std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);            \
            std::exit(1);                                                                            \
        }                                                                                           \
    } while (0)

namespace basalt::kernels {
// (a) decode one tile (band, input tile) of a matrix with the kernel's own code
__global__ void dbg_tile(const uint32_t* tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
                         uint16_t* out /*256: input*16+output*/) {
    const int lane = threadIdx.x & 31;
    if (threadIdx.x >= 32) return;
    constexpr int kPair[4] = {0, 2, 1, 3};
    for (int i = 0; i < 4; ++i) {
        const int j = 4 * lane + i;
        const uint32_t cw = pair_window16(tiles, n, ((j + 1) * n) >> 3);
        const uint32_t bits = pair_bits_rot3(cw, mult, mask0, mask1);
        const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), o = j / 16 + 8 * ((j % 4) / 2);
        out[16 * in + o] = (uint16_t) (bits & 0xffffu);
        out[16 * (in + 1) + o] = (uint16_t) (bits >> 16);
    }
}
// (b) the A tile of one K step: 64 tokens x 128 inputs
__global__ void dbg_a(const uint16_t* x, int ldx, const __half* suh, int k0, __half* as) {
    load_a(x, ldx, 0, 64, suh, k0, as);
}
// (c) one tile x 8 tokens: D[output][token]
__global__ void dbg_mma(const uint32_t* tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1, const __half* as,
                        float* out /*16 x 8*/) {
    const int lane = threadIdx.x & 31;
    if (threadIdx.x >= 32) return;
    uint32_t frag[4];
    constexpr int kPair[4] = {0, 2, 1, 3};
    for (int i = 0; i < 4; ++i) {
        const int j = 4 * lane + i;
        const uint32_t cw = pair_window16(tiles, n, ((j + 1) * n) >> 3);
        frag[kPair[i]] = pair_bits_rot3(cw, mult, mask0, mask1);
    }
    float d[4] = {};
    const __half* ar = as + (size_t) (lane >> 2) * kAPad;
    const uint32_t b0 = *(const uint32_t*) (ar + 2 * (lane & 3));
    const uint32_t b1 = *(const uint32_t*) (ar + 2 * (lane & 3) + 8);
    mma16816(d, frag, b0, b1);
    const int o = lane >> 2, t = 2 * (lane & 3);
    out[(size_t) o * 8 + t] = d[0];
    out[(size_t) o * 8 + t + 1] = d[1];
    out[(size_t) (o + 8) * 8 + t] = d[2];
    out[(size_t) (o + 8) * 8 + t + 1] = d[3];
}
// (d) one full block of the gate pass: outputs [ob * 128, +128) of tokens [0, 64)
__global__ void dbg_block(const FusedArgs a, int e, int rt, int ob) {
    extern __shared__ __align__(16) __half sm[];
    fused_block(a, e, rt, ob, sm);
}
}  // namespace basalt::kernels

static void put_f16(uint8_t* p, float v) {
    const uint16_t b = k::f16_from_f32(v);
    std::memcpy(p, &b, 2);
}
static double get_f16(const uint8_t* p, int i) {
    uint16_t b;
    std::memcpy(&b, p + 2 * i, 2);
    return (double) k::f32_from_f16(b);
}

int main() {
    constexpr int kAPad = 136;   // the kernel's A row stride (BK + 8)
    std::mt19937 rng(7);
    const int gt = cpu::kStqPairTypeBase + (40 - 24) / 2;
    cpu::StqPair pr = cpu::stq_pair_row(40);
    const uint32_t mask1 = pr.rot == 19 ? ((pr.mask1 >> 16) | (pr.mask1 << 16)) : pr.mask1;

    // a random trellis for gate: NE x NF, pair-major
    const size_t gu_bytes = (size_t) NE * NF * 40 / 128;
    std::vector<uint8_t> trellis(gu_bytes);
    for (auto& b : trellis) b = (uint8_t) rng();
    std::vector<float> suh((size_t) NE), svh((size_t) NF);
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    std::vector<uint8_t> suhb((size_t) NE * 2), svhb((size_t) NF * 2);
    for (int i = 0; i < NE; ++i) { suh[(size_t) i] = ((rng() & 1) ? -1.f : 1.f) * su(rng); put_f16(&suhb[(size_t) i * 2], suh[(size_t) i]); }
    for (int i = 0; i < NF; ++i) { svh[(size_t) i] = sv(rng); put_f16(&svhb[(size_t) i * 2], svh[(size_t) i]); }

    // (a) one tile: band 0 (outputs 0..15), input tile 0 (inputs 0..15)
    {
        std::vector<float> inner((size_t) NE * NF);
        cpu::stq_dequant_inner(gt, trellis.data(), NE, NF, inner.data());
        uint32_t* t_d = nullptr;
        uint16_t* out_d = nullptr;
        CK(cudaMalloc(&t_d, gu_bytes));
        CK(cudaMalloc(&out_d, 512));
        CK(cudaMemcpy(t_d, trellis.data(), gu_bytes, cudaMemcpyHostToDevice));
        k::dbg_tile<<<1, 64>>>(t_d, 40, pr.mult, pr.mask0, mask1, out_d);
        CK(cudaStreamSynchronize(0));
        std::vector<uint16_t> got(256);
        CK(cudaMemcpy(got.data(), out_d, 512, cudaMemcpyDeviceToHost));
        double worst = 0, scale = 0;
        for (int i = 0; i < 16; ++i)
            for (int o = 0; o < 16; ++o) {
                const double want = inner[(size_t) o * NE + i];
                worst = std::max(worst, std::fabs((double) k::f32_from_f16(got[16 * i + o]) - want));
                scale = std::max(scale, std::fabs(want));
            }
        std::printf("(a) tile decode: max abs %.3e, scale %.3e, relative %.2e\n", worst, scale, worst / scale);
        cudaFree(t_d);
        cudaFree(out_d);
    }

    // (b) the A tile: x rows random, 64 tokens x 128 inputs
    const int K0 = 0;
    std::vector<uint16_t> x((size_t) 64 * NE);
    std::vector<float> xf((size_t) 64 * NE);
    for (size_t i = 0; i < xf.size(); ++i) {
        xf[i] = (float) std::normal_distribution<float>(0.f, 1.f)(rng);
        x[i] = k::f16_from_f32(xf[i]);
    }
    uint16_t *x_d = nullptr, *suh_d = nullptr;
    __half* as_d = nullptr;
    CK(cudaMalloc(&x_d, x.size() * 2));
    CK(cudaMalloc(&suh_d, suhb.size()));
    CK(cudaMalloc(&as_d, (size_t) 64 * kAPad * 2));
    CK(cudaMemcpy(x_d, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(suh_d, suhb.data(), suhb.size(), cudaMemcpyHostToDevice));
    k::dbg_a<<<1, 256>>>(x_d, NE, (const __half*) suh_d, K0, as_d);
    CK(cudaStreamSynchronize(0));
    std::vector<uint16_t> as((size_t) 64 * kAPad);
    CK(cudaMemcpy(as.data(), as_d, as.size() * 2, cudaMemcpyDeviceToHost));
    double aworst = 0, ascale = 0;
    for (int t = 0; t < 64; ++t) {
        std::vector<double> a((size_t) 128);
        for (int i = 0; i < 128; ++i) a[(size_t) i] = (double) xf[(size_t) t * NE + i] * get_f16(suhb.data(), i);
        for (int len = 1; len < 128; len <<= 1)
            for (int i = 0; i < 128; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const double p = a[(size_t) j], q = a[(size_t) (j + len)];
                    a[(size_t) j] = p + q;
                    a[(size_t) (j + len)] = p - q;
                }
        for (int i = 0; i < 128; ++i) a[(size_t) i] /= 128.0;
        for (int i = 0; i < 128; ++i) {
            const double want = a[(size_t) i];
            const double got = (double) k::f32_from_f16(as[(size_t) t * kAPad + i]);
            aworst = std::max(aworst, std::fabs(got - want));
            ascale = std::max(ascale, std::fabs(want));
        }
    }
    std::printf("(b) A tile: max abs %.3e, scale %.3e, relative %.2e\n", aworst, ascale, aworst / ascale);

    // (c) one mma: the tile of (a) against the first 8 tokens of the A tile
    {
        std::vector<float> inner((size_t) NE * NF);
        cpu::stq_dequant_inner(gt, trellis.data(), NE, NF, inner.data());
        uint32_t* t_d = nullptr;
        float* out_d = nullptr;
        CK(cudaMalloc(&t_d, gu_bytes));
        CK(cudaMalloc(&out_d, 16 * 8 * 4));
        CK(cudaMemcpy(t_d, trellis.data(), gu_bytes, cudaMemcpyHostToDevice));
        k::dbg_mma<<<1, 32>>>(t_d, 40, pr.mult, pr.mask0, mask1, as_d, out_d);
        CK(cudaStreamSynchronize(0));
        std::vector<float> got(16 * 8);
        CK(cudaMemcpy(got.data(), out_d, got.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0, scale = 0;
        for (int o = 0; o < 16; ++o)
            for (int t = 0; t < 8; ++t) {
                double want = 0;
                for (int i = 0; i < 16; ++i) {
                    const double ai = (double) k::f32_from_f16(as[(size_t) t * kAPad + i]);
                    want += (double) inner[(size_t) o * NE + i] * ai;
                }
                worst = std::max(worst, std::fabs((double) got[(size_t) o * 8 + t] - want));
                scale = std::max(scale, std::fabs(want));
            }
        std::printf("(c) one mma vs the double dot: max abs %.3e, scale %.3e, relative %.2e\n", worst, scale,
                    worst / scale);
        cudaFree(t_d);
        cudaFree(out_d);
    }

    // (d) one whole block of the gate pass against the double reference
    {
        std::vector<float> inner((size_t) NE * NF);
        cpu::stq_dequant_inner(gt, trellis.data(), NE, NF, inner.data());
        const size_t blob_bytes = 2 * (size_t) NE * NF * 40 / 128 + 2 * (size_t) NF * NE * 40 / 128 +
                                  6 * (size_t) (NE + NF) * 2;
        std::vector<uint8_t> blob(blob_bytes);
        std::memcpy(blob.data(), trellis.data(), (size_t) NE * NF * 40 / 128);
        std::memcpy(blob.data() + (size_t) NE * NF * 40 / 128, trellis.data(), (size_t) NE * NF * 40 / 128);
        uint8_t* v = blob.data() + blob_bytes - 6 * (size_t) (NE + NF) * 2;
        std::memcpy(v, suhb.data(), suhb.size());
        std::memcpy(v + 2 * NE, svhb.data(), svhb.size());
        std::memcpy(v + 2 * NE + 2 * NF, suhb.data(), suhb.size());
        std::memcpy(v + 4 * NE + 2 * NF, svhb.data(), svhb.size());
        uint8_t* blob_d = nullptr;
        CK(cudaMalloc(&blob_d, blob_bytes));
        CK(cudaMemcpy(blob_d, blob.data(), blob_bytes, cudaMemcpyHostToDevice));
        float* gu_d = nullptr;
        CK(cudaMalloc(&gu_d, (size_t) 64 * 2 * NF * 4));
        CK(cudaMemset(gu_d, 0, (size_t) 64 * 2 * NF * 4));
        k::FusedArgs a;
        std::memset(&a, 0, sizeof a);
        a.ex[0].blob = blob_d;
        a.ex[0].rows = 64;
        a.ex[0].row0 = 0;
        a.ex[0].gu_n = 40;
        a.ex[0].d_n = 40;
        a.ex[0].gu_mult = pr.mult;
        a.ex[0].gu_mask0 = pr.mask0;
        a.ex[0].gu_mask1 = mask1;
        a.ex[0].d_mult = pr.mult;
        a.ex[0].d_mask0 = pr.mask0;
        a.ex[0].d_mask1 = mask1;
        a.ex[0].up_off = (uint32_t) ((size_t) NE * NF * 40 / 128);
        a.ex[0].down_off = (uint32_t) (2 * (size_t) NE * NF * 40 / 128);
        a.ex[0].vec_off = (uint32_t) (blob_bytes - 6 * (size_t) (NE + NF) * 2);
        a.n = 1;
        a.n_embd = NE;
        a.n_ff = NF;
        a.nblocks = 8;
        a.ldx = NE;
        a.ldy = 2 * NF;
        a.down = 0;
        a.x = x_d;
        a.out = gu_d;
        for (int ob = 0; ob < 8; ++ob) {
            k::dbg_block<<<1, 256, 1024 * 33, 0>>>(a, 0, 0, ob);
            CK(cudaStreamSynchronize(0));
        }
        std::vector<float> gu((size_t) 64 * 2 * NF);
        CK(cudaMemcpy(gu.data(), gu_d, gu.size() * 4, cudaMemcpyDeviceToHost));
        // reference: A = H_n(suh x) (double), z = inner^T A, y = svh H_n(z)
        double worst = 0, scale = 0;
        for (int t = 0; t < 8; ++t) {
            std::vector<double> A((size_t) NE);
            for (int i = 0; i < NE; ++i) A[(size_t) i] = (double) xf[(size_t) t * NE + i] * get_f16(suhb.data(), i);
            for (int len = 1; len < 128; len <<= 1)
                for (int b0 = 0; b0 < NE; b0 += 128)
                    for (int i = 0; i < 128; i += len << 1)
                        for (int j = i; j < i + len; ++j) {
                            const double pp = A[(size_t) (b0 + j)], qq = A[(size_t) (b0 + j + len)];
                            A[(size_t) (b0 + j)] = pp + qq;
                            A[(size_t) (b0 + j + len)] = pp - qq;
                        }
            for (auto& vv : A) vv /= 128.0;
            std::vector<double> z((size_t) NF, 0.0);
            for (int o = 0; o < NF; ++o)
                for (int i = 0; i < NE; ++i) z[(size_t) o] += (double) inner[(size_t) o * NE + i] * A[(size_t) i];
            for (int len = 1; len < 128; len <<= 1)
                for (int b0 = 0; b0 < NF; b0 += 128)
                    for (int i = 0; i < 128; i += len << 1)
                        for (int j = i; j < i + len; ++j) {
                            const double pp = z[(size_t) (b0 + j)], qq = z[(size_t) (b0 + j + len)];
                            z[(size_t) (b0 + j)] = pp + qq;
                            z[(size_t) (b0 + j + len)] = pp - qq;
                        }
            for (int o = 0; o < NF; ++o) {
                const double want = z[(size_t) o] * get_f16(svhb.data(), o);
                const double got = (double) gu[(size_t) t * 2 * NF + 2 * o];
                worst = std::max(worst, std::fabs(got - want));
                scale = std::max(scale, std::fabs(want));
            }
        }
        std::printf("(d) one gate block (all 8 output blocks): max abs %.3e, scale %.3e, relative %.2e\n", worst, scale,
                    worst / scale);
    }
    return 0;
}
// (d) one whole block's epilogue: appended check, run by dbg2
