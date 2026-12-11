// tests/kernels/sm86_gating_proj_test.cu - gdn_gating_proj on a card without thread-block clusters (the slice kernel:
// one 16-row mma tile per block, the eight K slices on its four warps, partials summed in rank order in shared memory)
// against a double-precision reference of the same product and gates.
//
//     sm86_gating_proj_test
//
// gate[t][h] = softplus(a[t][h] + dt[h]) * ssm_a[h], beta[t][h] = sigmoid(b[t][h]), [a; b] = x . w^T, for FP32 x (two
// BF16 terms) and BF16 x, HV = 48 and 32, a whole tile of rows and a ragged one (the tail tiles of the launch).  x's
// two-term split is about 17 bits, so the tolerances are the ones tests/kernels/dense_ops_parity.cpp uses against its
// double reference: 3e-4 on the gate, 3e-5 on beta.
#include "basalt/kernels/dense_ops.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace {

int fails = 0;

void check(const char* what, cudaError_t e) {
    if (e == cudaSuccess) return;
    std::printf("  %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

struct Ref {
    std::vector<double> gate, beta;
};

// the reference: an exact product in double, then the epilogue's expression
template <class X>
Ref reference(const std::vector<X>& x, const std::vector<uint16_t>& w, const std::vector<float>& dt,
              const std::vector<float>& ssm_a, int T, int HV, int K) {
    Ref r;
    r.gate.assign((size_t) T * HV, 0.0);
    r.beta.assign((size_t) T * HV, 0.0);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < HV; ++h) {
            double a = 0.0, b = 0.0;
            for (int k = 0; k < K; ++k) {
                double xv;
                if constexpr (std::is_same_v<X, float>) xv = x[(size_t) t * K + k];
                else {
                    const __nv_bfloat16 hb = __ushort_as_bfloat16(x[(size_t) t * K + k]);
                    xv = __bfloat162float(hb);
                }
                a += xv * __bfloat162float(__ushort_as_bfloat16(w[(size_t) h * K + k]));
                b += xv * __bfloat162float(__ushort_as_bfloat16(w[(size_t) (HV + h) * K + k]));
            }
            const double v = a + dt[h];
            r.gate[(size_t) t * HV + h] = (v > 20.0 ? v : std::log1p(std::exp(v))) * ssm_a[h];
            r.beta[(size_t) t * HV + h] = 1.0 / (1.0 + std::exp(-b));
        }
    return r;
}

template <class X>
void run(const char* name, int T, int HV, int K, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<X> x((size_t) T * K);
    for (auto& v : x) {
        const float f = 0.5f * nd(rng);
        if constexpr (std::is_same_v<X, float>) v = f;
        else v = __bfloat16_as_ushort(__float2bfloat16_rn(f));
    }
    std::vector<uint16_t> w((size_t) 2 * HV * K);
    for (auto& v : w) v = __bfloat16_as_ushort(__float2bfloat16_rn(0.1f * nd(rng)));
    std::vector<float> dt((size_t) HV), sa((size_t) HV);
    for (auto& v : dt) v = 0.3f * nd(rng);
    for (auto& v : sa) v = 0.5f + 0.1f * nd(rng);

    X* dx = nullptr;
    uint16_t* dw = nullptr;
    float *ddt = nullptr, *dsa = nullptr, *dg = nullptr, *db = nullptr;
    check("malloc", cudaMalloc(&dx, x.size() * sizeof(X)));
    check("malloc", cudaMalloc(&dw, w.size() * sizeof(uint16_t)));
    check("malloc", cudaMalloc(&ddt, (size_t) HV * sizeof(float)));
    check("malloc", cudaMalloc(&dsa, (size_t) HV * sizeof(float)));
    check("malloc", cudaMalloc(&dg, (size_t) T * HV * sizeof(float)));
    check("malloc", cudaMalloc(&db, (size_t) T * HV * sizeof(float)));
    check("copy", cudaMemcpy(dx, x.data(), x.size() * sizeof(X), cudaMemcpyHostToDevice));
    check("copy", cudaMemcpy(dw, w.data(), w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    check("copy", cudaMemcpy(ddt, dt.data(), (size_t) HV * sizeof(float), cudaMemcpyHostToDevice));
    check("copy", cudaMemcpy(dsa, sa.data(), (size_t) HV * sizeof(float), cudaMemcpyHostToDevice));
    check("fill", cudaMemset(dg, 0xFF, (size_t) T * HV * sizeof(float)));
    check("fill", cudaMemset(db, 0xFF, (size_t) T * HV * sizeof(float)));
    if constexpr (std::is_same_v<X, float>)
        basalt::kernels::gdn_gating_proj(dx, dw, ddt, dsa, dg, db, T, HV, K, nullptr);
    else
        basalt::kernels::gdn_gating_proj((const uint16_t*) dx, dw, ddt, dsa, dg, db, T, HV, K, nullptr);
    check("sync", cudaDeviceSynchronize());

    const Ref want = reference<X>(x, w, dt, sa, T, HV, K);
    std::vector<float> g((size_t) T * HV), b((size_t) T * HV);
    check("back", cudaMemcpy(g.data(), dg, g.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check("back", cudaMemcpy(b.data(), db, b.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double wg = 0.0, wb = 0.0;
    int bad = 0;
    for (size_t i = 0; i < g.size(); ++i) {
        const double dg_ = std::fabs(g[i] - want.gate[i]);
        const double db_ = std::fabs(b[i] - want.beta[i]);
        wg = std::max(wg, dg_);
        wb = std::max(wb, db_);
        if (!(dg_ <= 3e-4) || !(db_ <= 3e-5)) ++bad;
    }
    std::printf("  %-44s %s  (max |gate| %.2e, |beta| %.2e, %d of %zu over tolerance)\n", name,
                bad ? "*** WRONG ***" : "matches", wg, wb, bad, g.size());
    fails += bad;
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(ddt);
    cudaFree(dsa);
    cudaFree(dg);
    cudaFree(db);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::printf("no GPU\n");
        return 77;
    }
    std::printf("sm86_gating_proj_test: %s, cc %d.%d\n", prop.name, prop.major, prop.minor);
    std::mt19937 rng(23);
    const int K = 512;
    for (int HV : {48, 32}) {
        for (int T : {16, 64, 100}) {   // one tile, whole tiles, and a ragged tail (100 = 6 tiles of 16 + 4 rows)
            char name[128];
            std::snprintf(name, sizeof name, "fp32 x, T %d, HV %d, K %d", T, HV, K);
            run<float>(name, T, HV, K, rng);
            std::snprintf(name, sizeof name, "bf16 x, T %d, HV %d, K %d", T, HV, K);
            run<uint16_t>(name, T, HV, K, rng);
        }
    }
    std::printf("%s\n", fails ? "*** FAILED ***" : "the slice kernel matches the double reference");
    return fails ? 1 : 0;
}
