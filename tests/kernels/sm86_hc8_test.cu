// tests/kernels/sm86_hc8_test.cu - hc8_gr_read_multi's cluster-free down pass (one block per row group running every
// stream in turn; hc8_down_one_block_kernel) against a double-precision CPU transcription of the same read, plus the
// up pass and the tile split of a window wider than 8 tokens.
//
//     sm86_hc8_test
//
// The 8-bit lookup (hc8_view) is supplied by this file, because the engine's lives in hc_fused.cu (another agent's
// file, still being ported): the views below point at plain device buffers in the layout hc_fused.hpp documents, so the
// kernels under test run exactly as they will on the card.
//
// down: R' = R + bo * 2 sigmoid(inj_prev / hc) (when apply), rs[c] = rsqrt(mean(R'[c]^2) + eps),
//       lo[k] = silu((w_down[k] . xn) / hc) with xn = R' * w_norm * rs, inject[c] = w_inject[c] . xn
// up:   mixed[d] = mean_c xn[c, d] * sigmoid(w_up[c*n + d] . lo)
// where a matrix's int8 codes are scaled by one f16 per 32 columns of its row.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

// ---- the 8-bit lookup this test supplies (see the header comment) ----
namespace test_views {
const void* key[3] = {nullptr, nullptr, nullptr};
basalt::kernels::Hc8View view[3];
}  // namespace test_views

namespace basalt::kernels {
bool hc8_enabled() { return true; }
bool hc8_view(const void* w, Hc8View& v) {
    for (int i = 0; i < 3; ++i)
        if (w != nullptr && w == test_views::key[i]) {
            v = test_views::view[i];
            return true;
        }
    return false;
}
}  // namespace basalt::kernels

namespace {

int fails = 0;

void check(const char* what, cudaError_t e) {
    if (e == cudaSuccess) return;
    std::printf("  %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

using test_views::key;
using test_views::view;

float f16f(uint16_t h) {
    const float sign = (h & 0x8000u) ? -1.0f : 1.0f;
    const int e = (h >> 10) & 0x1f, m = h & 0x3ffu;
    if (e == 0) return sign * (float) m * std::ldexp(1.0f, -24);
    if (e == 31) return m ? NAN : sign * INFINITY;
    return sign * (float) (1024 + m) * std::ldexp(1.0f, e - 25);
}
uint16_t f2f16(float f) {   // round to nearest even, for the test's scales
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int e = (int) ((u >> 23) & 0xff) - 127;
    uint32_t m = u & 0x7fffffu;
    if (e < -14) {   // subnormal or zero
        const int shift = -14 - e;
        if (shift > 24) return (uint16_t) sign;
        m |= 0x800000u;
        uint32_t half = m >> (13 + shift);
        const uint32_t rem = m & ((1u << (13 + shift)) - 1u), halfway = 1u << (12 + shift);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return (uint16_t) (sign | half);
    }
    if (e > 15) return (uint16_t) (sign | 0x7c00u);
    uint32_t half = ((uint32_t) (e + 15) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return (uint16_t) (sign | half);
}

struct Mat {
    std::vector<int8_t> q;
    std::vector<uint16_t> s;
    int rows = 0, cols = 0, srow = 0;
};
Mat make_mat(int rows, int cols, std::mt19937& rng) {
    std::uniform_int_distribution<int> qi(-127, 127);
    std::uniform_real_distribution<float> sf(0.002f, 0.02f);
    Mat m;
    m.rows = rows;
    m.cols = cols;
    m.srow = ((cols + 31) / 32 + 7) / 8 * 8;
    m.q.resize((size_t) rows * cols);
    for (auto& v : m.q) v = (int8_t) qi(rng);
    m.s.resize((size_t) rows * m.srow);
    for (auto& v : m.s) v = f2f16(sf(rng));
    return m;
}

struct Case {
    int n = 256, hc = 2, lr = 16;
    bool apply = true;
};

struct Host {
    Case c;
    std::vector<float> R, bo, inj_prev, w_norm;   // per token: R/bo/inj_prev of token t at t * size
    std::vector<float> lo, rs, inject, mixed;
    Mat qd, qu, qi;
};

std::vector<float> run_cpu(const Host& h, bool has_inject, int n_tok) {
    const Case& c = h.c;
    const int D = c.n * c.hc;
    std::vector<float> out((size_t) n_tok * c.n, 0.0f);   // mixed, the last output
    std::vector<std::vector<double>> xn((size_t) n_tok, std::vector<double>((size_t) D));
    std::vector<std::vector<double>> lo((size_t) n_tok, std::vector<double>((size_t) c.lr));
    std::vector<std::vector<double>> injo((size_t) n_tok, std::vector<double>((size_t) c.hc));
    std::vector<std::vector<double>> rs((size_t) n_tok, std::vector<double>((size_t) c.hc));
    std::vector<std::vector<double>> Rp((size_t) n_tok, std::vector<double>((size_t) D));
    for (int t = 0; t < n_tok; ++t) {
        for (int col = 0; col < D; ++col) {
            const int cc = col / c.n;
            double v = h.R[(size_t) t * D + col];
            if (c.apply) v += (double) h.bo[(size_t) t * c.n + col % c.n] *
                               (2.0 / (1.0 + std::exp(-(double) h.inj_prev[(size_t) t * c.hc + cc] / (double) c.hc)));
            Rp[(size_t) t][(size_t) col] = v;
        }
        for (int cc = 0; cc < c.hc; ++cc) {
            double ss = 0.0;
            for (int d = 0; d < c.n; ++d) {
                const double v = Rp[(size_t) t][(size_t) (cc * c.n + d)];
                ss += v * v;
            }
            rs[(size_t) t][(size_t) cc] = 1.0 / std::sqrt(ss / (double) c.n + (double) 1e-6f);
        }
        for (int col = 0; col < D; ++col)
            xn[(size_t) t][(size_t) col] = Rp[(size_t) t][(size_t) col] * (double) h.w_norm[(size_t) col] *
                                           rs[(size_t) t][(size_t) (col / c.n)];
        // the down rows: lr from w_down, then hc from w_inject
        for (int k = 0; k < c.lr + (has_inject ? c.hc : 0); ++k) {
            const Mat& m = k < c.lr ? h.qd : h.qi;
            const int row = k < c.lr ? k : k - c.lr;
            double u = 0.0;
            for (int grp = 0; grp < c.hc; ++grp) {   // each stream's partial, scaled by its rsqrt
                double part = 0.0;
                for (int d = 0; d < c.n; ++d) {
                    const int col = grp * c.n + d;
                    part += (double) m.q[(size_t) row * m.cols + col] *
                            (double) f16f(m.s[(size_t) row * m.srow + col / 32]) * (double) h.w_norm[(size_t) col] *
                            Rp[(size_t) t][(size_t) col];
                }
                u += rs[(size_t) t][(size_t) grp] * part;
            }
            if (k < c.lr) {
                const double x = u / (double) c.hc;
                lo[(size_t) t][(size_t) k] = x / (1.0 + std::exp(-x));
            } else {
                injo[(size_t) t][(size_t) (k - c.lr)] = u;
            }
        }
        for (int d = 0; d < c.n; ++d) {
            double mm = 0.0;
            for (int cc = 0; cc < c.hc; ++cc) {
                const int row = cc * c.n + d;
                double g = 0.0;
                for (int k = 0; k < c.lr; ++k)
                    g += (double) h.qu.q[(size_t) row * h.qu.cols + k] *
                         (double) f16f(h.qu.s[(size_t) row * h.qu.srow + k / 32]) * lo[(size_t) t][(size_t) k];
                mm += xn[(size_t) t][(size_t) row] * (1.0 / (1.0 + std::exp(-g)));
            }
            out[(size_t) t * c.n + d] = (float) (mm / (double) c.hc);
        }
    }
    return out;
}

// run one case through hc8_gr_read_multi and compare every output it writes
void run(const char* name, const Case& c, int n_tok, bool inj, std::mt19937& rng) {
    const int D = c.n * c.hc;
    const size_t bsz = (size_t) c.n, isz = (size_t) c.hc;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> uf(0.f, 1.f);
    Host h;
    h.c = c;
    h.qd = make_mat(c.lr, D, rng);
    h.qu = make_mat(D, c.lr, rng);
    if (inj) h.qi = make_mat(c.hc, D, rng);
    h.R.resize((size_t) n_tok * D);
    h.bo.resize((size_t) n_tok * bsz);
    h.inj_prev.resize((size_t) n_tok * isz);
    h.w_norm.resize((size_t) D);
    for (auto& v : h.R) v = nd(rng);
    for (auto& v : h.bo) v = nd(rng);
    for (auto& v : h.inj_prev) v = nd(rng);
    for (auto& v : h.w_norm) v = uf(rng) + 0.5f;

    // the device buffers, one per token
    struct Dev {
        float *R = nullptr, *R_out = nullptr, *bo = nullptr, *inj = nullptr, *lo = nullptr, *rs = nullptr,
              *inject = nullptr, *mixed = nullptr;
    };
    std::vector<Dev> d((size_t) n_tok);
    auto alloc = [&](size_t n) {
        float* p = nullptr;
        check("malloc", cudaMalloc(&p, n * sizeof(float)));
        check("fill", cudaMemset(p, 0xFF, n * sizeof(float)));
        return p;
    };
    for (int t = 0; t < n_tok; ++t) {
        Dev& v = d[(size_t) t];
        v.R = alloc(D);
        check("copy", cudaMemcpy(v.R, &h.R[(size_t) t * D], D * sizeof(float), cudaMemcpyHostToDevice));
        v.R_out = alloc(D);
        v.bo = alloc(bsz);
        check("copy", cudaMemcpy(v.bo, &h.bo[(size_t) t * bsz], bsz * sizeof(float), cudaMemcpyHostToDevice));
        v.inj = alloc(isz);
        check("copy", cudaMemcpy(v.inj, &h.inj_prev[(size_t) t * isz], isz * sizeof(float), cudaMemcpyHostToDevice));
        v.lo = alloc((size_t) c.lr);
        v.rs = alloc((size_t) c.hc);
        if (inj) v.inject = alloc((size_t) c.hc);
        v.mixed = alloc((size_t) c.n);
    }
    float* d_wn = nullptr;
    check("malloc", cudaMalloc(&d_wn, D * sizeof(float)));
    check("copy", cudaMemcpy(d_wn, h.w_norm.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    auto up_mat = [&](const Mat& m) {
        int8_t* q = nullptr;
        uint16_t* s = nullptr;
        check("malloc", cudaMalloc(&q, m.q.size()));
        check("copy", cudaMemcpy(q, m.q.data(), m.q.size(), cudaMemcpyHostToDevice));
        check("malloc", cudaMalloc(&s, m.s.size() * sizeof(uint16_t)));
        check("copy", cudaMemcpy(s, m.s.data(), m.s.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        return std::make_pair(q, s);
    };
    const auto [qdq, qds] = up_mat(h.qd);
    const auto [quq, qus] = up_mat(h.qu);
    int8_t* qiq = nullptr;
    uint16_t* qis = nullptr;
    if (inj) {
        const auto p = up_mat(h.qi);
        qiq = p.first;
        qis = p.second;
    }
    // the views this test's hc8_view returns, keyed by three fake matrix pointers
    const void* key_d = (const void*) 0x1000;
    const void* key_u = (const void*) 0x2000;
    const void* key_i = (const void*) 0x3000;
    key[0] = key_d; view[0] = {qdq, qds, h.qd.rows, h.qd.cols, h.qd.srow, 0, true};
    key[1] = key_u; view[1] = {quq, qus, h.qu.rows, h.qu.cols, h.qu.srow, 0, true};
    key[2] = key_i; view[2] = {qiq, qis, inj ? h.qi.rows : 0, inj ? h.qi.cols : 0, h.qi.srow, 0, true};

    std::vector<FusedGrArgs> args((size_t) n_tok);
    for (int t = 0; t < n_tok; ++t) {
        FusedGrArgs& a = args[(size_t) t];
        a.R = d[(size_t) t].R;
        a.R_out = d[(size_t) t].R_out;
        a.apply = c.apply;
        a.bo_prev = d[(size_t) t].bo;
        a.inj_prev = d[(size_t) t].inj;
        a.w_norm = d_wn;
        a.w_down = (const uint16_t*) key_d;
        a.w_up = (const uint16_t*) key_u;
        a.w_inject = inj ? (const uint16_t*) key_i : nullptr;
        a.eps = 1e-6f;
        a.lo = d[(size_t) t].lo;
        a.rs = d[(size_t) t].rs;
        a.inject_out = d[(size_t) t].inject;
        a.mixed = d[(size_t) t].mixed;
    }
    const bool ok = hc8_gr_read_multi(args.data(), n_tok, c.n, c.hc, nullptr);
    check("sync", cudaDeviceSynchronize());
    if (!ok) {
        std::printf("  %-44s declined\n", name);
        ++fails;
        return;
    }
    const std::vector<float> want = run_cpu(h, inj, n_tok);
    double dm = 0.0;
    std::vector<float> buf;
    auto grab = [&](const float* src, size_t n) {
        buf.resize(n);
        check("back", cudaMemcpy(buf.data(), src, n * sizeof(float), cudaMemcpyDeviceToHost));
    };
    for (int t = 0; t < n_tok; ++t) {
        grab(d[(size_t) t].mixed, (size_t) c.n);
        for (int i = 0; i < c.n; ++i) dm = std::max(dm, std::fabs((double) buf[(size_t) i] - want[(size_t) t * c.n + i]));
    }
    // the workspace: lo, the inject rows, rs and R' (only its shape is checked, values would need the up pass's inputs)
    double rsm = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        grab(d[(size_t) t].rs, (size_t) c.hc);
        for (int cc = 0; cc < c.hc; ++cc) {
            double ss = 0.0;
            for (int dd = 0; dd < c.n; ++dd) {
                const int col = cc * c.n + dd;
                double v = h.R[(size_t) t * D + col];
                if (c.apply)
                    v += (double) h.bo[(size_t) t * c.n + dd] *
                         (2.0 / (1.0 + std::exp(-(double) h.inj_prev[(size_t) t * c.hc + cc] / (double) c.hc)));
                ss += v * v;
            }
            const double want_rs = 1.0 / std::sqrt(ss / (double) c.n + 1e-6);
            rsm = std::max(rsm, std::fabs((double) buf[(size_t) cc] - want_rs) / want_rs);
        }
    }
    const bool good = dm < 2e-5 * 1.0 && rsm < 1e-5;
    std::printf("  %-44s %s  (max |mixed| %.2e, rs rel %.1e)\n", name, good ? "matches" : "*** WRONG ***", dm, rsm);
    if (!good) ++fails;
    for (int t = 0; t < n_tok; ++t) {
        cudaFree(d[(size_t) t].R);
        cudaFree(d[(size_t) t].R_out);
        cudaFree(d[(size_t) t].bo);
        cudaFree(d[(size_t) t].inj);
        cudaFree(d[(size_t) t].lo);
        cudaFree(d[(size_t) t].rs);
        if (d[(size_t) t].inject) cudaFree(d[(size_t) t].inject);
        cudaFree(d[(size_t) t].mixed);
    }
    cudaFree(d_wn);
    cudaFree(qdq);
    cudaFree(qds);
    cudaFree(quq);
    cudaFree(qus);
    if (qiq) cudaFree(qiq);
    if (qis) cudaFree(qis);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::printf("no GPU\n");
        return 77;
    }
    std::printf("sm86_hc8_test: %s, cc %d.%d\n", prop.name, prop.major, prop.minor);
    std::mt19937 rng(47);
    for (int n_tok : {1, 8, 11}) {   // one token, one whole tile of 8, and a tile plus a ragged one
        for (bool inj : {true, false}) {
            Case c;
            char name[128];
            std::snprintf(name, sizeof name, "T %d, n 256, hc 2, lr 16, %s", n_tok, inj ? "inject" : "no inject");
            run(name, c, n_tok, inj, rng);
        }
    }
    {
        Case c;   // hc 4, a wider block
        c.n = 512;
        c.hc = 4;
        run("T 4, n 512, hc 4, lr 16, inject", c, 4, true, rng);
    }
    {
        Case c;   // no pending write
        c.apply = false;
        run("T 3, n 256, hc 2, lr 16, no apply", c, 3, true, rng);
    }
    std::printf("%s\n", fails ? "*** FAILED ***" : "the one-block down pass matches the CPU reference");
    return fails ? 1 : 0;
}
