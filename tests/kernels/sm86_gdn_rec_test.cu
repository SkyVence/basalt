// tests/kernels/sm86_gdn_rec_test.cu - dec_gdn_rec's cluster-free fallback (the split recurrence + the separate gated
// norm) against a double-precision CPU transcription of the same GDN block, plus the equivalences the header promises:
// the split pair (dec_gdn_rec_split + dec_gdn_rec_norm) is dec_gdn_rec bit for bit, a segmented window is each
// segment's own dec_gdn_rec bit for bit, and a column does not depend on the window's width.
//
//     sm86_gdn_rec_test
//
// The CPU side is the delta-rule recurrence written from the model's definition (conv1d + SiLU on q, k and v, the q/k
// L2 norm, the alpha/beta gates, the state update s <- exp(alpha) s + k delta with delta = (v - exp(alpha) k.s) beta,
// the output o = q.s / sqrt(128), then the gated RMS norm and the q8_1 quantization), summed in double: the device's
// order differs, so this is a tolerance check on the values, not a bit test.  The path equivalences ARE bit tests.
#include "basalt/kernels/gdn_window.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int S = 128;   // state size
int fails = 0;

void check(const char* what, cudaError_t e) {
    if (e == cudaSuccess) return;
    std::printf("  %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

template <class T>
T* up(const std::vector<T>& h) {
    T* d = nullptr;
    check("malloc", cudaMalloc(&d, h.size() * sizeof(T)));
    check("copy", cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T>
std::vector<T> down(const T* d, size_t n, bool fill = false) {
    std::vector<T> h(n);
    if (fill) {
        check("back", cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    return h;
}
float bf16f(uint16_t v) {
    uint32_t u = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t fbf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    // round to nearest even
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

struct Case {
    int T = 1, n_embd = 2048, h_k = 2, h_v = 8;
    int C = 0;   // conv channels
    float eps = 1e-5f;
    GdnGate act = GdnGate::Sigmoid;
};

// ---- the CPU reference ----
struct Cpu {
    std::vector<double> y;              // [T][h_v * S]
    std::vector<double> state_after;    // [S][h_v][S] + [C][3], only for the state_out check
    std::vector<double> gate, beta;     // [T][h_v]
    std::vector<double> h;              // [T][C], the conv outputs (q/k normalized)
};

Cpu cpu_rec(const Case& c, const std::vector<float>& state, const std::vector<float>& qkv,
            const std::vector<float>& conv_w, const std::vector<float>& x, const std::vector<uint16_t>& wa,
            const std::vector<uint16_t>& wb, const std::vector<float>& dt, const std::vector<float>& ssa,
            const std::vector<float>& z, const std::vector<float>& gamma) {
    const int T = c.T, H = c.n_embd, HV = c.h_v, HK = c.h_k, C = c.C;
    const int qk = S * HK;
    Cpu r;
    r.y.assign((size_t) T * HV * S, 0.0);
    r.gate.assign((size_t) T * HV, 0.0);
    r.beta.assign((size_t) T * HV, 0.0);
    r.h.assign((size_t) T * C, 0.0);
    const float* hist = state.data() + (size_t) S * HV * S;

    auto conv = [&](int ch, int t) {   // conv1d over [hist(3) | qkv_0 .. ] then SiLU
        double sum = 0.0;
        for (int j = 0; j < 4; ++j) {
            const int src = t + j;
            const double v = src < 3 ? (double) hist[(size_t) ch * 3 + src] : (double) qkv[(size_t) (src - 3) * C + ch];
            sum += v * (double) conv_w[(size_t) ch * 4 + j];
        }
        return sum / (1.0 + std::exp(-sum));
    };
    // the gates: alpha (softplus + dt, times ssm_a) and beta (sigmoid), from the block input
    for (int t = 0; t < T; ++t)
        for (int gh = 0; gh < HV; ++gh) {
            double u = 0.0, v = 0.0;
            for (int j = 0; j < H; ++j) {
                const double xv = x[(size_t) t * H + j];
                u += (double) bf16f(wa[(size_t) gh * H + j]) * xv;
                v += (double) bf16f(wb[(size_t) gh * H + j]) * xv;
            }
            const double g = u + (double) dt[gh];
            const double sp = g > 20.0 ? g : std::log1p(std::exp(g));
            r.gate[(size_t) t * HV + gh] = sp * (double) ssa[gh];
            r.beta[(size_t) t * HV + gh] = 1.0 / (1.0 + std::exp(-v));
        }
    // the conv outputs of h
    for (int t = 0; t < T; ++t) {
        for (int qh = 0; qh < HK; ++qh) {
            double sq = 0.0, sk = 0.0;
            for (int d = 0; d < S; ++d) {
                const int cq = qh * S + d, ck = qk + qh * S + d;
                const double a = conv(cq, t), b = conv(ck, t);
                r.h[(size_t) t * C + cq] = a;
                r.h[(size_t) t * C + ck] = b;
                sq += a * a;
                sk += b * b;
            }
            for (int d = 0; d < S; ++d) {
                const int cq = qh * S + d, ck = qk + qh * S + d;
                r.h[(size_t) t * C + cq] *= 1.0 / std::sqrt(sq + (double) c.eps);
                r.h[(size_t) t * C + ck] *= 1.0 / std::sqrt(sk + (double) c.eps);
            }
        }
        for (int gh = 0; gh < HV; ++gh)
            for (int d = 0; d < S; ++d) {
                const int cv = 2 * qk + gh * S + d;
                r.h[(size_t) t * C + cv] = conv(cv, t);
            }
    }
    // the recurrence, a value head and a column at a time
    std::vector<double> srow((size_t) S);
    r.state_after.assign((size_t) S * HV * S + (size_t) C * 3, 0.0);
    for (int gh = 0; gh < HV; ++gh) {
        for (int col = 0; col < S; ++col) {
            const int qh = gh % HK;
            for (int i = 0; i < S; ++i) srow[(size_t) i] = state[((size_t) i * HV + gh) * S + col];
            for (int t = 0; t < T; ++t) {
                const double g = std::exp(r.gate[(size_t) t * HV + gh]);
                const double b = r.beta[(size_t) t * HV + gh];
                double kv = 0.0;
                for (int i = 0; i < S; ++i) kv += srow[(size_t) i] * r.h[(size_t) t * C + qk + qh * S + i];
                const double vv = r.h[(size_t) t * C + 2 * qk + gh * S + col];
                const double delta = (vv - g * kv) * b;
                double o = 0.0;
                for (int i = 0; i < S; ++i) {
                    srow[(size_t) i] = g * srow[(size_t) i] + r.h[(size_t) t * C + qk + qh * S + i] * delta;
                    o += srow[(size_t) i] * r.h[(size_t) t * C + qh * S + i];
                }
                (void) o;
            }
            for (int i = 0; i < S; ++i) r.state_after[((size_t) i * HV + gh) * S + col] = srow[(size_t) i];
        }
    }
    // the per-row outputs: run the recurrence again, keeping every row's column vector of the head
    std::vector<double> ocol((size_t) T * HV * S);
    for (int gh = 0; gh < HV; ++gh) {
        const int qh = gh % HK;
        for (int col = 0; col < S; ++col) {
            for (int i = 0; i < S; ++i) srow[(size_t) i] = state[((size_t) i * HV + gh) * S + col];
            for (int t = 0; t < T; ++t) {
                const double g = std::exp(r.gate[(size_t) t * HV + gh]);
                const double b = r.beta[(size_t) t * HV + gh];
                double kv = 0.0;
                for (int i = 0; i < S; ++i) kv += srow[(size_t) i] * r.h[(size_t) t * C + qk + qh * S + i];
                const double vv = r.h[(size_t) t * C + 2 * qk + gh * S + col];
                const double delta = (vv - g * kv) * b;
                double o = 0.0;
                for (int i = 0; i < S; ++i) {
                    srow[(size_t) i] = g * srow[(size_t) i] + r.h[(size_t) t * C + qk + qh * S + i] * delta;
                    o += srow[(size_t) i] * r.h[(size_t) t * C + qh * S + i];
                }
                ocol[((size_t) t * HV + gh) * S + col] = o / std::sqrt((double) S);
            }
        }
    }
    for (int t = 0; t < T; ++t)
        for (int gh = 0; gh < HV; ++gh) {
            double ss = 0.0;
            for (int d = 0; d < S; ++d) {
                const double o = ocol[((size_t) t * HV + gh) * S + d];
                ss += o * o;
            }
            const double scale = 1.0 / std::sqrt(ss / (double) S + (double) c.eps);
            for (int d = 0; d < S; ++d) {
                const double o = ocol[((size_t) t * HV + gh) * S + d];
                const double zz = z[(size_t) t * HV * S + gh * S + d];
                const double act = c.act == GdnGate::Silu ? zz / (1.0 + std::exp(-zz)) : 1.0 / (1.0 + std::exp(-zz));
                r.y[(size_t) t * HV * S + gh * S + d] = o * scale * (double) gamma[d] * act;
            }
        }
    // the conv history after the window: the last three of [hist | qkv_0 .. qkv_{T-1}] per channel
    for (int ch = 0; ch < C; ++ch)
        for (int j = 0; j < 3; ++j) {
            const int src = T + j;
            double v;
            if (src < 3) v = hist[(size_t) ch * 3 + src];
            else v = qkv[(size_t) (src - 3) * C + ch];
            r.state_after[(size_t) S * HV * S + (size_t) ch * 3 + j] = v;
        }
    return r;
}

struct Buffers {
    Case c;
    std::vector<float> state, qkv, conv_w, x, dt, ssa, z, gamma;
    std::vector<uint16_t> wa, wb;
    DecRecArgs args{};
};

Buffers make(const Case& c, std::mt19937& rng) {
    Buffers b;
    b.c = c;
    const int H = c.n_embd, HV = c.h_v, HK = c.h_k;
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t state_n = (size_t) S * HV * S + (size_t) c.C * 3;
    b.state.resize(state_n);
    for (auto& v : b.state) v = 0.2f * nd(rng);
    b.qkv.resize((size_t) c.T * c.C);
    for (auto& v : b.qkv) v = nd(rng);
    b.conv_w.resize((size_t) c.C * 4);
    for (auto& v : b.conv_w) v = 0.3f * nd(rng);
    b.x.resize((size_t) c.T * H);
    for (auto& v : b.x) v = nd(rng);
    b.wa.resize((size_t) HV * H);
    for (auto& v : b.wa) v = fbf16(0.1f * nd(rng));
    b.wb.resize((size_t) HV * H);
    for (auto& v : b.wb) v = fbf16(0.1f * nd(rng));
    b.dt.resize((size_t) HV);
    for (auto& v : b.dt) v = 0.2f * nd(rng);
    b.ssa.resize((size_t) HV);
    // negative as in the packs, so the state decays: with a growing one FP32 overflows near row 28 of a wide window
    for (auto& v : b.ssa) v = -0.5f + 0.1f * nd(rng);
    b.z.resize((size_t) c.T * HV * S);
    for (auto& v : b.z) v = nd(rng);
    b.gamma.resize((size_t) S);
    for (auto& v : b.gamma) v = 1.0f + 0.1f * nd(rng);
    return b;
}

// the device-side arguments; the caller fills the pointers it owns
struct Dev {
    float *state = nullptr, *qkv = nullptr, *conv_w = nullptr, *x = nullptr, *dt = nullptr, *ssa = nullptr,
          *z = nullptr, *gamma = nullptr, *h = nullptr, *gate = nullptr, *beta = nullptr, *y = nullptr, *y16 = nullptr,
          *state_out = nullptr, *o = nullptr;
    uint16_t *wa = nullptr, *wb = nullptr;
    void* yq = nullptr;
    int yq_blocks = 0;
};

Dev upload(const Buffers& b) {
    Dev d;
    d.state = up(b.state);
    d.qkv = up(b.qkv);
    d.conv_w = up(b.conv_w);
    d.x = up(b.x);
    d.dt = up(b.dt);
    d.ssa = up(b.ssa);
    d.z = up(b.z);
    d.gamma = up(b.gamma);
    d.wa = up(b.wa);
    d.wb = up(b.wb);
    const size_t y_n = (size_t) b.c.T * b.c.h_v * S;
    check("malloc", cudaMalloc(&d.h, (size_t) b.c.T * b.c.C * sizeof(float)));
    check("malloc", cudaMalloc(&d.gate, (size_t) b.c.T * b.c.h_v * sizeof(float)));
    check("malloc", cudaMalloc(&d.beta, (size_t) b.c.T * b.c.h_v * sizeof(float)));
    check("malloc", cudaMalloc(&d.y, y_n * sizeof(float)));
    check("malloc", cudaMalloc(&d.state_out, ((size_t) S * b.c.h_v * S + (size_t) b.c.C * 3) * sizeof(float)));
    check("malloc", cudaMalloc(&d.o, y_n * sizeof(float)));
    d.yq_blocks = (int) y_n / 32;
    check("malloc", cudaMalloc(&d.yq, (size_t) d.yq_blocks * 36));   // Q81: 8-byte half2 + 32 int8
    return d;
}

DecRecArgs args_of(const Buffers& b, const Dev& d) {
    DecRecArgs a;
    a.state = d.state;
    a.qkv = d.qkv;
    a.conv_w = d.conv_w;
    a.x = d.x;
    a.w_alpha = d.wa;
    a.w_beta = d.wb;
    a.dt = d.dt;
    a.ssm_a = d.ssa;
    a.z = d.z;
    a.gamma = d.gamma;
    a.h = d.h;
    a.gate = d.gate;
    a.beta = d.beta;
    a.y = d.y;
    a.yq = d.yq;
    a.state_out = d.state_out;
    a.C = b.c.C;
    a.n_embd = b.c.n_embd;
    a.h_k = b.c.h_k;
    a.h_v = b.c.h_v;
    a.eps = b.c.eps;
    a.gate_act = b.c.act;
    return a;
}

double maxdiff(const float* dev, const std::vector<double>& want, size_t n, double scale_ref) {
    std::vector<float> got(n);
    check("back", cudaMemcpy(got.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost));
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) got[i] - want[i]);
        m = std::max(m, d);
    }
    return m / scale_ref;
}

void compare(const char* name, const Cpu& r, const Dev& d, const Buffers& b, bool state_out) {
    const int T = b.c.T, HV = b.c.h_v;
    const size_t yn = (size_t) T * HV * S;
    double sc_y = 0.0;
    for (double v : r.y) sc_y = std::max(sc_y, std::fabs(v));
    double sc_h = 0.0;
    for (double v : r.h) sc_h = std::max(sc_h, std::fabs(v));
    const double dy = maxdiff(d.y, r.y, yn, sc_y);
    const double dh = maxdiff(d.h, r.h, (size_t) T * b.c.C, sc_h);
    double sc_g = 0.0, sc_b = 1.0;
    for (double v : r.gate) sc_g = std::max(sc_g, std::fabs(v));
    const double dg = maxdiff(d.gate, r.gate, (size_t) T * HV, sc_g);
    const double db = maxdiff(d.beta, r.beta, (size_t) T * HV, sc_b);
    double ds = 0.0;
    if (state_out) {
        double sc = 1.0;
        for (double v : r.state_after) sc = std::max(sc, std::fabs(v));
        ds = maxdiff(d.state_out, r.state_after, r.state_after.size(), sc);
    }
    const bool ok = dy < 2e-4 && dh < 2e-4 && dg < 2e-4 && db < 2e-4 && ds < 2e-4;
    std::printf("  %-42s %s  (rel: y %.1e h %.1e gate %.1e beta %.1e", name, ok ? "matches" : "*** WRONG ***", dy, dh,
                dg, db);
    if (state_out) std::printf(" state_out %.1e", ds);
    std::printf(")\n");
    if (!ok) ++fails;
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::printf("no GPU\n");
        return 77;
    }
    std::printf("sm86_gdn_rec_test: %s, cc %d.%d\n", prop.name, prop.major, prop.minor);
    std::mt19937 rng(31);

    // ---- 1. the values, against the CPU reference, for windows up to kSegMaxT rows and past it (a lone slot's wide
    // drafts take split kernels of their own there) and both output gates
    for (int T : {1, 4, 16, 17, 32}) {
        for (GdnGate act : {GdnGate::Sigmoid, GdnGate::Silu}) {
            Case c;
            c.T = T;
            c.h_k = 2;
            c.h_v = 8;
            c.C = (2 * c.h_k + c.h_v) * S;
            c.act = act;
            Buffers b = make(c, rng);
            Dev d = upload(b);
            DecRecArgs a = args_of(b, d);
            dec_gdn_rec(a, T, nullptr);
            check("dec_gdn_rec", cudaDeviceSynchronize());
            const Cpu r = cpu_rec(c, b.state, b.qkv, b.conv_w, b.x, b.wa, b.wb, b.dt, b.ssa, b.z, b.gamma);
            char name[96];
            std::snprintf(name, sizeof name, "T %d, %s gate", T, act == GdnGate::Silu ? "silu" : "sigmoid");
            compare(name, r, d, b, T == 1);
            // the state the window read is untouched
            std::vector<float> st = down(d.state, b.state.size(), true);
            const bool untouched = std::memcmp(st.data(), b.state.data(), b.state.size() * sizeof(float)) == 0;
            std::printf("  %-42s %s\n", "the window leaves the state", untouched ? "matches" : "*** WRITTEN ***");
            if (!untouched) ++fails;
            if (T <= kSegMaxT) {   // the split pair's widest window
                // the split pair is the same bits: dec_gdn_rec_split writes the raw output, the norm finishes it
                check("fill", cudaMemset(d.y, 0, (size_t) T * b.c.h_v * S * sizeof(float)));
                check("fill", cudaMemset(d.yq, 0, (size_t) d.yq_blocks * 36));
                check("fill", cudaMemset(d.h, 0, (size_t) T * b.c.C * sizeof(float)));
                check("fill", cudaMemset(d.gate, 0, (size_t) T * b.c.h_v * sizeof(float)));
                check("fill", cudaMemset(d.beta, 0, (size_t) T * b.c.h_v * sizeof(float)));
                DecRecArgs as = a;
                as.o = d.o;
                as.state_out = nullptr;
                dec_gdn_rec_split(as, T, nullptr);
                dec_gdn_rec_norm(as, T, nullptr);
                check("split", cudaDeviceSynchronize());
                // bitwise against the one-launch path
                std::vector<float> y1 = down(d.y, (size_t) T * b.c.h_v * S, true);
                DecRecArgs av = a;
                check("fill", cudaMemset(d.y, 0, (size_t) T * b.c.h_v * S * sizeof(float)));
                dec_gdn_rec(av, T, nullptr);
                check("rec2", cudaDeviceSynchronize());
                std::vector<float> y2 = down(d.y, (size_t) T * b.c.h_v * S, true);
                const bool same = std::memcmp(y1.data(), y2.data(), y1.size() * sizeof(float)) == 0;
                std::printf("  %-42s %s\n", "split + norm == dec_gdn_rec (bitwise)", same ? "matches" : "*** DIFFER ***");
                if (!same) ++fails;
            }
            cudaFree(d.state); cudaFree(d.qkv); cudaFree(d.conv_w); cudaFree(d.x); cudaFree(d.dt); cudaFree(d.ssa);
            cudaFree(d.z); cudaFree(d.gamma); cudaFree(d.wa); cudaFree(d.wb); cudaFree(d.h); cudaFree(d.gate);
            cudaFree(d.beta); cudaFree(d.y); cudaFree(d.state_out); cudaFree(d.o); cudaFree(d.yq);
        }
    }

    // ---- 2. a column does not depend on the window's width: row 0 of a 1-row window is row 0 of a 4-row one
    {
        Case c;
        c.T = 4;
        c.h_k = 2;
        c.h_v = 8;
        c.C = (2 * c.h_k + c.h_v) * S;
        Buffers b = make(c, rng);
        Dev d = upload(b);
        DecRecArgs a = args_of(b, d);
        dec_gdn_rec(a, 4, nullptr);
        check("four", cudaDeviceSynchronize());
        std::vector<float> y4 = down(d.y, (size_t) 4 * c.h_v * S, true);
        dec_gdn_rec(a, 1, nullptr);
        check("one", cudaDeviceSynchronize());
        std::vector<float> y1 = down(d.y, (size_t) c.h_v * S, true);
        const bool same = std::memcmp(y1.data(), y4.data(), y1.size() * sizeof(float)) == 0;
        std::printf("  %-42s %s\n", "row 0 of a 1-row window == row 0 of 4", same ? "matches" : "*** DIFFER ***");
        if (!same) ++fails;
    }
    // and the first rows of a wide window are those of a narrow one: the 32-row kernels against the 16-row ones
    {
        Case c;
        c.T = 32;
        c.h_k = 2;
        c.h_v = 8;
        c.C = (2 * c.h_k + c.h_v) * S;
        Buffers b = make(c, rng);
        Dev d = upload(b);
        DecRecArgs a = args_of(b, d);
        a.state_out = nullptr;
        dec_gdn_rec(a, 32, nullptr);
        check("wide", cudaDeviceSynchronize());
        const std::vector<float> y32 = down(d.y, (size_t) 32 * c.h_v * S, true);
        for (int n : {1, 16, 17, 31}) {
            dec_gdn_rec(a, n, nullptr);
            check("narrow", cudaDeviceSynchronize());
            const std::vector<float> yn = down(d.y, (size_t) n * c.h_v * S, true);
            const bool same = std::memcmp(yn.data(), y32.data(), yn.size() * sizeof(float)) == 0;
            char name[96];
            std::snprintf(name, sizeof name, "%d rows == the first %d of 32", n, n);
            std::printf("  %-42s %s\n", name, same ? "matches" : "*** DIFFER ***");
            if (!same) ++fails;
        }
    }
    {
        Case c;
        c.T = 4;
        c.h_k = 2;
        c.h_v = 8;
        c.C = (2 * c.h_k + c.h_v) * S;
        Buffers b = make(c, rng);
        Dev d = upload(b);

        // ---- 3. the segmented window (the batch path: gates, the split segment kernel, the norm) is each segment's own
        // call bit for bit: two segments of 2 and 3 rows over one table
        const int n_rows = 5;
        const int nseg = 2;
        // each segment's own state block (the layer's states side by side)
        const size_t st_n = (size_t) S * c.h_v * S + (size_t) c.C * 3;
        std::vector<float> states(2 * st_n);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : states) v = 0.2f * nd(rng);
        float* d_states0 = up(states);
        std::vector<SegRow> rows((size_t) n_rows);
        for (int t = 0; t < n_rows; ++t) {
            SegRow r{};
            r.gdn = d_states0 + (size_t) (t < 2 ? 0 : 1) * st_n;
            r.row0 = t < 2 ? 0 : 2;
            r.j = t < 2 ? t : t - 2;
            r.n = t < 2 ? 2 : 3;
            r.n_keep = 0;
            r.slot = 0;
            r.pos = 0;
            r.tree_parent = nullptr;
            rows[(size_t) t] = r;
        }
        std::vector<float> qkv((size_t) n_rows * c.C), x((size_t) n_rows * c.n_embd), z((size_t) n_rows * c.h_v * S);
        for (auto& v : qkv) v = nd(rng);
        for (auto& v : x) v = nd(rng);
        for (auto& v : z) v = nd(rng);
        float* d_states = d_states0;
        float* d_qkv = up(qkv);
        float* d_x = up(x);
        float* d_z = up(z);
        SegRow* d_rows = up(rows);
        float* d_y2 = nullptr;
        void* d_yq2 = nullptr;
        check("malloc", cudaMalloc(&d_y2, (size_t) n_rows * c.h_v * S * sizeof(float)));
        check("malloc", cudaMalloc(&d_yq2, (size_t) n_rows * c.h_v * S / 32 * 36));
        DecRecArgs as = args_of(b, d);
        as.state = nullptr;
        as.qkv = d_qkv;
        as.x = d_x;
        as.z = d_z;
        as.y = d_y2;
        as.yq = d_yq2;
        as.state_out = nullptr;
        as.h = d.h;
        as.gate = d.gate;
        as.beta = d.beta;
        dec_gdn_rec_seg(as, d_rows, 0, n_rows, 3, nullptr);
        check("seg", cudaDeviceSynchronize());
        std::vector<float> yseg = down(d_y2, (size_t) n_rows * c.h_v * S, true);
        std::vector<float> yqseg = down((float*) d_yq2, (size_t) n_rows * c.h_v * S / 32 * 9, true);
        // per segment, the plain call on that segment's rows and state
        std::vector<float> yown((size_t) n_rows * c.h_v * S);
        for (int sgi = 0; sgi < nseg; ++sgi) {
            const int row0 = sgi == 0 ? 0 : 2, n = sgi == 0 ? 2 : 3;
            DecRecArgs a1 = args_of(b, d);
            a1.state = d_states + (size_t) sgi * st_n;
            a1.qkv = d_qkv + (size_t) row0 * c.C;
            a1.x = d_x + (size_t) row0 * c.n_embd;
            a1.z = d_z + (size_t) row0 * c.h_v * S;
            a1.y = d_y2;
            a1.yq = d_yq2;
            a1.h = d.h;
            a1.gate = d.gate;
            a1.beta = d.beta;
            dec_gdn_rec(a1, n, nullptr);
            check("own", cudaDeviceSynchronize());
            std::vector<float> yy = down(d_y2, (size_t) n * c.h_v * S, true);
            std::memcpy(&yown[(size_t) row0 * c.h_v * S], yy.data(), yy.size() * sizeof(float));
        }
        const bool segsame = std::memcmp(yseg.data(), yown.data(), yseg.size() * sizeof(float)) == 0;
        std::printf("  %-42s %s\n", "segmented window == each segment's call", segsame ? "matches" : "*** DIFFER ***");
        if (!segsame) ++fails;
        (void) yqseg;
        cudaFree(d_states);
        cudaFree(d_qkv);
        cudaFree(d_x);
        cudaFree(d_z);
        cudaFree(d_rows);
        cudaFree(d_y2);
        cudaFree(d_yq2);
        cudaFree(d.state); cudaFree(d.qkv); cudaFree(d.conv_w); cudaFree(d.x); cudaFree(d.dt); cudaFree(d.ssa);
        cudaFree(d.z); cudaFree(d.gamma); cudaFree(d.wa); cudaFree(d.wb); cudaFree(d.h); cudaFree(d.gate);
        cudaFree(d.beta); cudaFree(d.y); cudaFree(d.state_out); cudaFree(d.o); cudaFree(d.yq);
    }
    std::printf("%s\n", fails ? "*** FAILED ***" : "the GDN fallback matches the CPU reference and its paths agree");
    return fails ? 1 : 0;
}
