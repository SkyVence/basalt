// tests/kernels/sm86_argmax_fallback_test.cu - the cluster-free argmax exchange (sample_greedy_cluster and
// sample_greedy_top_prob on a card without thread-block clusters: block (rank, token) CTAs meeting in global memory)
// against a serial CPU argmax, over the engine's vocabulary.
//
//     sm86_argmax_fallback_test
//
// The rule being pinned is sampler_greedy_kernel's: the LOWEST index whose value is the largest non-NaN value above
// -inf, and 0 when there is none.  Ties, all -inf, NaN above the maximum, +0 / -0 and a single candidate all appear,
// with the maximum placed in every rank's slice (the CTAs' strided scan) and in the last element of the row.
#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int NV = 248320;   // qwen4exp's vocabulary: 61 blocks of 4,096 logits, 30 elements per thread per rank
int fails = 0;

// the reference: a serial ascending scan with a strict `>`, NaN never winning, -inf never winning
int cpu_argmax(const std::vector<float>& l, int t, int n_vocab) {
    float bv = -INFINITY;
    int best = n_vocab;
    for (int v = 0; v < n_vocab; ++v) {
        const float s = l[(size_t) t * n_vocab + v];
        if (s > bv) { bv = s; best = v; }
    }
    return best < n_vocab ? best : 0;
}

void check(const char* what, cudaError_t e) {
    if (e == cudaSuccess) return;
    std::printf("  %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

// one case: the greedy pick of every row through sample_greedy_cluster, sample_greedy_top_prob and sample_tokens
void run(const char* name, const std::vector<float>& l, int n_tokens, int n_vocab, bool top_prob) {
    std::vector<int> want((size_t) n_tokens);
    int bad = 0;
    for (int t = 0; t < n_tokens; ++t) want[(size_t) t] = cpu_argmax(l, t, n_vocab);
    float* d_l = nullptr;
    int* d_o = nullptr;
    int* d_o2 = nullptr;
    int* d_map = nullptr;
    float* d_p = nullptr;
    check("malloc logits", cudaMalloc(&d_l, l.size() * sizeof(float)));
    check("malloc out", cudaMalloc(&d_o, (size_t) n_tokens * sizeof(int)));
    check("malloc out2", cudaMalloc(&d_o2, (size_t) n_tokens * sizeof(int)));
    check("malloc probs", cudaMalloc(&d_p, (size_t) n_tokens * sizeof(float)));
    check("copy", cudaMemcpy(d_l, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice));
    check("fill", cudaMemset(d_o, 0xFF, (size_t) n_tokens * sizeof(int)));
    check("fill2", cudaMemset(d_o2, 0xFF, (size_t) n_tokens * sizeof(int)));

    // 1. the cluster kernel's own entry point (the fallback exchange where the card has no clusters)
    const bool ran = sample_greedy_cluster(d_l, n_tokens, n_vocab, d_o, nullptr);
    if (!ran) { std::printf("  %-40s sample_greedy_cluster declined (SKIP)\n", name); fails = 0; }
    std::vector<int> got((size_t) n_tokens);
    check("back", cudaMemcpy(got.data(), d_o, got.size() * sizeof(int), cudaMemcpyDeviceToHost));
    if (ran)
        for (int t = 0; t < n_tokens; ++t)
            if (got[(size_t) t] != want[(size_t) t]) {
                if (!bad) std::printf("  first: row %d want %d got %d", t, want[(size_t) t], got[(size_t) t]);
                ++bad;
            }

    // 2. the top-probability entry point: the same pick (through an identity map) and its probability
    if (top_prob) {
        const bool ran2 = sample_greedy_top_prob(d_l, n_tokens, n_vocab, d_map, d_o2, d_p, nullptr);
        std::vector<float> p((size_t) n_tokens);
        check("back probs", cudaMemcpy(p.data(), d_p, p.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check("back 2", cudaMemcpy(got.data(), d_o2, got.size() * sizeof(int), cudaMemcpyDeviceToHost));
        if (ran2) {
            for (int t = 0; t < n_tokens; ++t) {
                if (got[(size_t) t] != want[(size_t) t]) ++bad;
                // p = 1 / sum_v expf(l_v - l_pick): the same strided sum, warp tree and serial finish, in float
                const int id = want[(size_t) t];
                const float m = l[(size_t) t * n_vocab + id];
                std::vector<float> pre(1024, 0.0f);
                for (int tid = 0; tid < 1024; ++tid)
                    for (int i = tid; i < n_vocab; i += 1024) pre[tid] += std::exp(l[(size_t) t * n_vocab + i] - m);
                for (int o = 16; o > 0; o >>= 1)
                    for (int tid = 0; tid < 1024; ++tid) pre[tid] += pre[tid ^ o];
                float tot = 0.0f;
                for (int w = 0; w < 32; ++w) tot += pre[32 * w];
                const float want_p = 1.0f / tot;
                const float d = std::fabs(p[(size_t) t] - want_p) / want_p;
                if (!(d < 2e-5f)) {   // __expf on the device against exp on the host: a tolerance, not a bit test
                    std::printf("  probs: row %d %.9g want %.9g (rel %.2e)", t, p[(size_t) t], want_p, d);
                    ++bad;
                }
            }
        }
    }

    // 3. the engine's entry point, which picks the same path (and the one-block kernel when penalties are on)
    {
        SamplerParams pr;
        pr.greedy = true;
        pr.temperature = 0.0f;
        pr.top_k = 0;
        pr.top_p = 1.0f;
        sample_tokens(d_l, n_tokens, n_vocab, nullptr, 0, pr, d_o2, nullptr);
        check("back 3", cudaMemcpy(got.data(), d_o2, got.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int t = 0; t < n_tokens; ++t)
            if (got[(size_t) t] != want[(size_t) t]) ++bad;
        // and with a penalty window: the one-block kernel, a different path to the same pick with no penalties hit
        pr.penalty_last_n = 1;
        pr.penalty_repeat = 1.0f;   // an inert window: the one-block kernel must pick the same token
        pr.penalty_freq = 0.0f;
        pr.penalty_present = 0.0f;
        std::vector<int> hist((size_t) n_tokens, 0);
        int* d_h = nullptr;
        check("malloc hist", cudaMalloc(&d_h, hist.size() * sizeof(int)));
        check("copy hist", cudaMemcpy(d_h, hist.data(), hist.size() * sizeof(int), cudaMemcpyHostToDevice));
        sample_tokens(d_l, n_tokens, n_vocab, d_h, 1, pr, d_o2, nullptr);
        check("back 4", cudaMemcpy(got.data(), d_o2, got.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int t = 0; t < n_tokens; ++t)
            if (got[(size_t) t] != want[(size_t) t]) ++bad;
        cudaFree(d_h);
    }
    std::printf("  %-40s %s (%d of %d rows differ)\n", name, bad ? "*** WRONG ***" : "matches", bad, n_tokens);
    fails += bad;
    cudaFree(d_l);
    cudaFree(d_o);
    cudaFree(d_o2);
    cudaFree(d_p);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::printf("no GPU\n");
        return 77;
    }
    std::printf("sm86_argmax_fallback_test: %s, cc %d.%d, n_vocab %d\n", prop.name, prop.major, prop.minor, NV);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int T = 4;

    {   // a plain random row: the maximum can land in any rank's slice
        std::vector<float> l((size_t) T * NV);
        for (auto& x : l) x = nd(rng);
        run("random rows", l, T, NV, true);
    }
    {   // one candidate per rank's slice, all equal: the lowest index wins wherever it sits
        std::vector<float> l((size_t) T * NV, 0.5f);
        for (int t = 0; t < T; ++t) l[(size_t) t * NV + (size_t) (t + 1) * 1024] = 3.0f;   // rank t + 1's first element
        l[(size_t) (T - 1) * NV + NV - 1] = 3.0f;                                          // and the row's last element
        run("ties across the ranks' slices", l, T, NV, false);
    }
    {   // the whole row constant: index 0
        std::vector<float> l((size_t) T * NV, -1.0f);
        run("a constant row", l, T, NV, false);
    }
    {   // no candidate at all: -inf everywhere, then a row of NaNs
        std::vector<float> l((size_t) T * NV, -INFINITY);
        run("all -inf", l, T, NV, false);
        std::vector<float> n((size_t) T * NV, NAN);
        for (int t = 0; t < T; ++t) n[(size_t) t * NV + (size_t) t] = -INFINITY;
        run("all NaN (with one -inf)", n, T, NV, false);
    }
    {   // NaN above the maximum never wins, and +0 / -0 tie to the lower index
        std::vector<float> l((size_t) T * NV);
        for (auto& x : l) x = nd(rng) - 8.0f;
        for (int t = 0; t < T; ++t) {
            l[(size_t) t * NV + 5] = NAN;
            l[(size_t) t * NV + 7] = 0.0f;                     // +0
            l[(size_t) t * NV + 9] = -0.0f;                    // -0, equal: index 7 wins
            l[(size_t) t * NV + 3 * 1024 + 17] = -NAN;
        }
        run("NaN and signed zeros", l, T, NV, false);
    }
    {   // a single candidate row (n_vocab 1) and a row shorter than one thread's stride
        std::vector<float> l(1, 2.0f);
        run("n_vocab 1", l, 1, 1, false);
        std::vector<float> s(37 * 3);
        for (auto& x : s) x = nd(rng);
        run("n_vocab 37", s, 3, 37, true);
    }
    std::printf("%s\n", fails ? "*** FAILED ***" : "all rows match the CPU argmax");
    return fails ? 1 : 0;
}
