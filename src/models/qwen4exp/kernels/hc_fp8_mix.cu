// src/models/qwen4exp/kernels/hc_fp8_mix.cu - the hyper-connection read of a verify window at the 2048-wide shape (hc_lr 256)
// as NInfer's FP8 gated-residual mix chain (Apache-2.0, see THIRD_PARTY_LICENSES), ported verbatim from ninfer
// src/ops/gated_residual/mix/fp8/rtx5090/{fused_prefill.cuh (combine_stream_encode), small.cuh (down_small,
// finish_small_down, grouped_up_kernel), shapes/fused_h2048.cu} and
// mix/fp8/kernel/output.cuh.  The stream route of a few tokens is Basalt's: NInfer's (small_mix.cuh) computes in BF16 on
// CUDA cores, so a token's bits would depend on its window's size.
//
// The matrices are the pack's hc_fp8 copies (E4M3 codes, one BF16 scale a row, rounded once from the checkpoint's BF16).
// The chain at m tokens:
//   m <= 2:   combine_stream_down (the encoded route's combine, codes, down product and SiLU in one kernel) +
//             grouped_up_kernel quantizing the rank vector itself: the same bits as the route below
//   m > 2:    combine_stream_encode (R', the norms, E4M3 codes per K segment, injection dots) + down_small (TMA) +
//             finish_small_down (silu, E4M3 rank vector) + the up product with the fused gate/mix epilogue:
//             grouped_up_kernel in tiles of 16 columns
// Every width takes the same K segments (16 a stream row) and the same up kernel: a token's bits do not depend on its
// window.
//
// Where Basalt's state differs from NInfer's, only the loads and stores at the boundary change: the residual R and
// the block output are FP32 rows (the block output may be the routed experts' combine, formed here), the injection
// coefficients are carried raw (gate 2 sigmoid(inj / 4) applied where read), the norm gain is the FP32 (1 + w), the
// normalized rows the epilogues read are a BF16 copy the combine writes, and the mixed rows are FP32.
#include "basalt/log.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "hc_fp8_mix_internal.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "hc_fp8_mix_io.cuh"
#include "hc_fp8_mix_encoded.cuh"
#include "hc_fp8_mix_up.cuh"
#include "hc_fp8_mix_stream.cuh"

namespace basalt::kernels {
namespace {

// ---- sm_86: the same chain on the CUDA cores, a window's tokens together --------------------------------------------
// A card below sm_90 has neither the FP8 tensor cores nor TMA, so the two routes above are built out: the E4M3 codes are
// decoded exactly in registers (the code's sign, exponent and mantissa are an f16's bits shifted, times 2^8) and the dots
// run in FP32 on every core.
//
// The rounding is the same as the encoded route's: a K segment's E4M3 scale is its largest magnitude / 448, the rank
// vector's one scale over its 256 values, the norm gain the FP32 (1 + w) of the normalized BF16 rows.
//
// Every chain keeps the order the scalar route had, so a read's values are the same bits: a rank row's dot is its 32
// spans of 256 values (one a lane, ascending), the 16 K segments are added in order, and the four stream gates are mixed
// in order.  A CTA runs *every token of the window* against its weights (down: a K segment of 32 rank rows; up: 16 output
// features), so the 2 MiB of codes are fetched once per read instead of once per token; the codes are read 16 bytes at a
// time (four codes a lane instruction), and the injection dots are CTAs beside the down product's.

// the four words of a 16-byte load, a j the compiler resolves
__device__ __forceinline__ uint32_t hc86_pick4(const uint4& v, int j) {
    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}

// The sixteen E4M3 codes of a 16-byte load, in order, as FP32 values times 2^-120: a code's sign to bit 31, its exponent
// and mantissa to bits 20..26 (the exponent biases differ by 120; a code's subnormals are FP32 subnormals).  The other
// factor of a product carries 2^118 (hc86_scaled), so a dot is its value times 2^-2: powers of two far from either end of
// the range, the same rounding at every step.
__device__ __forceinline__ void hc86_decode16(const uint4& v, float (&out)[16]) {
    const uint32_t q[4]{v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t w = q[c];
        out[4 * c + 0] = __uint_as_float(((w << 20) & 0x07f00000u) | ((w << 24) & 0x80000000u));
        out[4 * c + 1] = __uint_as_float(((w << 12) & 0x07f00000u) | ((w << 16) & 0x80000000u));
        out[4 * c + 2] = __uint_as_float(((w << 4) & 0x07f00000u) | ((w << 8) & 0x80000000u));
        out[4 * c + 3] = __uint_as_float(((w >> 4) & 0x07f00000u) | (w & 0x80000000u));
    }
}

// 64 codes, read once: past the L1
__device__ __forceinline__ void hc86_load64(const uint4* p, uint4 (&v)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = streaming_load(p + j);
}

// an E4M3 code as its value times 2^118 (at most 448 * 2^118), and what takes a dot of the two back to its value
__device__ __forceinline__ float hc86_scaled(uint32_t code) {
    return __uint_as_float(((code & 0x7fu) << 20) | ((code & 0x80u) << 24)) * 0x1p+119f * 0x1p+119f;
}
constexpr float kHc86Unscale = 4.0f;

// the k-th BF16 pair of a 16-byte load as FP32 values (k 0..3)
__device__ __forceinline__ float2 hc86_bf16_pair(const uint4& v, int k) {
    const uint32_t w = hc86_pick4(v, k);
    return make_float2(__bfloat162float(__ushort_as_bfloat16((std::uint16_t) (w & 0xffffu))),
                       __bfloat162float(__ushort_as_bfloat16((std::uint16_t) (w >> 16))));
}

// The down product's CTA: one K segment (512 values of the window's codes, decoded once into shared memory) against 32
// rank rows, two lanes a row (a lane a span of 256 values).  The up product's: 16 output features of the four streams.
constexpr int kHc86DownRows = 32;
constexpr int kHc86DownThreads = 2 * kHc86DownRows;
constexpr int kHc86DownGroups = G::kRank / kHc86DownRows;
constexpr int kHc86UpFeatures = 16;
constexpr int kHc86UpThreads = 4 * kHc86UpFeatures;

// ---- the combine: R', the stream norms, the normalized BF16 rows and the K segments' E4M3 codes (one CTA a stream)
template <Mode M>
__global__ __launch_bounds__(256) void hc86_combine(Inputs o, std::uint8_t* codes, float* controls, Bf* normalized) {
    constexpr int H = G::kWidth;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int t = blockIdx.x / G::kStreams, s = blockIdx.x % G::kStreams, row = t * G::kStreams + s;
    float v[8];
    float sum = 0;
    combine8<M>(o, t, row, tid * 8, v, sum, M != Mode::None || o.R_out != o.R ? o.R_out : nullptr);
    __shared__ float sums[8], inverse, wmax[8], segment[4];
    sum = block_reduce_sum<256>(sum, sums);
    if (tid == 0) inverse = rsqrtf(sum * (1.F / H) + o.epsilon);
    __syncthreads();
    float gain[8];
    gain8(o.w_norm + s * H + tid * 8, gain);
    const Bf16x8Pack xn = normalize8(v, gain, inverse);
    store_vec(normalized + (std::int64_t) row * H + tid * 8, load_vec<uint4>(&xn));
    float2 x[4];
    float maximum = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        x[p] = __bfloat1622float2(xn.pair[p]);
        maximum = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
    }
    maximum = warp_max(maximum);
    if (lane == 0) wmax[warp] = maximum;
    __syncthreads();
    // the stream's four K segments: threads [64 p, 64 p + 64) hold segment p (eight values each)
    const int part = tid >> 6;
    if (tid < 4) {
        const float sc = fmaxf(wmax[2 * tid], wmax[2 * tid + 1]) / 448.F;
        segment[tid] = sc;
        controls[t * hi::kDownParts + s * 4 + tid] = sc;
    }
    __syncthreads();
    const float inv = segment[part] > 0 ? 1.F / segment[part] : 0;
    alignas(8) std::uint16_t bits[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bits[p] = __nv_cvt_float2_to_fp8x2(make_float2(x[p].x * inv, x[p].y * inv), __NV_SATFINITE, __NV_E4M3);
    store_vec(codes + (std::int64_t) row * H + tid * 8, load_vec<uint2>(bits));   // [token][stream][feature]
}

// ---- the injection dots: w_inject's four rows against the token's normalized values, CTAs of the down kernel's grid ---
// The scalar route's chains: 256 threads' runs of 32 values, a tree a warp, the eight warps' sums in order; here a CTA's
// threads take the runs in turn.
__device__ __forceinline__ void hc86_inject(const Bf* normalized, const Bf* w_inject, float* out, int t, int j) {
    constexpr int Rounds = 256 / kHc86DownThreads, Warps = kHc86DownThreads / 32;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sums[8];
    uint4 xb[Rounds][4], wb[Rounds][4];
#pragma unroll
    for (int g = 0; g < Rounds; ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // 16 bytes a load: eight BF16 values
            const int at = (g * kHc86DownThreads + tid) * 32 + 8 * i;
            xb[g][i] = load_vec<uint4>(normalized + (std::int64_t) t * G::kTotal + at);
            wb[g][i] = load_vec<uint4>(w_inject + (std::int64_t) j * G::kTotal + at);
        }
#pragma unroll
    for (int g = 0; g < Rounds; ++g) {
        float a = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 xv = hc86_bf16_pair(xb[g][i], k), wv = hc86_bf16_pair(wb[g][i], k);
                a = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, a));
            }
        a = warp_reduce_sum(a);
        if (lane == 0) sums[g * Warps + warp] = a;
    }
    __syncthreads();
    if (tid == 0) {
        float s = sums[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) s += sums[k];
        out[t * G::kStreams + j] = s;
    }
}

// ---- the down product ------------------------------------------------------------------------------------------------
// The grid's first CTAs are the products': a K segment by a group of rank rows (the injection dots' follow).  A CTA
// leaves its segment's sums in `parts`
// [group][token][segment][row]; the last of a group's sixteen CTAs adds the segments in order (the scalar route's chains)
// and writes the rank values.  `arrived` counts a group's CTAs and is zero between reads.
template <int TMax>
__global__ __launch_bounds__(kHc86DownThreads) void hc86_down(const std::uint8_t* codes, const float* controls,
                                                              const std::uint8_t* w_down, const Bf* w_down_scales,
                                                              float* parts, unsigned* arrived, float* lo, int columns,
                                                              const Bf* normalized, const Bf* w_inject, float* inject_out) {
    constexpr int R = G::kRank, K = G::kTotal, Seg = K / kDownParts, Rows = kHc86DownRows;
    __shared__ __align__(16) float x[TMax][Seg];
    __shared__ bool last;
    constexpr int Products = kDownParts * kHc86DownGroups;
    if (blockIdx.x >= Products) {
        const int k = blockIdx.x - Products;
        hc86_inject(normalized, w_inject, inject_out, k / G::kStreams, k % G::kStreams);
        return;
    }
    const int tid = threadIdx.x, p = blockIdx.x % kDownParts, group = blockIdx.x / kDownParts;
    const int r = tid >> 1, half = tid & 1, row = group * Rows + r;
    // the lane's 256 codes
    const uint4* wq = reinterpret_cast<const uint4*>(w_down + (std::int64_t) row * K + p * Seg + half * (Seg / 2));
    float* part = parts + (std::int64_t) group * columns * kDownParts * Rows;
    for (int t0 = 0; t0 < columns; t0 += TMax) {
        const int n = min(TMax, columns - t0);
        uint4 ahead[4];   // the next 64 codes, in flight while the window's values are staged and the codes before them run
        hc86_load64(wq, ahead);
        for (int u = tid; u < n * (Seg / 4); u += kHc86DownThreads) {   // four codes a thread
            const int t = u / (Seg / 4), i = 4 * (u % (Seg / 4));
            const uint32_t c = *reinterpret_cast<const uint32_t*>(codes + (std::int64_t) (t0 + t) * K + p * Seg + i);
            const float4 v = make_float4(hc86_scaled(c & 0xffu), hc86_scaled((c >> 8) & 0xffu), hc86_scaled((c >> 16) & 0xffu),
                                         hc86_scaled(c >> 24));
            store_vec(&x[t][i], v);
        }
        __syncthreads();
        float s[TMax];
#pragma unroll
        for (int t = 0; t < TMax; ++t) s[t] = 0;
        for (int b = 0; b < Seg / 2; b += 64) {
            uint4 now[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) now[j] = ahead[j];
            if (b + 64 < Seg / 2) hc86_load64(wq + b / 16 + 4, ahead);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = b + 16 * j;
                float wv[16];
                hc86_decode16(now[j], wv);
#pragma unroll
                for (int t = 0; t < TMax; ++t) {
                    if (t >= n) continue;
#pragma unroll
                    for (int k = 0; k < 16; k += 4) {
                        const float4 a = load_vec<float4>(&x[t][half * (Seg / 2) + i + k]);
                        s[t] = fmaf(wv[k], a.x, s[t]);
                        s[t] = fmaf(wv[k + 1], a.y, s[t]);
                        s[t] = fmaf(wv[k + 2], a.z, s[t]);
                        s[t] = fmaf(wv[k + 3], a.w, s[t]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TMax; ++t) {
            if (t >= n) continue;
            const float v = s[t] + __shfl_xor_sync(0xffffffffu, s[t], 1);
            if (half == 0) part[((std::int64_t) (t0 + t) * kDownParts + p) * Rows + r] = v * kHc86Unscale;
        }
        __syncthreads();
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        last = atomicAdd(arrived + group, 1u) == (unsigned) kDownParts - 1;
        if (last) arrived[group] = 0;
        __threadfence();
    }
    __syncthreads();
    if (!last) return;
    const float scale = __bfloat162float(w_down_scales[row]);
    for (int token = half; token < columns; token += 2) {
        const volatile float* v = part + (std::int64_t) token * kDownParts * Rows + r;
        const float* c = controls + (std::int64_t) token * kDownParts;
        float acc = 0;
#pragma unroll
        for (int q = 0; q < kDownParts; ++q) acc = __fmaf_rn(v[q * Rows], c[q], acc);
        lo[(std::int64_t) token * R + row] = silu(acc * scale * .25F);
    }
}

// ---- the up product with the fused gate/mix epilogue --------------------------------------------------------------
// A CTA owns 16 output features of all four streams (a lane a feature's rank row), runs the rank rows
// against the window's rank vectors once for every token of the window, and mixes the four streams' gates in the scalar
// route's order.
template <int TMax>
__global__ __launch_bounds__(kHc86UpThreads) void hc86_up(const float* lo, const std::uint8_t* w_up,
                                                          const Bf* w_up_scales, const Bf* normalized, float* mixed,
                                                          int columns) {
    constexpr int H = G::kWidth, R = G::kRank, K = G::kTotal, F = kHc86UpFeatures;
    __shared__ __align__(16) float qlo[TMax * R];   // the window's rank vectors, quantized (hc86_scaled)
    __shared__ float wmax[TMax][kHc86UpThreads / 32];
    __shared__ float gates[TMax][G::kStreams][F];   // the four streams' sigmoids
    __shared__ float features[TMax][G::kStreams][F];   // and normalized values
    // a CTA's threads cover the streams of its features: 32/F streams a warp, F features a lane group
    constexpr int StreamsPerWarp = 32 / F;
    const int lane = threadIdx.x & 31;
    const int s = (threadIdx.x >> 5) * StreamsPerWarp + lane / F, f = lane % F;
    const int d = blockIdx.x * F + f;
    const int row = s * H + d;
    const uint4* wq = reinterpret_cast<const uint4*>(w_up + (std::int64_t) row * R);   // the lane's 256 codes
    for (int t0 = 0; t0 < columns; t0 += TMax) {
        const int n = min(TMax, columns - t0);
        uint4 ahead[4];   // the next 64 codes, in flight while the window's values are staged and the codes before them run
        hc86_load64(wq, ahead);
        float xn[TMax];   // the lane's feature of its stream, for the mix
#pragma unroll
        for (int t = 0; t < TMax; ++t)
            if (t < n) xn[t] = __bfloat162float(normalized[(std::int64_t) (t0 + t) * K + row]);
        // one E4M3 scale a rank vector over its 256 values, then its codes (finish_small_down's rounding)
        constexpr int Per = R / kHc86UpThreads, Warps = kHc86UpThreads / 32;   // 256 rank values over the CTA's threads
        float v[TMax][Per], slo[TMax];   // the values, one E4M3 scale a token
#pragma unroll
        for (int t = 0; t < TMax; ++t) {
            if (t >= n) continue;
            const float* l = lo + (std::int64_t) (t0 + t) * R + Per * threadIdx.x;
            float maximum = 0;
#pragma unroll
            for (int k = 0; k < Per; ++k) {
                v[t][k] = l[k];
                maximum = fmaxf(maximum, fabsf(v[t][k]));
            }
            maximum = warp_max(maximum);
            if (lane == 0) wmax[t][threadIdx.x >> 5] = maximum;
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < TMax; ++t) {
            if (t >= n) continue;
            float maximum = wmax[t][0];
#pragma unroll
            for (int g = 1; g < Warps; ++g) maximum = fmaxf(maximum, wmax[t][g]);
            const float sc = maximum > 0 ? maximum / 448.F : 0.F;
            const float inv = sc > 0 ? 1.F / sc : 0.F;
            slo[t] = sc;
#pragma unroll
            for (int k = 0; k < Per; ++k)
                qlo[t * R + Per * threadIdx.x + k] = hc86_scaled(__nv_cvt_float_to_fp8(v[t][k] * inv, __NV_SATFINITE, __NV_E4M3));
        }
        __syncthreads();
        float dot[TMax];
#pragma unroll
        for (int t = 0; t < TMax; ++t) dot[t] = 0;
        // the row's codes decoded once, then every token's rank vector against them
        for (int b = 0; b < R; b += 64) {
            uint4 now[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) now[j] = ahead[j];
            if (b + 64 < R) hc86_load64(wq + b / 16 + 4, ahead);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = b + 16 * j;
                float wv[16];
                hc86_decode16(now[j], wv);
#pragma unroll
                for (int t = 0; t < TMax; ++t) {
                    if (t >= n) continue;
                    const float4 a0 = load_vec<float4>(qlo + (std::int64_t) t * R + i);
                    const float4 a1 = load_vec<float4>(qlo + (std::int64_t) t * R + i + 4);
                    const float4 a2 = load_vec<float4>(qlo + (std::int64_t) t * R + i + 8);
                    const float4 a3 = load_vec<float4>(qlo + (std::int64_t) t * R + i + 12);
                    const float av[16]{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                       a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
#pragma unroll
                    for (int k = 0; k < 16; ++k) dot[t] = fmaf(wv[k], av[k], dot[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TMax; ++t) {
            if (t >= n) continue;
            features[t][s][f] = xn[t];
            gates[t][s][f] = sigmoid(dot[t] * kHc86Unscale * slo[t] * __bfloat162float(w_up_scales[row]));
        }
        __syncthreads();
        // the mix in the scalar route's order: stream 0's gate first, then 1, 2, 3
        if (threadIdx.x < F) {
            const int fd = blockIdx.x * F + threadIdx.x;
            for (int t = 0; t < n; ++t) {
                float acc = 0;
#pragma unroll
                for (int ss = 0; ss < G::kStreams; ++ss)
                    acc = fmaf(gates[t][ss][threadIdx.x], features[t][ss][threadIdx.x], acc);
                mixed[(std::int64_t) (t0 + t) * H + fd] = acc * .25F;
            }
        }
        __syncthreads();
    }
}

// Whether this device's kernels are the ones below (a card below sm_90 has no FP8 tensor cores and no TMA).
bool hc86_device() {
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return major < 9;
}


// ---- scratch, registry, dispatch ----------------------------------------------------------------------------------

struct Scratch {
    std::uint8_t* codes;   // [m][4H] down activations, then (aliased) [m][R] up activations
    float* controls;       // segment scales, injection partials, then the up scales
    float* partials;
    Bf* normalized;        // [m][4H]
    float* staged;         // [m][4H] (stream route)
    float* ranks;          // [m][R] the sm_86 route's rank values (its segment sums are in partials)
    unsigned* arrived;     // the down product's CTAs that are done, by row group (zero between reads)
};
constexpr std::size_t kCodesBytes = (std::size_t) kMaxColumns * G::kTotal;
constexpr std::size_t kControlBytes = (std::size_t) kMaxColumns * (16 * 5 + 1) * 4;
constexpr std::size_t kPartialBytes = (std::size_t) G::kRank * 16 * kMaxColumns * sizeof(float);   // 16 K segments
constexpr std::size_t kNormalizedBytes = (std::size_t) kMaxColumns * G::kTotal * 2;
constexpr std::size_t kStagedBytes = (std::size_t) 4 * G::kTotal * 4;
constexpr std::size_t kRankBytes = (std::size_t) kMaxColumns * G::kRank * sizeof(float);
constexpr std::size_t kArrivedBytes = 256;
constexpr std::size_t kSlotBytes = kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes + kStagedBytes +
                                   kRankBytes + kArrivedBytes;
constexpr int kSlots = 2;

struct Fp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};
std::mutex g_mu;
std::unordered_map<const void*, Fp8Copy> g_copies;
std::unordered_map<int, char*> g_scratch;   // by device
int g_slot = 0;

// the current device's scratch, allocated with its first copy (the reads may run inside a graph capture)
char* scratch_base(bool allocate) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(g_mu);
    char*& base = g_scratch[dev];
    if (base == nullptr && allocate &&
        (cudaMalloc(&base, kSlots * kSlotBytes) != cudaSuccess || cudaMemset(base, 0, kSlots * kSlotBytes) != cudaSuccess))
        base = nullptr;
    if (base == nullptr) {
        basalt::log::error("basalt", "hc read: no VRAM for the reads' scratch on CUDA%d", dev);
        std::abort();
    }
    return base;
}

Scratch scratch_at(int slot) {
    char* p = scratch_base(false) + (std::size_t) slot * kSlotBytes;
    Scratch s;
    s.codes = reinterpret_cast<std::uint8_t*>(p);
    s.controls = reinterpret_cast<float*>(p + kCodesBytes);
    s.partials = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes);
    s.normalized = reinterpret_cast<Bf*>(p + kCodesBytes + kControlBytes + kPartialBytes);
    s.staged = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes);
    s.ranks = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes + kStagedBytes);
    s.arrived = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(s.ranks) + kRankBytes);
    return s;
}

Scratch scratch() {
    const Scratch s = scratch_at(g_slot);
    g_slot = (g_slot + 1) % kSlots;
    return s;
}

// every window width takes the same K segments (an E4M3 scale per 512 values of a stream row): a token's rounding does
// not depend on the window it is in
template <class F>
decltype(auto) with_segments(int m, F f) {
    if (m <= 80) return f.template operator()<Segment<16, 16>, 16, 4>();
    return f.template operator()<Segment<16, 32>, 64, 2>();
}

template <class F>
decltype(auto) with_mode(Mode m, F&& f) {
    switch (m) {
    case Mode::None: return f.template operator()<Mode::None>();
    case Mode::Block: return f.template operator()<Mode::Block>();
    default: return f.template operator()<Mode::Parts>();
    }
}

// The sm_86 kernels run the window's tokens together: up to eight a launch (a wider window runs the same kernels in
// groups of eight, the same values because a token's arithmetic does not depend on the group it is in).
template <class F>
void with_columns(int columns, F&& f) {
    switch (columns < 8 ? columns : 8) {
    case 1: f.template operator()<1>(); break;
    case 2: f.template operator()<2>(); break;
    case 3: f.template operator()<3>(); break;
    case 4: f.template operator()<4>(); break;
    case 5: f.template operator()<5>(); break;
    case 6: f.template operator()<6>(); break;
    case 7: f.template operator()<7>(); break;
    default: f.template operator()<8>(); break;
    }
}

struct Read {
    Inputs in;
    Fp8Copy down, up;
    const Bf* inject;    // [4][4H] or null
    float* inject_out;   // [m][4] raw dots
    float* mixed;        // [m][H]
};

// whether the stream route stages R' for the up kernel to copy to R_out
bool stream_stages(const Read& r, Mode mode) { return mode != Mode::None || r.in.R_out != r.in.R; }

void launch_stream_down(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    const int m = r.in.columns;
    const bool stage = stream_stages(r, mode);
    float* values = s.partials;   // [m][R] the SiLU outputs
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<int Columns, bool Inject>() {
            constexpr auto kernel = combine_stream_down<Columns, M, Inject>;
            const int bytes = prepare_shared<stream_down_shared_bytes<Columns>(), kernel, true>();
            // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
            launch_pdl(kernel, dim3(G::kRank / kDownRowsPerCta), dim3(1024), (std::size_t) bytes, stream, r.in,
                       (const std::uint8_t*) r.down.codes, reinterpret_cast<const Bf*>(r.down.scales), r.inject,
                       stage ? s.staged : nullptr, s.normalized, values, r.inject_out);
            FP8_TMA_CUDA_CHECK(cudaGetLastError());
        };
        const auto columns = [&]<bool Inject>() {
            switch (m) {
            case 1: return submit.template operator()<1, Inject>();
            default: return submit.template operator()<2, Inject>();
            }
        };
        if (r.inject != nullptr)
            columns.template operator()<true>();
        else
            columns.template operator()<false>();
    });
}

// a programmatic dependent of the down kernel, or (`plain`) a plain launch
void launch_stream_up(const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool plain) {
    const int m = r.in.columns;
    const bool stage = stream_stages(r, mode);
    const float* values = s.partials;
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    constexpr auto kernel = grouped_up_kernel<Sg, 16, true>;
    const int bytes = prepare_shared<S::kSharedBytes, kernel>();
    const dim3 grid(G::kTotal / S::kBlockRows);
    const UpOutput output{s.normalized, r.mixed, m};
    const float* staged = stage ? s.staged : nullptr;
    if (plain)
        kernel<<<grid, S::kThreads, bytes, stream>>>((const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                                     reinterpret_cast<const Bf*>(r.up.scales), output, values, staged,
                                                     r.in.R_out);
    else
        FP8_TMA_CUDA_CHECK(launch_dependent({grid, dim3(S::kThreads), std::size_t(bytes), stream}, kernel,
                                            (const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                            reinterpret_cast<const Bf*>(r.up.scales), output, values, staged, r.in.R_out));
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void launch_stream(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    launch_stream_down(r, mode, s, stream);
    launch_stream_up(r, mode, s, stream, false);
}

// `dependent`: down_small starts during the combine (its weight tiles load while the combine runs); otherwise it is a
// plain launch after it
template <class Sg, int T, int Stages, bool Inject>
void launch_encoded_segments(const Read& r, Scratch s, cudaStream_t stream, bool dependent) {
    const int m = r.in.columns;
    using D = SmallDownSchedule<Sg, T, Stages>;
    const Fp8TmaDescriptors maps{fp8_tma_map(s.codes, m, G::kTotal, D::kBlockTokens, D::kBlockK),
                                 fp8_tma_map(r.down.codes, G::kRank, G::kTotal, D::kBlockRows, D::kBlockK)};
    constexpr auto kernel = down_small<Sg, T, Stages>;
    const int bytes = prepare_shared<D::kSharedBytes, kernel, true>();
    const dim3 grid(G::kRank / D::kBlockRows * Sg::kSegmentPartitions, div_up(m, T));
    if (dependent)
        FP8_TMA_CUDA_CHECK(launch_dependent({grid, dim3(D::kThreads), std::size_t(bytes), stream}, kernel, maps, s.partials, m));
    else
        kernel<<<grid, D::kThreads, bytes, stream>>>(maps, s.partials, m);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    // The reduction consumes only partials and controls: its output replaces down's codes.
    const int controls = down_control_elements<Sg>(m, Inject);
    FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kRank / Sg::kUpGroup, m), dim3(Sg::kUpGroup), 0, stream},
                                   finish_small_down<Sg, Inject, T>, (const float*) s.partials,
                                   reinterpret_cast<const Bf*>(r.down.scales), (const float*) s.controls, s.codes,
                                   s.controls + controls, r.inject_out, m));
}

void launch_encoded(const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool dependent_down) {
    const int m = r.in.columns;
    const bool inject = r.inject != nullptr;
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<bool Inject>() {
            with_segments(m, [&]<class Sg, int T, int Stages>() {
                // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
                launch_pdl(combine_stream_encode<Sg, M, Inject>, dim3(m * G::kStreams), dim3(256), 0, stream, r.in,
                           r.inject, s.codes, s.controls, s.normalized);
                FP8_TMA_CUDA_CHECK(cudaGetLastError());
                launch_encoded_segments<Sg, T, Stages, Inject>(r, s, stream, dependent_down);
            });
        };
        if (inject)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    });
    const int controls = with_segments(m, [&]<class Sg, int, int>() { return down_control_elements<Sg>(m, inject); });
    const std::uint8_t* ucodes = s.codes;
    const float* uscales = s.controls + controls;
    const UpOutput output{s.normalized, r.mixed, m};
    // the up product in tiles of 16 columns (or 4x16 weight-cached for m > 16), for every window width the same bits a column
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    if (m <= 80) {
        constexpr auto kernel = grouped_up_kernel<Sg, 16, false>;
        const int bytes = prepare_shared<S::kSharedBytes, kernel>();
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16)), dim3(S::kThreads),
                                             std::size_t(bytes), stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output,
                                            (const float*) nullptr, (const float*) nullptr, (float*) nullptr));
    } else if (m <= 160) {
        constexpr int kChunks = 2;
        constexpr auto kernel = grouped_up_wide_kernel<Sg, kChunks>;
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16 * kChunks)), dim3(S::kThreads),
                                             0, stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output));
    } else {
        constexpr int kChunks = 4;
        constexpr auto kernel = grouped_up_wide_kernel<Sg, kChunks>;
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16 * kChunks)), dim3(S::kThreads),
                                             0, stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output));
    }
}

// The read on the sm_86 route: the combine (and, with `inject` rows, the injection dots) or (`up`) the up product alone.
// `route_down`: also the down product (the stream route's kernels are launched a stage at a time by their test).
void launch_hc86(const Read& r, Mode mode, const Scratch& s, cudaStream_t stream, bool down = true, bool up = true) {
    const int m = r.in.columns;
    if (down) {
        with_mode(mode, [&]<Mode M>() {
            hc86_combine<M><<<m * G::kStreams, 256, 0, stream>>>(r.in, s.codes, s.controls, s.normalized);
        });
        FP8_TMA_CUDA_CHECK(cudaGetLastError());
        with_columns(m, [&]<int TMax>() {
            const dim3 grid(kDownParts * kHc86DownGroups + (r.inject != nullptr ? m * G::kStreams : 0));
            hc86_down<TMax><<<grid, kHc86DownThreads, 0, stream>>>(s.codes, s.controls, r.down.codes,
                                                               reinterpret_cast<const Bf*>(r.down.scales), s.partials,
                                                               s.arrived, s.ranks, m, s.normalized, r.inject, r.inject_out);
        });
        FP8_TMA_CUDA_CHECK(cudaGetLastError());
    }
    if (up) {
        with_columns(m, [&]<int TMax>() {
            const dim3 grid(G::kWidth / kHc86UpFeatures);
            hc86_up<TMax><<<grid, kHc86UpThreads, 0, stream>>>(s.ranks, r.up.codes,
                                                           reinterpret_cast<const Bf*>(r.up.scales), s.normalized,
                                                           r.mixed, m);
        });
        FP8_TMA_CUDA_CHECK(cudaGetLastError());
    }
}

// The read's copies and inputs (false: w_down or w_up has no copy); an invalid read aborts.
bool prepare_read(const HcFusedArgs& a, Read& r, Mode& mode) {
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto d = g_copies.find(a.w_down), u = g_copies.find(a.w_up);
        if (d == g_copies.end() || u == g_copies.end()) return false;
        r.down = d->second;
        r.up = u->second;
    }
    if (a.T < 1 || a.T > kMaxColumns || a.n_embd != G::kWidth || (a.apply && a.inj_prev == nullptr) ||
        (a.c_parts != nullptr && (a.c_k < 1 || a.c_k > kMaxParts)) ||
        (a.w_inject != nullptr && a.inject_out == nullptr)) {
        basalt::log::error("basalt", "hc read: invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    r.in = Inputs{a.R, a.R_out, a.bo_prev, a.c_parts, a.c_w, a.c_shared, a.c_k, a.inj_prev, a.w_norm, a.eps, a.T};
    r.inject = reinterpret_cast<const Bf*>(a.w_inject);
    r.inject_out = a.w_inject != nullptr ? a.inject_out : nullptr;
    r.mixed = a.mixed;
    mode = !a.apply ? Mode::None : a.c_parts != nullptr ? Mode::Parts : Mode::Block;
    return true;
}

}  // namespace

void hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    scratch_base(true);
    std::lock_guard<std::mutex> lock(g_mu);
    g_copies[w] = Fp8Copy{codes, scales};
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch();
    if (hc86_device())   // a card below sm_90: the CUDA-core route (no FP8 tensor cores, no TMA)
        launch_hc86(r, mode, s, stream);
    else if (a.T <= kStreamColumns)
        launch_stream(r, mode, s, stream);
    else
        launch_encoded(r, mode, s, stream, true);
    if (a.xq != nullptr) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

namespace hc_fp8_mix_internal {

bool read_on(const HcFusedArgs& a, Route route, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch();
    if (hc86_device())
        launch_hc86(r, mode, s, stream);
    else if (route == Route::Stream)
        launch_stream(r, mode, s, stream);
    else
        launch_encoded(r, mode, s, stream, route == Route::Encoded);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

bool stream_kernel(const HcFusedArgs& a, bool up, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch_at(0);
    if (hc86_device())
        launch_hc86(r, mode, s, stream, !up, up);
    else if (up)
        launch_stream_up(r, mode, s, stream, true);
    else
        launch_stream_down(r, mode, s, stream);
    return true;
}

}  // namespace hc_fp8_mix_internal

}  // namespace basalt::kernels
