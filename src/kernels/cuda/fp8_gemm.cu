// src/kernels/cuda/fp8_gemm.cu - see include/basalt/kernels/fp8_gemm.hpp.  NInfer's row-scaled A8 TMA GEMM and its
// activation quantizer (ninfer src/ops/linear/kernels/fp8/fp8_a8.cu, fp8_a8_tma_mma.cuh; Apache-2.0).
#include "basalt/log.hpp"
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <atomic>
#include <type_traits>

namespace basalt::kernels {
namespace fp8_tma {

namespace {
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}
}  // namespace

TmaMap fp8_tma_map(const std::uint8_t* pointer, int rows, int k, int block_rows, int block_k) {
    CUtensorMap result{};
    const cuuint64_t dimensions[]{static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[]{static_cast<cuuint64_t>(k)};
    const cuuint32_t box[]{static_cast<cuuint32_t>(block_k), static_cast<cuuint32_t>(block_rows)};
    const cuuint32_t steps[]{1, 1};
    const auto swizzle = block_k == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    const EncodeFn f = encode_fn();
    // Copy the represented E4M3 bytes; the row scales remain explicit epilogue operands.
    if (f == nullptr || f(&result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(pointer), dimensions,
                          strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "fp8 gemm: FP8 TMA descriptor for [%d x %d] (box %d x %d) failed", rows, k, block_rows,
                     block_k);
        std::abort();
    }
    TmaMap m;
    std::memcpy(&m, &result, sizeof m);
    return m;
}

}  // namespace fp8_tma

namespace {
using namespace fp8_tma;

template <class In>
__device__ __forceinline__ float2 load_pair(const In* x, std::int64_t pair) {
    if constexpr (std::is_same_v<In, float>)
        return reinterpret_cast<const float2*>(x)[pair];
    else
        return bf16x2_bits_to_float2(reinterpret_cast<const std::uint32_t*>(x)[pair]);
}

// ninfer fp8_a8_quantize_kernel: one CTA a token, amax / 448 as the token's scale, E4M3 codes saturated.
template <class In, int Threads>
__global__ __launch_bounds__(Threads, 2) void fp8_a8_quantize_kernel(const In* __restrict__ input, int k,
                                                                     std::uint8_t* __restrict__ codes,
                                                                     float* __restrict__ scales) {
    constexpr int warps = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;
    const int token = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pairs_per_token = k / 2;
    const std::int64_t base = static_cast<std::int64_t>(token) * pairs_per_token;
    auto* output_pairs = reinterpret_cast<std::uint16_t*>(codes + static_cast<std::int64_t>(token) * k);
    float maximum = 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        maximum = fmaxf(maximum, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F;
    }
    __syncthreads();
    const float scale = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        output_pairs[pair] = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) scales[token] = scale;
}

#if BASALT_CUDA_CC >= 90
struct LinearF32Output {
    float* data;
    std::int32_t rows;
    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * rows + row] = value;
    }
};

// The plain projection: NInfer's RTX 5090 tile tiers (32x64 for short windows, 64x128 mid, 128x128 bulk).
using Thin = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using Mid = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Bulk = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
// Bulk with exactly 256 rows into FP32 (the hyper-connection down product): 64-token tiles on four consumer warps, two
// CTAs a SM, a token tile's two row tiles launched next to each other (the second can find the activations in L2); the
// same K order per output
using Narrow = Fp8A8TmaMmaSchedule<64, 128, 128, 1, 4, 2, 2, Fp8MmaRaster::RowFast>;

template <class Output>
void gemm(const Fp8A8Gemm& g, Output out, cudaStream_t s) {
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    if (g.tokens <= 32 || g.rows % 128 != 0)
        launch_fp8_a8_tma_mma<Thin>(p, out, LinearIdentityEpilogue{}, s);
    else if (g.tokens <= 256)
        launch_fp8_a8_tma_mma<Mid>(p, out, LinearIdentityEpilogue{}, s);
    else if constexpr (std::is_same_v<Output, LinearF32Output>) {
        if (g.rows == 256)
            launch_fp8_a8_tma_mma<Narrow>(p, out, LinearIdentityEpilogue{}, s);
        else
            launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
    } else
        launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
}

void check(const Fp8A8Gemm& g) {
    if (g.x == nullptr || g.x_scales == nullptr || g.w == nullptr || g.w_scales == nullptr || g.tokens <= 0 ||
        g.k % 128 != 0 || g.rows % 64 != 0) {
        basalt::log::error("basalt", "fp8 gemm: invalid operands (rows %d, k %d, tokens %d)", g.rows, g.k, g.tokens);
        std::abort();
    }
}
}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<__nv_bfloat16, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<float, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check(g);
    gemm(g, LinearBf16Output{reinterpret_cast<__nv_bfloat16*>(y), g.rows}, (cudaStream_t) stream);
}

void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    check(g);
    gemm(g, LinearF32Output{y, g.rows}, (cudaStream_t) stream);
}

void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream_) {
    check(g);
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const LinearBf16Output out{reinterpret_cast<__nv_bfloat16*>(y), g.rows / 2};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, SwiGluTokenMajorMmaRows<S>{});
        return;
    }
    const auto launch = [&]<class Schedule> {
        using S = Schedule;
        launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr, SwiGluTokenMajorMmaRows<S>{});
    };
    if (g.tokens <= 256)
        launch.template operator()<Fp8A8TmaMmaSchedule<32, 64, 128, 2, 2, 2, 2>>();
    else if (g.tokens <= 512)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 4, 2, 2>>();
    else if (g.tokens < 2048)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>>();
    else
        launch.template operator()<Fp8A8TmaMmaSchedule<128, 128, 128, 4, 4, 2, 1>>();
}

void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream_) {
    check(g);
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const SharedF32Output out{y, beta, routed, g.rows};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SharedA8Epilogue{}, stream);
    } else if (g.tokens <= 256) {
        using S = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    } else {
        using S = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    }
}

#else
}  // namespace

// ---- Ampere (sm_86): the same product without TMA or FP8 tensor cores -------------------------------
// There is no block-scaled FP8 mma below Hopper, but E4M3's 3-bit significand is exact in f16, so the same bytes run
// through the f16 tensor cores instead of the FP32 units: fp8_tma/fp8_gemm.cuh's cp.async stages decode each k16
// group in registers with the bit trick (value / 256, then an exact power-of-two multiply) and feed mma.sync
// m16n8k16 with FP32 accumulation.  The k16 steps run in K order, so an output row's bits depend on neither the token
// tile nor the chunk length.  The plain projection's epilogue stages a tile through BF16 in shared memory, one
// rounding more than this entry point's FP32 contract; the collective epilogue below writes the scaled FP32
// fragments straight out instead (and its BF16 sibling rounds once, as the Blackwell tile does).
namespace {

__device__ __forceinline__ float bf16_value(std::uint16_t bits) { return __uint_as_float((std::uint32_t) bits << 16); }
__device__ __forceinline__ std::uint16_t bf16_bits(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}
// the warp's dot product of two k-long E4M3 rows, broadcast to every lane (the SwiGLU and shared-down fallbacks)
__device__ __forceinline__ float warp_dot(const std::uint8_t* __restrict__ a, const std::uint8_t* __restrict__ b, int k,
                                          int lane) {
    float s = 0.0f;
    for (int i = lane; i < k; i += 32)
        s = fmaf(__half2float(__nv_cvt_fp8_to_halfraw(a[i], __NV_E4M3)),
                 __half2float(__nv_cvt_fp8_to_halfraw(b[i], __NV_E4M3)), s);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    return __shfl_sync(0xffffffffu, s, 0);
}

// The output view of the FP32 product: [tokens][rows].
struct F32RowsOut {
    float* data;
    int rows;
    __device__ __forceinline__ float* at(int row, int token) const {
        return data + static_cast<std::int64_t>(token) * rows + row;
    }
};

// The mma fragments (already multiplied by the token and row scales) out to the output.  The row tile divides the
// weight rows, so only the token edge needs a guard; the caller runs FullTokens when the tile is whole.
template <bool Bf16>
struct DirectEpilogue {
    template <class S, bool Full, class Output>
    __device__ __forceinline__ void finish_tile(Output output, unsigned char *,
                                                float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin,
                                                int token_begin, int, int token_end) const {
        constexpr int producers = [] {
            if constexpr (requires { S::kProducerThreads; })
                return S::kProducerThreads;
            else
                return 0;
        }();
        const int tid = static_cast<int>(threadIdx.x) - producers;
        const int warp = tid >> 5, lane = tid & 31;
        const int token = token_begin + (warp / S::kWarpsRows) * S::kWarpTokens + (lane >> 2);
        const int row = row_begin + (warp % S::kWarpsRows) * S::kWarpRows + 2 * (lane & 3);
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt)
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                const float(&v)[4] = acc[mt][mr];
                const int r = row + mr * 8;
                const int t0 = token + mt * 16, t1 = t0 + 8;
                if (Full || t0 < token_end) {
                    if constexpr (Bf16)
                        *reinterpret_cast<__nv_bfloat162*>(output.at(r, t0)) = __floats2bfloat162_rn(v[0], v[1]);
                    else
                        *reinterpret_cast<float2*>(output.at(r, t0)) = make_float2(v[0], v[1]);
                }
                if (Full || t1 < token_end) {
                    if constexpr (Bf16)
                        *reinterpret_cast<__nv_bfloat162*>(output.at(r, t1)) = __floats2bfloat162_rn(v[2], v[3]);
                    else
                        *reinterpret_cast<float2*>(output.at(r, t1)) = make_float2(v[2], v[3]);
                }
            }
    }
};

namespace ft = fp8_tma;
// A warp's 64 tokens x 32 weight rows: eight warps as 2 x 4 over a 128 x 128 block (16 mma tiles), two stages of
// 128 K values; the 64-token block is the same eight warps over half the mma tiles (with a third stage).  The row
// tile has to divide the tensor's rows (the launcher maps row_tiles = rows / kBlockRows), so a width that is not a
// multiple of 128 takes the 128 x 64 block of four warps.
using AmpHalf = ft::Fp8A8MmaSchedule<64, 128, 128, 2, 4, 3, 1, ft::Cache::cg, ft::Cache::cg,
                                     ft::Fp8MmaFragmentPipeline::PingPong, ft::Fp8MmaRaster::TokenFast>;
using AmpFull = ft::Fp8A8MmaSchedule<128, 128, 128, 2, 4, 2, 1, ft::Cache::cg, ft::Cache::cg,
                                     ft::Fp8MmaFragmentPipeline::PingPong, ft::Fp8MmaRaster::TokenFast>;
using AmpSlim = ft::Fp8A8MmaSchedule<128, 64, 128, 2, 2, 2, 1, ft::Cache::cg, ft::Cache::cg,
                                     ft::Fp8MmaFragmentPipeline::PingPong, ft::Fp8MmaRaster::TokenFast>;

int multiprocessors() {
    static std::atomic<int> n{0};
    int v = n.load(std::memory_order_relaxed);
    if (v == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        if (v <= 0) v = 1;
        n.store(v, std::memory_order_relaxed);
    }
    return v;
}

// The grid is row tiles x token tiles and every block of a call runs the same K loop, so a call's time is its waves
// of blocks.  The 64-token block carries 55% of the 128-token block's time (a measured ratio, and the same eight
// warps' K loop with half the mma tiles): it is the shorter call exactly when the full block's count would round up
// to another wave.
bool use_half_block(int tokens, int row_tiles) {
    const int per_wave = multiprocessors();
    const int waves64 = (row_tiles * ft::div_up(tokens, 64) + per_wave - 1) / per_wave;
    const int waves128 = (row_tiles * ft::div_up(tokens, 128) + per_wave - 1) / per_wave;
    return waves64 * 55 < waves128 * 100;
}

template <bool Bf16>
void gemm_ampere(const Fp8A8Gemm& g, void* y, cudaStream_t stream) {
    const ft::Fp8A8Operands p{g.x,    g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales),
                              g.rows, g.k,        g.tokens};
    const auto launch = [&]<class Schedule>() {
        if constexpr (Bf16)
            ft::launch_fp8_a8_mma<Schedule>(p, ft::LinearBf16Output{static_cast<__nv_bfloat16*>(y), g.rows},
                                            DirectEpilogue<true>{}, stream);
        else
            ft::launch_fp8_a8_mma<Schedule>(p, F32RowsOut{static_cast<float*>(y), g.rows}, DirectEpilogue<false>{},
                                            stream);
    };
    if (g.rows % 128 != 0)
        launch.template operator()<AmpSlim>();
    else if (use_half_block(g.tokens, g.rows / 128))
        launch.template operator()<AmpHalf>();
    else
        launch.template operator()<AmpFull>();
}

// the gate rows then the up rows (width each); y[token][j] = BF16(silu(gate_j) * up_j)
__global__ void f8_swiglu_kernel(const std::uint8_t* __restrict__ x, const float* __restrict__ x_scales,
                                 const std::uint8_t* __restrict__ w, const std::uint16_t* __restrict__ w_scales,
                                 std::uint16_t* __restrict__ y, int width, int k) {
    const int warps = (int) blockDim.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int j = (int) blockIdx.x * warps + ((int) threadIdx.x >> 5);
    const int token = (int) blockIdx.y;
    if (j >= width) return;
    const std::uint8_t* xrow = x + (std::int64_t) token * k;
    const float g = warp_dot(xrow, w + (std::int64_t) j * k, k, lane) * x_scales[token] * bf16_value(w_scales[j]);
    const float u = warp_dot(xrow, w + (std::int64_t) (width + j) * k, k, lane) * x_scales[token] *
                    bf16_value(w_scales[width + j]);
    if (lane != 0) return;
    const float s = g / (1.0f + __expf(-g));
    y[(std::int64_t) token * width + j] = bf16_bits(s * u);
}

__global__ void f8_shared_down_kernel(const std::uint8_t* __restrict__ x, const float* __restrict__ x_scales,
                                      const std::uint8_t* __restrict__ w, const std::uint16_t* __restrict__ w_scales,
                                      const float* __restrict__ beta, const float* __restrict__ routed,
                                      float* __restrict__ y, int rows, int k) {
    const int warps = (int) blockDim.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row = (int) blockIdx.x * warps + ((int) threadIdx.x >> 5);
    const int token = (int) blockIdx.y;
    if (row >= rows) return;
    const float d = warp_dot(x + (std::int64_t) token * k, w + (std::int64_t) row * k, k, lane);
    if (lane != 0) return;
    const std::int64_t index = (std::int64_t) token * rows + row;
    const float local = routed != nullptr ? routed[index] : 0.0f;
    y[index] = fmaf(beta[token], d * x_scales[token] * bf16_value(w_scales[row]), local);
}

void check_ampere(const Fp8A8Gemm& g) {
    if (g.x == nullptr || g.x_scales == nullptr || g.w == nullptr || g.w_scales == nullptr || g.tokens <= 0 ||
        g.k % 128 != 0 || g.rows % 64 != 0) {
        basalt::log::error("basalt", "fp8 gemm: invalid operands (rows %d, k %d, tokens %d)", g.rows, g.k, g.tokens);
        std::abort();
    }
}
constexpr int kWarpsPerBlock = 8;

}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<__nv_bfloat16, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<float, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check_ampere(g);
    gemm_ampere<true>(g, y, (cudaStream_t) stream);
}

void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    check_ampere(g);
    gemm_ampere<false>(g, y, (cudaStream_t) stream);
}

void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check_ampere(g);
    const int width = g.rows / 2;
    const dim3 grid((unsigned) ((width + kWarpsPerBlock - 1) / kWarpsPerBlock), (unsigned) g.tokens);
    f8_swiglu_kernel<<<grid, 32 * kWarpsPerBlock, 0, (cudaStream_t) stream>>>(g.x, g.x_scales, g.w, g.w_scales, y, width,
                                                                             g.k);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream) {
    check_ampere(g);
    const dim3 grid((unsigned) ((g.rows + kWarpsPerBlock - 1) / kWarpsPerBlock), (unsigned) g.tokens);
    f8_shared_down_kernel<<<grid, 32 * kWarpsPerBlock, 0, (cudaStream_t) stream>>>(g.x, g.x_scales, g.w, g.w_scales, beta,
                                                                                  routed, y, g.rows, g.k);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

#endif

}  // namespace basalt::kernels
