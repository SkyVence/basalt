// src/kernels/cuda/exl3_fused_gemm.cu - see include/basalt/kernels/exl3_fused_gemm.hpp.
//
// The trellis layout and the pair codebook are ExLlamaV3's / Sushi's (the same ones exl3_kernels.cu implements): the
// decode below is copied from there (pair_bits_rot3, the tail-biting window, the pair-major tile words) and the
// reference is kernels::cpu::stq_dequant_inner plus the two Hadamards in double.
//
// One block: one expert, BM = 64 of its token rows, BN = 128 output rows of one matrix (gate, up or down), the whole K
// in 128-input steps.  A block computes outputs [out_block * 128, +128) of the matrix, which is exactly one 128-point
// Hadamard block, so the output transform is the block's own epilogue.  The eight warps own 16 output rows each, so a
// warp's trellis tiles are its band (16 outputs) and its decode is one mma A fragment per (tile, K step): no decoded
// weight is written to memory or to shared memory at all.
#include "basalt/kernels/exl3_fused_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::kernels {
namespace {

constexpr int BM = 64;              // token rows a block covers
constexpr int BN = 128;             // output rows a block covers (one Hadamard block)
constexpr int BK = 128;             // inputs a K step covers (one Hadamard block)
constexpr int kThreads = 256;       // 8 warps, one output band each
constexpr int kAPad = BK + 8;       // halves a token row of A is stored with (the pad keeps the B loads conflict free)
constexpr int kOPad = BN + 4;       // floats a token row of the output tile is stored with
constexpr int kPairs = 4;           // codewords a lane decodes (its four A registers)

// Shared memory: the A tile (64 x 128) and, after the K loop, the block's 128 outputs x 64 tokens as FP32.
constexpr size_t kSmemBytes = (size_t) BM * kOPad * sizeof(float);
static_assert(kSmemBytes >= (size_t) BM * kAPad * sizeof(__half), "the A tile has to fit the epilogue's buffer");

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "basalt: exl3 fused gemm: %s: %s\n", what, cudaGetErrorString(e));
        std::abort();
    }
}

// ---------------------------------------------------------------- the trellis decode (exl3_kernels.cu's)
// The two fp16 weights of a PAIR1 codeword, low half first, scaled by 4096.0h (0x6c00) into normal fp16 range so the
// mma never sees FP16 subnormal inputs.  mask1 is the codebook row's, rotated once for rot == 19 (exl3_expert_desc).
__device__ __forceinline__ uint32_t pair_bits_rot3(uint32_t cw, uint32_t mult, uint32_t mask0, uint32_t mask1_rot3) {
    const uint32_t product = cw * mult;
    const uint32_t h0 = product & mask0;
    const uint32_t h1 = __funnelshift_l(product, product, 3) & mask1_rot3;
    const uint32_t lo = __byte_perm(h0, h1, 0x5410);
    const uint32_t hi = __byte_perm(h0, h1, 0x7632);
    const __half2 sum = __hadd2(*(const __half2*) &lo, *(const __half2*) &hi);
    const __half2 scale = __halves2half2(__ushort_as_half(0x6c00u), __ushort_as_half(0x6c00u));
    const __half2 w = __hmul2(sum, scale);
    return *(const uint32_t*) &w;
}

__device__ __forceinline__ uint32_t pair_window16(const uint32_t* __restrict__ tile, int n, int e) {
    const int W = n >> 1;
    const int hi = (e - 1) >> 5, s = ((hi + 1) << 5) - e;
    const int lo = hi == 0 ? W - 1 : hi - 1;
    const uint64_t w = ((uint64_t) __ldg(tile + lo) << 32) | __ldg(tile + hi);
    return (uint32_t) ((w >> s) & 0xffffu);
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The 128-point Sylvester-Hadamard of a token's block of 128 values: each of four threads holds 32 of them (its quarter,
// lanes 8 apart), so stages 1..16 are its own registers and stages 32 and 64 cross the quarter's threads.  Unnormalised:
// the caller scales by 1 / 128 where the reference normalises.
__device__ __forceinline__ void fwt128x4(float (&v)[32], int lane) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1)
#pragma unroll
        for (int m = 0; m < 32; ++m)
            if (!(m & h)) {
                const float a = v[m], c = v[m + h];
                v[m] = a + c;
                v[m + h] = a - c;
            }
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int dist = 8 << s;   // lane xor 8 (quarter bit 0), then 16 (bit 1)
        const bool up = (lane & dist) != 0;
#pragma unroll
        for (int m = 0; m < 32; ++m) {
            const float other = __shfl_xor_sync(0xffffffffu, v[m], dist);
            v[m] = up ? other - v[m] : v[m] + other;
        }
    }
}

__device__ __forceinline__ void get8(const uint4& p, float (&v)[8]) {
    const __half2* h = (const __half2*) &p;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = __low2float(h[i]);
        v[2 * i + 1] = __high2float(h[i]);
    }
}

// One K step's A tile: BM tokens x BK inputs of the expert's rows, H_n (suh * x) as fp16.  A thread holds one token's
// quarter (32 inputs), the same split the transform needs; rows past the expert's are zeroed (their results are
// discarded by the epilogue).
__device__ __forceinline__ void load_a(const uint16_t* __restrict__ x, int ldx, int row0, int end_row,
                                       const __half* __restrict__ suh, int k0, __half* __restrict__ as) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = warp * 8 + (lane & 7), q = lane >> 3;
    const bool ok = row0 + row < end_row;
    const int r = ok ? row0 + row : row0;   // an out-of-range row reads the expert's first: made zero below
    const uint4* const xp = (const uint4*) (x + (size_t) r * ldx + k0 + q * 32);
    const uint4* const sp = (const uint4*) (suh + k0 + q * 32);
    float v[32];
    if (ok) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a[8], b[8];
            get8(xp[i], a);
            get8(sp[i], b);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[8 * i + j] = a[j] * b[j];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = 0.f;
    }
    fwt128x4(v, lane);
    __half* const dst = as + (size_t) row * kAPad + q * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) dst[i] = __float2half(v[i] * 0.0078125f);   // the 1 / 128 the reference's H carries
}

struct FusedArgs {
    Exl3FusedExpert ex[kExl3FusedGroup];
    const uint16_t* x = nullptr;
    float* out = nullptr;
    int n = 0;
    int n_embd = 0, n_ff = 0;
    int nblocks = 0;            // 128-output blocks a block covers over the two matrices (or the one down matrix)
    int ldx = 0, ldy = 0;
    int down = 0;               // the down pass (no gate/up interleave and no matrix selector)
};

__device__ __forceinline__ void fused_block(const FusedArgs& a, int e, int rt, int ob, __half* sm) {
    const Exl3FusedExpert& ex = a.ex[e];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n_embd = a.n_embd, n_ff = a.n_ff;
    const int K = a.down ? n_ff : n_embd;
    const int nblocks_mat = a.down ? a.nblocks : a.nblocks / 2;    // blocks over one of gate / up
    const int mat = a.down ? 0 : ob / nblocks_mat;
    const int obm = a.down ? ob : ob % nblocks_mat;                // the block within the matrix
    const int out0 = obm * BN;
    const int n = a.down ? ex.d_n : ex.gu_n;
    const uint32_t mult = a.down ? ex.d_mult : ex.gu_mult;
    const uint32_t mask0 = a.down ? ex.d_mask0 : ex.gu_mask0;
    const uint32_t mask1 = a.down ? ex.d_mask1 : ex.gu_mask1;
    const uint8_t* const base = (const uint8_t*) ex.blob;
    const uint32_t mat_off = a.down ? ex.down_off : (mat ? ex.up_off : 0);
    const __half* const vec = (const __half*) (base + ex.vec_off);
    const __half* const suh = vec + (a.down ? 2 * (n_embd + n_ff) : (mat ? n_embd + n_ff : 0));
    const __half* const svh = suh + (a.down ? n_ff : n_embd);

    const int kt_n = K / 16;                  // input tiles of the matrix
    const int band = out0 / 16 + warp;        // this warp's 16 output rows
    const uint32_t* const tiles = (const uint32_t*) (base + mat_off);
    // the band's first tile word: pair-major [OT / 2][IT][2][n / 2]
    const size_t band_off = (size_t) (band / 2) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);

    const int row0 = ex.row0 + rt * BM, end_row = ex.row0 + ex.rows;
    float acc[8][4] = {};                     // [token group of 8][mma D: outputs lane/4, +8 x tokens 2 (lane%4), +1]

#pragma unroll 1
    for (int ks = 0; ks < K / BK; ++ks) {
        __syncthreads();
        load_a(a.x, a.ldx, row0, end_row, suh, ks * BK, sm);
        __syncthreads();
        const __half* const as = sm;
#pragma unroll
        for (int sub = 0; sub < BK / 16; ++sub) {
            const uint32_t* const tp = tiles + band_off + (size_t) (ks * (BK / 16) + sub) * (size_t) n;
            uint32_t frag[4];
            constexpr int kPair[4] = {0, 2, 1, 3};            // the A register each codeword fills
#pragma unroll
            for (int i = 0; i < kPairs; ++i) {
                const uint32_t cw = pair_window16(tp, n, ((4 * lane + i + 1) * n) >> 3);
                frag[kPair[i]] = pair_bits_rot3(cw, mult, mask0, mask1);
            }
#pragma unroll
            for (int g = 0; g < BM / 8; ++g) {
                const __half* const ar = as + (size_t) (g * 8 + (lane >> 2)) * kAPad + sub * 16;
                const uint32_t b0 = *(const uint32_t*) (ar + 2 * (lane & 3));
                const uint32_t b1 = *(const uint32_t*) (ar + 2 * (lane & 3) + 8);
                mma16816(acc[g], frag, b0, b1);
            }
        }
    }

    // the epilogue: the block's 128 outputs of 64 tokens, then H_n over the outputs (the block is one Hadamard block)
    __syncthreads();
    float* const so = (float*) sm;
#pragma unroll
    for (int g = 0; g < BM / 8; ++g) {
        const int t = g * 8 + 2 * (lane & 3), o = warp * 16 + (lane >> 2);
        so[(size_t) t * kOPad + o] = acc[g][0];
        so[(size_t) (t + 1) * kOPad + o] = acc[g][1];
        so[(size_t) t * kOPad + o + 8] = acc[g][2];
        so[(size_t) (t + 1) * kOPad + o + 8] = acc[g][3];
    }
    __syncthreads();
    const int row = warp * 8 + (lane & 7), q = lane >> 3;
    if (row0 + row >= end_row) return;
    float v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = so[(size_t) row * kOPad + q * 32 + i];
    fwt128x4(v, lane);
    const int out = out0 + q * 32;
    if (a.down) {
        float* const d = a.out + (size_t) (row0 + row) * a.ldy + out;
#pragma unroll
        for (int i = 0; i < 32; ++i) d[i] = v[i] * __half2float(svh[out + i]);
    } else {
        float* const d = a.out + (size_t) (row0 + row) * a.ldy + 2 * out + mat;
#pragma unroll
        for (int i = 0; i < 32; ++i) d[2 * i] = v[i] * __half2float(svh[out + i]);
    }
}

__global__ void __launch_bounds__(kThreads, 2) exl3_fused_kernel(const __grid_constant__ FusedArgs a) {
    extern __shared__ __align__(16) __half sm[];
    int b = (int) blockIdx.x;
    const int nblocks = a.nblocks;
    for (int e = 0; e < a.n; ++e) {
        const int rts = (a.ex[e].rows + BM - 1) / BM;
        const int blocks = rts * nblocks;
        if (b < blocks) {
            fused_block(a, e, b / nblocks, b % nblocks, sm);
            return;
        }
        b -= blocks;
    }
}

// Hh[row0 + t][c] = fp16(silu(GU[row0 + t][2 c]) * GU[row0 + t][2 c + 1]), the same values as swiglu_interleaved.
__device__ __forceinline__ uint16_t hf_sat_k(float f) {
    f = isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f);
    return __half_as_ushort(__float2half_rn(f));
}

__global__ void exl3_fused_swiglu_kernel(const __grid_constant__ FusedArgs a, const float* __restrict__ gu,
                                         uint16_t* __restrict__ hh) {
    const Exl3FusedExpert& ex = a.ex[blockIdx.y];
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n = (int64_t) ex.rows * a.n_ff;
    if (i >= n) return;
    const int64_t t = i / a.n_ff, c = i % a.n_ff;
    const float* const r = gu + (size_t) (ex.row0 + t) * (2 * a.n_ff);
    const float g = r[2 * c], u = r[2 * c + 1];
    hh[(size_t) (ex.row0 + t) * a.n_ff + c] = hf_sat_k(g / (1.0f + __expf(-g)) * u);
}

void fill(FusedArgs& a, const Exl3FusedExpert* ex, int n, const uint16_t* x, float* out, int n_embd, int n_ff, int ldx,
          int ldy, int down) {
    std::memset(&a, 0, sizeof a);
    std::memcpy(a.ex, ex, sizeof(Exl3FusedExpert) * (size_t) n);
    a.x = x;
    a.out = out;
    a.n = n;
    a.n_embd = n_embd;
    a.n_ff = n_ff;
    a.nblocks = down ? n_embd / BN : 2 * n_ff / BN;
    a.ldx = ldx;
    a.ldy = ldy;
    a.down = down;
}

int blocks_of(const FusedArgs& a, const Exl3FusedExpert* ex) {
    int blocks = 0;
    for (int i = 0; i < a.n; ++i) blocks += ((ex[i].rows + BM - 1) / BM) * a.nblocks;
    return blocks;
}

}  // namespace

bool exl3_fused_fits(const void* blob, const Exl3FusedExpert* ex, int n, int n_embd, int n_ff) noexcept {
    if (blob == nullptr || ex == nullptr || n <= 0 || n > kExl3FusedGroup) return false;
    if (n_embd <= 0 || n_ff <= 0 || n_embd % BN || n_ff % BN) return false;
    for (int i = 0; i < n; ++i) {
        if (ex[i].blob == nullptr || ex[i].rows <= 0) return false;
        if (ex[i].gu_n < 24 || ex[i].gu_n > 64 || (ex[i].gu_n & 1) || ex[i].d_n < 24 || ex[i].d_n > 64 ||
            (ex[i].d_n & 1))
            return false;
    }
    return true;
}

void exl3_fused_gu(const Exl3FusedExpert* ex, int n, const uint16_t* x, float* gu, int n_embd, int n_ff,
                   void* stream) {
    if (n <= 0) return;
    FusedArgs a;
    fill(a, ex, n, x, gu, n_embd, n_ff, n_embd, 2 * n_ff, 0);
    exl3_fused_kernel<<<blocks_of(a, ex), kThreads, kSmemBytes, (cudaStream_t) stream>>>(a);
    ck("exl3_fused_gu");
}

void exl3_fused_down(const Exl3FusedExpert* ex, int n, const uint16_t* h, float* dm, int n_embd, int n_ff,
                     void* stream) {
    if (n <= 0) return;
    FusedArgs a;
    fill(a, ex, n, h, dm, n_embd, n_ff, n_ff, n_embd, 1);
    exl3_fused_kernel<<<blocks_of(a, ex), kThreads, kSmemBytes, (cudaStream_t) stream>>>(a);
    ck("exl3_fused_down");
}

void exl3_fused_swiglu(const Exl3FusedExpert* ex, int n, const float* gu, uint16_t* hh, int n_ff, void* stream) {
    if (n <= 0) return;
    FusedArgs a;
    std::memset(&a, 0, sizeof a);
    std::memcpy(a.ex, ex, sizeof(Exl3FusedExpert) * (size_t) n);
    a.n = n;
    a.n_ff = n_ff;
    int rows = 0;
    for (int i = 0; i < n; ++i) rows = std::max(rows, ex[i].rows);
    const int bx = (rows * n_ff + 255) / 256;
    exl3_fused_swiglu_kernel<<<dim3((unsigned) bx, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(a, gu, hh);
    ck("exl3_fused_swiglu");
}

}  // namespace basalt::kernels
