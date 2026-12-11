// include/basalt/kernels/narrow_bf16.cuh - FP8 E4M3 and FP4 E2M1 codes as bf16x2 for a kernel's mma operands.  Device
// code only (no kernel): include from a .cu.
//
// Every E4M3 and E2M1 value is exact in bf16.  `cvt.rn.bf16x2.e4m3x2` and `cvt.rn.bf16x2.e2m1x2` (one instruction each)
// need PTX ISA 9.2, CUDA 13.2, and the sm_89 / sm_100 hardware; the ptxas of CUDA 13.0 and 13.1 rejects them, and so
// does the ptxas of any architecture below.  There the codes go to f16x2 (`cvt.rn.f16x2.*`, also exact) and each half
// widens through f32 to bf16, which gives the same bits, NaNs included.  `mul.rn.bf16x2` is sm_90 arithmetic: below it
// the product is taken in f32 (exact: a code times a UE4M3 scale has at most five significant bits) and rounded once.
// tests/kernels/narrow_bf16_parity.cu compares the two ways on every input.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

// `cvt.rn.bf16x2.e4m3x2` / `cvt.rn.bf16x2.e2m1x2` need the architecture-specific targets (sm_100a / sm_120a; nvcc defines
// __CUDA_ARCH_SPECIFIC__ for those), not plain sm_89 / sm_90 / sm_100 / sm_120.
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && \
    (!defined(__CUDA_ARCH__) || \
     (__CUDA_ARCH__ >= 1000 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))))
#define BASALT_CVT_BF16X2_NARROW 1
#else
#define BASALT_CVT_BF16X2_NARROW 0
#endif

// the block-scaled FP4 conversion alone (sm_100a / sm_120a)
#if !defined(__CUDA_ARCH__) || \
    (__CUDA_ARCH__ >= 1000 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)))
#define BASALT_E2M1_CVT_BF16_HW 1
#else
#define BASALT_E2M1_CVT_BF16_HW 0
#endif

// bf16 arithmetic (mul.rn.bf16x2) is sm_90; the conversions alone are sm_80
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
#define BASALT_BF16X2_MUL 1
#else
#define BASALT_BF16X2_MUL 0
#endif

namespace basalt::kernels {

/// f16x2 as bf16x2, for values bf16 holds exactly (each half through f32)
__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned f) {
    unsigned h;
    asm("{\n"
        ".reg .f16 l, u;\n"
        ".reg .f32 a, b;\n"
        "mov.b32 {l, u}, %1;\n"
        "cvt.f32.f16 a, l;\n"
        "cvt.f32.f16 b, u;\n"
        "cvt.rn.bf16x2.f32 %0, b, a;\n"
        "}\n"
        : "=r"(h)
        : "r"(f));
    return h;
}

/// two E4M3 codes (the low 16 bits of v, the low byte the lower half) as an f16 pair, exactly and branch-free: a code's
/// sign, exponent and mantissa are an f16's bits 15 and 12..7 shifted, the value times 2^-8 (subnormals become f16
/// subnormals), and a multiply by 2^8 (exact: the largest code, 448, is inside f16) yields the value.  A magnitude of
/// 0x7F is NaN and becomes the canonical 0x7FFF, as the hardware conversion gives.  (kernels/cuda/fp4_cvt.cuh's
/// e4m3x2_f16x2 is the same code, kept there because the device-only headers do not include this one.)
__device__ __forceinline__ unsigned e4m3x2_f16x2_bits(unsigned v) {
    // the two codes sit at bits 7..0 and 15..8; the f16 halves at 15..0 and 31..16
    const unsigned h = ((v & 0x00000080u) << 8) | ((v & 0x0000007fu) << 7) |
                       ((v & 0x00008000u) << 16) | ((v & 0x00007f00u) << 15);
    const __half2 f = __hmul2(*reinterpret_cast<const __half2*>(&h), __half2_raw{0x5c00u, 0x5c00u});   // 2^8 a half
    const unsigned nanc = ((v & 0x00007f7fu) + 0x00000101u) & 0x00008080u;
    unsigned nanm = 0;
    if (nanc & 0x00000080u) nanm |= 0x00007fffu;
    if (nanc & 0x00008000u) nanm |= 0x7fff0000u;
    return *reinterpret_cast<const unsigned*>(&f) | nanm;
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 through f16x2
__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_f16(unsigned x) {
    unsigned f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"(v));
#else
    f = e4m3x2_f16x2_bits(x & 0xffffu);
#endif
    return f16x2_bf16x2(f);
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 through f16x2
__device__ __forceinline__ void e2m1x8_bf16x2_via_f16(unsigned w, unsigned (&h)[4]) {
    unsigned f[4];
#if BASALT_E2M1_CVT_BF16_HW
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(w));
#else
    // a code's bits 3..0 are an f16's sign and its top three exponent / mantissa bits, the value times 2^14
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b = (w >> (8 * i)) & 0xffu;
        const unsigned t = (b & 0x0fu) | ((b >> 4) << 16);
        const unsigned bits = ((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9);
        const __half2 fv = __hmul2(*reinterpret_cast<const __half2*>(&bits), __half2_raw{0x7400u, 0x7400u});
        f[i] = *reinterpret_cast<const unsigned*>(&fv);   // the true E2M1 value, exactly (2^14 times the bits)
    }
#endif
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = f16x2_bf16x2(f[i]);
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 (exact)
__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned x) {
#if BASALT_CVT_BF16X2_NARROW
    unsigned h;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
#else
    return e4m3x2_bf16x2_via_f16(x);
#endif
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 times the bf16x2 scale sc (exact:
/// a code times a UE4M3 scale has at most five significant bits)
__device__ __forceinline__ void e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
#if BASALT_CVT_BF16X2_NARROW
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 t3, b3;\n"
        "mul.rn.bf16x2 %0, t0, %5;\n"
        "mul.rn.bf16x2 %1, t1, %5;\n"
        "mul.rn.bf16x2 %2, t2, %5;\n"
        "mul.rn.bf16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w), "r"(sc));
#else
    unsigned t[4];
    e2m1x8_bf16x2_via_f16(w, t);
#if BASALT_BF16X2_MUL
#pragma unroll
    for (int i = 0; i < 4; ++i) asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(h[i]) : "r"(t[i]), "r"(sc));
#else
    // the product in f32 (exact for <= 5 significant bits) and one rounding to bf16: the same bits as the bf16 mul
    const __nv_bfloat162 s = *reinterpret_cast<const __nv_bfloat162*>(&sc);
    const float2 sf = __bfloat1622float2(s);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&t[i]));
        const __nv_bfloat162 r = __floats2bfloat162_rn(f.x * sf.x, f.y * sf.y);
        h[i] = *reinterpret_cast<const unsigned*>(&r);
    }
#endif
#endif
}

}  // namespace basalt::kernels
