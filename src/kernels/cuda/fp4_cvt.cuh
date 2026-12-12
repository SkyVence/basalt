#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
// src/kernels/cuda/fp4_cvt.cuh - the E2M1 / E4M3 -> FP16 conversions, shared by the tile experts (expert_tile.cuh) and
// the v3 prompt attention (qsa_prompt_attn.cu) and the decode verify attention (qsa_dec_attn.cu).
//
// `cvt.rn.f16x2.e2m1x2` needs the block-scaled FP4 hardware (the architecture-specific sm_100a / sm_120a targets);
// `cvt.rn.f16x2.e4m3x2` needs sm_89.  Where a card has neither, the same values are built in registers, bit-exactly: a
// pair of codes is placed on two f16 halves' sign / exponent / mantissa bits and scaled by a power of two (exact: the
// E2M1 codes are 0 and +-0.5 .. +-6, the E4M3 ones reach 448), which is 5 to 10 instructions a pair with no branches.

// The block-scaled FP4 conversion instructions (`cvt.*.e2m1x2`) exist only on the architecture-specific targets
// (sm_100a / sm_120a), not on the plain ones (sm_100, sm_120); nvcc defines __CUDA_ARCH_SPECIFIC__ /
// __CUDA_ARCH_FAMILY_SPECIFIC__ exactly for those.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define BASALT_E2M1_CVT_HW 1
#else
#define BASALT_E2M1_CVT_HW 0
#endif

namespace basalt::kernels {

// two E4M3 codes (the low 16 bits of v, the low byte the lower half) as an f16 pair, exactly, branch-free: a code's sign,
// exponent and mantissa are an f16's bits 15, 12..7 shifted, which is the value times 2^-8 (subnormals become f16
// subnormals), and a multiply by 2^8 (exact: the largest code, 448, is well inside f16) yields the value.  A code whose
// magnitude is 0x7F is NaN: that half becomes a NaN, as the hardware conversion gives.
__device__ __forceinline__ uint32_t e4m3x2_f16x2(uint32_t v) {
    // the two codes sit at bits 7..0 and 15..8; the f16 halves at 15..0 and 31..16
    const uint32_t h = ((v & 0x00000080u) << 8) | ((v & 0x0000007fu) << 7) |
                       ((v & 0x00008000u) << 16) | ((v & 0x00007f00u) << 15);
    const __half2 f = __hmul2(*reinterpret_cast<const __half2*>(&h), __half2_raw{0x5c00u, 0x5c00u});   // 2^8 a half
    // a magnitude of 0x7F plus 1 carries into the byte's bit 7: exactly that half is a NaN
    const uint32_t nanc = ((v & 0x00007f7fu) + 0x00000101u) & 0x00008080u;
    uint32_t nanm = 0;
    if (nanc & 0x00000080u) nanm |= 0x00007fffu;
    if (nanc & 0x00008000u) nanm |= 0x7fff0000u;
    return *reinterpret_cast<const uint32_t*>(&f) | nanm;
}

// two E2M1 codes (one byte, the low nibble the lower half) as an f16 pair, exactly: a code's bits 3..0 land on an f16's
// sign (bit 15) and its bits 11..9, which is the value times 2^14 (the subnormal code 0.5 included), and a multiply by
// 2^14 (0x7400 a half, exact: the codes are 0 and +-0.5 .. +-6) yields the value.
__device__ __forceinline__ uint32_t e2m1x2_f16x2(uint32_t b) {
    const uint32_t t = (b & 0x0fu) | ((b >> 4) << 16);   // the codes' nibbles at bits 0..3 and 16..19
    const uint32_t bits = ((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9);
    const __half2 f = __hmul2(*reinterpret_cast<const __half2*>(&bits), __half2_raw{0x7400u, 0x7400u});
    return *reinterpret_cast<const uint32_t*>(&f);
}

// The four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j] (the
// conversions read the bytes in place, no shifts)
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if BASALT_E2M1_CVT_HW
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
#else
#pragma unroll
    for (int j = 0; j < 4; ++j) d[j] = e2m1x2_f16x2((w >> (8 * j)) & 0xffu);
#endif
}

// the two halves of a word as two f16 pairs of E4M3 codes, exactly (read in place)
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi) : "r"(w));
#else
    lo = e4m3x2_f16x2(w & 0xffffu);
    hi = e4m3x2_f16x2(w >> 16);
#endif
}

// The two E4M3 scale bytes of one raw NVFP4 block (db = the 16-bit pair, low byte = group 2b) as the FP16 pair
// {s_2b, s_2b + 1}. E4M3 -> FP16 is exact, subnormals included.
__device__ __forceinline__ __half2 nv4_scale_pair(uint32_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) db, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);   // the codes convert to their true E2M1 values: the scale stays raw
#else
    const uint32_t h = e4m3x2_f16x2(db & 0xffffu);   // the same pair in registers (no conversion instruction)
    return *reinterpret_cast<const __half2*>(&h);
#endif
}

}  // namespace basalt::kernels
