// tests/kernels/sm86_fp4_cvt_test.cu - the register E2M1 / E4M3 -> f16 conversions (fp4_cvt.cuh, expert_tile.cuh) over
// every input against an exact host decode: e4m3x2_f16x2 and nv4_scale_pair on all 65,536 code pairs, ue4m3_f16x2 on
// all 256 scale bytes, e2m1x2_f16x2 on all 256 code pairs.
//
//     sm86_fp4_cvt_test
//
// On a card without the conversion instructions these are the register sequences; elsewhere the instructions. Either
// way the bits must be the exact values (a NaN code: any NaN; NVFP4's scale: the magnitude, 0x7F as 0).
#include "kernels/cuda/expert_tile.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace bk = basalt::kernels;

__global__ void cvt_kernel(uint32_t* e4m3, uint32_t* nv4, uint32_t* ue4m3, uint32_t* e2m1) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= 65536u) return;
    e4m3[v] = bk::e4m3x2_f16x2(v);
    const __half2 s = bk::nv4_scale_pair(v);
    nv4[v] = *reinterpret_cast<const uint32_t*>(&s);
    if (v < 256u) {
        ue4m3[v] = bk::xt::ue4m3_f16x2(v);
        e2m1[v] = bk::e2m1x2_f16x2(v);
    }
}

// an E4M3 code's value (NaN for magnitude 0x7F)
double e4m3_value(uint32_t c) {
    const uint32_t m = c & 0x7fu;
    if (m == 0x7fu) return NAN;
    const int e = (int) (m >> 3), f = (int) (m & 7u);
    const double mag = e == 0 ? std::ldexp((double) f, -9) : std::ldexp(1.0 + f / 8.0, e - 7);
    return (c & 0x80u) ? -mag : mag;
}

double e2m1_value(uint32_t c) {
    static const double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8u) ? -kMag[c & 7u] : kMag[c & 7u];
}

// the f16 bits of an exactly representable value (every E4M3 / E2M1 value is), -0 kept
uint16_t f16_bits(double v) {
    const __half h = __double2half(v);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

bool f16_is_nan(uint16_t b) { return (b & 0x7c00u) == 0x7c00u && (b & 0x03ffu) != 0; }

int fails = 0;
void expect_half(const char* what, uint32_t in, int half, uint16_t got, double want) {
    const bool ok = std::isnan(want) ? f16_is_nan(got) : got == f16_bits(want);
    if (!ok && ++fails <= 16)
        std::printf("  %s(0x%04x) half %d: got 0x%04x, want %g (0x%04x)\n", what, in, half, got, want,
                    std::isnan(want) ? 0x7fffu : f16_bits(want));
}

}  // namespace

int main() {
    uint32_t *d_e4m3 = nullptr, *d_nv4 = nullptr, *d_ue = nullptr, *d_e2m1 = nullptr;
    if (cudaMalloc(&d_e4m3, 65536 * 4) != cudaSuccess || cudaMalloc(&d_nv4, 65536 * 4) != cudaSuccess ||
        cudaMalloc(&d_ue, 256 * 4) != cudaSuccess || cudaMalloc(&d_e2m1, 256 * 4) != cudaSuccess) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    cvt_kernel<<<256, 256>>>(d_e4m3, d_nv4, d_ue, d_e2m1);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAIL: kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::vector<uint32_t> e4m3(65536), nv4(65536), ue(256), e2m1(256);
    cudaMemcpy(e4m3.data(), d_e4m3, 65536 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(nv4.data(), d_nv4, 65536 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ue.data(), d_ue, 256 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(e2m1.data(), d_e2m1, 256 * 4, cudaMemcpyDeviceToHost);

    for (uint32_t v = 0; v < 65536u; ++v) {
        const double lo = e4m3_value(v & 0xffu), hi = e4m3_value(v >> 8);
        expect_half("e4m3x2_f16x2", v, 0, (uint16_t) e4m3[v], lo);
        expect_half("e4m3x2_f16x2", v, 1, (uint16_t) (e4m3[v] >> 16), hi);
        expect_half("nv4_scale_pair", v, 0, (uint16_t) nv4[v], lo);
        expect_half("nv4_scale_pair", v, 1, (uint16_t) (nv4[v] >> 16), hi);
    }
    for (uint32_t v = 0; v < 256u; ++v) {
        const uint32_t m = v & 0x7fu;
        const double s = m == 0x7fu ? 0.0 : e4m3_value(m);   // the magnitude; 0x7F as 0
        expect_half("ue4m3_f16x2", v, 0, (uint16_t) ue[v], s);
        expect_half("ue4m3_f16x2", v, 1, (uint16_t) (ue[v] >> 16), s);
        expect_half("e2m1x2_f16x2", v, 0, (uint16_t) e2m1[v], e2m1_value(v & 0xfu));
        expect_half("e2m1x2_f16x2", v, 1, (uint16_t) (e2m1[v] >> 16), e2m1_value(v >> 4));
    }
    cudaFree(d_e4m3);
    cudaFree(d_nv4);
    cudaFree(d_ue);
    cudaFree(d_e2m1);
    std::printf(fails ? "FAILED (%d)\n" : "PASS: every E4M3 pair, NVFP4 scale pair, UE4M3 byte and E2M1 pair exact\n", fails);
    return fails ? 1 : 0;
}
