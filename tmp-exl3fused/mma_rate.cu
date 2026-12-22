#include <cstdint>
// tmp-exl3fused/mma_rate.cu - the mma structure of the fused kernel without the decode or the A transform:
// 64 tokens x 128 outputs x K, 8 warps, one 16-output band each, 2 blocks an SM.  The card's practical rate for this
// kernel shape, to tell whether time goes to the mma or to the trellis work.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s\n", cudaGetErrorString(e_)); return 1; } } while (0)

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

constexpr int kAPad = 136;
__global__ void __launch_bounds__(256, 2) mma_only(const __half* sm0, float* out, int K, int blocks) {
    extern __shared__ __align__(16) __half sm[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __half* as = sm;
    for (int i = threadIdx.x; i < 64 * kAPad; i += 256) as[i] = __ushort_as_half((unsigned short) (i & 1023));
    __syncthreads();
    uint32_t frag[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
    float acc[8][4] = {};
    for (int ks = 0; ks < K / 128; ++ks) {
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const __half* const ar0 = as + (size_t) (lane >> 2) * kAPad + sub * 16;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const __half* const ar = ar0 + g * 8 * kAPad;
                const uint32_t b0 = *(const uint32_t*) (ar + 2 * (lane & 3));
                const uint32_t b1 = *(const uint32_t*) (ar + 2 * (lane & 3) + 8);
                mma16816(acc[g], frag, b0, b1);
            }
        }
    }
    float s = 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) s += acc[g][0] + acc[g][1] + acc[g][2] + acc[g][3];
    if (s == 12345.678f) out[blockIdx.x] = s;
}

int main() {
    __half* sm0 = nullptr;
    float* out = nullptr;
    CK(cudaMalloc(&sm0, 2048 * 2));
    CK(cudaMalloc(&out, 4096 * 4));
    CK(cudaMemset(sm0, 0, 2048 * 2));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const int blocks = 4096, K = 2048;
    const size_t smem = 64 * kAPad * 2;
    CK(cudaFuncSetAttribute(mma_only, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
    for (int i = 0; i < 3; ++i) mma_only<<<blocks, 256, smem>>>(sm0, out, K, blocks);
    CK(cudaDeviceSynchronize());
    float ms = 0;
    CK(cudaEventRecord(e0));
    for (int i = 0; i < 20; ++i) mma_only<<<blocks, 256, smem>>>(sm0, out, K, blocks);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    CK(cudaEventElapsedTime(&ms, e0, e1));
    const double macs = (double) blocks * 64 * 128 * K;
    std::printf("mma only: %.2f ms per %d blocks -> %.1f TFLOP/s (%.2f T MACs/s)\n", ms / 20, blocks,
                2 * macs * 20 / ms / 1e9, macs * 20 / ms / 1e12);
    // the fused path's real grid: 12288 blocks a layer
    const double layer_macs = (double) 256 * (2.0 * 128 * 2 * 512 * 2048 + 2.0 * 128 * 2048 * 512) / 2;
    std::printf("  if a layer were this kernel at 12288 blocks of 16.8M MACs: %.2f ms\n",
                (ms / 20) * 12288 / blocks);
    (void) layer_macs;
    return 0;
}
