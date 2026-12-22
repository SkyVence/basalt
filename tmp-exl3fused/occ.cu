#include "../src/kernels/cuda/exl3_fused_gemm.cu"
#include <cstdio>
int main() {
    int n = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, (const void*) basalt::kernels::exl3_fused_kernel, 256, 33792);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, basalt::kernels::exl3_fused_kernel);
    std::printf("blocks/SM %d, regs %d, local %d, smem %zu\n", n, fa.numRegs, (int) fa.localSizeBytes,
                (size_t) fa.sharedSizeBytes);
    return 0;
}
