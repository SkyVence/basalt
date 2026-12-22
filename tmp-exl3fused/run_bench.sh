#!/bin/sh
# builds and runs tmp-exl3fused/bench_fused.cu against build-opt-exl3fused
set -e
B=/src/build-opt-exl3fused
CU=/usr/local/cuda-13.5/targets/x86_64-linux
cd /src/tmp-exl3fused
nvcc -O3 -std=c++20 -arch=sm_86 -DBASALT_CUDA_CC=86 -DBASALT_NVTX=1 -I/src/include -c bench_fused.cu -o bench_fused.o
if [ -n "$DBG" ]; then nvcc -O3 -std=c++20 -arch=sm_86 -DBASALT_CUDA_CC=86 -DBASALT_NVTX=1 -I/src/include -c dbg.cu -o dbg.o; fi
g++ -O2 -o bench_fused bench_fused.o \
  -Wl,--start-group \
  $B/libmodel_qwen4exp_kernels.a $B/libmodel_qwen4exp_prefill.a $B/libmodel_qwen4exp_engine.a \
  $B/libmodel_qwen4exp_hc_fp8_mix.a $B/libfp8_tma.a $B/libprefill_i8.a $B/libmodel_qwen4exp_prompt_attn.a \
  $B/libmodel_qwen4exp_peer_tiles.a $B/libmodel.a $B/libtiers.a $B/libkernels_cpu.a $B/libwindow_gemm.a \
  $B/libprefill_mxfp8.a $B/libpeer_share.a $B/libkernels.a $B/libkernels_tile.a $B/libprefill_q8.a \
  $B/libmodel_qwen4exp_moe_fused.a $B/libprefill_fp4.a $B/libmmq.a $B/libcore.a $B/libmodel_file.a \
  $B/libplatform.a $B/libggml_quants.a \
  $CU/lib/libcublas.so $CU/lib/libcublasLt.so $CU/lib/libcudart.so \
  -Wl,--end-group \
  $CU/lib/libcudadevrt.a $CU/lib/libcudart_static.a -ldl -lrt -lpthread
./bench_fused "$@"
