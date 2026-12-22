set -e
B=/src/build-opt-exl3fused
CU=/usr/local/cuda-13.5/targets/x86_64-linux
cd /src/tmp-exl3fused
nvcc -O3 -std=c++20 -arch=sm_86 -DBASALT_CUDA_CC=86 -I/src/include -c dbg.cu -o dbg.o
g++ -O2 -o dbg dbg.o -Wl,--start-group $B/libkernels_cpu.a $B/libkernels.a $B/libcore.a $B/libplatform.a $B/libggml_quants.a $B/libmodel_file.a $CU/lib/libcudart.so -Wl,--end-group $CU/lib/libcudadevrt.a $CU/lib/libcudart_static.a -ldl -lrt -lpthread
./dbg
