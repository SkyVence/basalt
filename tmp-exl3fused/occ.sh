set -e
CU=/usr/local/cuda-13.5/targets/x86_64-linux
cd /src/tmp-exl3fused
nvcc -O3 -std=c++20 -arch=sm_86 -DBASALT_CUDA_CC=86 -I/src/include -c occ.cu -o occ.o
g++ -O2 -o occ occ.o $CU/lib/libcudart.so $CU/lib/libcudadevrt.a $CU/lib/libcudart_static.a -ldl -lrt -lpthread
./occ
