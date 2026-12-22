set -e
CU=/usr/local/cuda-13.5/targets/x86_64-linux
cd /src/tmp-exl3fused
nvcc -O3 -std=c++20 -arch=sm_86 -c mma_rate.cu -o mma_rate.o
g++ -O2 -o mma_rate mma_rate.o $CU/lib/libcudart.so $CU/lib/libcudadevrt.a $CU/lib/libcudart_static.a -ldl -lrt -lpthread
./mma_rate
