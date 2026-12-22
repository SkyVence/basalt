moedecode's scratch microbenchmark (not built by cmake; nothing here is installed).

mb_exl3.cu: the decode PAIR1 rows kernel at this pack's shapes (2048x1280 gate+up, 640x2048 down, 6 groups a launch,
4 rows an entry, STQ_P1_N54/N56 descs).  It #includes src/kernels/cuda/exl3_kernels.cu, so it measures the engine's own
kernel, and it carries HEAD's kernel verbatim as old_pair_rows_dev_kernel, so the A/B runs in one process and the two
outputs are compared bit for bit.

Build (in the container, from /src):
  nvcc -std=c++20 -O3 --expt-relaxed-constexpr --forward-unknown-to-host-compiler -DBASALT_CUDA_CC=86 \
    -I/src/include -I/src/src --generate-code=arch=compute_86,code=[compute_86,sm_86] -Wno-deprecated-gpu-targets \
    -o tmp-moedecode/mb_exl3 tmp-moedecode/mb_exl3.cu -L/src/build-opt-moedecode -lcore -lcudart
Run:
  ./tmp-moedecode/mb_exl3 60
