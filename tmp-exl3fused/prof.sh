B=/src/build-opt-exl3fused
CU=/usr/local/cuda-13.5/targets/x86_64-linux
cd /src/tmp-exl3fused
ncu --target-processes all --kernel-name regex:exl3_fused_kernel --launch-count 4 --set full --section SpeedOfLight --section Occupancy --section WarpStateStats --section InstructionStats ./bench_fused 2>&1 | tail -80
