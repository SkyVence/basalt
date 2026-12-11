# The sm_86 port (Ampere, RTX 3070)

This branch builds Basalt for a card of compute capability 8.6 (Ampere: RTX 30-series) and runs Qwen4-35B-A3B with the
community STQ packs. Upstream builds for Blackwell only (sm_120 / sm_121); nothing here changes the Blackwell path, the
alternative code is behind `#if BASALT_CUDA_CC < 90` or `#if __CUDA_ARCH__ < 890`.

## Building

The host needs no CUDA toolkit: build inside an NVIDIA CUDA 13 devel container that has cmake and ninja, with the source
tree mounted. Ampere needs CUDA 13's software conversions (below sm_89 there are no FP8/FP4 convert instructions).

```sh
podman build -t basalt-build:sm86 - <<'EOF'
FROM docker.io/nvidia/cuda:13.0.1-devel-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build git ccache
EOF
podman run --rm -it --device nvidia.com/gpu=all --security-opt=label=disable \
  -v "$PWD:/src" -v "$HOME/llm/ccache:/ccache" -w /src basalt-build:sm86 \
  bash -lc 'cmake -S . -B build-sm86 -G Ninja -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=86 \
            -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache && ninja -C build-sm86'
```

`cmake/target_arch.cmake` accepts `86` and `89` next to `120`/`121`; the `a` (architecture-specific) target suffix is
only used from sm_90 on, so the FP4 / block-scaled targets are compiled as `86-real` and their Ampere code is the
fallback in each file.

## What Ampere has and has not

| Blackwell | Ampere replacement |
| --- | --- |
| FP4 / FP8 tensor-core MMA, block scaling (`.kind::mxf4nvf4`) | FP16/BF16 MMA (`m16n8k16`), INT8 MMA (`m16n8k32`), or FP32 FMA; E4M3 decodes with CUDA's software conversion |
| TMA (`cp.async.bulk.tensor`, `CUtensorMap`) | `cp.async` (sm_80) or plain vector loads; double buffering with `__syncthreads` |
| `mbarrier` tx-count pipelines | `cp.async` groups + `__syncthreads` |
| Thread-block clusters / DSMEM | global memory, or one block |
| `stmatrix`, `griddepcontrol`, `setmaxnreg` | `st.shared`/`ldmatrix`, no-op (PDL already compiles out below sm_90), `__launch_bounds__` |

`cuda_fp8.h` / `cuda_fp4.h` conversions (`__nv_cvt_fp8_to_halfraw`, `__nv_cvt_fp8x2_to_halfraw2`,
`__nv_cvt_fp4x2_to_halfraw2`) do compile for sm_86: the headers carry the bit-level implementation for architectures
without the instructions.

## The Qwen4-35B-A3B STQ path on Ampere

The 8 GB pack (`Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt`) keeps the published pack's dense int8 rows, int8 head, FP8
hyper-connections, IQ4_NL n-gram table, MTP drafter, DFlash 2 drafter and vision tower; only the routed experts are
STQ/EXL3 trellis. Its cards, in order of use:

- **decode**: the EXL3 grouped kernels (`exl3_kernels.cu`, ExLlamaV3's trellis decode with `m16n8k16` FP16 MMA) already
  run on Ampere; the int8 dense GEMV/GEMM (`native_mmvq*`, `q8_mma`) and the router/sampler/GDN kernels are Ampere code.
- **prefill**: int8 dense (`i8_gemm`, with its own `cp.async` + `ldmatrix` path below sm_90), the hyper-connection FP8
  rows, the PLE n-gram rows, and the MTP drafter.
- **not used by this pack**: the NVFP4/MXFP8 expert tiles, which the engine itself only selects on compute capability
  12.0+ (`peer_experts.cpp`'s `tile_layer`, `verify.hpp`'s `tile_type`).

### Fallbacks on this branch

- `src/models/qwen4exp/prefill/kernels_body.inc`: the hyper-connection up-mix (E4M3 × E4M3 MMA) runs on the BF16 MMA
  below sm_89: `gr_silu`'s BF16 rows and the FP8 weight rows decoded to BF16 once per call with the row scale folded in
  (`f8_rows_bf16_kernel`), then the existing `gr_up_mix` BF16 kernel.
- `src/kernels/cuda/fp8_gemm.cu`: the row-scaled E4M3 down projection (NInfer's TMA GEMM) becomes a warp-per-row FP32
  dot with the row scales in the epilogue.
- `src/models/qwen4exp/kernels/dec_moe_peer_t_m{0,1}.cu`: the peer tier's FP4 tensor-core "tile" experts report "no
  tile" below sm_90; the peer tier keeps its q8_1 rows. The engine never asks for them on Ampere.
- `src/prefill/mmq/mmq_common.cuh`: the MMQ kernels' floor drops from 8.9 to 8.6 (they only need `dp4a`).
- `cmake/target_arch.cmake`: 8.6 and 8.9 accepted; no `a` suffix below sm_90.

## Running

```sh
bin/basalt serve /models/Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt --kv int8 --max-context 32768 \
  --drafter mtp --ple-io direct
```

`--kv nvfp4` is Blackwell tensor-core code; on Ampere use `--kv int8` (the pack's recommended format anyway). The
experts that do not fit in 8 GB stay in host RAM and are read over PCIe.

## Status

Build: `ninja -C build-sm86` is green for `-DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=86` (CUDA 13.5.1,
GCC 13.3), and `bin/basalt` loads the 8 GB STQ pack on an RTX 3070 and answers coherently.

Measured on this machine (Ryzen 7 9800X3D, 32 GB DDR5-6000, RTX 3070 at 220 W, desktop using ~2.4 GiB VRAM so ~4.3 GiB
free at start), pack `Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt`, `--kv int8 --ple-io direct --drafter mtp
--vram-reserve-mib 1024`, `basalt-bench --seed 1 -r 2`:

| test | tok/s | accept % | draft len |
| --- | ---: | ---: | ---: |
| pp16384 | 431 ± 6 | - | - |
| tg conv | 62 ± 2 | 72.9 | 1.83 |
| tg struct | 74 ± 1 | 79.0 | 2.79 |
| tg prose | 62 ± 1 | 63.1 | 1.05 |

VRAM while running: 6.7 GiB used of 8.0 (1.1 GiB free above the reserve). The engine keeps 9.4 GiB of experts
page-locked in host RAM and ~990 expert blobs (0.9 GiB) in the card's cache, swapping the hottest; this machine's PCIe
4.0 x16 link probes at 26.9 GB/s, so decode is mostly the CPU/RAM expert tier (a 60% CPU share in prompt reads).

Generate, same pack, `--max-context 2048 --spec 2`:

```
prompt  : 760 6511 314 9338 369              ("The capital of France is")
output  : 11751 13 561 6511 314 9564 369 ... (" Paris. The capital of Germany is Berlin. The capital of Italy is Rome. ...")
decode 36.4 tok/s, prefill 17.3 tok/s (4 tokens)
```

`--kv nvfp4` is the Blackwell tensor-core KV format; on Ampere use `--kv int8` (the pack's recommended format anyway).

## What is still Blackwell-only on this branch

- The NVFP4 / MXFP8 expert tiles and their TMA pipelines: the engine never selects them below sm_90
  (`peer_experts.cpp`, `verify.hpp`'s `tile_type`), and `moe_fp4` / `moe_mxfp8` refuse with a message.
- The fused hyper-connection read (`hc_fused`) and the fused mid chain: below sm_90 they fall back to the unfused
  paths, which the engine logs as `mid_chain: device not covered ... the unfused kernels run`.
- `fp8_a8_gemm_test`'s direct tile schedule: on sm_86 it is compared in values (its epilogue stages through BF16), not
  bits.  `dense_tc_parity` skips itself on Ampere ("needs thread-block clusters") while the engine's int8-row dense
  path (`dense_sk`) is used by the packs and runs.

Numbers are one machine's; the Blackwell tiles are faster than these fallbacks by design.
