# The sm_86 port (Ampere, RTX 3070)

This branch builds Basalt for a card of compute capability 8.6 (Ampere: RTX 30-series) and runs Qwen4-35B-A3B with the
community STQ packs; the other models build too (see below). Upstream builds for Blackwell only (sm_120 / sm_121); nothing here changes the Blackwell path, the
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
- `src/prefill/mmq/mmq_common.cuh`: the MMQ kernels' floor drops from 8.9 (they only need `dp4a`); upstream's Ampere peer support
  (merged in) lowers it further, to 8.0.
- `cmake/target_arch.cmake`: 8.6 and 8.9 accepted; no `a` suffix below sm_90.

## Running

```sh
bin/basalt serve /models/Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt --kv int8 --max-context 32768 \
  --drafter dflash2 --ple-io direct --vram-reserve-mib 300
```

- `--kv int8`: `--kv nvfp4` is Blackwell tensor-core code. int8 is the pack's recommended format anyway.
- `--vram-reserve-mib 300`: the default reserve leaves VRAM unused that the expert cache can take on an 8 GB card. 1024 to
  300 gave +10% decode and +25% prefill. 128 measures the same but turns off the deferred checkpoint buffer.
- `--drafter dflash2` (the pack's default on one card) is faster than `--drafter mtp` on this build: see the table below.
  MTP uses about 0.5 GiB less VRAM.
- `--vision dynamic` works: the image encoder waits in pinned RAM (864 MiB) and borrows expert-cache slots only while it
  reads an image. A 1280x800 image (1,000 tokens) encodes in 0.3 s; decode right after it is back to normal.
- Every MiB of VRAM other programs hold comes out of the expert cache. A headless boot (no desktop, ~17 MiB used at idle)
  measured +20% decode over a KDE session holding ~2.3 GiB.
- The experts that do not fit in VRAM stay in page-locked host RAM (9.8 GiB for this pack). If RAM is short at start the
  engine reads the rest from the SSD ("experts on SSD" in the start line), which is much slower: leave ~12 GiB free.

## Optimizations on this branch

The first working port (`70f23ce`) ran the published fallbacks. These commits make the Ampere paths fast:

| Commit | Change | Effect on this machine |
| --- | --- | --- |
| `e1d8f2e` | `fp8_gemm`: the row-scaled E4M3 projection on an sm_86 tensor-core tile instead of a warp-per-row FP32 dot | part of the prefill gain below |
| `aa41411` | prefill: pin the routed experts' cublasLt algorithm at 128 rows | prefill ~600 to ~3,200 tok/s at 16K (with `e1d8f2e`) |
| `171823a` | `hc86_down/up/inject` (hyper-connection decode) read each matrix once per window; `exl3_pair_rows_v8` drops its L2 prefetch below sm_90 | decode +23% |
| `304cfe6` | the adaptive expert tier's swap round is issued at the end of the previous window, not at the start of the next | decode +2% |

Tried and rejected (no commit): CPU expert-pool changes (pinning, burst sizes; within noise end to end), a fused EXL3
prefill GEMM (faster alone, -15% end to end).

## Measured

Ryzen 7 9800X3D (8 cores, AVX-512), 32 GB DDR5-6000, RTX 3070 8 GB at 220 W, PCIe 4.0 x16 (26.9 GB/s), Linux 7.3,
driver 620.73, CUDA 13.5. Pack `Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt`, `--kv int8 --ple-io direct --vram-reserve-mib 300
--max-context 32768`, `basalt-bench -p 16384 -t conv,struct,prose --seed 1 -r 2`, KDE session open (~1.5 GiB VRAM used by
other programs), engine at `304cfe6`:

| Drafter | pp16384 | tg conv | tg struct | tg prose |
| --- | ---: | ---: | ---: | ---: |
| none (`--spec 0`) | 3,447 | 79 | 81 | 82 |
| MTP (`--drafter mtp`) | 3,188 | 105 (acc 70%, len 1.5) | 139 (77%, 2.8) | 106 (62%, 1.1) |
| DFlash 2 (`--drafter dflash2`) | 3,503 | 124 (70%, 2.8) | **281** (94%, 6.8) | 108 (60%, 1.5) |

With MTP at `--max-context 70000`: pp65536 3,060 tok/s (prefill holds its rate to 64K).

The first port (`70f23ce`, `--vram-reserve-mib 1024`, same machine, MTP): pp16384 431, tg 62 / 74 / 62.

Against llama.cpp on the same machine (its own UD-IQ2_M GGUF, so not the same weights; tuned `-fa on -t 8`, best of a
decode-tuned and a prefill-tuned setup, the repository's own OpenAI-compatible harness): Basalt decodes about 1.5x and
reads prompts about 1.7x faster at 32K; at 256K context in a simulated coding-agent session (tool calls, real source
files) llama.cpp's decode falls from 60 to 23 tok/s while Basalt's stays above 130.

## The other models on Ampere

Every model builds for sm_86 (`-DBASALT_MODELS=all`). The cluster, TMA-prefetch and FP4-MMA code they use takes these
routes below sm_90; nothing on this list has run on an Ampere card yet, so each needs its parity test there first.

| Model | Blackwell code | Ampere route |
| --- | --- | --- |
| Inkling 2 | fused window attention (a 3-block cluster, int8 KV, up to 3 rows) | the unfused `decode_prepare` + `attention_decode` the other KV formats use (`inkling2_kv_int8_parity`) |
| Inkling 2 | expert and KV read-ahead (`cp.async.bulk.prefetch.L2`) | no-ops: each step's loads go to memory directly |
| DeepSeek-V4.1-Flash | indexer keys (one cluster per token, DSMEM reduction) | `index_key_one_kernel`: one block per token, same rows per warp and the same finish, so the same bits (`attn_index_parity`'s frozen hashes) |
| DeepSeek-V4.1-Flash | FP8-cache indexer scores and level-2 marks on the FP4 MMA (sm_100+) | the scalar scorer reading the packed FP4 rows (`idx_score_kernel<true>`) and the scalar level-2 marks (`attn_index_parity`, `prefill_index_parity`) |
| Qwen4 / Qwen3.8-Flash-Next, Inkling 2, Hy4-flash | NVFP4 expert prompt GEMMs (`moe_fp4`, block-scaled FP4 MMA) | MMQ on the same blobs: `fp4::supported()` is false below sm_90, so the layouts size MMQ buffers for whole chunks |

The register conversions (`fp4_cvt.cuh`'s `e4m3x2_f16x2` / `e2m1x2_f16x2`, used for NVFP4 scales and codes below sm_89
/ sm_100) are checked on every input by `sm86_fp4_cvt_test`.

The Qwen3.6 / Qwen3.8-27B (`qwen35`), ERNIE-5.5-Flash and GLM-5.3-Flash code needed no source change to build.

## What is still Blackwell-only on this branch

- The NVFP4 / MXFP8 expert tiles and their TMA pipelines: the engine never selects them below sm_90
  (`peer_experts.cpp`, `verify.hpp`'s `tile_type`), and `moe_fp4` / `moe_mxfp8` refuse with a message.
- MXFP8 expert packs (Inkling 2, Gemma 4, Qwen4's MXFP8 layers): `moe_mxfp8` has no Ampere path and MMQ no MXFP8 type,
  so their prompts stop with the refusal.
- Gemma 4's MoE prompt: it needs `moe_fp4` or `moe_mxfp8`; MMQ's SwiGLU has no GELU form.
- `fp4_dense` (the dense models' `--mlp-nvfp4` planes, Inkling 2's DFlash 2 drafter head): it refuses below sm_90.
- The fused hyper-connection read (`hc_fused`) and the fused mid chain: below sm_90 they fall back to the unfused
  paths, which the engine logs as `mid_chain: device not covered ... the unfused kernels run`.
- `fp8_a8_gemm_test`'s direct tile schedule: on sm_86 it is compared in values (its epilogue stages through BF16), not
  bits.  `dense_tc_parity` skips itself on Ampere ("needs thread-block clusters") while the engine's int8-row dense
  path (`dense_sk`) is used by the packs and runs.

## Other Ampere / Ada ports

| Fork | Base | What it has that this branch did not | Here |
| --- | --- | --- | --- |
| `giocom/basalt-3060X2` | 0.7.3, 2x RTX 3060 | NVFP4 / UE4M3 decode by `prmt` lookup instead of CUDA's software FP8 conversion (their claim: decode +6.5% on an NVFP4 pack) | taken for the scales (`nv4_scale_pair`, `ue4m3_f16x2` now use `e4m3x2_f16x2`); the E2M1 codes were already branch-free |
| | | INT8 tensor-core `dense_tc` on sm_80 (their claim: +5%) | already here: every `dense_tc` layout has its `cp.async` path |
| | | NVFP4 prompts on MMQ, Inkling attention guard | same idea, done with a runtime capability query |
| `KurrynDev13/Basalt-Ada` | sm_89 | FP16 `m16n8k16` W4A16 NVFP4 GEMMs for `moe_fp4` and `fp4_dense`, MXFP8 on the sm_89 E4M3 MMA | not taken: needs Ampere scale decode and a card to validate; the MXFP8 part is sm_89-only |
| `eluguzubusi403-byte/basalt-ampere` | 0.7.1 | exact NVFP4 MMA emulation on BF16, `moe_fp4` with `cp.async` rings | not taken: gated on `BASALT_CUDA_CC >= 900`, which no build defines, so it would also turn off the Blackwell paths |
| `ildargiv/basalt-3060-12gb`, `cicalooo/basalt-linux-ampere` | 0.6.2 | packaging of giocom's earlier port | nothing to take |
| `OlegVAkulov/basalt-mixed-gpu-inference` | 0.7.x | mixed-GPU peer patches (Inkling sm_86 peer, MMQ parity) | the Inkling peer guard is already here (`stream_hw_ok`) |

giocom's DeepSeek-V4.1-Flash port compiles `mma16864_mxfp4` to nothing below sm_100 while the host still launches the
tensor-core scorer, so an FP8 indexer cache scores garbage there; this branch routes it to the scalar scorer.

Numbers are one machine's; the Blackwell tiles are faster than these fallbacks by design.
