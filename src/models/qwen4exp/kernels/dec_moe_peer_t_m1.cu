// src/models/qwen4exp/kernels/dec_moe_peer_t_m1.cu - the peer window kernel on the tensor-core experts, Q2 = false, MIX = true (see dec_moe_peer.hpp).
#include "dec_moe_peer.hpp"

#if !defined(BASALT_CUDA_CC) || BASALT_CUDA_CC >= 90
#include "dec_moe_prelude.cuh"
#include "dec_moe_tile.cuh"
#include "dec_moe_peer.cuh"

namespace basalt::kernels {
const void* dm_peer_fn_t_m1() { return (const void*) dm_peer_kernel<false, true, true>; }
}  // namespace basalt::kernels
#else
// See dec_moe_peer_t_m0.cu: the tile experts need FP4 tensor cores, which Ampere has not, and the runtime routes to
// them only on compute capability 12.0+.
namespace basalt::kernels {
const void* dm_peer_fn_t_m1() { return nullptr; }
}  // namespace basalt::kernels
#endif
