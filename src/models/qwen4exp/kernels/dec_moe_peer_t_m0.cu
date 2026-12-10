// src/models/qwen4exp/kernels/dec_moe_peer_t_m0.cu - the peer window kernel on the tensor-core experts, Q2 = false, MIX = false (see dec_moe_peer.hpp).
#include "dec_moe_peer.hpp"

#if !defined(BASALT_CUDA_CC) || BASALT_CUDA_CC >= 90
#include "dec_moe_prelude.cuh"
#include "dec_moe_tile.cuh"
#include "dec_moe_peer.cuh"

namespace basalt::kernels {
const void* dm_peer_fn_t_m0() { return (const void*) dm_peer_kernel<false, false, true>; }
int dm_peer_tile_smem() { return kDmTileSmem; }
}  // namespace basalt::kernels
#else
// The tile experts are built on Blackwell's FP4 tensor cores (expert_tile.cuh's sm_120a converts and block-scaled
// MMA), and peer_experts.cpp routes a layer to them only on compute capability 12.0+.  Below that the peer tier keeps
// its q8_1 rows (dm_peer_fn_q0_*), so these two entry points only have to say "no tile here": the null kernel fails
// cudaFuncGetAttributes and a zero shared-memory size fails the occupancy query, and neither is ever reached.
namespace basalt::kernels {
const void* dm_peer_fn_t_m0() { return nullptr; }
int dm_peer_tile_smem() { return 0; }
}  // namespace basalt::kernels
#endif
