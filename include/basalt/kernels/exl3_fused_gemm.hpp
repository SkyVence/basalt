// include/basalt/kernels/exl3_fused_gemm.hpp - the prompt path's routed experts on PAIR1 (STQ trellis) weights with no
// dequantized copy between the trellis decoder and the GEMM.
//
// The dequantizer (exl3_dequant_gu_f16 / _down_f16) turns each expert's 2.5 bpw trellis into the original basis as fp16
// and writes it out (6.3 MiB an expert), and the cuBLAS product then reads it back: the decoder's two Hadamard passes
// over every weight tile cost more ALU than the GEMM itself, and the round trip costs the bandwidth.  A GLM can instead
// multiply in the trellis' own basis, as ExLlamaV3's EXL3 GEMM does: the two 128-point Hadamards move to the token's
// activations (once per matrix pass) and the block's 128 outputs (once per tile), where they are a fraction of the
// values, and the trellis tiles decode straight into the mma B fragments.
//
// y = x W^T with W = 128 * diag(svh) H_n inner H_n diag(suh) (the basis the dequantizer writes, see
// exl3_kernels.hpp): A = H_n (suh x), z = inner^T A, y = 128 svh H_n z.  The kernel's butterflies are unnormalised, so
// A = F(suh x) / 128 and y = svh F(z); nothing downstream transforms an activation.
//
// fp16 mma m16n8k16, fp32 accumulate.  The weights are the A operand (16 outputs x 16 inputs, the decoded pairs), the
// activations the B operand (16 inputs x 8 tokens), so a lane's four codewords are exactly the four registers of the A
// fragment.  A token's result depends on nothing but its own row and the K order (never on how many tokens share the
// call or the launch: #132).
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// One expert of a fused PAIR1 launch: its blob, the chunk rows it owns, and its PAIR1 rate and codebook row.  The
/// offsets are the blob's own (they follow the rate through exl3_expert_layout), so experts of different rates share a
/// launch.
struct Exl3FusedExpert {
    const void* blob = nullptr;
    int rows = 0;          ///< token rows it owns
    int row0 = 0;          ///< its first row of the chunk's activations and outputs
    int gu_n = 0;          ///< the PAIR1 rate of gate and up (24..64, even)
    int d_n = 0;           ///< the PAIR1 rate of down
    uint32_t gu_mult = 0, gu_mask0 = 0, gu_mask1 = 0;   ///< the pair codebook row, mask1 already rotated (rot 19 folded)
    uint32_t d_mult = 0, d_mask0 = 0, d_mask1 = 0;
    uint32_t up_off = 0, down_off = 0, vec_off = 0;     ///< byte offsets inside the blob
};

/// The largest group one launch takes (a block's expert is found by scanning the list).
inline constexpr int kExl3FusedGroup = 16;

/// True when this kernel takes the layer: PAIR1 gate and up and down, both widths whole 128-value blocks.
bool exl3_fused_fits(const void* blob, const Exl3FusedExpert* ex, int n, int n_embd, int n_ff) noexcept;

/// GU[row0 + t][2 r + m] = (x W_m^T)[r], fp32, gate interleaved with up (row 2 r = gate's r, 2 r + 1 = up's), for each
/// expert's rows: x is the chunk's FP16 rows (n_embd wide).  One launch covers up to kExl3FusedGroup experts.
void exl3_fused_gu(const Exl3FusedExpert* ex, int n, const uint16_t* x, float* gu, int n_embd, int n_ff,
                   void* stream);

/// Dm[row0 + t][r] = (h W_down^T)[r], fp32, h the chunk's FP16 SwiGLU rows (n_ff wide).
void exl3_fused_down(const Exl3FusedExpert* ex, int n, const uint16_t* h, float* dm, int n_embd, int n_ff, void* stream);

/// Hh[row0 + t][c] = fp16(silu(GU[row0 + t][2 c]) * GU[row0 + t][2 c + 1]) for every expert's rows, one launch: the same
/// values swiglu_interleaved writes (hf_sat), over a whole group.
void exl3_fused_swiglu(const Exl3FusedExpert* ex, int n, const float* gu, uint16_t* hh, int n_ff, void* stream);

}  // namespace basalt::kernels
