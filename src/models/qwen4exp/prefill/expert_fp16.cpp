#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/exl3_fused_gemm.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

// gemm.cu: pin this thread's next FP16 product shapes at the width the routed experts run at, not a full window's
// (one algorithm per shape, so #132 still holds).  The experts' products are the only ones at these widths.
void gemm_expert_pin(bool on);
namespace {
struct ExpertPinScope {
    ExpertPinScope() { gemm_expert_pin(true); }
    ~ExpertPinScope() { gemm_expert_pin(false); }
};
}  // namespace

// The blob of the expert order[j] holds where the dequantizer can read it, or null when it must be streamed
const uint8_t* Prefill::Run::Chunk::Experts::Group::resident_blob(size_t j) {
    const int32_t e = order[j];
    const int32_t rs = m.host_res ? m.host_res[(size_t) l * m.g->n_expert + e] : -1;
    return rs >= 0 && m.cache ? m.cache->device_slot(rs) : (m.ring_peer ? m.ring_peer->slot_ptr(l, e) : nullptr);
}

// One expert into the fused PAIR1 group: its blob is held (and its ring slot) until the group's launches are enqueued.
// The group is flushed at kFpGroup experts, or by the caller when the next expert is not a PAIR1 one it can share.
bool Prefill::Run::Chunk::Experts::Group::fp_fuse(size_t j, const uint8_t* blob_dev, int slot) {
    const int32_t e = order[j];
    const auto& f = lay.fmt[(size_t) l];
    const int gt = lay.gu_type(l, e), dt = lay.d_type(l, e);
    // A block covers 64 token rows, so the fused kernel wants the experts of a wide chunk: a few-token prompt keeps
    // the dequantizer's products (a 1-row expert would otherwise pad a block's whole tile).
    const bool pair = T >= 2048 && m.cnt[(size_t) e] >= 32 && basalt::kernels::cpu::stq_pair_supported(gt) &&
                      basalt::kernels::cpu::stq_pair_supported(dt) && N % 128 == 0 && FF % 128 == 0;
    if (!pair) return false;
    if (fp_n == 0) {
        fp_gt = gt;
        fp_dt = dt;
    } else if (gt != fp_gt || dt != fp_dt) {
        if (!flush_fp16()) return false;
        fp_gt = gt;
        fp_dt = dt;
    }
    const auto L = basalt::kernels::exl3_expert_layout(gt, dt, f.n_embd, f.n_ff);
    const int gn = basalt::kernels::cpu::stq_pair_n(gt), dn = basalt::kernels::cpu::stq_pair_n(dt);
    basalt::kernels::Exl3FusedExpert& x = fp_ex[fp_n];
    x = basalt::kernels::Exl3FusedExpert{};
    x.blob = blob_dev;
    x.rows = (int) m.cnt[(size_t) e];
    x.row0 = (int) m.off[(size_t) e];
    x.gu_n = gn;
    x.d_n = dn;
    const auto& pg = basalt::kernels::cpu::stq_pair_row(gn);
    const auto& pd = basalt::kernels::cpu::stq_pair_row(dn);
    auto m1 = [](const basalt::kernels::cpu::StqPair& p) {
        return p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
    };
    x.gu_mult = pg.mult;
    x.gu_mask0 = pg.mask0;
    x.gu_mask1 = m1(pg);
    x.d_mult = pd.mult;
    x.d_mask0 = pd.mask0;
    x.d_mask1 = m1(pd);
    x.up_off = (uint32_t) L.up_off;
    x.down_off = (uint32_t) L.down_off;
    x.vec_off = (uint32_t) (L.bytes - basalt::kernels::cpu::exl3_vec_bytes(f.n_embd, f.n_ff));
    fp_slot[fp_n] = slot;
    ++fp_n;
    return fp_n < kFpGroup || flush_fp16();
}

// The group's gate and up (one launch), its SwiGLU rows (one) and its down (one): the current tree's dequantizer and
// per-expert cuBLAS products replaced.  Held ring slots are released once the launches are on the compute stream.
bool Prefill::Run::Chunk::Experts::Group::flush_fp16() {
    if (fp_n == 0) return true;
    basalt::kernels::exl3_fused_gu(fp_ex, fp_n, m.Xs, m.GU, (int) N, (int) FF, m.cs);
    basalt::kernels::exl3_fused_swiglu(fp_ex, fp_n, m.GU, m.Hh, (int) FF, m.cs);
    basalt::kernels::exl3_fused_down(fp_ex, fp_n, m.Hh, m.Dm, (int) N, (int) FF, m.cs);
    for (int i = 0; i < fp_n; ++i)
        if (fp_slot[i] >= 0) {
            cudaEventRecord(m.used[fp_slot[i]], m.cs);
            m.used_of[fp_slot[i]] = fp_slot[i];
        }
    if (stream_all) give_back(consumed);   // the held ring entries are read
    fp_n = 0;
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::compute_fp16(size_t j, const uint8_t* blob_dev, int slot) {
    const int32_t e = order[j];
    const int q = (int) (j % DQ);
    if (!use_mmq && lay.native) {
        // the fused PAIR1 path: the expert joins its group until it is full (or an expert of another form arrives)
        if (fp_fuse(j, blob_dev, slot)) return true;
        if (fp_n != 0) {
            if (!flush_fp16()) return false;
            if (fp_fuse(j, blob_dev, slot)) return true;
        }
    }
    if (m.dq_of[q] != (int) j) {
        // The ring buffer holds another expert: dequantize this one, and the resident experts after it whose ring
        // buffers are free, in one launch per matrix kind.  One expert's gate and up are 200 tiles, about one per SM,
        // so a launch covering four experts keeps the machine busy instead of running a wave and a tail.
        if (lay.native) {
            const auto& f = lay.fmt[(size_t) l];
            const int gt = lay.gu_type(l, e), dt = lay.d_type(l, e);
            if (basalt::kernels::cpu::exl3_supported(gt) || basalt::kernels::cpu::stq_pair_supported(gt)) {
                // EXL3 / STQ-PAIR1: both transforms and the scale vectors go into the fp16 weights, so the inputs stay
                // as they are. The trellis is turned into fp16 by the dequantizer on its own stream, so the GEMMs of
                // the batch before still reading their half of the ring run beside it instead of ahead of it.
                const auto L = basalt::kernels::exl3_expert_layout(gt, dt, f.n_embd, f.n_ff);
                if (!m.dq_live) {
                    if (cudaStreamCreateWithFlags(&m.dq_s, cudaStreamNonBlocking) != cudaSuccess) return false;
                    for (int i = 0; i < DQ; ++i)
                        if (cudaEventCreateWithFlags(&m.dq_done[i], cudaEventDisableTiming) != cudaSuccess ||
                            cudaEventCreateWithFlags(&m.dq_free[i], cudaEventDisableTiming) != cudaSuccess)
                            return false;
                    m.dq_live = true;
                }
                const void* bd[DQB] = {blob_dev};
                int run = 1;
                while (run < DQB && j + (size_t) run < order.size() && stage_of[j + run] < 0) {
                    const int32_t ne = order[j + (size_t) run];
                    if (lay.gu_type(l, ne) != gt || lay.d_type(l, ne) != dt) break;
                    const uint8_t* nb = resident_blob(j + (size_t) run);
                    if (nb == nullptr) break;
                    bd[run++] = nb;
                }
                uint16_t* gu[DQB];
                uint16_t* dn[DQB];
                for (int i = 0; i < run; ++i) {
                    const int qi = (int) ((j + (size_t) i) % DQ);
                    gu[i] = m.dq_gu[qi];
                    dn[i] = m.dq_d[qi];
                    cudaStreamWaitEvent(m.dq_s, m.dq_free[qi], 0);   // an unrecorded event is no wait
                }
                if (slot >= 0) cudaStreamWaitEvent(m.dq_s, m.copied[slot], 0);   // wait for the staged blob's H2D copy
                basalt::kernels::exl3_dequant_gu_f16_multi(L, bd, gu, run, m.dq_s);
                basalt::kernels::exl3_dequant_down_f16_multi(L, bd, dn, run, m.dq_s);
                for (int i = 0; i < run; ++i) {
                    const int qi = (int) ((j + (size_t) i) % DQ);
                    cudaEventRecord(m.dq_done[qi], m.dq_s);
                    m.dq_of[qi] = (int) (j + (size_t) i);
                }
                if (slot >= 0) { cudaEventRecord(m.used[slot], m.dq_s); m.used_of[slot] = slot; }
                slot = -1;   // the blob is released by the dequantizer's stream, above
            } else {
                // NVFP4: the tail's FP32 scales {s_gate, s_up, s_down} go into the fp16 weights
                const float* tail = f.tail ? (const float*) (blob_dev + f.bytes - f.tail) : nullptr;
                basalt::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                   m.dq_gu[q], m.cs, tail, f.up_type);
                basalt::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs,
                                                tail ? tail + 2 : nullptr);
            }
        } else {
            blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
        }
        m.dq_of[q] = (int) j;
    }
    if (slot >= 0) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
    if (m.dq_live) cudaStreamWaitEvent(m.cs, m.dq_done[q], 0);   // this slot's fp16 weights are made
    const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
    ExpertPinScope expert_pin;
    m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * 2 * FF, ne, 2 * FF, N);
    swiglu_interleaved(m.GU + o0 * 2 * FF, m.Hh + o0 * FF, ne, m.cs);
    m.gemm.f16(m.Hh + o0 * FF, m.dq_d[q], m.Dm + o0 * N, ne, N, FF);
    if (m.dq_live) cudaEventRecord(m.dq_free[q], m.cs);   // both of this slot's weights are read
    return true;
}

}  // namespace basalt::prefill
