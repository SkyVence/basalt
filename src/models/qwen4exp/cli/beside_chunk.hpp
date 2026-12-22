// src/models/qwen4exp/cli/beside_chunk.hpp - the safe sizes of --beside-chunk-tokens.
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::cli {

/// The prompt path's chunk grid: a full chunk on it keeps one layout size, not one rounded up to the next 256.
inline constexpr int kBesideChunkStep = 256;
/// Below this a prompt chunk takes the routed-only expert path (Prefill::kStreamAllMinDefault).
inline constexpr int kBesideChunkMin = 2048;
/// The largest prompt chunk (--prefill auto's ceiling and prefill_alone_rows).
inline constexpr int kBesideChunkMax = 65536;
/// The beside-loan floor (Engine::kBesideChunkFloor) and the default chunk with a peer card.
inline constexpr int kBesideChunkPeerMin = 4096;

/// The refusal of a --beside-chunk-tokens value, or null when it is safe.
inline const char* beside_chunk_error(int tokens, bool peer) {
    if (tokens < kBesideChunkMin || tokens > kBesideChunkMax || tokens % kBesideChunkStep != 0)
        return "--beside-chunk-tokens must be a multiple of 256 from 2048 to 65536";
    if (peer && tokens < kBesideChunkPeerMin)
        return "--beside-chunk-tokens must be at least 4096 with a peer card";
    return nullptr;
}

}  // namespace basalt::models::qwen4exp::cli
