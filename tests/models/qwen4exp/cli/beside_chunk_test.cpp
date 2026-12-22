// tests/models/qwen4exp/cli/beside_chunk_test.cpp - valid --beside-chunk-tokens sizes (CPU only).
#include "models/qwen4exp/cli/beside_chunk.hpp"

#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using basalt::models::qwen4exp::cli::beside_chunk_error;
    check(beside_chunk_error(2048, false) == nullptr && beside_chunk_error(8192, false) == nullptr &&
          beside_chunk_error(65536, false) == nullptr && beside_chunk_error(2304, false) == nullptr,
          "multiples of 256 from 2048 to 65536 are accepted on one card");
    check(beside_chunk_error(1024, false) != nullptr && beside_chunk_error(1792, false) != nullptr,
          "a chunk below 2048 is refused");
    check(beside_chunk_error(3000, false) != nullptr, "a chunk off the 256-token grid is refused");
    check(beside_chunk_error(65792, false) != nullptr, "a chunk above 65536 is refused");
    check(beside_chunk_error(4096, true) == nullptr && beside_chunk_error(8192, true) == nullptr,
          "4096 and up are accepted with a peer card");
    check(beside_chunk_error(2048, true) != nullptr && beside_chunk_error(2304, true) != nullptr,
          "a chunk below 4096 is refused with a peer card");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
