// src/program/serve/live_settings.hpp - the SET command: the settings a running engine takes, read and checked as one.
#pragma once

#include <algorithm>
#include <charconv>
#include <optional>
#include <string>
#include <string_view>

#include "basalt/program/flag_rules.hpp"

namespace basalt::program::serve {

/// The settings one SET line names; the others keep their value.
struct LiveSettings {
    long long seq = 0;                              // the line's number, which its answer repeats
    std::optional<int> beside_chunk_tokens;         // the model checks it (ModelSession::set_beside_chunk_tokens)
    std::optional<int> beside_decode_percent;
    std::optional<int> conversation_idle_seconds;
};

/// Reads `SET <number> <flag name>=<whole number> ...` into `out`. The refusal, or "" when every setting is named and
/// valid; a refused line gives its number alone.
inline std::string read_live_settings(std::string_view line, LiveSettings& out) {
    LiveSettings got;
    constexpr std::string_view kCommand = "SET";
    line.remove_prefix(std::min(kCommand.size(), line.size()));
    const auto next_word = [&line] {
        line.remove_prefix(std::min(line.find_first_not_of(" \r"), line.size()));
        const std::string_view word = line.substr(0, line.find_first_of(" \r"));
        line.remove_prefix(word.size());
        return word;
    };
    const auto whole = [](std::string_view text, auto& value) {
        const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
        return ec == std::errc{} && end == text.data() + text.size();
    };
    if (!whole(next_word(), out.seq)) return "the line has no number";
    got.seq = out.seq;
    bool any = false;
    for (std::string_view word = next_word(); !word.empty(); word = next_word()) {
        const size_t eq = word.find('=');
        const std::string name(word.substr(0, eq));
        std::optional<int>* const to = name == "beside-chunk-tokens"         ? &got.beside_chunk_tokens
                                       : name == "beside-decode-percent"     ? &got.beside_decode_percent
                                       : name == "conversation-idle-seconds" ? &got.conversation_idle_seconds
                                                                             : nullptr;
        if (to == nullptr) return name + ": not a setting a running engine takes";
        int value = 0;
        if (eq == std::string_view::npos || !whole(word.substr(eq + 1), value)) return name + ": needs a whole number";
        *to = value;
        any = true;
    }
    if (!any) return "no setting named";
    if (got.beside_decode_percent)
        if (const char* why = beside_decode_percent_error(*got.beside_decode_percent)) return why;
    if (got.conversation_idle_seconds && *got.conversation_idle_seconds < 0)
        return "--conversation-idle-seconds must be 0 or more";
    out = got;
    return {};
}

}  // namespace basalt::program::serve
