// tests/program/live_settings_test.cpp - the SET line's settings (live_settings.hpp): all of them read, or none.
#include "live_settings.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

using basalt::program::serve::LiveSettings;
using basalt::program::serve::read_live_settings;

int main() {
    {
        LiveSettings s;
        CHECK(read_live_settings("SET 7 beside-chunk-tokens=4096 beside-decode-percent=80 conversation-idle-seconds=120", s).empty());
        CHECK(s.beside_chunk_tokens == 4096 && s.beside_decode_percent == 80 && s.conversation_idle_seconds == 120 && s.seq == 7);
    }
    {   // a setting not named stays unset; 0 is a value
        LiveSettings s;
        CHECK(read_live_settings("SET 7 conversation-idle-seconds=0\r", s).empty());
        CHECK(s.conversation_idle_seconds == 0 && !s.beside_chunk_tokens && !s.beside_decode_percent);
    }
    // one bad setting refuses the line and leaves the others unread
    for (const char* line : {"SET 7", "SET 7 ", "SET 7 beside-decode-percent=80 kv=int8", "SET 7 beside-decode-percent=80 beside-chunk-tokens",
                             "SET 7 beside-decode-percent=80 conversation-idle-seconds=", "SET 7 beside-decode-percent=1001",
                             "SET 7 beside-decode-percent=80 conversation-idle-seconds=-1", "SET 7 beside-decode-percent=8x",
                             "SET 7 beside-decode-percent=99999999999"}) {
        LiveSettings s;
        CHECK(!read_live_settings(line, s).empty());
        CHECK(!s.beside_decode_percent && !s.conversation_idle_seconds && !s.beside_chunk_tokens && s.seq == 7);
    }
    {   // a line without a number has no answer to match
        LiveSettings s;
        CHECK(!read_live_settings("SET", s).empty() && !read_live_settings("SET beside-decode-percent=80", s).empty());
        CHECK(!s.beside_decode_percent);
    }
    if (g_fail) return 1;
    std::printf("live_settings_test: ok\n");
    return 0;
}
