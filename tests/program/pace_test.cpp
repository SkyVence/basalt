// tests/program/pace_test.cpp - speed limits and minimum speeds (pace.hpp): the rate a limit gives, its burst after a
// stall, which requests make room for one behind its minimum, and the time a request counts as held back.
#include "pace.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

using basalt::program::serve::Pace;
using basalt::program::serve::PaceRounds;

namespace {

struct Req {
    Pace pace;
    double tokens = 0, last = 0, gap = 0;   // the longest time between two of its windows
    int left_out = 0, most_left_out = 0;    // rounds in a row others ran and it did not
};

Req req(double limit, double least) {
    Req r;
    r.pace.limit = limit;
    r.pace.least = least;
    r.pace.start(0);
    return r;
}

// A card whose round of n requests takes base + each * n seconds and gives every one of them `window` tokens.
void run(std::vector<Req>& rs, double seconds, double base, double each, int window) {
    PaceRounds rounds;
    double now = 0;
    while (now < seconds) {
        std::vector<Pace*> ready;
        for (Req& r : rs) ready.push_back(&r.pace);
        const std::vector<uint8_t> go = rounds.pick(now, ready);
        int n = 0;
        for (const uint8_t g : go) n += g;
        if (n == 0) {
            double wait = 1e9;
            for (const Req& r : rs) wait = std::min(wait, r.pace.wait(now));
            CHECK(wait > 0);
            now += wait;
            continue;
        }
        now += base + each * n;
        for (size_t i = 0; i < rs.size(); ++i) {
            Req& r = rs[i];
            r.left_out = go[i] ? 0 : r.left_out + 1;
            r.most_left_out = std::max(r.most_left_out, r.left_out);
            if (!go[i]) continue;
            r.pace.emitted(now, window);
            r.tokens += window;
            r.gap = std::max(r.gap, now - r.last);
            r.last = now;
        }
    }
}

bool near(double a, double b, double share) { return std::abs(a - b) <= share * b; }

}  // namespace

int main() {
    {   // no value: every request runs in every round, and none counts as held back
        PaceRounds rounds;
        Pace a, b;
        for (int i = 0; i < 50; ++i) {
            const auto go = rounds.pick(i * 0.01, {&a, &b});
            CHECK(go[0] && go[1]);
            a.emitted(i * 0.01, 4);
        }
        CHECK(!a.on() && a.held == 0 && b.held == 0);
    }
    {   // a fast card: each request gets its own limit, in an even stream
        std::vector<Req> rs{req(100, 0), req(200, 0), req(0, 0)};
        run(rs, 20, 0.004, 0.001, 4);
        CHECK(near(rs[0].tokens / 20, 100, 0.02));
        CHECK(near(rs[1].tokens / 20, 200, 0.02));
        CHECK(rs[2].tokens / 20 > 500);
        CHECK(rs[0].gap < 0.06);
        CHECK(rs[0].pace.held > 10 && rs[2].pace.held == 0);
    }
    {   // a slow card: the limit takes nothing, so nothing is held back for it
        std::vector<Req> rs{req(100, 0), req(100, 0)};
        run(rs, 10, 0.05, 0.005, 4);
        CHECK(near(rs[0].tokens / 10, 4 / 0.06, 0.02));
        CHECK(rs[0].pace.held == 0);
    }
    {   // after a stall at most kBurst of the limit is made up
        Pace p;
        p.limit = 100;
        p.start(0);
        p.emitted(5, 1);
        int burst = 0;
        while (p.wait(5) <= 0) {
            p.emitted(5, 1);
            ++burst;
        }
        CHECK(burst >= 8 && burst <= (int) (Pace::kBurst * 100) + 1);
    }
    {   // a full card: the requests with a minimum speed hold it, the others go on
        std::vector<Req> rs;
        for (int i = 0; i < 4; ++i) rs.push_back(req(200, 200));
        for (int i = 0; i < 4; ++i) rs.push_back(req(100, 0));
        std::vector<Req> flat = rs;
        for (Req& r : flat) r.pace.least = 0;
        const double base = 0.0068, each = 0.0026;   // 4 requests: 232 tok/s each, 8: 145
        run(rs, 20, base, each, 4);
        run(flat, 20, base, each, 4);
        CHECK(flat[0].tokens / 20 < 180);   // the limits alone leave them short
        CHECK(near(rs[0].tokens / 20, 200, 0.03));
        CHECK(rs[7].tokens / 20 > 30);
        CHECK(rs[7].most_left_out <= PaceRounds::kSitOut);
        CHECK(rs[7].pace.held > 0);
    }
    {   // more than the card can give: those without a minimum still get one round in four
        std::vector<Req> rs;
        for (int i = 0; i < 8; ++i) rs.push_back(req(0, 1000));
        rs.push_back(req(0, 0));
        run(rs, 10, 0.02, 0.002, 4);
        CHECK(near(rs[0].tokens / rs[8].tokens, 4, 0.05));
        CHECK(rs[8].most_left_out == PaceRounds::kSitOut);
    }
    {   // room for all: a minimum speed that is met costs the others no round
        std::vector<Req> rs{req(200, 200), req(100, 0)};
        run(rs, 20, 0.004, 0.001, 4);
        CHECK(near(rs[0].tokens / 20, 200, 0.02));
        CHECK(near(rs[1].tokens / 20, 100, 0.02));
    }
    {   // the wait past the due time is not the limit's
        PaceRounds rounds;
        Pace p;
        p.limit = 100;
        p.start(0);
        p.emitted(0, 4);   // due at 0.04
        CHECK(!rounds.pick(0, {&p})[0]);
        CHECK(rounds.pick(1, {&p})[0]);
        CHECK(near(p.held, 0.04, 0.001));
    }
    if (g_fail == 0) std::printf("pace_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
