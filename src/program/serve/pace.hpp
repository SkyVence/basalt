// src/program/serve/pace.hpp - which running requests take the next round under their speed limits and minimum speeds,
// apart from the runtime, so the rule can be tested without an engine.
//
// Times are seconds of any steady clock. A request with neither value is always due and never sat out by itself.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::program::serve {

/// One request's output speed: `limit` and `least` in tokens a second, 0 for none (`least` is at most `limit`).
struct Pace {
    /// How far a request may fall behind its schedule and still make it up: the longest burst past an even stream.
    static constexpr double kBurst = 0.1;
    /// How far behind its minimum speed a request is before the others make room for it.
    static constexpr double kBehind = kBurst / 2;

    double limit = 0, least = 0;
    double held = 0;   ///< the seconds it stood ready and did not run

    bool on() const { return limit > 0 || least > 0; }
    void start(double now) { due_ = owed_ = now; }
    /// `n` tokens went out at `now`: the next ones are due once the limit has allowed these.
    void emitted(double now, int64_t n) {
        if (limit > 0) due_ = std::max(due_, now - kBurst) + (double) n / limit;
        if (least > 0) owed_ = std::max(owed_, now - kBurst) + (double) n / least;
    }
    /// The seconds until the limit lets it run (0: now).
    double wait(double now) const { return limit > 0 ? std::max(0.0, due_ - now) : 0.0; }
    /// Whether it runs too slowly for its minimum speed.
    bool behind(double now) const { return least > 0 && now - owed_ > kBehind; }

    /// It stands ready at `now` and does not run, for its own limit or for another request.
    void hold(double now, bool own_limit) {
        held_from_ = now;
        own_limit_ = own_limit;
    }
    /// Ends a hold: a wait past the limit's due time is the round's, not the limit's.
    void settle(double now) {
        if (held_from_ < 0) return;
        held += std::max(0.0, (own_limit_ ? std::min(now, due_) : now) - held_from_);
        held_from_ = -1;
    }

private:
    double due_ = 0, owed_ = 0, held_from_ = -1;
    bool own_limit_ = false;
};

/// The choice between the requests ready for a round.
class PaceRounds {
public:
    /// A request due this soon joins the round of one that is due, so close ones share it.
    static constexpr double kJoin = 0.005;
    /// The rounds in a row the requests without a minimum speed sit out for one that is behind its own.
    static constexpr int kSitOut = 3;

    /// Which of `ready` run now. A request ahead of its limit does not. While one is behind its minimum speed, those
    /// without a minimum join one round in kSitOut + 1, all together, so none starves and that round batches well.
    std::vector<uint8_t> pick(double now, const std::vector<Pace*>& ready) {
        std::vector<uint8_t> run(ready.size(), 0);
        bool due = false, behind = false, others = false;
        for (Pace* p : ready) {
            p->settle(now);
            due = due || p->wait(now) <= 0;
        }
        for (size_t i = 0; i < ready.size(); ++i) {
            run[i] = due && ready[i]->wait(now) <= kJoin;
            if (!run[i]) continue;
            behind = behind || ready[i]->behind(now);
            others = others || ready[i]->least <= 0;
        }
        const bool sit = behind && others && sat_ < kSitOut;
        if (others) sat_ = sit ? sat_ + 1 : 0;
        for (size_t i = 0; i < ready.size(); ++i) {
            const bool sits = run[i] && sit && ready[i]->least <= 0;
            if (run[i] && !sits) continue;
            run[i] = 0;
            ready[i]->hold(now, !sits);
        }
        return run;
    }

private:
    int sat_ = 0;
};

}  // namespace basalt::program::serve
