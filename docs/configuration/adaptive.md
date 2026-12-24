# Adaptive expert tier

The adaptive tier applies to Qwen3.8-Flash-Next and Qwen4-35B-A3B when the GPUs hold only part of the experts. It counts
what the conversation routes to and, in rounds beside decode, moves the most
used experts into VRAM. The defaults are the fastest the project measured.

## How a round works

Routing counts rank the experts not in VRAM. A round swaps the most-routed ones in for the least-routed resident ones. A server round
takes three windows: copy out, copy in on a side stream, then use. Counts decay after each round. On the main card every layer ranks
together; on a peer card the main card takes its share first. Moving experts changes rounding, so a token's output depends on where the experts were when it ran. Rounds count windows and the window sizes follow the
drafts' outcomes, never the clock, so greedy replay depends on both the [starting expert placement](diagnostics.md#timing-and-profiles)
and the session history (the same requests in the same order). A
different history, or a different `adapt-every`, places the experts differently and can change it. Requests running at the same time in several
slots still depend on when each arrives.
[Frozen tier and reproducible mode](placement.md) compares the two flags that make runs repeatable, their limits and their cost.

### The fast round (one card, one running slot)

When a round's victims all keep their bytes in the RAM copy, nothing has to be copied out: the evicted experts are simply marked
non-resident and their slot is overwritten. The server takes that case at the end of the previous window, after the last layer's
ring is served: the incoming experts are copied in on the refill stream while the commit and the drafts run, and the next window's
start only waits for those copies and publishes the new table. The experts are therefore resident for the very next window, and
every window can start a round instead of every third one. The last layer is left out (its kernels may still be reading their
slots), and the path is off with a layer split, a peer tier, more than one running slot, or when a victim is not in RAM
(that round keeps the three-window steps). Which experts move is still the ranking's decision, so the fast round changes only *when* a copy lands, never *which*
expert is routed; a session's greedy output stays deterministic, but it can differ from a run with the fast round off because
the placement differs.

## Settings

| Setting | Default | Trade-off |
| --- | --- | --- |
| `adapt-every` | 1 on a server, 4 with `gpu-mode split` | Fewer, later rounds cost less link, but a topic change or a fresh engine waits N windows. |
| `adapt-swaps` | 96 | Bigger rounds catch up faster and move more bytes (about 2.6 MiB per NVFP4 expert each way). The RAM copy keeps four times N free places for the evicted experts; when the RAM has no room beside the experts, the copy gives back the coldest ones to keep them and warns when it cannot. |
| `peer-adapt-swaps` | `adapt-swaps` | Same, on the peer's link. `0` freezes the peer tier. |
| `adapt-decay` | 0.85 (0.7 with `gpu-mode split`) | Lower follows topic changes sooner. Higher keeps a long-run placement. |
| `expert-profile-save` | off | Saves the placement; a continuing workload starts on it, a different one starts wrong. |

`hit=` in the `done` line counts only the main card's VRAM lookups, so a higher `hit` is not always faster. Compare `tg`.

## Cadence

A long cadence is what hurts: the first round of a fresh engine and every topic change wait for it. Small rounds can win where the card is small, since each round moves fewer experts over the link.
