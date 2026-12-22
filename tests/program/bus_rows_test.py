#!/usr/bin/env python3
"""Where a batch window's missed experts go changes at --exp batch_bus_rows (default 4 rows).

    bus_rows_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

Without drafts a window has one row a slot. Three slots' windows plan on the card, whose missed experts all go to the CPU
pool: the engine's hit rate line counts none over PCIe. Four slots' windows plan on the host, which gives the link its
share: the line counts some. With the boundary at 0 four slots stay on the card's plan. Needs a GPU and a model that
leaves experts in RAM (exit 77 when every expert is resident).
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

from batch_stop_test import ROOT, Engine

sys.path.insert(0, str(ROOT / "tools"))
from batch_identity import fixture_ids, run_slots  # noqa: E402

RATE = re.compile(r"decode expert cache hit rate: [\d.]+% \(\d+ hits / (\d+) lookups\)(?:; (\d+) more read by the GPU over PCIe)?")


def bus_experts(command: list[str], slots: int, log: Path) -> tuple[int, int]:
    """(experts looked up, experts read over the bus) after `slots` replies decoded together."""
    ids = fixture_ids(ROOT / "data" / "bench", "conv")
    eng = Engine([*command, "--max-running", str(slots)], log)
    try:
        run_slots(eng, [(b, ids) for b in range(slots)], 48)
    finally:
        eng.stop()
    seen = RATE.findall(log.read_text(errors="replace"))
    if not seen:
        return 0, 0
    return int(seen[-1][0]), int(seen[-1][1] or 0)


def main() -> int:
    engine, model, *extra = sys.argv[1:]
    command = [engine, "--model", model, "--serve", "--spec", "1", "--prompt-cache", "0", *extra]
    failures = 0
    with tempfile.TemporaryDirectory(prefix="basalt_bus_rows_") as tmp:
        for slots, flags, wants_bus in ((3, [], False), (4, [], True), (4, ["--exp", "batch_bus_rows=0"], False)):
            looked, bus = bus_experts([*command, *flags], slots, Path(tmp) / "engine.log")
            if looked == 0:
                print("bus_rows_test: SKIP (every expert is resident)")
                return 77
            ok = (bus > 0) == wants_bus
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {slots} slots {' '.join(flags)}: {bus} experts over the bus, {looked} looked up", flush=True)
    print(f"bus_rows_test: {'FAIL' if failures else 'PASS'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
