"""A request's output speed: the headers a gateway sets it by, and its keys on the engine's GEN line.

The speed belongs to whoever runs the server, not to the client: it is read from headers alone, on a server with an API
key, and travels under a key that no request body can hold."""
from __future__ import annotations

import math

LIMIT_HEADER = "x-basalt-speed-limit"       # the most output tokens a second; 0 = no limit, also where the server has one
LEAST_HEADER = "x-basalt-min-speed"         # the speed the requests without a minimum make room for
SPEED_KEY = ("speed",)                      # in the request dict handed to the engine: (limit, minimum), 0 = none
MOST = 100_000


class SpeedRefused(Exception):
    """The headers on a server without an API key: any client could set them."""


def speed_value(name: str, value) -> float:
    """`value` as tokens a second, 0 to MOST; ValueError names `name`."""
    try:
        v = float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError):
        v = math.nan
    if not 0 <= v <= MOST:
        raise ValueError(f"{name}: a number of tokens a second from 0 (none) to {MOST}")
    return v


def requested_speed(headers, keyed: bool, default_limit: float = 0) -> tuple[float | None, float]:
    """The (limit, minimum) a request's headers name; a limit of None leaves the server's `default_limit`."""
    got = {}
    for name in (LIMIT_HEADER, LEAST_HEADER):
        values = headers.get_all(name) or []
        if values and not keyed:
            raise SpeedRefused(f"{name}: only a server with an API key takes it")
        if len(values) > 1:                 # one from the client beside the gateway's: which one holds is not a guess to make
            raise ValueError(f"{name}: sent {len(values)} times")
        if values:
            got[name] = speed_value(name, values[0].strip())
    limit, least = got.get(LIMIT_HEADER), got.get(LEAST_HEADER, 0.0)
    top = default_limit if limit is None else limit
    if top and least > top:
        raise ValueError(f"{LEAST_HEADER}: {least:g} is above the request's speed limit of {top:g}")
    return limit, least


def engine_keys(speed) -> str:
    """The GEN line's keys of a request's (limit, minimum)."""
    limit, least = speed or (0, 0)
    return (f" speed_limit={limit:g}" if limit else "") + (f" min_speed={least:g}" if least else "")


def speed_fields(sampling) -> dict:
    """A request's speed as the status shows it: `speed_limit` and `min_speed` (None: none), nothing held back yet."""
    limit, least = (sampling or {}).get(SPEED_KEY) or (0, 0)
    return {"speed_limit": limit or None, "min_speed": least or None, "held_ms": None}
