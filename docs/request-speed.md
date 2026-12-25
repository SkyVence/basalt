# A request's output speed

A gateway in front of the server can hold a request to an output speed, and can give a request a speed the others make
room for. Both come from HTTP headers that only a holder of the server's API key can send. Prompt reading has no limit.

| Header | Value | Absent |
|---|---|---|
| `X-Basalt-Speed-Limit` | the most output tokens a second, `0` to `100000`; `0`: no limit, also where the server has a default | the server's default, `speed-limit` |
| `X-Basalt-Min-Speed` | the output tokens a second the other requests make room for; at most the limit | none |

Every generation route takes them: `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses` and the
KoboldCpp routes.

- **The gateway sets them, never its client.** The gateway builds its request to the server itself, and does not pass on
  these headers from its own clients. A body field cannot set a speed: the server ignores one.
- **400:** a value that is no number in the range, a minimum above the limit, or a header sent twice. Nothing runs.
- **403:** the header on a server without `--api-key`.

Thinking counts as output. A speed holds per request, so a client with several requests has it several times.

## What the engine does

`src/program/serve/pace.hpp` chooses the slots of each decode round.

- **Limit.** The tokens a window sends move the slot's next due time on by their number over the limit. A slot that is
  not due sits the round out. It makes up at most 100 ms of lost time, so a stall is not followed by a long burst. A
  window sends several tokens where drafts are kept, so the stream comes in steps of one window.
- **Nothing due.** The engine sleeps until the first slot is due. A new request, a stop or a control line wakes it.
- **Minimum speed.** While a slot is more than 50 ms behind its minimum, the slots without one join one round in four,
  all together. No slot stops, and the minimum is a preference, not a promise: a card too slow for all the minimums asked
  gives each its share. Whoever sends the requests keeps their number to what the card can hold.
- **No speed set.** Every ready slot joins every round.

A limit shares the card; it adds no speed. Rounds with fewer slots give fewer tokens a second in total, so a minimum
speed costs total throughput while it is needed.

## Where it shows

A held-back request shows its limit and the time it was held, so that it does not read as a slow card:

```
[server] s1 done  pp=96/89c 0.1s  tg=1720 99.8t/s acc=65% dl=2.9  limit=100t/s held=9.4s  ttft=0.1s  end=stop
```

`held` is the time the request was ready and did not run, for its own limit or for another request's minimum, over all its
passes. `min=` follows `limit=` when it has a minimum. The same figures are `speed_limit`, `min_speed` and `held_ms` in the
rows of `/slots`, in the request history of `/metrics` and in the reply's `timings`. `/v1/status` has the default as `speed_limit`.
