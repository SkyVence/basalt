# Settings while the server runs

`GET /v1/settings` lists what can change without a restart of the server; `POST /v1/settings` changes it. Both need the
server's API key, and a server without one refuses the POST with a `403`. With several models, `?model=NAME` or `"model": NAME`
names the one meant; without it, it is the one `/v1/status` shows.

```
curl -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" http://localhost:8080/v1/settings \
  -d '{"set": {"slots-in-use": 8, "speed-limit": 100}}'
```

| Setting | Applies | Value |
|---|---|---|
| `speed-limit` | now | output tokens a second of a request that [names no limit](request-speed.md); `0` or `null`: none |
| `slots-in-use` | now | the most requests that run at once, up to `max-running`; `null`: all |
| `beside-chunk-tokens` | now | as [the option](configuration/index.md), for the reads that start afterwards |
| `beside-decode-percent` | now | as the option |
| `conversation-idle-seconds` | now | as the option |
| `model` | reload | the path of another file of the same model, such as another bitrate |
| `max-running`, `max-context`, `kv`, `drafter`, `vram-reserve-mib` | reload | as the options; `null`: the default |
| `conversation-cache-mib`, `conversation-cache-disk-mib` | reload | as the options; `null`: the default |

`GET` gives each setting as `{"value": ..., "applies": "now" | "reload"}`, with `null` for one left to the engine, and only those
the model has. `beside-chunk-tokens`, `beside-decode-percent` and `conversation-idle-seconds` take no `null`: to go back, give the
option's default as a number. Everything in a POST is checked before anything changes, the engine's flags by the model's own rules: one bad
value is a `400` and changes nothing.

- **They last until the server ends**, also across an unload or a crash of the engine. What should outlast it goes in the
  config file or on the command line.
- **`200`:** all of it holds.
- **`202`:** accepted, not yet in force. `reload` in the answer says a reload waits; without one, an engine busy with a long
  prompt, or with its one request, takes the change after it.
- **`409`:** a reload is running, a load is running, the model sleeps, or the model runs as a pool of GPUs, which takes only
  the settings that apply now.

Fewer `slots-in-use` end no reply: the running ones finish, and new ones start once fewer run than the new number. The memory of the
other slots stays reserved; `max-running` gives it back.

## The reload

1. From the POST on, the model's new requests are held. A held stream gets a keep-alive comment every 10 seconds; a request
   without a stream gets nothing until its answer, so its client needs a timeout that allows for the wait. With
   `max-queue` or `queue-timeout` set, those limits answer it with a `429` or `503`.
2. The running replies finish. There is no time limit.
3. The engine ends, which saves its conversations to the disk cache when that is on, and starts with the new settings.
   Read again are those shorter than `conversation-cache-disk-min-tokens`, and all of them after a change of `kv` or `model`,
   until the old value is back.
4. The held requests run.

When the engine does not start, the previous settings load again and the held requests run on them. A model that is not loaded
takes the settings at its next load, and goes back in the same way.

A second POST before the reload starts joins it; posting the old values cancels it. `/health` keeps answering `200`, with `loading` set
during the load, unless `--health-loading 503` asks otherwise.

`GET /v1/settings` and `/v1/status` show how it goes:

```
"reload": {"state": "waiting" | "running", "settings": {...}, "since": 1767000000},
"last_reload": {"settings": {...}, "at": 1767000000, "seconds": 21.4, "error": null}
```

`reload` is `null` when none waits or runs. An `error` in `last_reload` says why the settings did not load; the `value`s
are then the previous ones. `seconds` counts the end of the old engine and the load, and is `null` for a model that was not loaded.
