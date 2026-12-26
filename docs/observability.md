# Observability (GlitchTip / Sentry)

`loractl` reports errors and panics to a [GlitchTip](https://glitchtip.com) /
Sentry-protocol instance. Telemetry is **opt-in via one env var** and a
complete no-op when unset:

```sh
export SENTRY_DSN='http://<key>@<host>/<project-id>'
loractl train config/examples/lora.yaml
```

Panics and fatal command errors become issues; `tracing::error!` events become
issues and `warn!`/`info!` become breadcrumbs. Delivery is independent of the
console log level (`-v`/`-q`/`RUST_LOG`), so telemetry never hinges on how
verbose the terminal output is.

Console verbosity itself: warnings and errors print by default, `-v`/`-vv`/`-vvv`
add info/debug/trace, and `-q` drops to errors only. The flags raise the level
for **loractl's own logs only** — third-party crates stay at `warn`, so `-vv` on
a GPU build does not bury the run under wgpu/naga chatter. A non-empty
`RUST_LOG` overrides the flags entirely and is the escape hatch for everything
else (`RUST_LOG=wgpu_core=debug,warn`).

At `-v` and above, each setup phase — the one-time dataset encode, the
multi-gigabyte checkpoint loads, quantization, LoRA injection — also leaves a
scrollback line, throttled to roughly one per 10% of a countable phase — except
dataset-encode cache misses, which report per example because each miss is
minutes of work.

Progress goes to **stderr** (the bar, the log lines); stdout carries only the
final `adapter: <path>`. When *stderr* is not a terminal — `nohup … > train.log
2>&1`, a dispatched `gpu.yml` — indicatif draws nothing, so the phase lines
print at the default level instead, and a redirected log never sits empty
through a 40-minute setup. Redirecting stdout alone (`… > train.log`) leaves
stderr a terminal, so there you still get the live bar. `-q` silences the lines
either way.
