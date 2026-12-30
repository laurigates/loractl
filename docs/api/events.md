# loractl HTTP API — the event wire contract (M5)

`loractl-api` is a renderer over `loractl-core`, exactly like the CLI: where
the CLI turns `TrainEvent`s into a progress bar, the API serializes the *same*
events as JSON over Server-Sent Events (SSE). This document is the contract a
GUI (or any HTTP client) builds against. Design rationale lives in
[ADR-0003](../adrs/0003-http-api-event-streaming.md).

## Endpoints

| Endpoint | Request | Success | Errors |
|---|---|---|---|
| `POST /runs` | `Content-Type: application/json`, body = a JSON `TrainConfig` (same schema as the YAML config file) | `201` `{"id":1,"events_url":"/runs/1/events"}` | `401` `{"error":"missing or invalid bearer token"}` — [auth](#authentication) is enabled and the request lacks the token<br>`400` `{"error":"…"}` — a path escapes its base ([output](#output-paths-are-confined), [input](#input-paths-are-confined)), or the config is [refused by the trainer](#configs-are-checked-before-a-run-starts)<br>`409` `{"error":"…"}` — a run that is still training [writes to the same `output.dir`](#one-run-per-output-directory)<br>`422` invalid body — plain-text diagnostic, see below<br>`429` `{"error":"…"}` — the [concurrency cap](#concurrency-cap) is saturated<br>(none of these create a run, and none burn an id) |
| `GET /runs/{id}/events` | — | `200` `text/event-stream`: full replay from event 0, then live tail, with keep-alive comments | `401` — same [auth](#authentication) gate as `POST /runs`<br>`404` `{"error":"unknown run id"}` — the id was never issued **or its run has been evicted** (see [Run retention](#run-retention)) |

| `DELETE /runs/{id}` | — | `202`, empty body: the run was asked to [stop](#stopping-a-run) | `401` — same auth gate<br>`404` `{"error":"unknown run id"}` — never issued or evicted<br>`409` `{"error":"…"}` — the run has already ended |

There is no run listing and no status endpoint — see ADR-0003's cut list and revive triggers. Auth is **optional
and off by default** (see [Authentication](#authentication)); the default
`127.0.0.1` bind is what keeps the unauthenticated default safe, and a
non-loopback bind without a token now refuses to start. The confinement and
cap below are the guards that hold in every configuration.

Error bodies are **not uniform**. `400` (path or config rejection), `404`, `409`, and `429` are
JSON `{"error": "…"}`, but the `422` comes from axum's `Json` extractor and is
**plain text** (`content-type: text/plain; charset=utf-8`) describing the
deserialization failure, e.g.:

```
Failed to deserialize the JSON body into the target type: missing field `model` at line 1 column 2
```

**Unknown keys are rejected (#246).** Every struct in the schema is
`deny_unknown_fields`, so a misspelled or stale key anywhere in the body
(`optim.lrr`, `dataset.caption_droput_rate`) is a `422` naming the key and its
path, e.g. ``optim: unknown field `lrr`, expected one of `lr`, …``, instead of
a run that silently trains at the default. A client that adds its own fields
to the body must strip them before posting.

Do not parse `422` bodies as JSON — surface them as a human-readable
diagnostic. A syntactically malformed body — not even valid JSON — is also a
**plain-text** `400` from the extractor, so a client that wants to distinguish
"bad config" from "bad JSON" must check `content-type`, not just the status.

### Configs are checked before a run starts

A body that deserializes can still be a config the trainer refuses: a negative
`optim.lr`, a `lora.targets` pattern that is not a valid regex or matches no
layer, a quantization mode the backend does not support. `POST /runs` asks the
trainer first and answers `400` with its message, which names the config key.

Only the config is read at this point. A problem that needs a file (a missing
checkpoint, an empty dataset folder) still surfaces as a `failed` event on the
run's stream. So does a run whose `compute.precision` differs from that of an
earlier run on the same device: the server process keeps the first one.

## Authentication

Auth is a single optional bearer token, gated on one env var (#62):

| | |
|---|---|
| Env var | `LORACTL_API_TOKEN` |
| Default | unset — **no auth** (the zero-config localhost dev loop) |

With the token set, **every** request — all three endpoints, and any endpoint
added later — must carry it:

```sh
curl -sX POST localhost:3000/runs -H "Authorization: Bearer $LORACTL_API_TOKEN" -H 'content-type: application/json' -d @/tmp/run.json
```

The rules:

- A missing, malformed, or wrong token is `401` with the JSON body
  `{"error":"missing or invalid bearer token"}` and a `WWW-Authenticate:
  Bearer` challenge. The message is deliberately the same in all three cases.
- The scheme is case-insensitive (`bearer x` works); the token itself is
  compared byte-exact, in constant time.
- A rejected request does no work and leaves no trace: the body is never
  parsed, no run is created, no id is burned.
- The read side is gated too — event streams carry run configuration and
  resolved output paths, so `GET /runs/{id}/events` without the token is a
  `401`, checked **before** the run lookup (an unauthorized caller cannot
  probe which ids exist).
- Setting `LORACTL_API_TOKEN` to an **empty** string is a startup error, not
  "auth off" — unset it to disable auth.
- **A non-loopback bind requires a token.** `LORACTL_API_ADDR` beyond
  `127.0.0.1`/`::1` with no token configured refuses to start, turning
  "localhost is the guard" from a convention into an enforced invariant.

Browser note: the native `EventSource` API cannot set request headers, so a
browser GUI talking to a token-protected server should consume the SSE stream
via `fetch` + `ReadableStream` (or proxy the token server-side). The wire
format is unchanged either way. TLS remains out of scope — put a reverse
proxy in front for genuinely remote use.

## Output paths are confined

`output.dir` and `output.name` become real filesystem writes (the run's
directory, its checkpoints, its `.safetensors` adapter). The endpoint is
unauthenticated, so those fields are **not** taken as literal paths: they name
a location *inside* a base directory the server owns.

| | |
|---|---|
| Env var | `LORACTL_OUTPUT_BASE` |
| Default | `./runs` (relative to the server's working directory) |

The rules, all enforced before any run is created:

- **`output.dir` must be relative and free of `..` components.** An absolute
  path (`/etc/loractl`) or a traversal (`../../..`) is a `400`.
- **`output.name` must be a plain file name** — no separators, no `..`, not
  empty. It is joined onto the dir, so it escapes just as easily.
- **Symlinks may not escape the base**, even ones already on disk.

An accepted request runs against the **resolved absolute path**, which is what
the `checkpoint` / `sample` / `stopped` / `finished` events report — so `"dir": "demo"`
with the default base surfaces as `.../runs/demo/lora.safetensors`, not
`demo/lora.safetensors`. Nothing outside the base is ever created.

## Input paths are confined

The paths a run **reads** are confined the same way, under a second base (#224).
Models and datasets usually live outside the output tree, so they get their
own directory; point it at the one that holds them.

| | |
|---|---|
| Env var | `LORACTL_INPUT_BASE` |
| Default | `./inputs` (relative to the server's working directory) |

Confined fields: `dataset.path`, `model.base` (unless it is `synthetic` or
`mnist`), `model.checkpoint`, and the file overrides `model.denoiser`,
`model.text_encoder`, `model.vae`, `model.tokenizer`, `model.training_adapter`.
The rules match the output fields: relative only, no `..` components, no symlink
escapes, otherwise `400` with the offending field named. A relative `model.*`
override keeps its core meaning (joined onto `model.base`), so
`{"base": "krea2", "vae": "vae.safetensors"}` reads
`$LORACTL_INPUT_BASE/krea2/vae.safetensors`. The trainer receives the resolved
absolute paths. An empty `dataset.path` is left as is.

This closes an existence and parse-error oracle: load errors stream back over
SSE, so an unconfined read path would report on any file the process can reach.
`resume.from` is a read too, but it points at a previous run's artifacts, so it
stays under the output base.

## Concurrency cap

Each run occupies a thread doing real compute for as long as it trains, so the
number of **simultaneous** runs is bounded. Past the cap, `POST /runs` returns
`429` immediately rather than queueing — a client learns at once instead of
timing out.

| | |
|---|---|
| Env var | `LORACTL_MAX_CONCURRENT_RUNS` |
| Default | `4` |

A slot is released once the run's event stream has closed, so the retry is
simply the same `POST` again. This is a resource guard, not a scheduler: there
is no queue and no fairness between clients.

## One run per output directory

Two runs writing one directory overwrite each other's checkpoints and
`.optim.safetensors` resume files. While a run is training, a second
`POST /runs` whose `output.dir` resolves to the same directory is a `409`
naming the first run's id. `output.name` is not considered, because checkpoint
names do not include it. Clients that omit `output:` all get the same default
directory, so concurrent runs need an explicit `output.dir` each.

The directory is free again once the run's event stream has closed; a client
that posts again on the `finished` event itself can still get the `409`. Posting the
same config then continues the finished run when `resume.auto` is on (the
default); see [Lifecycle contract](#lifecycle-contract).

## Stopping a run

`DELETE /runs/{id}` asks a run to stop. It returns `202` at once, and the run
ends after the step in progress, or between two examples while the dataset is
being encoded. A sample image being rendered is abandoned, and one more step may
run after it. A model load is not interrupted, so on a real model this can take
minutes. Asking again while the run is still going is another `202`.

The run's stream then ends with `stopped`:

- `step` is the last completed step.
- `checkpoint` is the file that holds the run's progress, whatever
  `checkpoint_every` is. A `checkpoint` event for the same file precedes it. To
  continue the run, post the same config with `resume.from` set to that file. It
  is `null` when the run had not changed the weights yet, and nothing was saved.
- The demo trainers (`synthetic`, `mnist`) write a checkpoint too, but cannot
  resume.

A request that arrives during the last step changes nothing: the stream ends with
`finished`. The run's events stay available as for any other ended run.

## Event shapes

Every `data:` payload is a flat JSON object whose `type` field is the
discriminator. Eight event types come from core's `TrainEvent`:

```json
{"type":"started","total_steps":1000}
{"type":"phase","name":"load","detail":"MMDiT (13.1 GiB)"}
{"type":"phase","name":"encode","detail":"caching latents","done":3,"total":40}
{"type":"step","step":42,"loss":1.2345,"lr":0.0001}
{"type":"checkpoint","step":250,"path":"output/checkpoint-250.safetensors"}
{"type":"sample","step":500,"path":"output/sample-500.png"}
{"type":"warning","message":"lr clipped"}
{"type":"stopped","step":420,"checkpoint":"output/checkpoint-420.safetensors"}
{"type":"stopped","step":0,"checkpoint":null}
{"type":"finished","adapter_path":"output/lora.safetensors"}
```

**These ten examples are enforced byte-for-byte by the
`train_event_wire_shapes` golden test**
(`crates/loractl-core/tests/event_json.rs`) — the strings above are copied
verbatim from that test. If this document and that test ever disagree, the
document has drifted; fix the document.

`step.lr` is the learning rate **applied on that step** — the scheduled rate when
`optim.schedule` is set (warmup/decay, #212), so a client can plot the curve
straight from the stream; with the default constant schedule it is `optim.lr` on
every step. It is a pure function of the global step number, so a resumed run
reports the same values an uninterrupted one would for those steps (provided
`steps` is unchanged across the resume, since it is the decay horizon).

`phase` reports progress through a long setup or background phase that is not
an optimization step — the one-time dataset encode, a multi-gigabyte
checkpoint load, LoRA injection. `detail` is human-readable text for this
update. `done` and `total` are **omitted entirely** when the phase is not
countable (both examples above are contract), so a client must treat them as
optional rather than expecting `null`. A phase may report any number of times —
including none — but every `phase` event precedes the run's first `step` (see
the ordering guarantee below); a client that only tracks steps can ignore the
type outright.

`name` is a **stable machine-readable phase id** from a closed vocabulary, so a
client may key on it:

| `name` | The phase it reports |
|---|---|
| `encode` | The one-time dataset encode — VAE latents and caption conditioning into the on-disk cache. Countable: one report per example. On a real model a single cache miss costs minutes, so this is the phase that dominates a first run. |
| `dataset` | Reading the prepared cache back, then the example / bucket / batch summary for the run. |
| `load` | A checkpoint load: the VAE, the text encoder, the MMDiT. `detail` names the component and, when readable, its size. |
| `quantize` | Building and streaming the int8/int4 frozen-base skeleton. Countable: one report per base-linear site (261 on the real Krea 2 denoiser). |
| `merge` | Folding an optional training adapter into the frozen base before LoRA injection. With `compute.quant` it comes before `quantize`: the adapter is read then, and merged as each site is quantized. |
| `inject` | Building the LoRA adapter set across the matched injectable sites. |

Three properties a client should rely on, all pinned by tests:

- **Countable phases are throttled** to roughly 100 reports each regardless of
  size — with one deliberate exception: an `encode` **cache miss** reports every
  example, because a single miss is minutes of encoder work and is exactly what
  the operator is waiting on (cache *hits* are throttled normally). So `done` is
  monotonic but **sparse and irregular**.

  Treat `done` as an **absolute snapshot**, never as +1 per event. Drive a
  progress bar by *assigning* — `bar.value = done; bar.max = total` — rather
  than incrementing. Stateless assignment is also self-healing across an SSE
  reconnect, where a counting client would desynchronize permanently.
- **A countable phase closes at `done == total`.** The terminal snapshot is
  always emitted, so a client can retire the phase on it rather than guessing
  from the next phase's arrival.
- **Phases report setup**: every `phase` event of a training run precedes its
  first `step`. Consumers that measure step timing (the bench harness) ignore
  them for exactly this reason — they never contaminate a measured step.

`warning` carries any non-fatal advisory the trainer wants an operator to see:
a config that leaves the measured fit envelope, a gradient overflow that
skipped a step (a run that only skips ends in `failed`), or — with no ordering
guarantee relative to `phase`/`step` — a **resume announcement** (#180).

Two warnings have an ordering guarantee: on the diffusion path the fit-envelope
advisory and the skipped-images warning both precede the run's first `encode`
phase event, and so the text encoder and VAE load, every image decode, and the
MMDiT. The tag-dropout warning (#220) comes right after that first event, still
before anything is encoded or loaded: it says how many caption variants the run
will encode, or that none of them dropped a tag.

The **fit-envelope advisory** (#179) fires when a config leaves the one
configuration this repo has measured (512px, int4, block-level gradient
checkpointing) — naming the derived trunk sequence at both resolutions, the
retained block-input set at both, and `just step-probe`. It is exactly one
`warning`, it is advisory rather than a refusal, and there is deliberately no
config key to suppress it.

The **skipped-images warning** is a separate `warning`, emitted at most once,
when the dataset folder holds images in a format training does not read
(`.webp`, `.heic`, `.tiff`, …). Its text carries the count and up to three file
names.

A resumed run emits exactly one resume `warning`
naming the source it continued, the step it continues *from*, and explicitly
what was and was **not** restored (AdamW's moments and the loss scale, when a
`.optim.safetensors` sidecar sits beside the source *and records the same step
count the source does* — a sidecar left behind by a different run is named and
skipped rather than paired with these weights; never the LoRA dropout masks,
which are named when `lora.dropout` is set). It carries no
machine-readable fields by design — a client that needs the step number reads
it from the `step` events, whose numbering continues rather than restarting.
An automatic resume (`resume.auto`) against a denoiser file with a different
name than the source records adds one more `warning`, right after `started`.
Note the consequence for progress: `started.total_steps` is the run's **total**
target, so a resumed run emits fewer `step` events than that number.

Another warning right after `started` names a checkpoint that a later,
interrupted run left behind, when this run goes ahead without it: it has nothing
left to train, or it goes back to an older checkpoint with
`resume.allow_unfinished`.

On the diffusion path the final step also emits a `checkpoint`, just before
`finished`, whatever `checkpoint_every` is: the file is a copy of the final
adapter that a later, extended run does not overwrite. It is written before the
final adapter. A rerun that trains no steps emits none.

The ninth type is the API-layer terminal event, produced by `loractl-api`
itself (in `crates/loractl-api/src/state.rs`, not by core) when a run fails —
whether the trainer returned an error or panicked:

```json
{"type":"failed","error":"creating output dir output: Permission denied (os error 13)"}
```

`error` is a human-readable message (the full `anyhow` error chain for trainer
errors, or `"trainer panicked: <message>"` for a panic).

## SSE framing

Each event is one SSE frame carrying all three fields:

```
id: 4
event: finished
data: {"type":"finished","adapter_path":"output/lora.safetensors"}

```

- **`id:`** — the 0-based per-run history index. Stable across replays, so it
  is the ordering/deduplication key: standard `EventSource` semantics, and it
  leaves `Last-Event-ID` resume open without the server implementing it.
- **`event:`** — the same string as the JSON `type` field. `EventSource`
  listeners can bind per event name (unknown names are auto-ignored); since
  `data` repeats `type`, fetch-stream parsers may ignore SSE event names
  entirely.
- **Keep-alive comment frames** (lines starting with `:`) flow during long
  gaps between events. Clients must skip comment lines.

## Lifecycle contract

1. `GET /runs/{id}/events` **always replays from index 0**, then live-tails.
   A reconnect is a full replay; deduplicate by `id:`.
2. Every stream ends with **exactly one terminal event** — `finished`,
   `stopped` or `failed` — after which the server closes the connection.
3. **A stream that closes *without* a terminal event means the server died**
   (or the transport failed) — reconnect and replay.
4. Evolution: the server only **adds** event types and fields; it never
   renames or removes them within a major version. Clients MUST ignore
   unknown `type` values and unknown fields.
5. Serialization notes: paths are UTF-8 strings; `serde_json` serializes
   non-finite floats as `null`, so clients must tolerate `"loss": null`; an
   event the server cannot serialize (e.g. a non-UTF-8 path) is replaced
   server-side by `{"type":"warning","message":"unserializable event"}`.
6. Caveats: run ids are process-local and **not stable across server
   restarts**; two *consecutive* runs sharing the same `output.dir` and
   `output.name` are one training run when `resume.auto` is on (the default):
   the second **continues** the first rather than starting over (a
   `TrainConfig` property, not an API one). It fails instead if the first used
   another dataset folder, base model or set of LoRA sites, or was interrupted
   and left checkpoints ahead of its final adapter. Concurrent runs cannot
   share a directory (`409`), but a CLI run or a second server process writing
   there is not detected. `resume.from` is confined under the output base
   exactly as `output.dir` is, so a request cannot name a file outside it. The
   failure messages print the server's full path; drop the output base from it
   before using it as `resume.from`.
7. A run's history is **not retained forever** — see [Run retention](#run-retention).

## Run retention

The event history *is* the replay buffer (ADR-0003), so it is held in memory
for the life of the run. To give that a ceiling, the server keeps only the
**N most-recently-completed runs**; older completed runs are evicted and their
events dropped, so `GET /runs/{id}/events` on an evicted id is a plain `404`,
indistinguishable from an id that was never issued.

| | |
|---|---|
| Env var | `LORACTL_RUN_RETENTION` |
| Default | `32` |
| Applies to | **completed** runs only |

Two guarantees a client can rely on:

- **An in-flight run is never evicted**, whatever `LORACTL_RUN_RETENTION` is
  set to — only a run that has emitted its terminal event (`finished`,
  `stopped` or `failed`) is a candidate.
- **An open stream is never cut short by eviction.** A subscriber that is
  already streaming an evicted run drains its full history and receives its
  terminal event; eviction only removes the run from the lookup registry, so
  it is a *future* `GET` that 404s.

Consume a run's events while it is fresh; a client that needs history beyond
the retention window must persist it itself. Setting the value higher trades
memory for a longer replay window; `0` evicts each run the moment it finishes.

## Trying it with curl

Start the server (bind address via `LORACTL_API_ADDR`, default
`127.0.0.1:3000`):

```sh
just serve
```

In another terminal, write a config and start a run. Note `output.dir` is
**relative** — it resolves under `LORACTL_OUTPUT_BASE` (default `./runs`), and
an absolute path or a `..` would be rejected with a `400`. `dataset.path` is
relative too, resolving under `LORACTL_INPUT_BASE` (default `./inputs`):

```sh
cat > /tmp/run.json <<'JSON'
{
  "steps": 5,
  "seed": 42,
  "model": { "base": "synthetic" },
  "lora": { "rank": 4, "alpha": 4.0 },
  "dataset": { "path": "./data" },
  "output": { "dir": "demo", "checkpoint_every": 2 }
}
JSON
curl -sX POST localhost:3000/runs -H 'content-type: application/json' -d @/tmp/run.json
```

```json
{"id":1,"events_url":"/runs/1/events"}
```

Stream the run's events (replays from the start, then tails live):

```sh
curl -N localhost:3000/runs/1/events
```

```
id: 0
event: started
data: {"type":"started","total_steps":5}

id: 1
event: warning
data: {"type":"warning","message":"M2 BurnTrainer trains a synthetic LoRA-MLP classifier demo; real base-model + image-dataset ingestion arrives in a later milestone. Build with --features mnist and set model.base=\"mnist\" to train on MNIST."}

id: 2
event: step
data: {"type":"step","step":1,"loss":2.4849,"lr":0.0001}

...

id: 9
event: finished
data: {"type":"finished","adapter_path":"/srv/loractl/runs/demo/lora.safetensors"}
```

(Loss values vary run to run; the frame sequence and shapes are what the
contract pins. With `steps: 5` and `checkpoint_every: 2` the full stream is
`started`, `warning`, five `step`s with `checkpoint`s after steps 2 and 4,
then `finished` — ids 0 through 9. `adapter_path` is the request's relative
`"dir": "demo"` **resolved** under the server's output base, so its prefix is
whatever `LORACTL_OUTPUT_BASE` points at.)

An unknown run id returns a JSON 404:

```sh
curl -s localhost:3000/runs/99/events
```

```json
{"error":"unknown run id"}
```
