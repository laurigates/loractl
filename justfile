# Forward recipe arguments to shell bodies as real positionals ($1.., $@), so a
# recipe can pass `"$@"` through with quoting/backslashes byte-intact (the
# step-probe regexes below need this). Existing `{{...}}` interpolations are
# unaffected.
set positional-arguments

default:
    @just --list

# Build the whole workspace.
[group('dev')]
build:
    cargo build

# Install the `loractl` binary via `cargo install`, with the GPU backend
# feature detected from the host: macOS → wgpu (Metal); Linux with nvcc →
# cuda,wgpu; otherwise wgpu (Vulkan/DX12). Override with an explicit feature
# list (`just install cuda`) or `just install cpu` for the ndarray-only build.
# Runtime backend selection stays in config (`compute.backend`) — the feature
# only compiles the backend in. Feature matrix: README § Install.
# Also rewrites ~/.zfunc/_loractl from the new binary when ~/.zfunc exists.
[group('dev')]
install features="detect":
    #!/usr/bin/env bash
    set -euo pipefail
    features="{{features}}"
    if [ "$features" = "detect" ]; then
        case "$(uname -s)" in
            Darwin) features="wgpu" ;;
            *) if command -v nvcc >/dev/null 2>&1; then features="cuda,wgpu"; else features="wgpu"; fi ;;
        esac
        echo "install: detected features: $features (override: just install <features> | cpu)"
    fi
    if [ "$features" = "cpu" ]; then
        cargo install --path crates/loractl-cli
    else
        cargo install --path crates/loractl-cli --features "$features"
    fi
    if [ -d "$HOME/.zfunc" ]; then
        bin="${CARGO_INSTALL_ROOT:-${CARGO_HOME:-$HOME/.cargo}}/bin/loractl"
        completions="$("$bin" completions zsh)"
        printf '%s\n' "$completions" > "$HOME/.zfunc/_loractl"
        echo "install: refreshed ~/.zfunc/_loractl (open shells need: exec zsh)"
    fi

# Install the NVIDIA CUDA toolkit (libraries the `cuda` backend loads at run time)
# from NVIDIA's official apt repo, on the GPU host itself. The version is
# detected from the installed driver's ceiling (`nvidia-smi`'s "CUDA Version"),
# overridable: `just install-cuda 12.9`. Installs `cuda-toolkit-X-Y` ONLY —
# never the `cuda`/`cuda-drivers` metapackages, which would replace a
# distro-managed driver (on Pop!_OS that breaks the system76 driver stack; its
# own repo is no alternative, system76-cuda-latest is stuck at 11.2 < sm_89).
# Ends by symlinking nvcc into /usr/local/bin so `command -v nvcc` (and
# `just install`'s detection) sees it without shell-profile surgery.
[group('dev')]
install-cuda version="detect":
    #!/usr/bin/env bash
    set -euo pipefail
    [ "$(uname -s)" = "Linux" ] || { echo "install-cuda: Linux-only — run it on the GPU host, not from a Mac" >&2; exit 1; }
    command -v nvidia-smi >/dev/null || { echo "install-cuda: nvidia-smi not found — install the NVIDIA driver first" >&2; exit 1; }
    command -v apt-get >/dev/null || { echo "install-cuda: apt-based distros only; see https://developer.nvidia.com/cuda-downloads" >&2; exit 1; }
    version="{{version}}"
    if [ "$version" = "detect" ]; then
        if command -v nvcc >/dev/null; then
            echo "install-cuda: nvcc already present ($(nvcc --version | grep -o 'release [0-9.]*')) — pass a version explicitly to install another"
            exit 0
        fi
        version=$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | grep -o '[0-9.]*')
        [ -n "$version" ] || { echo "install-cuda: could not read the driver's CUDA ceiling from nvidia-smi" >&2; exit 1; }
        echo "install-cuda: driver supports up to CUDA $version"
    fi
    major="${version%%.*}"; minor="${version#*.}"; minor="${minor%%.*}"
    . /etc/os-release
    case " $ID ${ID_LIKE:-} " in
        *ubuntu*) repo="ubuntu$(echo "${VERSION_ID}" | tr -d .)" ;;
        *) echo "install-cuda: only Ubuntu-family distros are mapped to an NVIDIA repo (got ID=$ID); see https://developer.nvidia.com/cuda-downloads" >&2; exit 1 ;;
    esac
    if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
        wget -qO /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/${repo}/x86_64/cuda-keyring_1.1-1_all.deb"
        sudo dpkg -i /tmp/cuda-keyring.deb
    fi
    sudo apt-get update
    sudo apt-get install -y "cuda-toolkit-${major}-${minor}"
    sudo ln -sf "/usr/local/cuda-${major}.${minor}/bin/nvcc" /usr/local/bin/nvcc
    nvcc --version
    echo "install-cuda: done — 'just install' will now detect the cuda feature"

# Clean build artifacts.
[group('dev')]
clean:
    cargo clean

# Run the CLI with arbitrary args, e.g. `just run train config/examples/lora.yaml`.
[group('dev')]
run *ARGS:
    cargo run -p loractl-cli -- {{ARGS}}

# Scaffold a starter training config from a template to stdout — redirect to a
# file, e.g. `just init krea2 > config/my.yaml`. Presets: synthetic (default),
# wgpu, flow, krea2. To write directly with an overwrite guard, call the binary:
# `loractl init --preset krea2 -o config/my.yaml`.
[group('dev')]
init preset="synthetic":
    cargo run -q -p loractl-cli -- init --preset {{preset}}

# Train from a config with the real BurnTrainer (synthetic LoRA-MLP demo by default).
[group('dev')]
train config="config/examples/lora.yaml":
    cargo run -p loractl-cli -- train {{config}}

# Serve the HTTP/SSE API (bind addr via LORACTL_API_ADDR, default 127.0.0.1:3000).
# Try: curl -sX POST localhost:3000/runs -H 'content-type: application/json' -d @run.json
# then: curl -N localhost:3000/runs/1/events
[group('dev')]
serve:
    cargo run -p loractl-api

# Print shell completions, e.g. `just completions fish`.
[group('dev')]
completions shell="zsh":
    cargo run -p loractl-cli -- completions {{shell}}

# Lint with clippy, warnings-as-errors. DEFAULT features only — the `mnist`
# feature pulls the burn-dataset HTTP downloader (reqwest/tokio), so keeping it
# out of the default gate preserves an offline, fast `just lint`. The mnist code
# path is linted on demand via `just lint-mnist`. Checks formatting first.
[group('quality')]
lint: fmt-check
    cargo clippy --all-targets -- -D warnings

# Lint the opt-in mnist feature path (compiles burn-vision/reqwest/tokio; no network).
[group('quality')]
lint-mnist:
    cargo clippy -p loractl-core --all-targets --features mnist -- -D warnings

# Lint the opt-in gpt2-real feature path (compiles the ignored real-gpt2 test).
[group('quality')]
lint-gpt2-real:
    cargo clippy -p loractl-core --all-targets --features gpt2-real -- -D warnings

# Lint the opt-in qwen-vae-real feature path (compiles the ignored real-VAE test).
[group('quality')]
lint-vae-real:
    cargo clippy -p loractl-core --all-targets --features qwen-vae-real -- -D warnings

# Lint the opt-in flux2-vae-real feature path (compiles the ignored real-VAE test).
[group('quality')]
lint-flux2-vae-real:
    cargo clippy -p loractl-core --all-targets --features flux2-vae-real -- -D warnings

# Lint the opt-in qwen3vl-real feature path (compiles the ignored real-encoder test).
[group('quality')]
lint-qwen3vl-real:
    cargo clippy -p loractl-core --all-targets --features qwen3vl-real -- -D warnings

# Lint the opt-in qwen35-real feature path (compiles the ignored real MOSS-Image conditioner tests).
[group('quality')]
lint-qwen35-real:
    cargo clippy -p loractl-core --all-targets --features qwen35-real -- -D warnings

# Lint the opt-in mmdit-real feature path (compiles the ignored real-MMDiT test).
[group('quality')]
lint-mmdit-real:
    cargo clippy -p loractl-core --all-targets --features mmdit-real -- -D warnings

# Lint the opt-in `plot` feature path (#215): the loss/LR curve PNG renderer in
# loractl-cli. Pure-Rust (plotters + ab_glyph), offline, small.
[group('quality')]
lint-plot:
    cargo clippy -p loractl-cli --all-targets --features plot -- -D warnings

# Static check of .github/workflows/** (#248; CI parity: actionlint.yml). Needs
# `actionlint` on PATH (and `shellcheck` to check `run:` blocks).
[group('quality')]
lint-actions:
    actionlint

# Print the runner labels a release needs (#282; release-runners.yml starts each).
[group('maintenance')]
release-runners:
    python3 scripts/release_runner_labels.py

# Lint the opt-in wgpu GPU-backend path (M7). Compiles the cubecl/wgpu/naga
# subtree + the gated wgpu smoke test; no GPU is needed to COMPILE and nothing
# runs. Kept out of the default `just lint` so that stays offline and fast.
[group('quality')]
lint-wgpu:
    cargo clippy -p loractl-core --all-targets --features wgpu -- -D warnings

# Lint the opt-in metal GPU-backend path (native Metal shaders, bf16). Compiles
# on Linux too; running needs macOS.
[group('quality')]
lint-metal:
    cargo clippy -p loractl-core --all-targets --features metal -- -D warnings

# Lint the opt-in cuda GPU-backend path. Linux/Windows only. Neither nvcc nor a
# GPU is needed to COMPILE (the CUDA libraries are loaded at run time; the first
# build downloads a prebuilt LLVM, 320 MB in ~/.local/share/tracel) and nothing
# runs; `just test-cuda` runs the smokes on a real GPU.
[group('quality')]
lint-cuda:
    cargo clippy -p loractl-core --all-targets --features cuda -- -D warnings

# NOTE: tch has no lint recipe: burn-tch needs a linked libtorch.

# Format the workspace.
[group('quality')]
fmt:
    cargo fmt --all

# Check formatting without writing (CI parity).
[group('quality')]
fmt-check:
    cargo fmt --all -- --check

# Run tests (offline, fast — mnist not enabled).
#
# `--examples` is a SECOND invocation on purpose: cargo defaults examples to
# `test = false`, so a plain `cargo test` only *builds* them and silently skips
# any `#[cfg(test)]` they carry. The measurement examples (`bench_step`,
# `step_probe`, `quant_probe`, `decode_probe`) are load-bearing tools whose
# flag contracts CI dispatches depend on, so their tests have to actually run — the same
# examples-are-a-blind-spot problem `.claude/rules/cargo-gate-coverage.md`
# documents for `cargo build`. Keep in sync with ci.yml's test job.
[group('test')]
test:
    cargo test
    cargo test --examples

# Run the opt-in `plot` feature's offline tests (#215): the curve PNG renderer.
# Not covered by `just test` (the feature is off by default); CI's test job runs
# this too — keep them in sync.
[group('test')]
test-plot:
    cargo test -p loractl-cli --features plot

# Dead-code report: `pub` items nothing outside their own file names, plus
# manifest dependencies nothing imports. REPORTING ONLY, deliberately not part
# of `just lint` — the pub-item scan matches names textually, so it cannot see
# an item reached through type inference (`model.transformer.h[0]` never writes
# `Transformer`). On its one run in anger, 10 of 49 candidates were genuinely
# internal — so expect to reject most of what it prints. Treat the output as
# candidates and let `cargo check --all-targets` + `cargo doc` adjudicate each
# one; scripts/pub-census.sh's header documents the workflow.
#
# Deliberately NOT wired in as clippy lints, each measured on this tree:
#   unused_crate_dependencies  797 hits — fires per-target for every dep a
#                              given target does not use. Unusable.
#   unreachable_pub             26 hits — 5 are the idiomatic `pub fn` in
#                              tests/common/mod.rs, which is not a defect.
#   clippy::redundant_clone     11 hits — nursery, i.e. explicitly unstable;
#                              double-reports the same expression.
#   clippy::needless_pass_by_value  10 hits — all in the trainer entry points
#                              a future decomposition will rewrite anyway.
# Needs cargo-machete (`cargo install cargo-machete`); skipped if absent.
[group('quality')]
dead-code:
    @./scripts/pub-census.sh
    @echo
    @if command -v cargo-machete >/dev/null 2>&1; then cargo machete; else \
        echo "cargo-machete not installed — skipping the unused-dependency scan."; \
        echo "  cargo install cargo-machete"; fi

# Test-coverage summary via cargo-llvm-cov (default/offline features). Prints a
# per-file table to stdout; local only, no thresholds or CI upload. For a
# browsable report add `--html --open`; for CI add `--lcov --output-path …`.
[group('quality')]
coverage:
    cargo llvm-cov

# RustSec advisory scan of Cargo.lock (CI parity with
# .github/workflows/security-audit.yml). Accepted advisories are documented in
# .cargo/audit.toml; needs cargo-audit (`cargo install cargo-audit`).
[group('quality')]
audit:
    cargo audit

# Supply-chain gate: licenses + banned/duplicate crates + crate sources, per
# deny.toml (CI parity with the `deny` job in .github/workflows/ci.yml). Default
# features only, matching the committed Cargo.lock; advisories live in
# .cargo/audit.toml (see `just audit`), not deny.toml. Needs cargo-deny.
[group('quality')]
deny:
    cargo deny check licenses bans sources

# Anchors in hubs/*.md pin prose claims to code symbols; this fails when an
# anchored symbol's logic fingerprint moves. Cosmetic edits do not fire.
# Needs `surf` on PATH: https://github.com/Connorrmcd6/surface (see CONTRIBUTING).
# On a divergence, re-read the printed claim and fix the prose, THEN `surf verify`.
# Docs↔code drift gate (CI parity with .github/workflows/docs-drift.yml).
[group('quality')]
surf:
    surf lint
    surf check

# Run the (network + heavy) MNIST LoRA convergence proof — not part of `just test`.
[group('test')]
test-mnist:
    cargo test -p loractl-core --features mnist -- --ignored mnist_lora_converges

# Run the opt-in real-GPT-2 forward-parity test (needs `just gpt2-reference` first).
[group('test')]
test-gpt2-real:
    cargo test -p loractl-core --features gpt2-real -- --ignored real_gpt2_forward_matches_pytorch_golden

# Run the opt-in real Qwen-Image VAE parity test (needs `just vae-real-reference`
# first). --release: the real decoder is tens of GMACs; debug ndarray crawls.
[group('test')]
test-vae-real:
    cargo test --release -p loractl-core --features qwen-vae-real -- --ignored real_qwen_vae_encode_decode_matches_diffusers_golden

# Run the opt-in real FLUX.2 VAE encode parity test (needs
# `just flux2-vae-real-reference` first).
[group('test')]
test-flux2-vae-real:
    cargo test --release -p loractl-core --features flux2-vae-real --test flux2_vae_real -- --ignored

# Run the opt-in real Krea-2-Raw text-encoder parity test (needs
# `just qwen3vl-real-reference` first). --release: a 4B-parameter forward.
[group('test')]
test-qwen3vl-real:
    cargo test --release -p loractl-core --features qwen3vl-real -- --ignored real_qwen3vl_conditioning_matches_transformers_golden

# Check MOSS-Image's real tokenizer against transformers' token ids (needs
# `just moss-tokenizer-reference` first).
[group('test')]
test-moss-tokenizer-real:
    cargo test -p loractl-core --features qwen35-real --test qwen35_real -- --ignored real_moss_tokenizer_matches_transformers

# Run the opt-in real Qwen3.5-9B conditioning parity test (needs
# `just qwen35-real-reference` first). --release: a 9B-parameter forward.
[group('test')]
test-qwen35-real:
    cargo test --release -p loractl-core --features qwen35-real --test qwen35_real -- --ignored --nocapture real_moss_conditioning_matches_transformers_golden

# Run the opt-in real Krea-2-Raw MMDiT staged-parity test (needs
# `just mmdit-real-reference` first). Depth-truncated real widths — see the test docs.
[group('test')]
test-mmdit-real:
    cargo test --release -p loractl-core --features mmdit-real -- --ignored real_mmdit_truncated_forward_matches_krea2_golden

# Run the opt-in real MOSS-Image denoiser parity test (needs
# `just moss-dit-real-reference <denoiser>` first).
[group('test')]
test-moss-dit-real:
    cargo test --release -p loractl-core --test moss_dit_parity -- --ignored the_real_weights_match_upstream

# Run the opt-in real scaled-fp8 turbo proof (M15; depth-truncated like
# test-mmdit-real). Pass the path to a ComfyUI-style scaled-fp8 checkpoint,
# e.g. the local krea2_turbo_fp8_scaled.safetensors (13.1 GB).
[group('test')]
test-turbo-real fp8_path:
    LORACTL_TURBO_FP8={{fp8_path}} cargo test --release -p loractl-core --features mmdit-real -- --ignored turbo_fp8_real

# Run the wgpu GPU smokes (M7 portability + the M13 f16/grad-checkpointing
# variant) on a real GPU — Metal on Apple Silicon. The ONLY way the
# double-gated `#[ignore]`d smokes run; never fires in CI.
#
# Only the test files with such tests are built: with a GPU backend linked in,
# each test binary is ~400-500 MB, and the crate has over 70.
# `tests/gpu_recipes.rs` keeps the lists complete.
# `--no-fail-fast`: a failing file must not hide the results of the others.
[group('test')]
test-wgpu:
    cargo test --no-fail-fast -p loractl-core --features wgpu --test wgpu_smoke --test wgpu_f16_smoke --test device_failure -- --ignored wgpu

# Run the cuda GPU smokes (the synthetic f32 + grad-checkpointing smoke and
# the tiny-krea2 diffusion e2e) on a real NVIDIA GPU (Linux). The ONLY way the
# double-gated `#[ignore]`d cuda tests run; `just lint-cuda` compiles them.
# Builds only the listed test files, for the reason given above `test-wgpu`.
[group('test')]
test-cuda:
    cargo test --no-fail-fast -p loractl-core --features cuda --test cuda_smoke --test device_failure --test block_ckpt --test diffusion_trainer --test quant_mmdit --test quant_trainer -- --ignored cuda

# Train on an NVIDIA GPU through the real CLI, backend selected purely from
# config/flags. f32-only (burn#5162 broke non-f32 autodiff on cuda under 0.21).
[group('dev')]
run-cuda config="config/examples/lora.yaml":
    cargo run --release -p loractl-cli --features cuda -- train {{config}} --backend cuda

# On-box quantization validation (#96): load a real Krea-2 denoiser at full
# krea2() depth on cuda as int8 (default) or int4 and report coverage, resident
# VRAM (int8 ≈ 13–15 GB, int4 ≈ 8 GB), and real-weight dequant error.
# Linux+NVIDIA + a 24 GB GPU; needs the multi-GB checkpoint. int4: `just
# quant-probe <denoiser> int4`; MOSS-Image: `just quant-probe <denoiser> int8 moss-image`.
[group('probe')]
quant-probe denoiser quant="int8" variant="krea2":
    cargo run --release -p loractl-core --features cuda --example quant_probe -- {{denoiser}} --quant {{quant}} --variant {{variant}}

# ADR-0005 step-VRAM probe (#96, #25): run a few REAL DiffusionTrainer steps
# from a config and report peak resident VRAM per LoRA target set, so this is
# the sweep that confirms a config fits the 24 GB card. Note what Addendum 2
# corrected: retention is topology-driven, so trained-site count is NOT the
# lever it was first thought to be, and demand DOES scale with sequence
# length — i.e. with resolution (the earlier "resolution is not a lever"
# reading came from two arms that both rode the ceiling). Re-probe after
# changing resolution or targets. Linux+NVIDIA + the real
# multi-GB checkpoints; a warm encode cache skips the slow CPU encode phase.
# e.g. `just step-probe config/examples/krea2-comfyui.yaml --target 'attn\.(wq|wv)$' --steps 3`
# Args forward through `"$@"` (set positional-arguments, top of file) so a
# quoted regex like 'attn\.(wq|wv)$' or 'blocks\.\d+\.attn\.' reaches the probe
# byte-intact — a bare {{args}} interpolation would strip the quoting and
# corrupt the pattern (0 sites matched → bogus fit verdict).
[group('probe')]
step-probe *args:
    cargo run --release -p loractl-core --features cuda --example step_probe -- "$@"

# #110 step-throughput bench: time REAL training steps and report the
# RESULT/SANITY/MODEL lines. The sibling of step-probe — that one answers "does
# this config fit the card", this one "how fast does it run". Needed before any
# lever that spends throughput to buy VRAM (#158/ADR-0008) can be judged, and
# for the int8/int4 QLoRA throughput question (#96). Args forward through "$@"
# for the same quoting reason as step-probe.
# e.g. `just bench config/examples/krea2-comfyui.yaml --steps 8 --seq-len 1536`
# Pass --seq-len: without it the token count is image-only and understates
# tok_s/tflops (ms= is measured either way). See the example's header.
# cuda-only, and there is deliberately no `bench-wgpu`: the harness itself is
# backend-agnostic (it reads `compute.backend`), but a wgpu real-model run has
# nothing trustworthy to time until burn#5162 is fixed — timing a numerically
# corrupt run would produce a real number for work nobody wants. Build with
# --features wgpu by hand if that changes.
[group('probe')]
bench *args:
    cargo run --release -p loractl-core --features cuda --example bench_step -- "$@"

# #217 decode-fraction probe: time the dataset scan's pixel work (read, Lanczos3
# resize, center-crop, CHW pack) in ISOLATION: the pre-#197 loader, the current
# one serial, and its bounded-window rayon form. Prints the arms plus the
# absolute per-image deltas as RESULT/MODEL/SANITY lines. The encode phase's
# wall clock cannot resolve this (decode is ~0.05% of it); this can. CPU-only,
# no weights, runs in seconds.
# With no directory it decodes a generated synthetic set (offline smoke); for a
# real figure, point it at a fetched dataset (decode cost tracks source size):
#   just dataset-fetch tuxemon tmp/datasets/tuxemon-56 56
#   just decode-probe tmp/datasets/tuxemon-56 --images 32 --bucket 512x512
# --release matters: a debug build times an unoptimized `image` crate. Args
# forward through "$@" like the other probes.
[group('probe')]
decode-probe *args:
    cargo run --release -p loractl-core --example decode_probe -- "$@"

# The offline arm of the bench: the tiny-krea2 fixture on ndarray, no GPU. Its
# NUMBERS are meaningless (a 2-block toy at 32px) — it exists to keep the
# harness itself runnable and honest on any host. Stages a dataset copy under
# tmp/ so the checked-in fixture never grows a .loractl-cache, exactly as
# ledger-probe does.
[group('probe')]
bench-offline *args:
    rm -rf tmp/bench
    mkdir -p tmp/bench/dataset
    cp crates/loractl-core/tests/fixtures/dataset-tiny/* tmp/bench/dataset/
    cargo run --release -p loractl-core --example bench_step -- config/probes/tiny-bench.yaml "$@"

# What `step_probe` and `bench_step` do with a MOSS-Image config, offline: the
# tiny fixture on ndarray. The numbers are meaningless.
[group('probe')]
moss-probe-offline:
    rm -rf tmp/moss-probe
    mkdir -p tmp/moss-probe/dataset
    cp crates/loractl-core/tests/fixtures/dataset-tiny/* tmp/moss-probe/dataset/
    cargo run -p loractl-core --example step_probe -- config/probes/tiny-moss-image.yaml --steps 3
    cargo run -p loractl-core --example bench_step -- config/probes/tiny-moss-image.yaml

# Materialize a PINNED PUBLIC captioned dataset into loractl's image + .txt
# layout. `just dataset-fetch` with no arguments lists the registry; otherwise
# `just dataset-fetch tuxemon tmp/datasets/tuxemon-56 56`.
#
# Public and revision-pinned on purpose: #175/#178 close on before/after
# numbers, and a number measured against a folder only one person has is an
# assertion rather than a result. Entries are taken in filename order, so a
# smaller `n` is a strict PREFIX of a larger one — which is what lets the
# residency matrix vary example count and nothing else.
#
# Set HF_HOME to a roomy disk first; the default cache lands on the root disk,
# which is the one that fills (see .claude/rules/gpu-runner-failure-signatures.md).
[group('maintenance')]
dataset-fetch key="" out="" n="0":
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -z "{{key}}" ]; then exec ./scripts/fetch_dataset.py --list; fi
    out="{{out}}"
    [ -n "$out" ] || out="tmp/datasets/{{key}}-{{n}}"
    ./scripts/fetch_dataset.py --dataset "{{key}}" --out "$out" --limit "{{n}}"

# The #175/#178 on-box acceptance matrix: peak VRAM across several dataset
# sizes on BOTH sides of a revision pair, plus a bench arm so the per-step read
# the lazy loader added is priced rather than assumed.
#
# This is the measurement PR #197 explicitly did not claim — it needs the real
# 24 GB card and the multi-GB checkpoints, and #175's criterion is a SCALING
# claim ("peak no longer scales with example count"), which a single
# before/after pair cannot answer. Default is three sizes (8,24,40): two points
# always fit a line exactly, so only a third can test the linearity an
# O(dataset) bug predicts. `--sizes` overrides.
#
# Cost is one cold encode at the largest size (~8.5 min/image, measured) plus
# ~2 min per warm arm — the encode cache is shared across revisions and reused
# for every prefix, so the third point is nearly free.
#
# The card must be idle: the probe reads whole-GPU nvidia-smi, so a resident
# ComfyUI is added to every peak. The script refuses rather than report a
# poisoned number; `--free-endpoint http://127.0.0.1:8188` drops ComfyUI's idle
# weight cache without stopping it, `--stop-service comfyui.service` is the
# hammer. `--dry-run` runs the preflight alone, which is the cheap way to
# confirm a scheduled window will actually work.
#
# e.g. just residency-matrix --models-root ~/ComfyUI/models --free-endpoint http://127.0.0.1:8188
[group('probe')]
residency-matrix *args:
    ./scripts/residency-matrix.sh "$@"

# burn#5332 follow-up: does burn-flex match threaded burn-ndarray on the CPU
# matmul the dataset-encode phase is bound by? burn's maintainers plan to
# deprecate burn-ndarray in favour of burn-flex and asked exactly this, so the
# answer has to be a measurement rather than a preference.
#
# Runs five arms of `examples/cpu_backend_probe.rs`. The backend and SIMD are
# Cargo features; threading is capped at run time:
#
#   1. ndarray, 1 thread   (RAYON_NUM_THREADS=1 MATMUL_NUM_THREADS=1)
#   2. ndarray, all cores  (the config the library ships today)
#   3. flex, 1 thread      (--features flex, RAYON_NUM_THREADS=1)
#   4. flex, all cores     (--features flex)
#   5. flex, SIMD          (--features flex-simd)
#
# CPU-only and GPU-free, so it runs anywhere — but run it on the 24-core box if
# the numbers are going anywhere public, since the figures already on burn#5332
# (94.2 ms scalar / 32.0 ms threaded at seq 512, hidden 2560) were measured
# there and a comparison across hosts is not a comparison. --release always:
# a debug-profile GEMM measures rustc, not the backend.
#
# e.g. `just flex-probe --seq 512 --hidden 2560 --iters 20`
[group('probe')]
flex-probe *args:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "=== arm 1/5: ndarray, single thread ==="
    RAYON_NUM_THREADS=1 MATMUL_NUM_THREADS=1 cargo run --release -p loractl-core --example cpu_backend_probe -- "$@"
    echo "=== arm 2/5: ndarray, all cores ==="
    cargo run --release -p loractl-core --example cpu_backend_probe -- "$@"
    echo "=== arm 3/5: flex, single thread ==="
    RAYON_NUM_THREADS=1 cargo run --release -p loractl-core --features flex --example cpu_backend_probe -- "$@"
    echo "=== arm 4/5: flex, all cores ==="
    cargo run --release -p loractl-core --features flex --example cpu_backend_probe -- "$@"
    echo "=== arm 5/5: flex, all cores + simd ==="
    cargo run --release -p loractl-core --features flex-simd --example cpu_backend_probe -- "$@"

# Lint the opt-in flex probe path (compiles burn-flex + the probe; nothing runs).
[group('quality')]
lint-flex:
    cargo clippy -p loractl-core --all-targets --features flex-simd -- -D warnings

# #132 retention-ledger validation (offline, ndarray): run both checkpointing
# arms over the tiny-krea2 fixture with the ledger enabled, then report each.
# Stages a dataset copy under tmp/ so the checked-in fixture never grows a
# .loractl-cache.
#
# DEGRADED WITHOUT THE FORK PIN: burn's Computed/DROP/BUILD event lines came
# from a burn-autodiff fork pinned via the workspace [patch.crates-io] block,
# removed once #132 closed. As it stands this recipe writes only loractl's own
# PHASE markers, and scripts/ledger-report.py aggregates whatever is present.
# TO BRING IT BACK: the fork branch (laurigates/burn @
# feat/retention-ledger-v0.21) is v0.21-based and this workspace is on 0.22, so
# its two ledger commits (12b0ba1e, 07c099e8) have to be ported first. Then
# restore PR #133's [patch.crates-io] block for the WHOLE burn workspace, not
# just burn-autodiff, or the Backend traits stop unifying, plus deny.toml's
# matching allow-git entry.
[group('probe')]
ledger-probe:
    rm -rf tmp/ledger-probe
    mkdir -p tmp/ledger-probe/dataset
    cp crates/loractl-core/tests/fixtures/dataset-tiny/* tmp/ledger-probe/dataset/
    LORACTL_RETENTION_LEDGER=tmp/ledger-probe/balanced.ledger cargo run --release -p loractl-core --example step_probe -- config/probes/tiny-ledger-balanced.yaml
    LORACTL_RETENTION_LEDGER=tmp/ledger-probe/nockpt.ledger cargo run --release -p loractl-core --example step_probe -- config/probes/tiny-ledger-nockpt.yaml
    python3 scripts/ledger-report.py tmp/ledger-probe/balanced.ledger
    python3 scripts/ledger-report.py tmp/ledger-probe/nockpt.ledger

# End-to-end acceptance #1: train on the GPU through the real CLI, backend
# selected purely from config (`compute.backend: wgpu`). Metal on this Mac.
[group('dev')]
run-wgpu config="config/examples/lora-wgpu.yaml":
    cargo run -p loractl-cli --features wgpu -- train {{config}}

# Regenerate the PyTorch golden fixture for the numerics test (needs torch via uv).
[group('maintenance')]
reference:
    uv run reference/lora_reference.py > crates/loractl-core/tests/golden/lora_toy.json

# Regenerate the per-block int8 quantization golden (#96; torch via uv, no network).
[group('maintenance')]
quant-reference:
    uv run reference/quant_reference.py

# Regenerate the per-block int4 (Q4S) quantization golden (#96; torch via uv, no network).
[group('maintenance')]
quant-int4-reference:
    uv run reference/quant_int4_reference.py

# Regenerate the BurnTrainer step-loss golden (#49 H9; needs torch via uv).
#
# Two-stage, unlike the other references: burn's frozen base, LoRA `A` init, and
# synthetic dataset all come out of its seeded ChaCha RNG, which PyTorch cannot
# reproduce — so torch cannot DERIVE the run's inputs, it has to be GIVEN them.
# Stage 1 dumps burn's actual init + batches (~5 MB, throwaway); stage 2 replays
# the same training loop in torch over that dump and emits the small loss golden,
# which is the only artifact that lands in git.
[group('maintenance')]
burn-trainer-reference:
    #!/usr/bin/env bash
    set -euo pipefail
    dump="$(mktemp -d)"
    trap 'rm -rf "$dump"' EXIT
    cargo run -q -p loractl-core --example dump_synthetic_run -- "$dump"
    uv run reference/burn_trainer_reference.py --dump "$dump" > "$dump/golden.json"
    mv "$dump/golden.json" crates/loractl-core/tests/golden/burn_trainer_steps.json

# Regenerate the kohya-ss export golden fixture (numpy only, no torch/network).
[group('maintenance')]
export-reference:
    uv run reference/lora_export_reference.py > crates/loractl-core/tests/golden/lora_export.json

# Regenerate the ComfyUI Krea 2 LoRA-key contract golden (#137). Downloads
# comfy/utils.py + comfy/lora.py at a pinned commit; no torch. Fails loudly if
# upstream drops an alias the export depends on — bump COMFY_COMMIT in the
# script deliberately, and re-read the Krea2 branch when you do.
[group('maintenance')]
krea2-lora-keys-reference:
    uv run reference/krea2_lora_keys_reference.py --out crates/loractl-core/tests/golden

# Regenerate the optim.schedule golden from diffusers' own schedule code at a
# pinned tag (#247). Pure-Python AST extraction; no torch.
[group('maintenance')]
lr-schedule-reference:
    uv run reference/lr_schedule_reference.py > crates/loractl-core/tests/golden/lr_schedule.json

# Regenerate the training-adapter merge-at-load golden (#83; numpy only, no
# torch/network). Pins the `W += (alpha/rank)·B·A` merge math + layout convention.
[group('maintenance')]
training-adapter-merge-reference:
    uv run reference/training_adapter_merge_reference.py > crates/loractl-core/tests/golden/training_adapter_merge.json

# Regenerate the flow-matching golden fixture for the M8 numerics test (needs torch via uv).
[group('maintenance')]
flow-reference:
    uv run reference/flow_reference.py > crates/loractl-core/tests/golden/flow_toy.json

# Regenerate the checked-in tiny-GPT-2 parity fixture (weights + golden; torch via uv).
[group('maintenance')]
gpt2-tiny-reference:
    uv run reference/gpt2_tiny_reference.py --out crates/loractl-core/tests/fixtures

# Download real gpt2 + generate its (uncommitted) golden for the opt-in parity test.
[group('maintenance')]
gpt2-reference:
    uv run reference/gpt2_reference.py --out crates/loractl-core/tests/fixtures

# Regenerate the checked-in tiny Qwen-Image VAE parity fixture (weights + golden;
# torch + diffusers via uv, no network — the tiny VAE is constructed locally).
[group('maintenance')]
vae-reference:
    uv run reference/qwen_vae_reference.py --out crates/loractl-core/tests/fixtures

# Download the real Qwen/Qwen-Image VAE (the checkpoint Krea 2 wraps) + generate
# its (uncommitted) f32 safetensors + golden for the opt-in parity test.
[group('maintenance')]
vae-real-reference:
    uv run reference/qwen_vae_reference.py --real --out crates/loractl-core/tests/fixtures

# Regenerate the checked-in ComfyUI-native (Qwen/WAN) keyed tiny VAE fixture by
# re-keying the tiny diffusers fixture (numpy + safetensors only, no torch/
# network); self-verifies the rename against diffusers' own converter.
[group('maintenance')]
vae-native-reference:
    uv run reference/qwen_vae_native_reference.py --out crates/loractl-core/tests/fixtures

# Regenerate the checked-in tiny FLUX.2 VAE fixture, both key layouts (torch +
# diffusers via uv; fetches BFL's pinned autoencoder source).
[group('maintenance')]
flux2-vae-reference:
    uv run reference/flux2_vae_reference.py --out crates/loractl-core/tests/fixtures

# Download both real FLUX.2 VAE files from Comfy-Org/MOSS-Image + generate their
# (uncommitted) golden for the opt-in parity test.
[group('maintenance')]
flux2-vae-real-reference:
    uv run reference/flux2_vae_reference.py --real --out crates/loractl-core/tests/fixtures

# Regenerate the checked-in tiny Qwen3-VL parity fixture (weights + golden;
# torch + transformers via uv, no network — the tiny model is constructed locally).
[group('maintenance')]
qwen3vl-reference:
    uv run reference/qwen3vl_reference.py --out crates/loractl-core/tests/fixtures

# Download krea/Krea-2-Raw's text_encoder + tokenizer (~8.9 GB bf16, re-saved
# f32 ~18 GB) + generate its (uncommitted) goldens for the opt-in parity test.
[group('maintenance')]
qwen3vl-real-reference:
    uv run reference/qwen3vl_reference.py --real --out crates/loractl-core/tests/fixtures

# Regenerate the checked-in tiny Qwen3.5 fixture for MOSS-Image's conditioner
# (weights, tokenizer, goldens; fetches one pinned chat template, torch via uv).
[group('maintenance')]
qwen35-reference:
    uv run reference/qwen35_reference.py --out crates/loractl-core/tests/fixtures

# Fetch MOSS-Image's real tokenizer (20 MB, pinned, uncommitted) and regenerate
# the checked-in token ids.
[group('maintenance')]
moss-tokenizer-reference:
    uv run reference/qwen35_reference.py --real-tokenizer --out crates/loractl-core/tests/fixtures

# Generate the (uncommitted) goldens of the real Qwen3.5-9B text encoder for the
# opt-in parity test. Downloads 18 GB, or pass `--model-dir <MOSS-Image-Base>`.
[group('maintenance')]
qwen35-real-reference *args:
    uv run reference/qwen35_reference.py --real --out crates/loractl-core/tests/fixtures {{args}}

# Regenerate the checked-in tiny MMDiT parity fixture (weights + golden;
# downloads krea-ai/krea-2's mmdit.py at a pinned commit; torch via uv).
[group('maintenance')]
mmdit-reference:
    uv run reference/mmdit_reference.py --out crates/loractl-core/tests/fixtures

# Regenerate the checked-in Krea 2 sampler golden from the tiny MMDiT weights
# (downloads krea-ai/krea-2's sampling.py at a pinned commit; torch via uv).
[group('maintenance')]
krea2-sample-reference:
    uv run reference/krea2_sample_reference.py

# Download krea/Krea-2-Raw's raw.safetensors (26.3 GB, kept for M14) +
# generate the (uncommitted) depth-truncated real-width fixture + golden.
[group('maintenance')]
mmdit-real-reference:
    uv run reference/mmdit_reference.py --real --out crates/loractl-core/tests/fixtures

# Regenerate the checked-in tiny-krea2 composed bundle + tiny dataset (M14;
# torch/diffusers/transformers via uv, no network).
[group('maintenance')]
krea2-reference:
    uv run reference/krea2_reference.py

# Regenerate the checked-in fp8 goldens + fp8 tiny fixtures (M15: LUT, dequant
# cases, fp8 tiny-mmdit + golden, tiny-krea2 turbo_fp8 twins). Downloads the
# pinned mmdit.py at regen time only; torch/transformers/diffusers via uv.
[group('maintenance')]
fp8-reference:
    uv run reference/fp8_reference.py --out crates/loractl-core/tests/fixtures

# Regenerate the LoRA `__metadata__` consumer-contract golden — the metadata
# keys AUTOMATIC1111's Lora extension reads, extracted from PINNED upstream
# source (tag v1.10.1) rather than transcribed. Needs network; the emitted
# golden keeps `tests/lora_metadata_keys.rs` offline.
[group('maintenance')]
lora-metadata-keys-reference:
    uv run reference/lora_metadata_keys_reference.py --out crates/loractl-core/tests/golden

# Regenerate the MOSS-Image denoiser fixture from the official model at a pinned
# commit, checked against ComfyUI's port (requires uv and network).
[group('maintenance')]
moss-dit-reference:
    uv run reference/moss_dit_reference.py --out crates/loractl-core/tests/fixtures

# Regenerate the tiny MOSS-Image bundle and its training golden: a LoRA trained by
# PyTorch on the official model class (requires uv and network).
[group('maintenance')]
moss-image-train-reference:
    uv run reference/moss_image_train_reference.py --out crates/loractl-core/tests/fixtures

# Generate the (uncommitted) real-weight MOSS-Image golden from a downloaded
# single-file denoiser, truncated to its first blocks (requires uv and network).
[group('maintenance')]
moss-dit-real-reference denoiser:
    uv run reference/moss_dit_real_reference.py {{ quote(denoiser) }} --out crates/loractl-core/tests/fixtures

# Regenerate the key map ComfyUI builds for a MOSS-Image LoRA, from its source at
# a pinned commit (requires uv and network).
[group('maintenance')]
moss-lora-keys-reference:
    uv run reference/moss_lora_keys_reference.py --out crates/loractl-core/tests/golden

# Regenerate the MOSS-Image flow conventions golden from ComfyUI, DiffSynth-Studio
# and KohakuMossTrainer at pinned commits (requires uv and network).
[group('maintenance')]
moss-flow-reference:
    uv run reference/moss_flow_reference.py --out crates/loractl-core/tests/golden
