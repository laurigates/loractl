# Changelog

## [2.4.0](https://github.com/laurigates/loractl/compare/v2.3.0...v2.4.0) (2027-01-01)


### Features

* **cli:** train from a dataset folder and caption it first ([#329](https://github.com/laurigates/loractl/issues/329)) ([e2a8f8d](https://github.com/laurigates/loractl/commit/e2a8f8d8fcf646a766da32976639783468e13f82))


### Performance Improvements

* **core:** dequantize scaled-fp8 weights on all cores ([#324](https://github.com/laurigates/loractl/issues/324)) ([02b8cf1](https://github.com/laurigates/loractl/commit/02b8cf14472b16aac062ecba2f3bfeb7caca1630))

## [2.3.0](https://github.com/laurigates/loractl/compare/v2.2.0...v2.3.0) (2026-12-31)


### Features

* **cli:** keep drafting captions after a failure and report them all ([#326](https://github.com/laurigates/loractl/issues/326)) ([836425e](https://github.com/laurigates/loractl/commit/836425ecd778acab8a40d44283e3ca3050c97fe2))


### Bug Fixes

* **cli:** stop saving captioner refusals as captions ([#328](https://github.com/laurigates/loractl/issues/328)) ([891def5](https://github.com/laurigates/loractl/commit/891def57b7f0d94f5c8c276d8890b83963cb376b))

## [2.2.0](https://github.com/laurigates/loractl/compare/v2.1.0...v2.2.0) (2026-12-30)


### Features

* **core:** sample images while a Krea 2 LoRA trains ([#321](https://github.com/laurigates/loractl/issues/321)) ([4924b3b](https://github.com/laurigates/loractl/commit/4924b3b6b190da930e5a41bb6f4156ee55383545))

## [2.1.0](https://github.com/laurigates/loractl/compare/v2.0.0...v2.1.0) (2026-12-28)


### Features

* **core:** merge the training adapter into a quantized base ([#319](https://github.com/laurigates/loractl/issues/319)) ([9a2dea6](https://github.com/laurigates/loractl/commit/9a2dea6a41e0ad1638d9b3e67f0c8d87f9242e8a)), refs [#297](https://github.com/laurigates/loractl/issues/297)
* **trainer:** stop a run between steps and keep its progress ([24f3948](https://github.com/laurigates/loractl/commit/24f39485dcf5403919e04bb8a52096f79e069bd8)), refs [#297](https://github.com/laurigates/loractl/issues/297)


### Bug Fixes

* **core:** compute RoPE tables from host positions ([7cddf19](https://github.com/laurigates/loractl/commit/7cddf19bd2de23e41538226f401166663509533d))

## [2.0.0](https://github.com/laurigates/loractl/compare/v1.3.0...v2.0.0) (2026-12-27)


### ⚠ BREAKING CHANGES

* **core:** the candle backend is gone, use compute.backend: metal for bf16 on Apple Silicon. The minimum Rust version is 1.95. One process can use only one float precision per device.

### Features

* **core:** move to burn 0.22 ([#307](https://github.com/laurigates/loractl/issues/307)) ([f4734f2](https://github.com/laurigates/loractl/commit/f4734f2bff265a0f33f7c92ebd50be43e430cb31)), refs [#79](https://github.com/laurigates/loractl/issues/79)


### Bug Fixes

* **core:** load ComfyUI's full-precision Qwen3-VL text encoder ([32aada1](https://github.com/laurigates/loractl/commit/32aada1f7815a6c9067b3dce556c346527da2762))

## [1.3.0](https://github.com/laurigates/loractl/compare/v1.2.0...v1.3.0) (2026-12-24)


### Features

* **core:** record every run and a dataset hash in adapter metadata ([#310](https://github.com/laurigates/loractl/issues/310)) ([9188234](https://github.com/laurigates/loractl/commit/91882347a8e1636d1769845cf3441362c0b300ca)), refs [#296](https://github.com/laurigates/loractl/issues/296) [#297](https://github.com/laurigates/loractl/issues/297)


### Bug Fixes

* **trainer:** stop on a failed GPU task before saving weights ([#305](https://github.com/laurigates/loractl/issues/305)) ([33e1364](https://github.com/laurigates/loractl/commit/33e136420a23f897277f40cc2e3373f0c1054d39))

## [1.2.0](https://github.com/laurigates/loractl/compare/v1.1.0...v1.2.0) (2026-12-23)


### Features

* **dataset:** add per-tag caption dropout over cached variants ([#306](https://github.com/laurigates/loractl/issues/306)) ([64e0e4a](https://github.com/laurigates/loractl/commit/64e0e4a62617fd234d16f3f1e94f5683202d2c53))
* **trainer:** keep the final step as a numbered checkpoint ([#301](https://github.com/laurigates/loractl/issues/301)) ([12c8fe7](https://github.com/laurigates/loractl/commit/12c8fe718135539c4d9e0ce53562489ee407a7a0))


### Bug Fixes

* **core:** reject bad configs, busy output directories and int8 files up front ([#299](https://github.com/laurigates/loractl/issues/299)) ([0c8fdfd](https://github.com/laurigates/loractl/commit/0c8fdfdea89a23849a2768a4eba6c79199160cc7))
* **trainer:** protect adapters and checkpoints when a run is resumed or fails ([#298](https://github.com/laurigates/loractl/issues/298)) ([e67e700](https://github.com/laurigates/loractl/commit/e67e7003e103d3f6aa50bf182e037d6c22803383))


### Performance Improvements

* **core:** encode only live caption tokens; curves across resume, hosting fixes ([#300](https://github.com/laurigates/loractl/issues/300)) ([13f9715](https://github.com/laurigates/loractl/commit/13f9715c93d41f7d95e4daeed0b10e9b596e0c26))

## [1.1.0](https://github.com/laurigates/loractl/compare/v1.0.0...v1.1.0) (2026-12-22)


### Features

* **cli:** add captions check for dataset caption problems ([#291](https://github.com/laurigates/loractl/issues/291)) ([c87224c](https://github.com/laurigates/loractl/commit/c87224caecc3805381c6e9708aebe7ed3ff39e49))
* **cli:** add captions draft, driven by a user-supplied captioner ([#293](https://github.com/laurigates/loractl/issues/293)) ([c155e9e](https://github.com/laurigates/loractl/commit/c155e9e84b960e4ab2190f0a37726ffa68f9546f))
* **core:** key the dataset cache by content and add cache prune ([#290](https://github.com/laurigates/loractl/issues/290)) ([3614c88](https://github.com/laurigates/loractl/commit/3614c88131fde89c397b78283089d8cd6009d22a))


### Bug Fixes

* **ci:** build Apple Silicon releases on macos-15 ([#295](https://github.com/laurigates/loractl/issues/295)) ([a63c294](https://github.com/laurigates/loractl/commit/a63c2944cda84097bff51b9b3bb57966d606004b))
* **cli:** refresh zsh completions on just install ([#294](https://github.com/laurigates/loractl/issues/294)) ([db0b059](https://github.com/laurigates/loractl/commit/db0b0599edf932f40f51152b8e6d21691e9ac995))

## [1.0.0](https://github.com/laurigates/loractl/compare/v0.24.0...v1.0.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* **config:** a config file, env var under a config section, or POST /runs body carrying a key the schema does not know is now rejected (load error / HTTP 422) instead of silently ignored.
* **api:** API requests must give dataset and model paths relative to LORACTL_INPUT_BASE; absolute paths are rejected with 400.

### Features

* **config:** reject unknown keys across the TrainConfig schema ([4947733](https://github.com/laurigates/loractl/commit/4947733147689a1c05ce6fd6a49e31be132fde17)), closes [#246](https://github.com/laurigates/loractl/issues/246)
* **trainer:** report the observed caption-dropout count before the first step ([#276](https://github.com/laurigates/loractl/issues/276)) ([6cdcfc1](https://github.com/laurigates/loractl/commit/6cdcfc1c9b1ee53496e45aea0e766ec8cbfe53b1)), closes [#251](https://github.com/laurigates/loractl/issues/251)


### Bug Fixes

* **api:** confine dataset and model paths under LORACTL_INPUT_BASE ([#277](https://github.com/laurigates/loractl/issues/277)) ([83d40c2](https://github.com/laurigates/loractl/commit/83d40c2ea1b2756e13e0230c00fd0f639faacae1)), closes [#224](https://github.com/laurigates/loractl/issues/224)
* **core:** keep the HF token on same-host redirects; strip a BOM from token files ([#272](https://github.com/laurigates/loractl/issues/272)) ([b269bb6](https://github.com/laurigates/loractl/commit/b269bb69a3e98ffb3a84808346efc7a6c93f6af3)), closes [#249](https://github.com/laurigates/loractl/issues/249)
* **deps:** bump url to 2.5.9 and rustix to 1.1.6 ([a142ffa](https://github.com/laurigates/loractl/commit/a142ffa2cb4fba5e17e00d739c7f018f27618ba0))
* **mcp:** expand GITHUB_PERSONAL_ACCESS_TOKEN with ${VAR} syntax ([#271](https://github.com/laurigates/loractl/issues/271)) ([6118c62](https://github.com/laurigates/loractl/commit/6118c627e6049921b2a7d4bea6548eabfd0790aa)), closes [#261](https://github.com/laurigates/loractl/issues/261)

## [0.24.0](https://github.com/laurigates/loractl/compare/v0.23.0...v0.24.0) (2026-10-29)


### Features

* **release:** ship prebuilt binaries and a Homebrew formula ([#259](https://github.com/laurigates/loractl/issues/259)) ([3e9daea](https://github.com/laurigates/loractl/commit/3e9daeae7b08f2b7a5a25510448fcc45d38e1efd))

## [0.23.0](https://github.com/laurigates/loractl/compare/v0.22.1...v0.23.0) (2026-10-23)


### Features

* **cli:** opt-in loss/LR curve PNG (plot feature) ([#241](https://github.com/laurigates/loractl/issues/241)) ([e75ff61](https://github.com/laurigates/loractl/commit/e75ff611f12e24d7faf79548c05aeceae2766ce4))
* **dataset:** caption dropout (dataset.caption_dropout_rate) ([#245](https://github.com/laurigates/loractl/issues/245)) ([830eff8](https://github.com/laurigates/loractl/commit/830eff85865b31e0d68a417bbe95783593c3f65a))
* **trainer:** learning-rate schedules with warmup (optim.schedule) ([#242](https://github.com/laurigates/loractl/issues/242)) ([3461cf2](https://github.com/laurigates/loractl/commit/3461cf29cd356988f3dcab4d7cd280454c13d66a))


### Bug Fixes

* **core:** authenticate HF tokenizer fetch and fail fast before checkpoint load ([#240](https://github.com/laurigates/loractl/issues/240)) ([5362b4c](https://github.com/laurigates/loractl/commit/5362b4ccc8b206f032fc241ad9825592aef81500))


### Performance Improvements

* **core:** decode-probe example times the dataset decode fraction in isolation ([#244](https://github.com/laurigates/loractl/issues/244)) ([a967e89](https://github.com/laurigates/loractl/commit/a967e89d1c9f56b688531debcefc0e0aced71c3a))

## [0.22.1](https://github.com/laurigates/loractl/compare/v0.22.0...v0.22.1) (2026-09-22)


### Bug Fixes

* **core:** migrate chunks_exact to as_chunks for clippy 1.98 ([#229](https://github.com/laurigates/loractl/issues/229)) ([8656e4b](https://github.com/laurigates/loractl/commit/8656e4be2c8c954384cefaa47fa951a1325fa4c7))
* **mcp:** launch PAL via uvx from PyPI ([#232](https://github.com/laurigates/loractl/issues/232)) ([8455e56](https://github.com/laurigates/loractl/commit/8455e5628e3c2216fef184b6d8d9ac5d78f8dbc9))

## [0.22.0](https://github.com/laurigates/loractl/compare/v0.21.0...v0.22.0) (2026-08-14)


### Features

* **bench:** CPU-backend probe — flex vs threaded ndarray (burn[#5332](https://github.com/laurigates/loractl/issues/5332) follow-up) ([#225](https://github.com/laurigates/loractl/issues/225)) ([58897f7](https://github.com/laurigates/loractl/commit/58897f704b1361ebb28d83bf7af1e7d3b48ff44b))

## [0.21.0](https://github.com/laurigates/loractl/compare/v0.20.0...v0.21.0) (2026-08-10)


### Features

* **bench:** N-point scaling arms for the residency matrix — three points for the price of two ([#205](https://github.com/laurigates/loractl/issues/205)) ([cc611de](https://github.com/laurigates/loractl/commit/cc611ded4f289339015721859025b8bd70663629))
* **bench:** N-point scaling arms, one shared cold encode — three points for the price of two ([cc611de](https://github.com/laurigates/loractl/commit/cc611ded4f289339015721859025b8bd70663629)), closes [#175](https://github.com/laurigates/loractl/issues/175)
* **core:** rebuild the dataset pipeline — O(batch) residency, bucket fitting, grid mode, parallel decode ([#197](https://github.com/laurigates/loractl/issues/197)) ([ea5733e](https://github.com/laurigates/loractl/commit/ea5733ed89049e9aebdf33d0dc32d3a16ae7f998))


### Bug Fixes

* **bench:** --dry-run must not stop the service it is only asking about ([#208](https://github.com/laurigates/loractl/issues/208)) ([836ca4c](https://github.com/laurigates/loractl/commit/836ca4c0d5e1b92ed5f2bdfebf7c7e3a105078d0)), closes [#175](https://github.com/laurigates/loractl/issues/175)


### Performance Improvements

* **bench:** parallelize the residency matrix's encode phase (~8.7x) ([#216](https://github.com/laurigates/loractl/issues/216)) ([d169fb4](https://github.com/laurigates/loractl/commit/d169fb4cd8c473780c0d6d02a723f60ef6722c0b))
* **core:** enable burn-ndarray multi-threads — ~8.5x on the CPU encode phase ([#211](https://github.com/laurigates/loractl/issues/211)) ([462dc93](https://github.com/laurigates/loractl/commit/462dc9306083bc80793115e0258441af5394508d)), closes [#209](https://github.com/laurigates/loractl/issues/209)

## [0.20.0](https://github.com/laurigates/loractl/compare/v0.19.1...v0.20.0) (2026-08-08)


### Features

* **bench:** harness for the two on-box acceptance criteria PR [#197](https://github.com/laurigates/loractl/issues/197) could not claim ([c192d16](https://github.com/laurigates/loractl/commit/c192d16c11d88b85ae6bd08f87dd6289ac4e38ed))


### Bug Fixes

* **bench:** absolute paths per arm, and refuse to score a matrix that never ran ([de5c6d8](https://github.com/laurigates/loractl/commit/de5c6d88d58e598e24cd84ce283cd74429fc3b48))
* **bench:** encode phases interleave — the wall-time extractor measured 17ms of a 78min phase ([d45f295](https://github.com/laurigates/loractl/commit/d45f295f317286dc5c2e539a009f66850116ce41))
* **bench:** pin the tokenizer per arm — krea/Krea-2-Raw is gated now ([260c53f](https://github.com/laurigates/loractl/commit/260c53f8db69bab3d48e1c3d03083cb324c6622f))
* **core:** explicit resume, a measured-fit advisory, and tokenizer-derived caption lengths ([#199](https://github.com/laurigates/loractl/issues/199)) ([073f23b](https://github.com/laurigates/loractl/commit/073f23b1b8e24cc95a0db37e1ec32ac7689d9d30))

## [0.19.1](https://github.com/laurigates/loractl/compare/v0.19.0...v0.19.1) (2026-08-04)


### Bug Fixes

* **bench:** pass the bench's real paths as flags, not LORACTL_ env vars ([#192](https://github.com/laurigates/loractl/issues/192)) ([6255438](https://github.com/laurigates/loractl/commit/6255438feec92305af06642d27535cabf2e0dfcf))

## [0.19.0](https://github.com/laurigates/loractl/compare/v0.18.0...v0.19.0) (2026-07-31)


### Features

* **cli:** add -v/-q verbosity and report setup phases during training ([220bc8c](https://github.com/laurigates/loractl/commit/220bc8cd9ecf72eeaa4fc391ff4bc43d6073e0e8))


### Bug Fixes

* **cli:** close countable phases, route progress to stderr, pin the -v ladder ([22e842d](https://github.com/laurigates/loractl/commit/22e842d1881aa8c78e6338c3f2c0f490dd8efc23))
* **trainer:** end the run on a negative MSE — the visible signature of a swallowed OOM ([7e58981](https://github.com/laurigates/loractl/commit/7e589815d151da5f98d1eb49e07c291ce2056bad))
* **trainer:** type check_step_loss's step as u64, matching the loop counter ([4faffb3](https://github.com/laurigates/loractl/commit/4faffb3c4cbd54f296a1dc3bd303683ce8dd4fb0))

## [0.18.0](https://github.com/laurigates/loractl/compare/v0.17.0...v0.18.0) (2026-07-27)


### Features

* **core:** time real training steps — the [#110](https://github.com/laurigates/loractl/issues/110) bench adapter and driver ([#161](https://github.com/laurigates/loractl/issues/161)) ([eb546ea](https://github.com/laurigates/loractl/commit/eb546ea9762a421e7917e278c061c7838ddebb99))

## [0.17.0](https://github.com/laurigates/loractl/compare/v0.16.0...v0.17.0) (2026-07-26)


### Features

* **core:** embed LoRA metadata (trigger words, training record) in exports ([bc02d60](https://github.com/laurigates/loractl/commit/bc02d60438b66307cb730bcf716156005a24638f))


### Bug Fixes

* **core:** f32 metadata precision, checkpoint semantics, consumer contract ([0b2f16c](https://github.com/laurigates/loractl/commit/0b2f16c60cd734caa7850c79ac6a454e3f30eee6))

## [0.16.0](https://github.com/laurigates/loractl/compare/v0.15.0...v0.16.0) (2026-07-24)


### Features

* **api:** expose GPU backend feature passthrough (wgpu/candle/cuda/tch) ([#151](https://github.com/laurigates/loractl/issues/151)) ([0b1ccae](https://github.com/laurigates/loractl/commit/0b1ccae404f593d60a6789bc33b3f030d0dbb705))

## [0.15.0](https://github.com/laurigates/loractl/compare/v0.14.0...v0.15.0) (2026-07-23)


### Features

* **trainer:** optional Krea-2-Turbo training-adapter merge-at-load ([#83](https://github.com/laurigates/loractl/issues/83)) ([1600ba3](https://github.com/laurigates/loractl/commit/1600ba340cd8350d8706a6504523b9db871a7bd4))


### Bug Fixes

* **trainer:** address [#83](https://github.com/laurigates/loractl/issues/83) review — widen merge scope, real-adapter alpha, frozen base ([958f762](https://github.com/laurigates/loractl/commit/958f7622dd4ff78fcc96a9086be3df7ab38de91b))


### Performance Improvements

* **trainer:** read training-adapter alpha metadata header-only ([#83](https://github.com/laurigates/loractl/issues/83) review) ([66f27b7](https://github.com/laurigates/loractl/commit/66f27b759288acf20167fb334615807e9535ff5b))

## [0.14.0](https://github.com/laurigates/loractl/compare/v0.13.0...v0.14.0) (2026-07-22)


### Features

* **brand:** add loractl logo and GitHub asset set ([7110bce](https://github.com/laurigates/loractl/commit/7110bce8c017347395a9552943256dbafbd5fecd))

## [0.13.0](https://github.com/laurigates/loractl/compare/v0.12.0...v0.13.0) (2026-07-19)


### Features

* **core:** block-level gradient checkpointing for the MMDiT trunk ([#134](https://github.com/laurigates/loractl/issues/134)) ([#135](https://github.com/laurigates/loractl/issues/135)) ([a1964af](https://github.com/laurigates/loractl/commit/a1964af5f102d7da070cf9e35c4ead7d2c4d54f4))
* **core:** retention-ledger attribution wiring ([#132](https://github.com/laurigates/loractl/issues/132)) ([b7be0b8](https://github.com/laurigates/loractl/commit/b7be0b898c7ca4c0a1a1e8cf9baf601e9a0cb5fd))
* **quant:** chunk large frozen-base dequants into row chunks ([#128](https://github.com/laurigates/loractl/issues/128)) ([#130](https://github.com/laurigates/loractl/issues/130)) ([5bc9902](https://github.com/laurigates/loractl/commit/5bc9902eec12456f139c89c00be8069c6bd849ae))


### Bug Fixes

* **core:** retention-ledger review fixes — deny allowlist, per-step report ([d112876](https://github.com/laurigates/loractl/commit/d11287604aa3df672c1c6bf73ed08f8429db43ec))

## [0.12.0](https://github.com/laurigates/loractl/compare/v0.11.0...v0.12.0) (2026-07-18)


### Features

* **core:** ADR-0005 step-VRAM probe + memory-lever configs ([#126](https://github.com/laurigates/loractl/issues/126)) ([f5bf4aa](https://github.com/laurigates/loractl/commit/f5bf4aad629106482285f48926e4c4c8f8a26fec))

## [0.11.0](https://github.com/laurigates/loractl/compare/v0.10.0...v0.11.0) (2026-07-18)


### Features

* **bench:** scaffold loractl-bench measurement harness crate ([#115](https://github.com/laurigates/loractl/issues/115)) ([d5fa97b](https://github.com/laurigates/loractl/commit/d5fa97b7002ad8c76c1ab607bfab3157f27b7073))
* **cli:** per-component model path-override flags ([#108](https://github.com/laurigates/loractl/issues/108)) ([42d219b](https://github.com/laurigates/loractl/commit/42d219bd53c5ab64a4cece458f5cbdb4bc765aad))
* **core:** QuantMatmulT-backward GPU diagnostic (quant_grad_compare) ([#114](https://github.com/laurigates/loractl/issues/114)) ([c3f0c76](https://github.com/laurigates/loractl/commit/c3f0c765ace0964d892d577e5dca386fd5739396))
* **flow:** resolution-based timestep shift with Krea 2 endpoints ([#107](https://github.com/laurigates/loractl/issues/107)) ([7ff5ef5](https://github.com/laurigates/loractl/commit/7ff5ef58f6545b4a0c0a092b41e7e9dd172e35d9))
* **quant:** int4 (Q4S) frozen-base quantization to fit a 24 GB step ([#119](https://github.com/laurigates/loractl/issues/119)) ([a2149db](https://github.com/laurigates/loractl/commit/a2149db850aa2bb41f3a171f27390a37f1b6978e))


### Bug Fixes

* **core:** restore example loads with skip_enum_variants ([#117](https://github.com/laurigates/loractl/issues/117)) ([4bc4757](https://github.com/laurigates/loractl/commit/4bc4757c98f65f1776fc1e9390f7b581aab5512f))

## [0.10.0](https://github.com/laurigates/loractl/compare/v0.9.0...v0.10.0) (2026-07-16)


### Features

* **config:** per-component model paths — load scattered ComfyUI files ([#101](https://github.com/laurigates/loractl/issues/101)) ([20a3d7a](https://github.com/laurigates/loractl/commit/20a3d7a68a4a90d4d3eaf419e0087ea7a3b10b37))
* **encode:** load a ComfyUI native-keyed Qwen-Image VAE ([#104](https://github.com/laurigates/loractl/issues/104)) ([ad87df4](https://github.com/laurigates/loractl/commit/ad87df4454476df74b33d8a6c7522f6f3aa5c4f1))
* **encode:** load a ComfyUI-fp8 Qwen3-VL text encoder ([#105](https://github.com/laurigates/loractl/issues/105)) ([7166c64](https://github.com/laurigates/loractl/commit/7166c64edac89bfe4238764f171eadb2e29e8863))
* **hf:** fetch the Qwen3-VL tokenizer on demand for ComfyUI layouts ([#103](https://github.com/laurigates/loractl/issues/103)) ([248d2e3](https://github.com/laurigates/loractl/commit/248d2e30be66ca0211bb3f887c76b550589ca25f))

## [0.9.0](https://github.com/laurigates/loractl/compare/v0.8.0...v0.9.0) (2026-07-16)


### Features

* **api:** optional bearer-token auth gated on LORACTL_API_TOKEN ([#92](https://github.com/laurigates/loractl/issues/92)) ([a00efdd](https://github.com/laurigates/loractl/commit/a00efddf93f2982894d35d48fd0efcaa24e5d839))
* **core:** cuda arms for the numerics ladder — grad_compare + cuda smoke ([#94](https://github.com/laurigates/loractl/issues/94)) ([002d421](https://github.com/laurigates/loractl/commit/002d421f5267cacb47a13fc42de17863bd91207f))
* **mmdit:** quantizable BaseLinear sites (int8 frozen base) ([#98](https://github.com/laurigates/loractl/issues/98)) ([8ccc40a](https://github.com/laurigates/loractl/commit/8ccc40a16c15071ea4cb48048c7d6d1210c2d502))
* **quant:** int8 QuantBackend core — scheme, custom autodiff op, goldens ([#97](https://github.com/laurigates/loractl/issues/97)) ([69b546b](https://github.com/laurigates/loractl/commit/69b546b65a2613232fd023938af35e677a5059c5))
* **quant:** on-box int8 validation — quant_probe + cuda int8 e2e ([#100](https://github.com/laurigates/loractl/issues/100)) ([6fda532](https://github.com/laurigates/loractl/commit/6fda532db8b66d62c443ecc47c16a4bf46964862))
* **trainer:** compute.quant=int8 — quantized frozen-base training ([#99](https://github.com/laurigates/loractl/issues/99)) ([fb0f3a8](https://github.com/laurigates/loractl/commit/fb0f3a8ac0001c75d713d74fa7f13b2000f77079))
* **trainer:** cuda backend for DiffusionTrainer (f32-only) ([#95](https://github.com/laurigates/loractl/issues/95)) ([562eb37](https://github.com/laurigates/loractl/commit/562eb3754374824678c5ebe52824f730f6cf7bec))

## [0.8.0](https://github.com/laurigates/loractl/compare/v0.7.0...v0.8.0) (2026-07-15)


### Features

* **cli:** add `loractl init` — scaffold a config from a template ([#89](https://github.com/laurigates/loractl/issues/89)) ([7e3a19c](https://github.com/laurigates/loractl/commit/7e3a19c871870d77ee8eb3566dc5950de6465dbf))

## [0.7.0](https://github.com/laurigates/loractl/compare/v0.6.0...v0.7.0) (2026-07-15)


### Features

* **trainer:** train on Krea-2-Turbo — variant seam + scaled-fp8 checkpoint loader (M15) ([#85](https://github.com/laurigates/loractl/issues/85)) ([856d85f](https://github.com/laurigates/loractl/commit/856d85fdf8f275e46713b7b210543f28f3c391a1))

## [0.6.0](https://github.com/laurigates/loractl/compare/v0.5.1...v0.6.0) (2026-07-15)


### Features

* **core:** DiffusionTrainer — the end-to-end Krea 2 LoRA trainer (M14) ([#73](https://github.com/laurigates/loractl/issues/73)) ([9188909](https://github.com/laurigates/loractl/commit/9188909b8c12c3a59c80ab322ca0adf08a3fd68b))
* **core:** image dataset pipeline — aspect buckets + latent/conditioning cache (M12) ([#71](https://github.com/laurigates/loractl/issues/71)) ([88972d9](https://github.com/laurigates/loractl/commit/88972d9519d10b4bb43d1b8b397cf0bfd0ebac3d))
* **core:** Krea 2 MMDiT denoiser with official-implementation parity + LoRA attach (M11) ([#70](https://github.com/laurigates/loractl/issues/70)) ([b17d5eb](https://github.com/laurigates/loractl/commit/b17d5eb73b348ee8d2468ab4f4331729989164ea))
* **core:** M13 memory knobs — f16 precision (wgpu) + gradient checkpointing ([#72](https://github.com/laurigates/loractl/issues/72)) ([5c86fcc](https://github.com/laurigates/loractl/commit/5c86fcc5c97996db132660b2eb24c53d493b6a53))
* **core:** Qwen3-VL text-conditioning encoder with transformers parity (M10) ([#69](https://github.com/laurigates/loractl/issues/69)) ([0a36056](https://github.com/laurigates/loractl/commit/0a360562acec9a55cb9b2db7e7983591037425c6))


### Bug Fixes

* **core:** real-run fixes — f16 numerics, adapter resume, candle arm, torch reference trainer (M14) ([#75](https://github.com/laurigates/loractl/issues/75)) ([6078bfd](https://github.com/laurigates/loractl/commit/6078bfdec373a33621f54c071eddbff7387d9dc0))

## [0.5.1](https://github.com/laurigates/loractl/compare/v0.5.0...v0.5.1) (2026-07-12)


### Bug Fixes

* **api:** bound run-registry memory and confine unauthenticated output paths ([#63](https://github.com/laurigates/loractl/issues/63)) ([5369e10](https://github.com/laurigates/loractl/commit/5369e10e4ffdcbfe4e1be0d2b1d223ae23dc49f3))

## [0.5.0](https://github.com/laurigates/loractl/compare/v0.4.1...v0.5.0) (2026-07-12)


### Features

* **just:** add clean recipe for build artifacts ([#57](https://github.com/laurigates/loractl/issues/57)) ([0f2489c](https://github.com/laurigates/loractl/commit/0f2489c51b89dd048bacc54571e4de413c04a8bc))
* **lora:** implement adapter dropout (was dead config) ([#51](https://github.com/laurigates/loractl/issues/51)) ([14fa603](https://github.com/laurigates/loractl/commit/14fa603db0f0f3cc8b8a88078a86078d35d7ff0b))


### Bug Fixes

* **trainer:** honor optim.weight_decay via AdamW ([#50](https://github.com/laurigates/loractl/issues/50)) ([594a057](https://github.com/laurigates/loractl/commit/594a057958c4dc09cd3d52dfba888476e0f64269))

## [0.4.1](https://github.com/laurigates/loractl/compare/v0.4.0...v0.4.1) (2026-07-11)


### Bug Fixes

* **deps:** clear security-audit advisories (crossbeam-epoch, num-bigint, indicatif 0.18) ([#35](https://github.com/laurigates/loractl/issues/35)) ([6c98774](https://github.com/laurigates/loractl/commit/6c987746188c9d43440a97e0b6d4659cf9545cfb))

## [0.4.0](https://github.com/laurigates/loractl/compare/v0.3.0...v0.4.0) (2026-07-11)


### Features

* **core:** rectified-flow v-param objective + timestep sampling (M8, [#19](https://github.com/laurigates/loractl/issues/19)) ([#33](https://github.com/laurigates/loractl/issues/33)) ([d859381](https://github.com/laurigates/loractl/commit/d85938152da3155db162b628b2ce4c460eb0ea28))

## [0.3.0](https://github.com/laurigates/loractl/compare/v0.2.0...v0.3.0) (2026-07-09)


### Features

* **core:** generalize LoRA injection + kohya-ss export (M6, [#17](https://github.com/laurigates/loractl/issues/17)) ([#28](https://github.com/laurigates/loractl/issues/28)) ([ce70295](https://github.com/laurigates/loractl/commit/ce70295da01aa81095dd1b45a9c247033378ac79))

## [0.2.0](https://github.com/laurigates/loractl/compare/v0.1.0...v0.2.0) (2026-07-05)


### Features

* **api:** add loractl-api HTTP/SSE event streaming (M5) ([#14](https://github.com/laurigates/loractl/issues/14)) ([fd7896b](https://github.com/laurigates/loractl/commit/fd7896b1e50b707866c42ffafe1237e53433a41e))
* **core:** add burn backend dep and a LoRA adapter module ([#7](https://github.com/laurigates/loractl/issues/7)) ([d6b3188](https://github.com/laurigates/loractl/commit/d6b3188ff688f0edb9e62292a46bf5443b0dde7c))
* **core:** add burn BurnTrainer + LoRA MNIST correctness harness ([#8](https://github.com/laurigates/loractl/issues/8)) ([a08b0d7](https://github.com/laurigates/loractl/commit/a08b0d7f5b4bef3a225325536d1fdacadedde37a))
* **core:** load real GPT-2 weights into burn with forward-pass parity (M3) ([#9](https://github.com/laurigates/loractl/issues/9)) ([f58d328](https://github.com/laurigates/loractl/commit/f58d3283c7503e3505f09e382474ebafc1f966d2))
* **core:** safetensors adapter I/O + sampling (M4) ([#11](https://github.com/laurigates/loractl/issues/11)) ([887cbef](https://github.com/laurigates/loractl/commit/887cbef78edab34ed81d4e93b022b5685e47e2c4))
* report errors to GlitchTip via the Sentry SDK ([#5](https://github.com/laurigates/loractl/issues/5)) ([25c9f27](https://github.com/laurigates/loractl/commit/25c9f27a81e6f1a6ee7d92f02701df20093bab4f))
* scaffold loractl — terminal-native LoRA trainer skeleton ([1f90a71](https://github.com/laurigates/loractl/commit/1f90a7127874dcea9e8a9439b264cb063f7a14d5))
