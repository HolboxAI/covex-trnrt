# Changelog

All notable changes to TrnRT are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/),
and versions follow [Semantic Versioning](https://semver.org/). Rebuild the compile cache for each release.

## [Unreleased]

### Added

- `benchmarks/`: the recipe behind each published trn2 point, one row per point with the build that serves it and the
  date of its published run. It includes a script to compile each build and one to serve a point on one engine of 8
  chips. It also has the AgentX client and scorer (InferenceX's definitions, at SemiAnalysis's rate and at AWS's
  Capacity Block price), the 8K/1K fixed-length client and scorer (InferenceX's fixed_seq recipe), and GSM8K by
  InferenceX's own eval plus a needle check. Before a run, the clients check that the server is one engine of the
  point's build in the point's acceptance mode. The compile, serve and client scripts have a `--dry-run`.
- The benchmark mode (`--spec-synth-al`) announces itself. `trnrt serve` and the engines warn in their output and logs,
  and `GET /health` carries a `benchmark_mode` block (the engine's from its start, a failed engine's 503 included; the
  router's once its polls have seen an engine in the mode). Every response of the engine (a 500 from an unhandled
  exception excepted), and of the router once it has seen the mode, carries the header `x-trnrt-synthetic-acceptance`. The accuracy tools read every engine's mode from
  `/v1/stats` and refuse a server with any engine in it.
- Three experimental model families: Qwen3.8-27B (`Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM`), GLM-5.3
  (`GlmMoeDsaForCausalLM`) and DeepSeek-V4.1-Flash (`DeepseekV41ForCausalLM`). Each matches an upstream reference on
  CPU on reduced random configurations (transformers 5.17.0 for the first two; for the third, DeepSeek's released
  inference code run in fp32 with its stale index-key read corrected, the decoder following its activation roundings by
  default, `TRNRT_DSV41_QUANTIZE=0` turning them off) and none
  has run on Trainium2 yet ([docs/MODELS.md](docs/MODELS.md)). GLM-5.3-Flash's code paths are unchanged.
- Amazon Ergo (`ErgoForCausalLM`), experimental: the decoder, its released checkpoint layout with MXFP4 experts (decoded
  exactly, refit to per-row FP8 on a device) and expert-parallel routed experts. It matches transformers 5.25.1's Ergo on
  CPU on a reduced random configuration, and a first `trn2.48xlarge` run (tp 64) on the real weights gave correct
  greedy output ([docs/MODELS.md](docs/MODELS.md)). The FP8 refit rounds the few values of the release's widest rows
  that fall in e4m3's subnormal range (3 of the 16,128 routed experts), by at most ~8e-6 of their row's largest. Its chat
  format has the `ergo` reasoning and tool-call parsers, and its tokenizer is built from `tokenizer.json` (encoding as
  transformers 5.25.1's ErgoTokenizer does on the released files). A family can give the engine its own tokenizer
  loader, and the server finds the reasoning block's start in the prompt by the served family's own tag.
  `tools/ergo_chat.py` runs it on one `trn2.48xlarge` and answers chat prompts, one or several requests at once
  ([docs/MODELS.md](docs/MODELS.md#running-ergo)).
- The model family is chosen from `config.json`'s architecture (`trnrt/models/families.py`); a family's module is
  imported only when its architecture is named. The families share a single-stream decoder base
  (`trnrt/models/plain.py`).
- The engine serves a model with no recurrent state (every layer attends over its KV cache): a prefix hit resumes the
  longest cached page-aligned prefix before the prompt's last token, with no state checkpoints. Such a model runs without the host cache tier, which restores
  prefixes from state checkpoints; the engine logs that the tier is off.
- Reasoning and tool-call parsers per family: `qwen3` reasoning and `qwen3_coder` tool calls for Qwen3.8-27B, GLM's
  for GLM-5.3, `deepseek_v41` reasoning and DSML tool calls for DeepSeek-V4.1-Flash. `/model_info` names the served
  family's parsers, `reasoning_effort` is checked against the family's chat template, and `--served-model-name`
  defaults to the family's name (`glm` for GLM-5.3-Flash, as before).
- Opt-in device paths, off by default and not yet run on a device: `TRNRT_QWEN_GDN_KERNEL=1` runs Qwen3.8-27B's Gated
  DeltaNet prefill through the NKI delta-rule kernel, and `TRNRT_GLM_MOE_EP=1` gives GLM-5.3 an expert-parallel MoE
  layout (whole experts per rank, `trnrt/kernels/moe_ep.py`) with `tools/check_moe_ep.py` to check its kernel on a
  NeuronCore ([docs/CONFIGURATION.md](docs/CONFIGURATION.md#environment-variables)).

### Changed

- The comparison with H100 and H200 ([docs/RESULTS.md](docs/RESULTS.md#against-h100-and-h200-inferencex-agentx-and-8k1k),
  the README and its charts) is now a run of this repository: 25 Nov 2026, with `benchmarks/`, the image from
  `docker/Dockerfile` and a compile cache built from source, each row naming the build that measured it. 0.2.0 published
  numbers from internal builds and said this release's builds were graph-equivalent to them. That held at 16-32 users,
  but the 1-8 and 12 user points and the 8K/1K recipe had run other builds. 12 users is no longer shown, as it was not
  measured on this repository. AgentX against H200 moves to 1.63-1.89× at 1-8 users (was 1.61-1.75×) and 1.09× at 16
  (was 1.07×); 8K/1K with MTP off moves to 0.52-1.00× at 1-64 users (was 0.56-0.76× at 1-32).

### Fixed

- `trnrt serve` refuses a `TRNRT_SPEC_SYNTH_AL` that is not a number with a usage error, where it stopped with a
  traceback, and prints the benchmark-mode banner only once its arguments are accepted.
- `stop_regex` refuses a pattern whose search could stall the server: one whose time can grow faster than the square
  of the text's length (nested or overlapping repeats, also on either side of a conditional group with no "no"
  branch, a possessive repeat or an atomic group after a repeat that can take its characters, a lookaround that can
  match more than one way or length, an optional or exactly counted empty part, an alternation or an optional part
  that can itself match the empty text), and one whose quadratic time has too large a factor (16 times a single
  repeat's for a pattern, 32 for a request's patterns together, counted once for each of its `n` choices, which each
  search every pattern; a capturing group's marks, a conditional group's test and a lookaround's check after a
  repeat count toward it, as the matcher runs them again at every character the repeat gives back). Some patterns 0.2.0 admitted are now refused with 400, among them `.*` followed by more
  than about 15 characters, and a lookahead that can match more than one length, such as `\.(?=\s|$)`; a request of
  more than 32 choices now takes no `stop_regex`. Measured on the host alone (CPython 3.13 on one Apple M3 Max core;
  no Neuron SDK or model precision is involved), a search over 2048 characters took, across runs: 13 to 21 ms for
  `\w+@` over a run of `a`, a single repeat and the cost's unit; 0.21 to 0.34 s for
  `(?:a|a)(?:a|a)(?:a|a)(?:a|a)\w+@` over a run of `a`, a pattern at the cap of 16
  (`test_a_requests_stop_regex_patterns_share_one_cost_bound`), so about twice that for a request at its cap, at
  every streamed piece; and 1.5 s for `(?:.(?!.*@@))+@@` over repeated English text, a lookaround over the rest of
  the text that 0.2.0 admitted (`test_the_reported_lookaround_patterns_are_refused_for_their_lookaround`).
- An engine whose full waiting queue refuses the `/health_generate` probe while its steps go on answers 200 `busy`,
  not 503: it is serving.
- `/v1/messages` refuses messages that end with an assistant message (a prefill) with 400: the chat template would
  answer with a new turn instead of continuing it.
- The unknown-field check on `/v1/chat/completions` and `/v1/completions` takes a field sent as null as unset, as SDKs
  send null for an argument passed as None. `prompt_cache_retention` is accepted and ignored, as `prompt_cache_key`
  is, and chat's `modalities` is accepted as `["text"]` and refused with any other modality.
- A choice that a `stop_regex` match ends counts as a stop, not an abort, in `/v1/stats`, the production log and
  `/metrics`.
- `/generate` leaves the stop token that ended a request (EOS or a `stop_token_ids` entry) out of its text when the
  tokenizer does not mark it special, as the OpenAI endpoints do.
- A `/flush_cache` whose client goes away while it waits for an idle engine is withdrawn, on the engine and through
  the router. The router then forgets every engine's prefixes, as it cannot tell which engines flushed first.
- A worker whose own start fails (its device listing failing on that rank alone, or any other error before it joins
  the process group) fails the engine's start at once, naming its rank, if it exits while rank 0 still waits for every
  worker to be ready to join, before or after its own ready. Rank 0 waited for the dead rank until the process group's
  4-hour timeout. A worker that never gets ready fails the start at that timeout, naming the ranks still pending. One
  that dies after every worker is ready and before the process group forms is still waited for until that timeout, as
  in 0.2.0.
- `serve` gives its engines 300 s together to close after its SIGTERM, enough for the step thread's stop, the
  bounded tensor-parallel stop and the workers' exit, terminate and kill (it gave each 120 s, and killed the first
  before its bounded stop ran). Those worker joins now share one deadline per phase, 30 s, 10 s and 10 s: joined one
  by one, 31 hung workers could take 31 times as long. On Linux a worker is killed when its rank 0 exits, so none
  outlives its engine holding a NeuronCore.
- Rank 0's host arena and board close with its engine, after its step thread has stopped, not first among the exit
  hooks.
- docs/API.md: `/v1/responses` ignores a field it does not know, where `/v1/chat/completions` refuses it; the page
  said both refuse. `log_metrics: false` leaves a request out of `/metrics`, `/v1/stats` and the production log; the
  page named only `/metrics`.
- docs/CONFIGURATION.md marks the arguments a build ignores: `--kda-shell-max-rows` in balanced and throughput (no KDA
  shell), and `--plain-bucket-min`, `--dyn-mtp-kv` and `--spec-hysteresis` in latency (no plain decode steps).

## [0.2.0] - 2026-11-24

Serving APIs for agent clients, and three builds chosen by users per engine in place of release 0.1.0's presets. Rebuild
the compile cache: every build has its own graphs. Each build's graphs are proven equal to the device-measured reference
builds with `tools/graph_equiv.py` on CPU; the device check of this release's own commit (`docker/check_image.py
--device`, and each build compiled and served on all 32 ranks) has not been run yet.

### Added

- Results against H100 and H200 on InferenceX AgentX and the 8K/1K recipe, per 8 accelerators at AWS Capacity Block
  prices ([docs/RESULTS.md](docs/RESULTS.md#against-h100-and-h200-inferencex-agentx-and-8k1k)).
- `/tokenize` and `/detokenize` (also under `/v1`). A chat request is counted exactly as
  `/v1/chat/completions` would send it to the engine. The router sends them to any live engine without touching its
  routing state ([docs/API.md](docs/API.md)).
- The native `/generate` (also PUT): `text` or `input_ids`, one prompt or a batch, `sampling_params`,
  streaming, output logprobs and request ids. The router routes it by its prompt or session
  ([docs/API.md](docs/API.md#generate)). A `/generate` that is cancelled (its client goes away) or refused (a rid
  already in use, a full queue) aborts only its own requests, never another live request that holds the same rid,
  as one from a client that reuses rids could.
- `/model_info`, `/server_info`, `/get_load`, `/health_generate`, `/abort_request` and `/flush_cache` (and
  their `get_` names), on each engine and on the router, which asks one engine or all of them
  ([docs/API.md](docs/API.md#info-and-admin-endpoints)).
- `n` choices on `/v1/chat/completions` and `/v1/completions`, sharing the prompt through the prefix cache; a seed gives
  choice i `seed + i` ([docs/API.md](docs/API.md#sampling-extras)).
- `stop_regex`, and keeping the stop text with `include_stop_str_in_output` or `no_stop_trim`.
- `skip_special_tokens: false`, and `matched_stop` on every finished choice.
- `stop_regex` refuses a pattern whose search can take more than about quadratic time in the text's length. Each search
  reaches back about 2048 characters before the text already searched, so a match must start there or later.
- `no_logs` on `/generate`: the request's record stays out of the production log.
- The OpenAI Responses API, `POST /v1/responses`, stateless: reasoning, message and function-call items, and the
  Responses stream events ([docs/API.md](docs/API.md#responses-api)).
- The Anthropic Messages API, `POST /v1/messages` and `/v1/messages/count_tokens`: thinking, text and tool-use blocks,
  Anthropic's stream events and error shape ([docs/API.md](docs/API.md#anthropic-messages-api)).
- The router routes `/v1/responses` and `/v1/messages` by session and prefix as it routes chat, and sends
  `/v1/messages/count_tokens` to any live engine.
- Scheduling flags, host only and per engine: `--schedule-policy` (`fcfs`, `lpm`, `lof`, `spf`),
  priority scheduling with the request field `priority` and priority preemption, `--max-queued-requests` and
  `--max-queued-tokens` (a full queue answers 503), and `--radix-eviction-policy` (`lru`, `lfu`, `slru`, `priority`,
  `tlru`). The defaults schedule as before ([docs/CONFIGURATION.md](docs/CONFIGURATION.md#scheduling)).
- `GET /v1/stats` adds the engine's live state and request rates, TTFT, decode-speed and end-to-end percentiles over
  recent windows, and `GET /dashboard` draws them; the router serves both for each engine
  ([docs/API.md](docs/API.md#statistics-and-the-dashboard)). The fields the router reads are unchanged.
- `TRNRT_PROD_DIR`: an opt-in on-disk log of request records (counts and times only) and gauges.
- `TRNRT_PROMPT_CACHE_MB`: an opt-in prompt token cache that builds a chat turn's prompt ids from the previous turn's,
  with the same ids as a full encode or none.
- Structured outputs through xgrammar, an optional dependency: `response_format` `json_object` and `json_schema`,
  `guided_*` and `structured_outputs`, and `/generate`'s `json_schema`, `regex` and `ebnf`. Also `min_tokens` and
  `thinking_token_budget`. They need `--structured-outputs`, which adds graphs that take a token mask
  ([docs/API.md](docs/API.md#structured-outputs-penalties-and-thinking-budgets)). Tested on CPU; not yet run on
  Trainium2, and the check that the default graphs are unchanged is pending.
- Repetition, frequency and presence penalties, with `--penalties` and `--penalty-buckets`, which add graphs that take
  penalty inputs ([docs/CONFIGURATION.md](docs/CONFIGURATION.md#structured-outputs-penalties-and-thinking-budgets)).
  Tested on CPU; not yet run on Trainium2.
- Host cache: batched moves (`--host-cache-batch`: a restore's and an eviction's pages in one call, every cache copied
  once per run of consecutive pages), save-once (`--host-cache-save-once`: the ranks of one context-parallel index keep
  one shared copy of a page in /dev/shm instead of one each), ascending page allocation (`--pool-ascending`) and the
  checkpoints' share of the host cache (`--host-cache-ckpt-frac`). Host only; on in the balanced and throughput builds.
  An engine with save-once refuses to start when /dev/shm cannot hold its arenas beside those of engines already running.
- `--no-plain-decode`: no plain decode graph, for a build whose speculation never turns off.
- The runner's side of the DSA selection's row classes: a plain decode batch in class-slot order, and a batch whose rows
  do not fit their classes sent to the next page bucket.
- Closing an engine bounds the tensor-parallel stop (120 s): a rank that never answers is named in the log and the
  workers are terminated, instead of holding the process.
- `--generation-config auto|none` for `serve` and `engine`: `none` serves the built-in sampling defaults (temperature
  and top_p 1.0) even when the checkpoint has a `generation_config.json`, on every endpoint (`/generate`, the
  Responses and Messages APIs, and `/model_info`'s `preferred_sampling_params` too). `auto`, the default, takes the
  checkpoint's values as before.

### Changed

- A request without `max_tokens` or `max_completion_tokens` generates at most the `max_new_tokens` in the checkpoint's
  `generation_config.json`, when it sets one (and `--generation-config` is `auto`). Such a chat request could run to
  the end of the context. A request's own limit is unchanged.
- The router parses a request's JSON in a worker thread and forwards the client's own bytes, and its prefix trees
  compare text by slices instead of one character at a time, so a large request stalls the streams it relays for less
  time (the JSON parser still holds the interpreter lock while it runs).
- The stop token that ends a request (EOS or a `stop_token_ids` entry) is no longer part of its text when the tokenizer
  does not mark it special.
- `min_new_tokens` on the OpenAI endpoints and `spaces_between_special_tokens: false` are refused with 400;
  they were ignored.
- `service_tier` other than `"auto"` or `"default"` is refused with 400 on `/v1/chat/completions`, `/v1/completions`
  and `/v1/responses`.
- Three builds replace the presets, one per band of expected users per engine: `--preset latency` (1-8 users, MTP
  speculative decoding at every step, no plain decode graph), `--preset balanced` (9-16, decode batches of 8, 16 and 24;
  the default) and `--preset throughput` (17 and up, decode batches of 16 and 24). `--preset auto --users N` (or
  `--users N` alone) picks the build for N users per engine ([docs/CONFIGURATION.md](docs/CONFIGURATION.md)). The
  earlier names still work and run the nearest build, with a deprecation warning: `batch8`, `mtp-batch8` and
  `mtp-always` run `latency`, `batch12` and `mtp-batch12` run `balanced`, `mtp-batch24` runs `throughput`. Every build
  has its own graphs: rebuild the compile cache.
- `TRNRT_DMA_HW=1` under every build.
- An engine whose device listing fails, or whose launch CPU set cannot pin every rank to its NeuronCore's NUMA node,
  refuses to start; `TRNRT_NUMA_PIN_OPTIONAL=1` starts it anyway, with a warning. Rank 0 logs how many ranks pinned.
- Every engine warms every slot of its IO pool, so no slot's buffers are built on a serving call.

### Fixed

- An unknown field on `/v1/chat/completions` or `/v1/completions`, or a field of the other endpoint, is refused with
  400 naming it, as AGENTS.md invariant 7 requires. It was ignored, and the request answered 200 as if it had been
  applied (`prediction`, `modalities`, `audio`, a misspelled field).
- A malformed `tools` array, or a `parallel_tool_calls` that is not a boolean, is refused with a 400 that names the
  field. Before, a non-array `tools` reached the chat template and raised there (a 500), and a malformed entry or
  `"false"` was accepted silently: a different prompt, and parallel calls kept. A function tool with `strict: true` is
  refused too (no tool-call grammar is served), on `/v1/chat/completions` and `/v1/responses`.
- The streaming tool-call parser no longer re-scans and re-renders the whole argument text on every push. A call
  whose value grows (a `write_file` content) cost O(n²) over the stream. Host CPU only (Apple M2, CPython 3.13.5;
  no Neuron SDK, model or precision involved): a GLM `write_file` call with tools enabled and 64 KB of content,
  pushed in 12-character chunks (about 3–4 tokens per engine step), 5,349 pushes, took 5–6 s of parser CPU time
  against `development` @ `ef581f5`, now 0.1 s. Streamed deltas and the non-streaming result are byte-identical to
  that baseline at every split of the parser test corpus and in 133,000 randomized differential runs; a layout the
  cursor scan does not recognise falls back to it.

## [0.1.0] - 2026-11-08

The first public release.

- GLM-5.3-Flash on one trn2.48xlarge: two engines of 32 tensor-parallel ranks behind a session-affine router, an
  OpenAI-compatible API, 1M-token context, a prefix cache with a host-memory tier, and NKI decode megakernels.
  These describe the configuration, not a measurement; [docs/RESULTS.md](docs/RESULTS.md) has the measured numbers with
  their context, and [docs/DEPLOY.md](docs/DEPLOY.md) the deployment.

### Added

- MTP speculative decoding with GLM-5.3-Flash's own MTP layer: 2 draft tokens a step, verified by the target in the next
  step, scheduled before the previous step is read back. Presets `mtp-always`, `mtp-batch8`, `mtp-batch12` and
  `mtp-batch24` ([docs/CONFIGURATION.md](docs/CONFIGURATION.md)), a dynamic mode that speculates only while few requests
  decode, and `trnrt:spec_decode_*` metrics. A benchmark mode (`--spec-synth-al`) reproduces InferenceX's synthetic
  acceptance; it is off by default ([docs/AGENTX.md](docs/AGENTX.md)).
- `TRNRT_DMA_HW`: the kernels' static DMA helpers in hardware DGE. The `mtp-*` presets set it, as in the builds behind
  the published MTP numbers; the other configurations leave it unset.
- Public release: README, docs, contributing and security policies, issue and pull request templates.
- CI: pre-commit (ruff lint and format), mypy, the CPU test suite, a package build check, Dockerfile lint and CodeQL.
  Release workflow.
- `tools/check_docs.py`: every relative Markdown link and image resolves.
- Branches: pull requests target `development` and are squash-merged; `main` takes promotions of `development` for
  releases only, as merge commits. Both need a maintainer's approval (`.github/CODEOWNERS`) and every review
  conversation resolved. Merging a promotion that bumps the version into `main` is the release: it tags `vX.Y.Z` on the
  merge commit and publishes, once per version (`tools/release_plan.py`).
- Contributor CI: actionlint and zizmor on the workflows (pre-commit); advisory PR checks (title format, a warning
  when traced code changes); dependency review; OpenSSF Scorecard; a weekly external-link check; a release dry run
  that builds the package and the container image.
- Area labels on every PR from the paths it changes (`.github/labeler.yml`), forks included.
- AI review on every ready-for-review PR into `development` (CodeRabbit, cubic, Greptile), never a required check.
- Contributing: a three-step quick start, issue forms for performance regressions and docs, Discussions for questions,
  `SUPPORT.md`.

### Changed

- A request without `temperature`, `top_p`, `top_k` or `min_p` takes the checkpoint's `generation_config.json`
  values. For GLM-5.3-Flash that is top_p 0.95; it was 1.0.
- The display name is TrnRT. The package, the `trnrt` command, environment variables and metric names are unchanged.
- Server, engine and router messages go through Python `logging`, on stderr. Their text is unchanged, and
  `TRNRT_LOG_LEVEL` sets the level. They used to be printed, some on stdout. A hang report still reaches stderr when
  nothing has configured logging. The CLIs' own start-up status lines (`engine up in`, `bucket warmup`,
  `engine N ready after`) are still printed, as is one status line in the frozen `model_runner.py`.
- Code style: the ruff formatter and a strict ruff rule set over all host code, tests and tools, plus mypy with zero
  errors. All enforced in pre-commit and CI. Traced code (kernels, models) is excluded, so no compiled graph changes.

### Fixed

- The router matches and inserts a sessionless request's text in its prefix trees in a worker thread, not on its event
  loop, which every relayed stream shares: a 1.1 MB (~250K-token) request stalled the loop for ~300 ms; now ~12 ms.
  The routing decisions are unchanged.
- A non-streaming client that disconnects from the router now aborts its request on the engine. The router kept its
  own connection to the engine open, so the engine generated to `max_tokens` and held a decode seat.
- The router answers a request body that is not a JSON object with 400, as each engine does, instead of 500.
