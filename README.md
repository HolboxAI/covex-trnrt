**COVEX TrnRT** is a fork of [RunanywhereAI/trnrt](https://github.com/RunanywhereAI/trnrt) by [HolboxAI](https://github.com/HolboxAI) focused on pushing **GLM-5.3-Flash** up and right on the [InferenceX AgentX](benchmarks/README.md) Pareto curve on AWS Trainium2 (`trn2.48xlarge`). Only changes verified to beat the baseline curve (`≥ +3%` M tok/$ at matching concurrency, `≤ 2%` regression elsewhere, 5-shot GSM8K `≥ 97.0%`) merge into `main`; everything else stays on feature branches ([CONTRIBUTING-COVEX.md](CONTRIBUTING-COVEX.md)).

## Amazon Ergo on Trainium2 (experimental)

Branch `feat/ergo-mxfp4-trn2` (synced with `feat/ergo-serve`) holds the in-progress port of [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) (1.1T MoE, 55B active, MXFP4 experts) to one `trn2.48xlarge`: one engine, tensor-parallel over 64 logical NeuronCores (16 chips, LNC 2). **Ergo has zero scored AgentX points today** — live gate status, parity artifacts, and architectural guardrails are tracked in [docs/ERGO_STATUS.md](docs/ERGO_STATUS.md).

- **Compiled & loaded on `trn2.48xlarge` (parity still failing):** All `10/10` runner NEFFs compile (`22.0 s` warm cache) and the real 65-shard checkpoint loads in `18.575 / 24.0 GiB` HBM per logical core (`5.425 GiB` free). Warm `B=1` 64-layer decode ran at `48.7–49.8 ms/tok` (`20.1–20.6 tok/s`), and `T=2048` prefill ran in `53.0 s` wall time (`8,064` host-synced `.cpu()` MoE chunk calls), **but emitted wrong tokens** instead of the Bedrock `us.amazon.ergo-1.0` answer ([docs/ergo_trn2_step3_unverified.json](docs/ergo_trn2_step3_unverified.json), [docs/ergo_bedrock_ref.json](docs/ergo_bedrock_ref.json)). Treat those timings as diagnostic bring-up numbers only.
- **Early checkpoint parity passed on CPU + `nki.simulate`:** Against unmodified NVIDIA `nemo_automodel` on the 62-token chat prompt, TrnRT `TP=64` matched `ErgoTokenEmbedding` (`rel_l2 = 0.0`), Layer 0 dense (`rel_l2 = 0.002111`), and Layer 1 `v2` FP8-rebased MoE (`rel_l2 = 0.005509`), while `nki.simulate` matched GQA prefill (`rel_l2 = 0.000559`) and `v2` MoE (`rel_l2 = 0.0` for `gather_hw=0/1`; [docs/ergo_ref_early_l0_1.json](docs/ergo_ref_early_l0_1.json)). A 4-layer `trn2.48xlarge` hidden-state bisect and full 64-layer CPU greedy reference are in progress to isolate the on-device bug.
- **Serving & AgentX `C1` harness wired on CPU:** `ErgoEngine` (`ErgoForCausalLM` dispatch in `trnrt serve`, chat template + dual EOS `[1, 248]`, multi-chunk prefill, `W=512` local-ring fork snapshots) and [benchmarks/agentx/client_ergo.sh](benchmarks/agentx/client_ergo.sh) (`--chips 16`) are merged on CPU; connecting `ErgoEngine` to the 64-rank `ErgoNeuronRunner` and on-device multi-chunk `1M` prefill are gated on token parity ([docs/ERGO_STATUS.md](docs/ERGO_STATUS.md)).

The table below preserves the earlier Gate 2 single-layer kernel projection timed on `trn2.48xlarge` on 2 Dec 2026 (Neuron SDK 2.32, synthetic weights at Ergo's real shapes, `median_us` single-call sync and `chain=8` dependent chained runs; details in [docs/ERGO_GATE2.md](docs/ERGO_GATE2.md), [docs/ergo_gate2_v1_results.json](docs/ergo_gate2_v1_results.json), and [docs/ergo_gate2_v2_results.json](docs/ergo_gate2_v2_results.json)):

| Concurrency | Ergo build | Decode step, 64 layers (projected sync / chained) | Decode tok/s per user (chained / sync) | Sync Target | Ergo AgentX (P90 tok/s/u, M tok/$) | GLM-5.3-Flash on trn2 (P90 tok/s/u, M tok/$) |
|---|---|---|---|---|---|---|
| c1 | `v2` (FP8-rebased ring) | 165.3 ms / 54.3 ms at 8K; 202.3 ms / 88.7 ms at 128K | 18.4 / 6.0 at 8K; 11.3 / 4.9 at 128K | ≤ 80 ms sync | not measured | 66.3, 2.08M |
| c4 | `v2` | not timed | – | – | not measured | 51.3, 3.60M |
| c8 | `v2` | not timed | – | – | not measured | 27.6, 5.43M |
| c16 | `v2` (FP8-rebased ring) | 251.0 ms / 140.7 ms at 8K | 7.1 / 4.0 | ≤ 130 ms sync | not measured | 14.2, 6.21M |
| c24 | `v2` | not timed | – | – | not measured | 11.5, 8.13M |
| c32 | `v2` | not timed | – | – | not measured | 10.8, 8.86M |

Standalone routed MoE `v2` improved over `v1` by **4.50×** sync / **5.68×** back-to-back at `B=1` (`1,845.1 -> 409.7 us` sync) and **13.48×** sync / **19.70×** back-to-back at `B=16` (`24,926.6 -> 1,848.8 us` sync; `98` distinct experts across `128` assignments, `0` spills across all 9 Gate 2 NEFFs).

## GLM-5.3-Flash AgentX Baseline Curve

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-agentx-p90-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/results-agentx-p90-light.png">
    <img alt="AgentX total tokens per dollar vs P90 interactivity on AWS Capacity Blocks: RunAnywhere TrnRT (trn2, 8 chips) vs H200 and H100" src="docs/assets/results-agentx-p90-dark.png" width="788">
  </picture>
</p>

1 engine = 8 Trainium2 chips (`$2.235/chip-hr`, `$17.88/hr` Capacity Block) vs. 8 H200 GPUs (`$6.866/GPU-hr`, `$54.93/hr`), 1 hour per point ([docs/RESULTS.md](docs/RESULTS.md#against-h100-and-h200-inferencex-agentx-and-8k1k)):

| Concurrency | Stock build | Stock TrnRT (P90 tok/s/u, M tok/$) | H200 (P90 tok/s/u, M tok/$) | COVEX `main` | Gain |
|---|---|---|---|---|---|
| c1 | `latency-golden` | 66.3, 2.08M | 272, 1.20M | 66.3, 2.08M (baseline) | – |
| c4 | `latency-golden` | 51.3, 3.60M | 235, 1.90M | 51.3, 3.60M (baseline) | – |
| c8 | `latency-golden` | 27.6, 5.43M | 168, 3.34M | 27.6, 5.43M (baseline) | – |
| c16 | `balanced` | 14.2, 6.21M | 87.8, 5.69M | 14.2, 6.21M (baseline) | – |
| c24 | `throughput` | 11.5, 8.13M | 78.7, 9.38M | 11.5, 8.13M (baseline) | – |
| c32 | `throughput` + `lpm` / `tlru` / `24G` / `strided=8192` | 10.7, 8.01M | 50.1, 9.87M | 10.8, 8.86M | +7.8% same-box (+10.6% vs `main`) |

Every performance PR commits `benchmarks/results/<date>-<slug>.json` and `.png`; CI renders the overlay curve with [`tools/plot_agentx_curve.py`](tools/plot_agentx_curve.py), posts it on the PR, and rejects the PR if it does not beat `main`.

## Open Optimization Tracks

- **EP=8×TP=4 MoE + Q=3 MTP verify at c12–c32 (`feat/ep8-mtp-verify-q3`):** Stock turns MTP off above c8 (`tp32_pb` hits the 512 moving-dimension limit above 32 rows and reloads weights per `(token, expert)` pair). Fix the SDK 2.32 `NCC_IIGCA117` AP partition conflict in `moe_ep_fp8` (36 local experts, `Is=512`), wire `kda_verify_q3` + `dsa_verify_union_q3` in `trnrt/models/hybrid.py`, and add `max_running=24/32` seats. Gate A bar: a 72-row EP verify+draft step must run in `≤ 1.47×` stock's 24-row `Q=1` step at real acceptance (`AL=2.20`) or `≤ 1.68×` at InferenceX golden acceptance (`AL=2.519`).
- **4K cold prefill latency (`717 ms` / `5,713 tok/s` → `≤ 400 ms`):** Uncached prompt tokens take ~40–55% of engine wall time at c24–c32. Fix the FX→HLO `xla/shape.h:848` failure on `moe_ep_fp8_prefill_kernel`, cut 4K chunked KDA/DSA prefill overhead, and overlap host-DRAM state restore with compute.
- **Host prefix-cache scheduling & checkpoint policy (`feat/marconi-lpm-tlru`):** Stock `throughput` already enables `save-once` (`16 GiB/rank`) and `state_ckpt_mid_export`. Benchmark LPM admission + TLRU eviction + `18–24 GiB/rank` host arena + strided KDA checkpoint spacing at c16–c32 (no `.neff` recompile) to measure and raise prefix-hit rate (`≥ 95%`).
- **Type-A half-layer EP MoE shell (`ep_ffn_half`, after EP verify serves):** Unfused XLA `mhc_pre`, router, and FP8 shared expert add `80–150 µs/layer` (`3.5–6.3 ms/step` across 42 MoE layers). Fold router + shared expert + `mhc_pre` into `moe_ep_fp8` while keeping AllReduces external.
- **Higher speculative acceptance (`spec_k=3` / EAGLE, `AL > 3.0`):** Stock c1–c8 already runs fused half/whole-layer megakernels with MTP `k=2` (`85%` HBM + TensorE/VectorE bound); longer draft acceptance is the main lever for c1–c8 tok/s/user.
- **Measured dead ends (do not repeat):** Cross-AllReduce persistent SBUF megakernels (`mk_kda_moe_w32_gate`: `+1.65%` best cell, `0.89×–1.01×` range, `all_pass=false`) and `TP=32` `ffn_half_dedupe` (`7–16%` slower than `ffn_half_pb` at `T=24–42` due to `Is=64` systolic under-utilization).

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img alt="TrnRT: the open LLM inference engine for AWS Trainium, by RunAnywhere" src="docs/assets/banner-dark.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/RunanywhereAI/trnrt/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/RunanywhereAI/trnrt/ci.yml?branch=development&style=flat-square&labelColor=161515&label=CI"></a>
  <a href="https://scorecard.dev/viewer/?uri=github.com/RunanywhereAI/trnrt"><img alt="OpenSSF Scorecard" src="https://img.shields.io/ossf-scorecard/github.com/RunanywhereAI/trnrt?style=flat-square&labelColor=161515&label=OpenSSF%20Scorecard"></a>
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-fd7014?style=flat-square&labelColor=161515"></a>
  <img alt="Python 3.13" src="https://img.shields.io/badge/python-3.13-fd7014?style=flat-square&labelColor=161515">
  <img alt="AWS Trainium2" src="https://img.shields.io/badge/AWS-Trainium2-fd7014?style=flat-square&labelColor=161515">
  <img alt="Neuron SDK 2.32" src="https://img.shields.io/badge/Neuron%20SDK-2.32-fd7014?style=flat-square&labelColor=161515">
</p>

<p align="center">
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="docs/RESULTS.md"><b>Benchmarks</b></a> ·
  <a href="docs/README.md"><b>Docs</b></a> ·
  <a href="docs/MEGAKERNELS.md"><b>Kernels</b></a> ·
  <a href="https://runanywhere.ai/blog/glm-5-3-flash-trainium2-nki-megakernels"><b>Blog post</b></a> ·
  <a href="https://runanywhere.ai"><b>runanywhere.ai</b></a>
</p>

**TrnRT** is an open inference engine for large language models on AWS Trainium. It serves an OpenAI-compatible API
from one `trn2.48xlarge`, runs decode as NKI megakernels (about one kernel per layer half), and keeps a prefix cache
across device and host memory. **GLM-5.3-Flash is the first supported model; more open models are on the way.**

How we built it, with the AgentX results: [Serving GLM-5.3-Flash on one Trainium2 box with NKI layer megakernels](https://runanywhere.ai/blog/glm-5-3-flash-trainium2-nki-megakernels).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cards-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/cards-light.svg">
    <img alt="3.57M tokens per minute on one trn2.48xlarge (AgentX, batch 12). 24 ms batch-8 decode step, down from 32.2 ms with NKI megakernels. $0.040 per million tokens at the spot price, $0.167 on a capacity block." src="docs/assets/cards-dark.svg" width="100%">
  </picture>
</p>

## Where TrnRT stands

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/standing-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/standing-light.svg">
    <img alt="1.6 to 1.9 times H200's tokens per dollar at 1, 4 and 8 users (MTP at InferenceX's golden acceptance length) and 1.09 times at 16, and 3.9 to 5.2 times H100's at 16, 24 and 32 users: InferenceX AgentX, one TrnRT engine of 8 Trainium2 chips against one 8-GPU node, at AWS Capacity Block prices." src="docs/assets/standing-dark.svg" width="100%">
  </picture>
</p>

On [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) AgentX, which replays real coding-agent sessions, one
TrnRT engine (8 Trainium2 chips, half a `trn2.48xlarge`) delivers more tokens per dollar than one 8-GPU H200 node at 1,
4, 8 and 16 concurrent users, and 3.9-5.2× an H100 node's at 16, 24 and 32 users. At 1, 4 and 8 users it runs the
`latency-golden` build: MTP speculation at InferenceX's golden acceptance length (2.519), the benchmark mode, whose
output text is not the model's. Both columns of those rows, tokens per dollar and tok/s per user, are at that synthetic
acceptance (as H200's are at theirs), so they compare speed, never output quality. All three run GLM-5.3-Flash's FP8
weights and are priced at AWS's Capacity Block list prices.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-agentx-users-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/results-agentx-users-light.png">
    <img alt="AgentX total tokens per dollar by concurrent users: trn2 above H200 at 1, 4, 8 and 16 users and above H100 at every measured concurrency, at AWS Capacity Block prices." src="docs/assets/results-agentx-users-dark.png" width="760">
  </picture>
</p>

| Users | trn2 build | Tokens per $: trn2 ÷ H200 | Tokens per $: trn2 ÷ H100 | P90 interactivity, tok/s per user: trn2 / H200 |
|---|---|---|---|---|
| 1 | `latency-golden` | **1.73×** | **1.60×** | 66.3 / 272 |
| 4 | `latency-golden` | **1.89×** | **1.88×** | 51.3 / 235 |
| 8 | `latency-golden` | **1.63×** | **2.02×** | 27.6 / 168 |
| 16 | `balanced` | **1.09×** | **3.89×** | 14.2 / 87.8 |
| 24 | `throughput` | 0.87× | **5.17×** | 11.5 / 78.7 |
| 32 | `throughput` | 0.81× | **4.95×** | 10.7 / 50.1 |

**Where we're behind.** Each trn2 user is slower: P90 interactivity (1 / the P90 inter-token latency, as InferenceX
plots it; the wait for the first token is not in it) is 10.7-66.3 tok/s per user against H200's 50.1-272 (at 1-8 users both at synthetic golden acceptance). At 24 and 32
users H200 delivers more tokens per dollar (0.81-0.87×), and on the 8K/1K fixed-length recipe, which has no prefix
reuse, trn2 delivers 0.89-1.00× H200's at 1-8 users and 0.52-0.82× at 16-64. Where a decode step's time goes is in
[docs/RESULTS.md](docs/RESULTS.md#where-a-decode-steps-time-goes).

<sub>InferenceX AgentX harness 1.0.12, canonical workload, one hour per point; ratios compare the same concurrency. The
1-8 user points use MTP at InferenceX's golden acceptance length (2.519; trn2's measured acceptance is 2.20): the
`latency-golden` build, whose output text is not the model's. Prices, AWS Capacity Blocks list, read 24 Nov 2026:
trn2.48xlarge $2.235 per Trainium2 chip-hour ($35.76 per instance-hour), p5.48xlarge $5.970 per H100-hour, p5e.48xlarge
$6.866 per H200-hour. Every trn2 number is a run of this repository on 25 Nov 2026 with
[benchmarks/](benchmarks/README.md) (the image from `docker/Dockerfile`, Neuron SDK 2.32, and a compile cache built from
source). GSM8K is 97.4-97.6% on the builds served with real acceptance (strict exact match, 5-shot, all 1,319 problems),
and each passed a needle test (on its answers; a host-tier restore is not observable on this server). GPU numbers are
InferenceX's public runs; we report no accuracy score for them and did not check them. Every table, source run and the method:
[docs/RESULTS.md](docs/RESULTS.md#against-h100-and-h200-inferencex-agentx-and-8k1k).</sub>

## Highlights

| Feature | What it does |
|---|---|
| **NKI megakernels** | One fused kernel per layer half for decode: KDA attention, the fused DSA layer, mHC and the MoE FFN. |
| **1M-token context** | Sparse attention (top 2,048) and linear attention, with fixed-size state. |
| **Prefix cache** | A radix tree over FP8 KV pages, plus a host-memory tier for evicted pages and state checkpoints. |
| **Two engines per box** | Each engine is tensor-parallel over 32 logical NeuronCores, behind a session-affine router. |
| **Three builds** | `latency`, `balanced` (the default) and `throughput`, each tuned for a band of users per engine; `--preset auto --users N` picks one. |
| **Agent-ready APIs** | OpenAI chat, completions and Responses, the Anthropic Messages API, the native `/generate` and `/tokenize`: streaming, tool calls, reasoning output and `n` choices. |
| **Structured outputs** | JSON schema, regex and EBNF through xgrammar, plus penalties and thinking budgets, each behind a flag. |
| **Scheduling** | First-come, longest-prefix, shortest-prompt and priority scheduling, queue limits and five prefix-cache eviction policies. |
| **Offline compile** | Every graph is built on a CPU host; the serving box loads them and compiles nothing by default. |

## Quickstart

You need Docker, a `trn2.48xlarge` to serve on, and any x86_64 host to compile on. New to Trainium? Start with
[docs/AWS.md](docs/AWS.md).

**1. Build the image** (Neuron SDK 2.32 (neuronx-cc 2.27), Python 3.13)

```bash
git clone https://github.com/RunanywhereAI/trnrt.git && cd trnrt
docker build -f docker/Dockerfile \
  --build-arg TRNRT_VERSION=$(python3 -c 'import trnrt; print(trnrt.__version__)') \
  --build-arg TRNRT_REVISION=$(git rev-parse HEAD) -t trnrt .
```

**2. Build the compile cache** (any x86_64 host, no NeuronCore needed; takes hours)

```bash
OUT=/data/trnrt REV=eb9eb208eb0d988989d07a6a12d0fdeb5f52574a
mkdir -p $OUT/nki $OUT/work
trnrt() { docker run --rm -e HF_TOKEN -v $OUT:$OUT \
  -v $OUT/nki:/var/tmp/nki-intermediate-cache trnrt "$@"; }
trnrt compile shapes zai-org/GLM-5.3-Flash --revision $REV --out $OUT
trnrt compile decisions --model zai-org/GLM-5.3-Flash --revision $REV --out $OUT
trnrt compile capture --out $OUT -- --model $OUT/shapes
trnrt compile compile --out $OUT --work-root $OUT/work
trnrt compile strip --out $OUT
```

**3. Serve** (on the `trn2.48xlarge`, with `$OUT/cache` and `$OUT/nki` copied over)

```bash
hf download zai-org/GLM-5.3-Flash --revision eb9eb208eb0d988989d07a6a12d0fdeb5f52574a \
  --local-dir /models/GLM-5.3-Flash
docker run --rm --privileged --network host --ipc=host \
  -v /data/trnrt/cache:/cache \
  -v /data/trnrt/nki:/var/tmp/nki-intermediate-cache \
  -v /models/GLM-5.3-Flash:/model \
  -e NEURON_LIBTORCH_CACHE_ROOT=/cache \
  trnrt serve --model /model --port 8000
```

**4. Call it** with any OpenAI client

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="glm",
    messages=[{"role": "user", "content": "Write a haiku about Trainium."}],
    extra_body={"session_id": "my-session"},  # keeps a conversation on one engine's prefix cache
)
print(reply.choices[0].message.content)
```

The full guide covers what each step needs, start-up checks, the three builds and every flag:
[deploy](docs/DEPLOY.md) · [API](docs/API.md) · [configuration](docs/CONFIGURATION.md).

## Supported hardware and models

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/support-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/support-light.svg">
    <img alt="Hardware: AWS Trainium2 (trn2.48xlarge, 16 chips, 96 GiB HBM each, Neuron SDK 2.32), supported. Models: GLM-5.3-Flash (320B MoE, 18B active, FP8, 1M-token context), supported. More open models: coming soon." src="docs/assets/support-dark.svg" width="100%">
  </picture>
</p>

| Target | Status |
|---|---|
| **AWS Trainium2**, `trn2.48xlarge` (16 chips, 2 engines × TP 32, LNC 2) | ✅ Supported |
| **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** (320B MoE, 18B active, FP8, 1M-token context) | ✅ Supported |
| More open models | 🔜 Coming soon. [Request a model](https://github.com/RunanywhereAI/trnrt/issues/new?template=30-model-request.yml) |

GLM-5.3-Flash is where TrnRT starts. The engine, router, caches and compile pipeline are built to carry more model
families, and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#adding-a-model-family) describes what a new one needs.

## Benchmarks

[SemiAnalysis AgentX](https://github.com/SemiAnalysisAI/agentx-harness) replays real coding-agent sessions. One
`trn2.48xlarge` ran it at a 1M-token context with 32 concurrent agents, for one hour per point:

| Decode batch | Requests / min | Tokens / min | Decode tok/s per user (p50) | First token, cached (p50) | $ / M tokens (spot) |
|---|---|---|---|---|---|
| 4 | 19.3 | 2.36M | 46.6 | 76.73 s | $0.061 |
| 8 | 25.2 | 3.02M | 29.4 | 28.82 s | $0.047 |
| **12** (default) | **28.9** | **3.57M** | 22.3 | 6.53 s | **$0.040** |

Tokens count input (cached input included) and output. Spot price: $8.60/h, us-east-2, 3 Nov 2026. On a capacity block
at $35.76/h, the batch 12 cost is $0.167 per million tokens. Full tables, cold-prompt latencies, long prompts and
methodology are in [docs/RESULTS.md](docs/RESULTS.md).

These numbers were measured with an earlier build of TrnRT, at release 0.1.0's batch presets, which this release's
builds replace. At release 0.1.0, this repository passed these checks against that build
([docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md#verification-status)):

- Graph equivalence: EQUAL on all 32 ranks, for all 157 graphs that build compiles in its default batch-12
  configuration.
- Outputs: byte-identical to that build's on 384 of 384 requests.
- Serving: the two-engine serve in the [Quickstart](#quickstart) passed end to end on the device.

This release's builds read EQUAL against the builds we serve, with bitwise-equal outputs on the device, and its
comparison with H100 and H200 above is a run of this repository. On this release the two-engine serve has run end to
end on CPU only so far; the device run is pending.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
    <img alt="Clients reach a session-affine router on port 8000, which sends each session to one of two engines. Each engine is tensor-parallel over 32 logical NeuronCores on 8 chips. Offline, five steps build the compile cache the engines load." src="docs/assets/architecture-dark.svg" width="100%">
  </picture>
</p>

Decode is not limited by memory bandwidth here; small instructions, kernel boundaries and exposed collectives dominate it. So
each decode megakernel follows three rules: keep the working set in SBUF, use both physical cores symmetrically, and move
the collectives into the kernel. [docs/MEGAKERNELS.md](docs/MEGAKERNELS.md) walks through every kernel.

## Repository layout

```text
trnrt/
├── __main__.py   CLI: serve, engine, compile
├── serve/        OpenAI API, session-affine router, output parsers
├── engine/       scheduler, prefix caches, tensor parallelism
├── models/       GLM-5.3-Flash: KDA, DSA, mHC, MoE, FP8 loading
├── kernels/      NKI decode megakernels and prefill kernels
└── compile/      offline compile: shapes, capture, neuronx-cc, strip
docker/           the serving and compile image
tools/            graph-equivalence gate, device checks, doc checks
benchmarks/       the recipe for every published point: builds, clients, scorers, accuracy
tests/            CPU test suite (no NeuronCore needed)
docs/             guides, results, kernel notes
```

More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Development

```bash
make dev     # editable install with test and lint tools (Python 3.13)
make check   # lint, type-check, then the CPU test suite
```

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for the test tiers and CI, [CONTRIBUTING.md](CONTRIBUTING.md) to send a
change (pull requests target `development`), [SUPPORT.md](SUPPORT.md) to get help, and [SECURITY.md](SECURITY.md) to
report a vulnerability.

## AWS resources

| Resource | Link |
|---|---|
| Trainium2 and `trn2` instances | [aws.amazon.com/ec2/instance-types/trn2](https://aws.amazon.com/ec2/instance-types/trn2/) |
| AWS Neuron SDK documentation | [awsdocs-neuron.readthedocs-hosted.com](https://awsdocs-neuron.readthedocs-hosted.com/) |
| NKI (Neuron Kernel Interface) | [NKI documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/index.html) |
| Neuron deep learning containers | [github.com/aws-neuron/deep-learning-containers](https://github.com/aws-neuron/deep-learning-containers) |
| EC2 Capacity Blocks for ML | [aws.amazon.com/ec2/capacityblocks](https://aws.amazon.com/ec2/capacityblocks/) |

## Acknowledgments

Thanks to the AWS Neuron team for NKI and its documentation, to Z.ai for releasing GLM-5.3-Flash, and to SemiAnalysis
for AgentX and its public traces. TrnRT includes code derived from other Apache-2.0 projects: see [NOTICE](NOTICE)
and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

[Apache License 2.0](LICENSE).

<p align="center">
  <br>
  <a href="https://runanywhere.ai">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/runanywhere-lockup-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/runanywhere-lockup-light.svg">
      <img alt="RunAnywhere" src="docs/assets/runanywhere-lockup-dark.svg" height="32">
    </picture>
  </a>
  <br>
  <sub>Built by <a href="https://runanywhere.ai">RunAnywhere</a>.</sub>
</p>

<sub>AWS, Amazon Web Services, Trainium, Inferentia and Neuron are trademarks of Amazon.com, Inc. or its affiliates. The
AWS logo appears here as published in AWS's Architecture Icons. TrnRT is an independent open-source project, not
affiliated with or endorsed by Amazon Web Services.</sub>
