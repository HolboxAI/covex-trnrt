# Amazon Ergo (`Amazon-FMR/Ergo`) Bring-Up & AgentX Status

Single source of truth for the `Amazon-FMR/Ergo` (`ErgoForCausalLM`, `1.1T` total / `55B` active MXFP4 MoE, 64 layers) port on one `trn2.48xlarge` (`16` Trainium2 chips, `64` logical NeuronCores at `LNC=2`, `TP=64`).

> [!IMPORTANT]
> **AgentX benchmark status (2 Dec 2026): `0` scored points.**
> The full 65-shard model compiles (`10/10` NEFFs), fits in HBM (`18.575 / 24.0 GiB/core`), and executes on `trn2.48xlarge`, **but on-device token generation is not yet parity-verified** ([`ergo_trn2_step3_unverified.json`](ergo_trn2_step3_unverified.json)). Any latency or throughput figure recorded before 64-layer greedy token parity passes is strictly diagnostic and must not be cited as validated model performance.

---

## 1. Gate Checklist

| # | Gate | Status | Evidence / Code | What counts as done |
|---|---|---|---|---|
| 1 | **Gate 2 NKI kernels (`v2` FP8-rebased MoE + GQA)** | **Done** | [`ERGO_GATE2.md`](ERGO_GATE2.md), [`ergo_gate2_v2_results.json`](ergo_gate2_v2_results.json) | `0` spills across decode NEFFs; `v2` MoE `4.50x` (`B=1`) and `13.48x` sync / `19.70x` chained (`B=16`) faster than `v1`; `rel_l2 = 0.0` in `nki.simulate`. |
| 2 | **64-rank Neuron compile & HBM fit on `trn2.48xlarge`** | **Done** | [`ergo_runner_compile.json`](ergo_runner_compile.json), [`ergo_trn2_step3_unverified.json`](ergo_trn2_step3_unverified.json) | `10/10` NEFFs compile cleanly (`22.04 s` warm cache); real 65-shard checkpoint loads in `18.575 / 24.0 GiB/core` (`5.425 GiB/core` free). |
| 3 | **Early CPU + `nki.simulate` parity vs. upstream `nemo_automodel`** | **Done** | [`ergo_ref_early_l0_1.json`](ergo_ref_early_l0_1.json), [`ergo_bedrock_ref.json`](ergo_bedrock_ref.json) | Unmodified `nemo_automodel` `ErgoTokenEmbedding`, Layer 0 dense, and Layer 1 MoE match TrnRT CPU TP=64 (`rel_l2 = 0.0`, `0.002111`, `0.005509`) and `nki.simulate` (`0.000559` GQA prefill, `0.0` `v2` MoE `ghw=0/1`) on the 62-token chat prompt (`sha256: 08aa4293...`). |
| 4 | **On-device token parity (`trn2.48xlarge` vs. 64-layer reference)** | **In progress** | [`tools/run_ergo_trn2.py`](../tools/run_ergo_trn2.py), [`trnrt/models/ergo_neuron.py`](../trnrt/models/ergo_neuron.py) | Isolate silicon divergence via `--max-layers 4 --dump-hidden-dir` (`--moe-gather-hw {1,0}`), match full 64-layer greedy token IDs + top-10 logits, and cache pre-packed shards (`--save-packed-dir` / `--load-packed-dir`) to replace the `2,662 s` cold pack. |
| 5 | **On-device multi-chunk `1M` prefill & grouped MoE prefill** | **Pending** | [`trnrt/models/ergo_neuron.py`](../trnrt/models/ergo_neuron.py), [`trnrt/kernels/ergo_gqa.py`](../trnrt/kernels/ergo_gqa.py) | Remove the `2,048`-token single-chunk cap and eliminate the `8,064` `.cpu()` MoE chunk syncs (`53,002 ms` wall time at `T=2048`). Multi-chunk prefill attends to prior KV on device up to `1,048,576` tokens. |
| 6 | **Connect `ErgoEngine` (`trnrt serve`) to 64-rank `ErgoNeuronRunner`** | **Pending (CPU adapter merged)** | [`trnrt/engine/ergo_engine.py`](../trnrt/engine/ergo_engine.py), [`tests/test_ergo_serve.py`](../tests/test_ergo_serve.py) | CPU `ErgoEngine` + `LLMEngine` dispatch + `client_ergo.sh` are merged (`107 passed, 3 skipped`). Remaining: wire 64-rank `ErgoNeuronRunner` with `W=512` local-ring fork snapshots (`6.0 MiB/core`) and pass live container HTTP SSE + tool-call replay checks. |
| 7 | **Scored AgentX `C1` (`--chips 16`) & `C4 / C8` curve** | **Pending** | [`benchmarks/agentx/client_ergo.sh`](../benchmarks/agentx/client_ergo.sh), [`benchmarks/preflight.py`](../benchmarks/preflight.py) | 1-hour profiled `C1` AgentX run at full `1,048,576` window scored with `--chips 16`, followed by paged FP8 KV + `--host-cache-gb` (per-rank) for `C4 / C8`. |

---

## 2. What Known Measurements Actually Mean

- **Step 3 unverified `B=1` decode (`49.84 ms/tok` at 62 tokens, `48.65 ms/tok` at 2,048 tokens):**
  Measured on `trn2.48xlarge` (Neuron SDK 2.32, `TP=64`, real 65-shard weights packed as `v2` FP8) across 15 decode steps after prefill ([`ergo_trn2_step3_unverified.json`](ergo_trn2_step3_unverified.json)). It executes all 64 layers per token (`~0.76 ms/layer` end-to-end vs. `165.3 ms` single-call host-synced projection), **but emitted wrong tokens** (`[251336, 549, 251336, ...]`, `", and,  ( ..."`). Treat as an unverified mechanical timing only.
- **Step 3 unverified `T=2048` prefill (`53,002 ms` wall time = `38.64 tok/s`):**
  The `53.0 s` wall time is dominated by temporary `.cpu()` host syncs across `63` MoE layers × `128` chunks (`8,064` `B=16` calls). The `6,810 ms` `prefill_compute_ms` field in [`ergo_trn2_step3_unverified.json`](ergo_trn2_step3_unverified.json) is a host-timer subtraction across `.cpu()` sync boundaries, **not** a measured pure-device prefill time.
- **Bedrock text reference vs. token-ID parity:**
  [`ergo_bedrock_ref.json`](ergo_bedrock_ref.json) (`us.amazon.ergo-1.0`) stores rendered text only: `"The capital of France is Paris."`. Its first generated word is `"The"`, **not** `"Paris"`. Token-level parity gates on the 64-layer CPU greedy token IDs and top-10 logits for the identical 62 prompt IDs (`sha256: 08aa4293e04cc78196a69f50aa492e7c116559d6f4597384858197081ae90463`).
- **Early L0–1 parity isolates silicon / NEFF compilation:**
  Because [`ergo_ref_early_l0_1.json`](ergo_ref_early_l0_1.json) passed against unmodified NVIDIA `nemo_automodel` on CPU (`0.0%` embed, `0.21%` Layer 0, `0.55%` Layer 1) and in `nki.simulate` (`0.056%` GQA prefill, `0.0%` `v2` MoE for both `gather_hw=0` and `gather_hw=1`), checkpoint weight transposes, MXFP4 $\to$ FP8 `v2` rebasing, and chat prompt rendering are verified for Layers 0–1. The Step 3 failure lies in compiled NEFFs or on-device execution (e.g., per-rank `vocab_start_t` constant folding in `ErgoNeuronEmbed` / `ErgoNeuronFinalHead`, `dge_mode.hwdge` hardware gather behavior, or `T=2048` Flash-Prefill wrapper spills).

---

## 3. Architectural Guardrails (Do Not Repeat)

1. **Do not re-run 64-layer `tools/run_ergo_trn2.py --mode generate` before the 4-layer bisect passes.**
   Cold 65-shard `v2` packing takes `44.4 min` on `trn2.48xlarge`. Use `--max-layers 4 --dump-hidden-dir` against CPU reference states first, and persist packed shards with `--save-packed-dir` / `--load-packed-dir` once parity passes.
2. **Never set `NEURON_RT_DISABLE_EXECUTION_BARRIER=1`.**
   As documented in [`trnrt/engine/engine.py`](../trnrt/engine/engine.py), disabling Neuron runtime execution barriers corrupts collective buffers and causes multi-rank hangs.
3. **Keep `TP=64` + `v2` FP8-rebased weights for 1-node `C1–C4` decode.**
   - Trainium2 (`NeuronCore-v3`) has no native FP4 TensorE instruction; `v2` offline E2M1+E8M0 $\to$ `float8_e4m3fn` + BF16 block-scale rebasing beat `v1` nibble unpacking by `4.5×–19.7×` and already fits in `18.575 / 24.0 GiB/core`.
   - At `B=1` (`8` active experts/token), `TP=64` reads an evenly balanced `8.25 MiB/layer/core` (`0.52 GiB/step`), whereas whole-expert `EP=64` (`8` local experts/core) suffers `1–2` hot-expert collisions per layer (`66–132 MiB/layer` straggler reads = `8–16×` worse per-step HBM bottleneck). Use expert-grouped execution on **prefill**, not `B=1` decode.
4. **Keep the full `1,048,576`-token context window for AgentX.**
   AgentX coding trajectories average ~`219K` input tokens and reach ~`997K`; truncating or rejecting above `200K` invalidates ~`39%` of benchmark requests.
   - `C1` fits in HBM: `1 × 1,048,576` FP8 global KV slot across the 16 global layers (`[3, 7, ..., 63]`, `1` KV head/rank after `8 -> 64` GQA replication) costs `4.00 GiB/core`, plus `6.0 MiB/core` across the 48 `W=512` local sliding-window rings (`4.01 GiB < 5.425 GiB` free headroom).
   - Multi-turn branching must snapshot the 48 `W=512` local rings (`6.0 MiB/core`) **at the fork token**, not only at completion end.
   - `C4 / C8` requires paged FP8 global KV + `--host-cache-gb` (note: `--host-cache-gb` is allocated **per rank**, so `8` means `512 GiB` across 64 ranks) and/or context-parallel KV deduplication across the 8 ranks sharing each KV head (`4.00 -> 0.50 GiB/core` per `1M` tokens).
