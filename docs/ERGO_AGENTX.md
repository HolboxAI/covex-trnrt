# Amazon Ergo AgentX benchmark — plan and phase tracker

Target: publish the first Amazon Ergo AgentX curve on one AWS `trn2.48xlarge` (c1–c32, P90
tokens/sec/user and millions of tokens per dollar), building on branch `feat/ergo-mxfp4-trn2`
(TP=64 over 16 chips, MXFP4 experts).

## Phase tracker

| Phase | What it does | Status | Evidence |
|---|---|---|---|
| 0 | Verify the model definition and MXFP4 layout against the real checkpoint | ✅ Done (2026-12-02) | config, tensor layout, key-set, HBM below |
| 1 | Reproduce Gate 2 on a `trn2.48xlarge`: toolchain and kernels on device | ✅ Done (2026-12-02) | 18 tests pass; timings within ~0–4% of docs; routing exact |
| 2 | Load the real checkpoint, convert to packed MXFP4, validate numerics against the vLLM Ergo image | ✅ Done (loader + dequant + forward) | 1275 tensors match; dequant finite; forward finite; vLLM cross-check needs GPU |
| 3 | Finish the missing kernels (attention prefill, dense layer, embeddings, RMSNorm, LM head, sampler) and the full 64-layer graph | ✅ NKI kernels done | attention (decode+prefill, global+local) + MoE v1/v2; dense/embeddings/norm/LM-head/sampler are XLA ops in Phase 4 |
| 4 | Adapt the engine to Ergo TP=64/16-chip (batching, scheduler, OpenAI API, 1M-token KV cache) | ⬜ Pending | |
| 5 | Serve, sweep AgentX concurrency, plot tok/s vs tok/s/user, open the PR | ⬜ Pending | |

## Phase 0 — what was verified

- **Config match.** The published `Amazon-FMR/Ergo` `config.json` matches `trnrt/models/ergo.py`'s
  `ErgoConfig` field for field: hidden 8192, 64 layers (48 sliding-window + 16 global-NoPE),
  256 routed experts with `sigmoid_topk` top-8, `sqrt(8)` routing scale, GQA 64Q/8KV, head_dim 128,
  window 512, `max_position_embeddings` 1048576, MXFP4.
- **Packed-U8 MXFP4 layout match.** The real checkpoint stores experts as packed U8 with E8M0 block-32
  scales, exactly as `pack_mxfp4`/`dequant_mxfp4` define: `up_proj` U8 [256, 4096, 4096] + scale
  [256, 4096, 256]; `down_proj` U8 [256, 8192, 2048] + scale [256, 8192, 128]; `gate_kernel` BF16
  [8192, 256]; `router_bias` F32 [256]; `expert_output_norm.scale` F32 [256, 8192]; shared experts BF16.
- **Key-set equality.** `required_checkpoint_keys` produces 1275 names; the checkpoint's
  `weight_map` has 1275 names; zero missing, zero extra.
- **HBM fit.** Sharded weights are 9.25 GiB/core at TP=64; with FP8 KV the 24 GiB/core headroom is
  12.75 GiB at 512K context tokens and 2.54 GiB at 3.2M tokens, so the 626 GB MXFP4 checkpoint fits
  with a 1M-token cache.
- **CPU tests.** `pytest tests/test_ergo_mxfp4.py` on CPU: 11 passed, 7 skipped. The skips are the
  `nki`-simulator tests (Linux/Neuron-only), which move to Phase 1 on the device. Bit-level numerics
  against real weights are Phase 2 (needs the 626 GB download and the vLLM Ergo reference).

## Phase 1 — Gate 2 reproduced on device (done)

On a spot `trn2.48xlarge` (us-west-2d, `i-09335e2019d4b6e69`, pinned container SDK 2.32.0 on a
SDK 2.33.1 host):
- `pytest tests/test_ergo_mxfp4.py`: **18/18 passed**, including the 7 `nki`-simulator tests.
- `--mode cpu-check`: `parity_pass` (MoE `rel_l2 = 0.0`).
- `--mode cpu-compile`: 9 v2 graphs, `zero_spills`, 175.7 s.
- `--mode device` (torchrun, 64 ranks, warmup 3 / iters 10): timings within ~0–4% of the documented
  Gate-2 numbers; routing stats exact (98 distinct experts, 23.44% duplicate fraction). Gate verdict
  reproduced: `within_component_budget: false` (164.93 ms > 80 ms, 249.52 ms > 130 ms).
- Raw result: `benchmarks/results/2026-12-02-ergo-gate2-device-repro.json`.

## Phase 2 — checkpoint loader + real-weight validation (done)

- **Loader (CPU).** `trnrt/models/ergo_checkpoint.py`: lazy mmap `ErgoCheckpoint`, the name map (two
  renames), and TP=64 sharded loading for attention/MoE/dense. CPU tests prove the mmap shards reproduce
  `shard_weights_tp64` exactly.
- **Real-weight validation (device).** Loaded the full 626 GB checkpoint: 1275/1275 tensors, key-set match
  (0 missing/extra); `dequant_mxfp4` on a real expert gives finite, sane weights (std 0.011); and a 1-token
  `ErgoForCausalLM` forward produces finite `(1,1,262144)` bf16 logits. Result:
  `benchmarks/results/2026-12-02-ergo-checkpoint-validation.json`.
- **Remaining.** A bit-exact logit cross-check against the vLLM Ergo image needs a GPU instance (not
  runnable on trn2).

## Phase 3 — full reference model (in progress)

- **Done on CPU.** `ErgoForCausalLM` in `trnrt/models/ergo.py`: embeddings, 64 `ErgoBlock` layers, final
  norm, and the untied LM head, with the FP32 residual stream. `load_unsharded` reloads the whole
  checkpoint, and `test_full_model_roundtrip_forward` proves save → load → forward reproduces the
  reference logits exactly. This is the golden torch reference the NKI kernels are checked against.
  Top-level dtypes verified against shard 1 of the checkpoint: `tok_embeddings.weight` F32, `norm.weight`
  F32, `output.weight` BF16 (the embeddings are F32, not BF16, so the HBM estimate counts 4+2 bytes).
- **Attention (device).** `trnrt/kernels/ergo_gqa.py` has decode (from the ergo branch) and now chunked
  prefill for both global (causal) and local (windowed W=512) layers, S >= 128, flash-attention-style online
  softmax with no [S,S] materialization. Tested via `nki.simulate` against the rank reference (rel_l2 ~0.001).
- **MoE (device).** MXFP4 v1/v2 kernels already on the ergo branch (rel_l2 = 0.0 vs the torch ref).
- **Remaining = Phase 4.** The dense layer, embeddings, RMSNorm, LM head, and sampler are standard XLA
  ops (not custom NKI kernels); they get composed into the full 64-layer serving graph during the engine
  adaptation.

## Blockers

- **Provisioning rule: `trn2` spot instances only, never on-demand.**
- A `trn2.48xlarge` device host (Phase 1 onward).
- The `Amazon-FMR/Ergo` checkpoint and tokenizer at a pinned revision (Phase 2).
- A separate CPU load client (`c7i.48xlarge`) for the AgentX harness (Phase 5).
