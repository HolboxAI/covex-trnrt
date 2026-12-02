# Phase 3 gap map — what "serve Ergo" actually requires

Source of truth: `trnrt/models/decoder.py` (`DecoderForCausalLM` + `DecoderLayer`),
`trnrt/models/config.py` (`ModelConfig`), `trnrt/models/loader.py` (`load_model`),
`trnrt/engine/model_runner.py` (the engine loop). The Ergo branch is **standalone**
— it is not wired into any of these.

## The engine's model contract

`model_runner.py` calls these on the model (must be reimplemented for Ergo):
- `forward_prefill(input_ids, positions, block_table, slot_mapping, last_index, …)`
- `forward_decode(input_ids, positions, block_table, context_lens, slot_mapping, …)`
- `forward_extend` / `forward_verify` (speculative decode; can be stubbed initially)
- `forward_logits(input_ids)` (scoring)
- KV/state cache: `kv_shapes` + `bind_kv_cache`, `state_shapes` + `bind_state`,
  `token_state_shapes` + `bind_token_states`, `aux_kv_shapes` + `bind_aux_kv`, `kv_layers`, `state_layers`
- `layer_tensors`, `layer_kind`, `group_fn`, `parameters`

`ModelConfig` is a frozen dataclass driving everything; `loader.load_model` builds it on `meta`
device then fills from safetensors with TP sharding via `get_slice` mmap.

## What is reusable (model-agnostic)

- `trnrt/serve/*` — router, API (OpenAI/Anthropic), scheduler, sampler, stats. None is GLM-specific.
- `ModelConfig` already has sigmoid-routing fields (`router_scoring="sigmoid"`, `router_bias`,
  `routed_scaling_factor`, `num_experts`, `moe_layers`) — GLM is also a sigmoid-topk MoE.
- **`DecoderForCausalLM._route` (decoder.py:678) is exactly Ergo's routing** (sigmoid + bias + topk +
  renormalize + scale) — reusable as-is. `_embed` / `_head` / `_sample` are nearly reusable too
  (Ergo: F32 embeddings, BF16 untied head, same sampler).
- The general `load_model` lazy-mmap + meta-device pattern.
- `ergo.py` reference + `ergo_moe_mxfp4.py` (MoE v1/v2) + `ergo_gqa.py` (GQA decode) — validated.

## Ergo-specific (what the decode loop must change)

- `_final`: GLM collapses hyper-connections (`_hybrid.final`); Ergo is a plain F32 RMSNorm.
- Attention: GQA 64Q/8KV (local sliding-window W=512 + global NoPE) vs GLM MLA/DSA/KDA.
- FFN: MXFP4 MoE (kernel exists) + dense layer-0 ReLU².
- Residuals: variance-preserving `ErgoResidual` gates (no hyper-connections, no MTP).

## What must be built

1. **Extend `ModelConfig`** for Ergo: `architecture="ergo"`, hybrid-attention spec (48 local
   sliding-window W=512 + 16 global NoPE per `global_attention_every_n_layers=4`), variance-preserving
   residual gates, `num_dense_blocks=1`, MXFP4 expert quant (currently hard-rejected at config.py:144),
   F32 residual stream, F32 embeddings.
2. **`DecoderLayer` for Ergo**: GQA attention (64Q/8KV, d=128) + dense layer-0 / MXFP4 MoE FFN +
   ErgoResidual, no hyper-connections, no MTP.
3. **`DecoderForCausalLM` for Ergo**: same interface, Ergo math — `_embed` (F32), `_final` (F32 RMSNorm),
   `_head` (BF16 LM head), `_run_layers`, `_route` (sigmoid_topk 256→8), `_sample`.
4. **Missing NKI kernels** (MoE + GQA *decode* exist; the rest do not):
   - prefill attention (local SWA causal mask + global causal mask) — the big one
   - embeddings (F32 lookup), final RMSNorm, LM head (BF16 linear), sampler
   - dense layer-0 FFN (ReLU²), the RMSNorm/residual gate ops around each sub-layer
5. **MXFP4 loader**: safetensors → packed U8 MXFP4 TP=64 shards, Ergo tensor names
   (`layers.{i}.feed_forward.up_proj` etc., `tok_embeddings.weight`, `norm.weight`, `output.weight`),
   embeddings F32 / output BF16 / norms F32. The FP8 loader (`_load_decoder`) is the template but is
   FP8 + GLM-names and rejects MXFP4.
6. **Engine changes**: TP=64 over all 16 chips (GLM is 2× TP=32), 256-expert routing gather, hybrid
   KV-cache layout (16 global layers store 1M context, 48 local store ≤512).

## Effort

Items 2–6 are the multi-week lift. Item 4 (prefill attention) and 6 (TP=64 + 256-expert routing)
are the risky/novel parts; the rest is mechanical but voluminous. This is "build a second inference
path," not "write one kernel." The gate (`within_component_budget=false`) is a separate Phase-5 problem.

## First concrete steps

1. Stub an `ErgoDecoder` with the `DecoderForCausalLM` interface, reusing `ergo.py` components, and
   get `forward_logits` correct on CPU (torch-native) — this is the correctness oracle.
2. Add `architecture="ergo"` to `ModelConfig.from_config_dict` and an Ergo `load_model` path.
3. Port the MoE + GQA-decode kernels into the decode loop; add prefill attention last.

## Decode-layer structure (from bench_ergo_gate1_trn2.py ErgoGate1DecodeLayer)

The bench harness's per-layer decode is a **simplified kernel-timing stub** — it must NOT be copied
verbatim into the serving loop. It uses plain residuals (`x + attn`, `h_mid + ffn`) and skips the
attention norms, q_norm/k_norm, and the variance-preserving `ErgoResidual` gates. The full serving
`_layer` must add those back around the NKI kernels:

1. `attention_norm` (ErgoComputeRMSNorm, F32) → wqkv → q_norm/k_norm → GQA decode kernel
   (`wrap_nki(ergo_gqa_decode_kernel)`, sliding-window or global mask) → wo + funcol.all_reduce.
2. `post_attention_norm` + `ErgoResidual` gate (beta/alpha blend).
3. `ffn_norm` → route (`route_ergo_topk` sigmoid-topk) → MXFP4 MoE kernel (`_call_routed_moe`) +
   funcol.all_reduce → shared expert → per-expert RMSNorm + renormalized weight sum.
4. `post_ffn_norm` + `ErgoResidual` gate.

The bench harness already shows the wiring pattern: `wrap_nki` + `platform.nki_grid()`,
`funcol.all_reduce(..., "sum", group)`, packed MXFP4 buffers via `_register_moe_buffers`, and
`route_ergo_topk` on device. The serving loop reuses all of that, wrapped in the full ErgoBlock math.

## KV-cache / decode-kernel contract (from kernels/ergo_gqa.py)

- The decode kernel is streaming online-softmax for S_q=1 over a **contiguous** K/V cache
  `[B, S_kv, 128]` (S_kv a multiple of 128), packed per call into `[B, N_blk, 128, 128]` TensorE blocks
  via `pack_kv_cache_blocks` (K `[d,k]` permuted, V `[k,d]`). K is stored pre-normalized + pre-rotated;
  V is raw. `build_decode_kv_mask` makes the `[B, N_blk, 1, 128]` additive mask from `kv_lens` +
  `is_local`/`window` (512).
- **Design decision:** the engine's KV cache is *paged* (`block_table` + `slot_mapping`), but the Ergo
  kernel assumes *contiguous*. First serving version: use a contiguous per-rank cache (matches the kernel,
  no paging/prefix-cache); add paging later. Local layers store only the last 512 tokens; global layers the
  full context.

## Engine KV allocation + decode driver (from engine/model_runner.py)

- The engine allocates paged KV as `[slots, nkv, Dk]` per layer (`slots = num_blocks * page_size`) via
  `model.kv_shapes()` + `alloc_kv()` + `model.bind_kv_cache()`, and compiles `forward_decode` whole
  (`compile_(model.forward_decode)`, line 366).
- The model's `_load`/`_store` do the paging (gather contiguous K/V from `block_table`/`slot_mapping`).
  So Ergo's `forward_decode` gathers a contiguous `[B, S_kv, 128]` slice from the paged cache, calls
  `ergo_gqa_decode_kernel`, and scatters back — the same pattern GLM's decoder uses. `forward_prefill` is
  compiled as prep graph → per-layer-run graphs → post graph (line 294), not whole.
