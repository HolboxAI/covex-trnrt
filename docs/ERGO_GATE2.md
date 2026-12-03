# Amazon Ergo (`MXFP4`, `TP=64`) Gate 2 Results on Trainium2

Reproducible Gate 2 v1 and v2 measurements for **Amazon Ergo** (`Amazon-FMR/Ergo`: `1.1T` total / `55B` active, `H=8192`, `64` layers = `48` sliding-window `W=512` local + `16` global NoPE, `GQA 64Q / 8KV`, `d=128`, `E=256`, `top-8`, `I_moe=4096` -> `Is=64` per rank at `TP=64`) on one AWS `trn2.48xlarge` (`64` logical cores at `LNC=2`).

## Files

- Model definition and `TP=64` sharding math: [`trnrt/models/ergo.py`](../trnrt/models/ergo.py)
- Real-weight lazy mmap loader and `24 GiB/core` HBM auditor: [`trnrt/models/ergo_loader.py`](../trnrt/models/ergo_loader.py)
- 64-layer `TP=N` engine (prefill, sliding-window/global KV cache, 16-token greedy generation): [`trnrt/models/ergo_engine.py`](../trnrt/models/ergo_engine.py)
- NKI MXFP4 MoE v1 & v2 FP8-rebased skewed-ring kernels: [`trnrt/kernels/ergo_moe_mxfp4.py`](../trnrt/kernels/ergo_moe_mxfp4.py)
- NKI GQA local/global prefill and KV-cache decode kernels: [`trnrt/kernels/ergo_gqa.py`](../trnrt/kernels/ergo_gqa.py)
- Unit and `nki.simulate` parity tests: [`tests/test_ergo_mxfp4.py`](../tests/test_ergo_mxfp4.py)
- Loader, wiring, and 16-token greedy parity tests: [`tests/test_ergo_engine.py`](../tests/test_ergo_engine.py)
- Gate 1 / Gate 2 compile + `64`-rank device harness: [`tools/bench_ergo_gate1_trn2.py`](../tools/bench_ergo_gate1_trn2.py)
- Machine-readable Gate 2 v1 summary: [`docs/ergo_gate2_v1_results.json`](ergo_gate2_v1_results.json)
- Machine-readable Gate 2 v2 + standalone v1/v2 comparison summary: [`docs/ergo_gate2_v2_results.json`](ergo_gate2_v2_results.json)
- Machine-readable Gate 2 v3 compile verification (`12` NEFFs, `0` spills): [`docs/ergo_gate2_v3_compile.json`](ergo_gate2_v3_compile.json)
- Machine-readable `T=2048` prefill compile verification (`8` NEFFs, `0` spills): [`docs/ergo_prefill_compile.json`](ergo_prefill_compile.json)

## Gate 2 Reproduction Commands

Container image (`trn2.48xlarge`, `TP=64`, `LNC=2`):

```text
public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.24.0.1.1.0-neuronx-py313-sdk2.32.0-ubuntu24.04@sha256:be11c204f419a63e2487b2124005156dad091fb9edbfcadf42d81b745e284c12
```

Inside the container (`--privileged --network host --ipc=host -e PYTHONPATH=/opt/trnrt -e TRNRT_NUMA_PIN_OPTIONAL=1`):

1. **Unit tests + `nki.simulate` parity (v1 + v2 + GQA decode):**

```bash
pytest -v tests/test_ergo_mxfp4.py
python tools/bench_ergo_gate1_trn2.py --mode cpu-check --config /opt/ergo-meta/config.json --hidden 512 --experts 16
```

2. **Compile all 9 v2 + standalone v1/v2 `.neff` graphs (`neuronx-cc`):**

```bash
python tools/bench_ergo_gate1_trn2.py --mode cpu-compile \
  --config /opt/ergo-meta/config.json --cache-dir /cache/ergo-v2 \
  --world 64 --batches 1,16 --extra-cases 1:131072 --moe-version v2 --include-standalone-moe
```

3. **Run the 64-rank device timing benchmark (`trn2.48xlarge`):**

```bash
torchrun --nproc_per_node=64 --master_port=29500 \
  tools/bench_ergo_gate1_trn2.py --mode device \
  --config /opt/ergo-meta/config.json --cache-dir /cache/ergo-v2 \
  --world 64 --batches 1,16 --extra-cases 1:131072 --moe-version v2 \
  --include-standalone-moe --warmup 3 --iters 10 --chain 8
```

---

## Gate 2 v2 Instrumented Results (`trn2.48xlarge`, `TP=64`, `LNC=2`)

### 1. Standalone Routed MoE (`v1` vs `v2`, No Attention / Shared / Collectives)

| Batch | Version | Single-Sync Median (`us`) | Single-Sync P90 (`us`) | Back-to-Back (`chain=8`, `us`) | Sync Speedup (`v1 / v2`) | Back-to-Back Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `v1` (LUT gather + 192 scale matmuls/pair) | 1,845.1 | 1,988.5 | 1,579.5 | – | – |
| 1 | `v2` (FP8-rebased 4-slot ring, `Q=2`) | **409.7** | **529.0** | **277.9** | **4.50×** | **5.68×** |
| 16 | `v1` (LUT gather + 192 scale matmuls/pair) | 24,926.6 | 25,078.7 | 24,132.8 | – | – |
| 16 | `v2` (FP8-rebased 4-slot ring, `Q=2`) | **1,848.8** | **1,920.0** | **1,225.1** | **13.48×** | **19.70×** |

### 2. Synthetic Router Expert Distribution (`routing_stats`)

Measured on the deterministic `route_ergo_topk` assignments fed to standalone `v1` and `v2`:

| Batch | Total `(token, expert)` Assignments | Distinct Experts Selected | Max Tokens / Expert | Duplicate Fraction (`1 - distinct / total`) |
|---:|---:|---:|---:|---:|
| 1 | 8 | 8 | 1 | 0.0% |
| 16 | 128 | 98 | 3 | 23.44% |

At `B=16` (`128` assignments across `256` experts), ideal expert deduplication can eliminate at most `23.44%` of expert DMA traffic (`128 -> 98` loads).

### 3. Whole-Component v2 Compile (`0` Spills Across All 9 Graphs, `175.70 s` Parallel)

| Kind | Case | NEFF Bytes | Wall (s) | `curbb_max` | `curbb_sum` | SB / PSUM / DRAM Spills |
|---|---|---:|---:|---:|---:|---|
| `component` (`v2`) | `B=1, KV=512` | 167,397 | 3.19 | 428 | 993 | 0 / 0 / 0 |
| `component` (`v2`) | `B=1, KV=8192` | 221,397 | 3.30 | 1,481 | 2,373 | 0 / 0 / 0 |
| `component` (`v2`) | `B=1, KV=131072` | 959,960 | 8.09 | 23,561 | 24,453 | 0 / 0 / 0 |
| `component` (`v2`) | `B=16, KV=512` | 635,893 | 8.72 | 6,608 | 15,540 | 0 / 0 / 0 |
| `component` (`v2`) | `B=16, KV=8192` | 1,398,168 | 11.82 | 11,827 | 37,620 | 0 / 0 / 0 |
| `standalone_moe_v1` | `B=1` | 739,820 | 4.26 | 9,267 | 18,576 | 0 / 0 / 0 |
| `standalone_moe_v1` | `B=16` | 11,658,694 | 70.34 | 148,167 | 296,344 | 0 / 0 / 0 |
| `standalone_moe_v2` | `B=1` | 76,434 | 1.88 | 428 | 862 | 0 / 0 / 0 |
| `standalone_moe_v2` | `B=16` | 373,434 | 4.05 | 6,608 | 13,624 | 0 / 0 / 0 |

### 4. Whole-Component v2 Device Latency (`trn2.48xlarge`, `TP=64`, `LNC=2`)

| Case | v1 Single-Sync (`us/layer`) | v2 Single-Sync (`us/layer`) | v2 Single-Sync P90 (`us/layer`) | v1 Chained (`us/layer`) | v2 Chained (`us/layer`) |
|---|---:|---:|---:|---:|---:|
| `B=1, KV=512` | 3,971.0 | **2,545.9** | 2,936.1 | 1,976.0 | **840.3** |
| `B=1, KV=8192` | 4,162.5 | **2,693.6** | 2,801.6 | 2,118.3 | **869.5** |
| `B=1, KV=131072` | 6,438.2 | **5,004.3** | 5,071.3 | 4,386.6 | **3,022.6** |
| `B=16, KV=512` | 29,928.3 | **3,662.1** | 3,774.0 | 28,138.4 | **1,923.9** |
| `B=16, KV=8192` | 31,010.3 | **4,699.7** | 4,797.1 | 29,287.1 | **3,020.4** |

### 5. 64-Layer Component Projection (`48 * local + 16 * global`) and Gate Verdict

| Baseline | Metric | `B=1, 8K` | `B=1, 128K` | `B=16, 8K` | Synchronized `80 ms / 130 ms` Gate |
|---|---|---:|---:|---:|---|
| v1 | Single-Call Sync (`median_us`) | 257.21 ms | 293.62 ms | 1,932.72 ms | **FAIL** |
| v1 | Chained (`chain=8`) | 128.74 ms | 165.03 ms | 1,819.24 ms | Reference only |
| **v2** | **Single-Call Sync (`median_us`)** | **165.30 ms** | **202.27 ms** | **250.98 ms** | **FAIL** (`> 80 ms` and `> 130 ms`) |
| **v2** | **Chained (`chain=8`)** | **54.25 ms** | **88.70 ms** | **140.67 ms** | Reference only (`12.9×` v1->v2 at `B=16`) |

**Gate Outcome (`within_component_budget: false`):**

- `v2` cuts standalone routed MoE latency by **13.48× sync / 19.70× back-to-back at `B=16`** (`24,926.6 -> 1,848.8 us` sync, `24,132.8 -> 1,225.1 us` back-to-back) and cuts whole-component chained `B=16 8K` latency **12.9×** (`1,819.24 -> 140.67 ms`, `B=1 8K` `128.74 -> 54.25 ms`).
- However, under the synchronized per-layer `.cpu()` benchmark metric (`80 ms / 130 ms` gate), `v2` still measures `165.30 ms` at `B=1` and `250.98 ms` at `B=16`, failing `within_component_budget`. Note that per-layer host `.cpu()` sync in the single-layer harness adds `~1.7 ms/layer` (`~109 ms` over 64 calls at `B=1`) above the dependent chained rate (`54.25 ms` at `B=1 8K` / `140.67 ms` at `B=16 8K`), so even with zero per-layer host-sync (`54.25 ms` / `140.67 ms`), `B=16` chained (`140.67 ms`) remains above `130 ms` before dense/output/sampler work and before deduplicating the `23.4%` overlapping expert loads.

---

## Gate 2 v3 Compile Verification (`neuronx-cc` SDK 2.32, Serving Unpaused)

Based on the chained v2 numbers (`c1 = 54.25 ms`, `c16 = 140.67 ms`), the standalone decode gate is closed and full serving work (`T=2048` prefill + 64-layer `TP=64` real-weight engine) is unpaused. The v3 decode kernels preserve the hardware-DGE ring-5 MoE (`gather_hw=1`), `KV_TILE=512` 2-slot SBUF prefetch + `LNC=2` split-KV GQA (`B=1`), and 2-AllReduce layer coalescing, verified across `12` compiled `.neff` graphs (`176.42 s`, `0` SB spills, `0` PSUM score, `0` DRAM demotions):

| Kind | Case | NEFF Bytes | Wall (s) | `curbb_max` | `curbb_sum` | SB / PSUM / DRAM Spills |
|---|---|---:|---:|---:|---:|---|
| `component` (`v3`) | `B=1, KV=512` | 171,847 | 4.01 | 428 | 948 | 0 / 0 / 0 |
| `component` (`v3`) | `B=1, KV=8192` | 226,246 | 4.09 | 428 | 1,589 | 0 / 0 / 0 |
| `component` (`v3`) | `B=1, KV=131072` | 611,794 | 5.25 | 5,274 | 11,429 | 0 / 0 / 0 |
| `component` (`v3`) | `B=16, KV=512` | 931,673 | 12.90 | 6,608 | 14,702 | 0 / 0 / 0 |
| `component` (`v3`) | `B=16, KV=8192` | 1,336,352 | 14.20 | 6,608 | 24,542 | 0 / 0 / 0 |
| `standalone_moe_v1` | `B=1` | 739,780 | 4.83 | 9,267 | 18,576 | 0 / 0 / 0 |
| `standalone_moe_v1` | `B=16` | 11,658,995 | 70.21 | 148,167 | 296,344 | 0 / 0 / 0 |
| `standalone_moe_v2` | `B=1` | 76,370 | 2.30 | 428 | 862 | 0 / 0 / 0 |
| `standalone_moe_v2` | `B=16` | 373,581 | 5.00 | 6,608 | 13,624 | 0 / 0 / 0 |
| `standalone_gqa` | `B=1, KV=8192` | 84,234 | 1.84 | 354 | 693 | 0 / 0 / 0 |
| `standalone_gqa` | `B=1, KV=131072` | 465,265 | 3.12 | 5,274 | 10,533 | 0 / 0 / 0 |
| `standalone_gqa` | `B=16, KV=8192` | 482,867 | 3.09 | 5,300 | 10,600 | 0 / 0 / 0 |

---

## Real `Amazon-FMR/Ergo` Layer-1 Verification & `T=2048` Prefill Compile

### 1. Real Checkpoint Layer-1 (`layers.1`, `E=256`, `TP=64`) MXFP4 v2 Parity & HBM Audit

Verified directly on published weights (`model-00001`, `model-00002`, and `model-00003-of-00065.safetensors`):

- `v2` pack shape: `[256, 128, 8448]` (`264.0 MiB` per layer per core, `4.318 s` CPU pack time)
- Exact FP8-rebased tiles: **`3,145,728 / 3,145,728`** (`100.0%` exact)
- Original `v1` dequantized MXFP4 vs `v2` FP8-rebased routed MoE reference parity on real `layers.1` rank-0 weights:
  - `B=1` (`8` experts): `rel_l2 = 0.002321`, `max_abs = 0.000791`
  - `B=16` (`82` distinct experts): `rel_l2 = 0.002216`, `max_abs = 0.002396`

| Component (`TP=64`, `24.0 GiB/core` Trn2 HBM) | Projected Size (`GiB/core`) | Notes |
|---|---:|---|
| Routed MXFP4 `v2` blobs (`63` layers) | 16.242 | `264.0 MiB` per layer (`[256, 128, 8448]`) |
| Replicated `expert_output_norm.scale` (`F32`, `63` layers) | 0.492 | `256 * 8192 * 4 B` per layer |
| Other weights (vocab-parallel `F32` embed + `BF16` head + layer-0 dense + shared + attn + norms) | 1.211 | `tok_embeddings` `F32`, `output` `BF16` |
| **Total weights** | **17.945** | **`6.055 GiB/core` headroom before KV** |
| KV cache (`C16`, `ctx=8192`, `BF16`) | 1.188 | `16` global layers store `8192`; `48` local store `512` (`0.594 GiB` in FP8) |

### 2. `T=2048` Prefill `nki.simulate` Parity & Zero-Spill `.neff` Compile (`neuronx-cc` SDK 2.32)

- Container tests (`pytest -v tests/test_ergo_mxfp4.py tests/test_ergo_engine.py`): `24 passed`
- `cpu-check` (`nki.simulate`, `LNC=2`): `gqa_prefill_rel_l2` = `0.001721` (`local_s640`) and `0.001726` (`global_s640`), `parity_pass: true`
- `cpu-compile --include-prefill --prefill-len 2048 --prefill-ffn-chunk 16` (`38.352 s`, all `8` graphs `0 / 0 / 0` SB/PSUM/DRAM spills):

| Kind | Sequence / Chunk | NEFF Bytes | Wall (s) | `curbb_max` | `curbb_sum` | SB / PSUM / DRAM Spills |
|---|---|---:|---:|---:|---:|---|
| `prefill_attn_local` (`W=512`) | `T=2048` | 200,469 | 3.23 | 817 | 1,592 | 0 / 0 / 0 |
| `prefill_attn_global` (NoPE) | `T=2048` | 240,346 | 2.87 | 1,576 | 2,984 | 0 / 0 / 0 |
| `prefill_ffn_chunk` (`v2`) | `chunk=16` (`T=2048`) | 445,347 | 6.00 | 6,608 | 13,610 | 0 / 0 / 0 |

### 3. `vocab_parallel=True` HBM Budget & 64-Rank Neuron Runner (`10` `.neff` Graphs)

- **HBM budget fix (`< 18.5 GiB/core` enforced before device copy):** `ErgoTPModel.from_checkpoint` (`trnrt/models/ergo_engine.py`) and `load_model` (`trnrt/models/loader.py`) now default `vocab_parallel=True` (`tp > 1`) and `drop_raw_mxfp4=True` (`moe_mode="v2"`), enforcing `assert_rank_weight_budget(..., max_gib=18.5)` (`trnrt/models/ergo_loader.py`). Replicating unsharded `tok_embeddings` (`8.0 GiB`) and `output` (`4.0 GiB`) across all 64 ranks would have pushed per-core weights to `29.76 GiB > 24.0 GiB` HBM; sharding vocab `1/64` (`4,096` rows/core) keeps per-core weights at `17.945 GiB`.
- **Stateless 64-rank runner (`trnrt/models/ergo_neuron.py`, `tools/run_ergo_trn2.py`):** Defines 9 stateless compiled shells (`10` `.neff` graphs with local/global attention specialization) matching full 4-layer CPU eager parity (`tests/test_ergo_engine.py`), reporting separate `prefill_ms` and `decode_ms` / `decode_ms_per_tok` / `decode_tok_s` alongside wall time:
  - Fixed two `F64` HLO literal promotions under `--auto-cast=none` (`torch.full_like` bounds in `_variance_residual` and `int64` column comparison in `ErgoNeuronFinalHead`) and bounded `--compile-workers` by available host RAM (`MemAvailable // 16 GiB`, capped at `10`).
  - All `10/10` graphs compiled on Neuron SDK 2.32 (`31.326 s` wall time, [`docs/ergo_runner_compile.json`](ergo_runner_compile.json)) with **`0` PSUM score** and **`0` DRAM demotions** across all 10 graphs and **`0 / 0 / 0` spills** across all 7 decode, MoE-FFN, embed, and final-head graphs (`dense_prefill`: `305` SB spills and `moe_prefill_attn_*`: `43` SB spills from the outer `[2048, 8192]` F32 RMSNorm/residual wrapper around the zero-spill NKI attention kernels).

| Graph Kind | Key | NEFF Bytes | Wall (s) | `hlo_insts` | SB / PSUM / DRAM Spills |
|---|---|---:|---:|---:|---|
| `embed_prefill` | `42022996` | 71,360 | 1.87 | 30 | 0 / 0 / 0 |
| `embed_decode` | `47b1cfa1` | 54,577 | 1.73 | 27 | 0 / 0 / 0 |
| `final_head_greedy` | `3e8fc167` | 178,261 | 2.74 | 86 | 0 / 0 / 0 |
| `dense_prefill` | `96b84e12` | 815,619 | 7.89 | 234 | 305 / 0 / 0 |
| `moe_prefill_attn_local` | `d5137838` | 544,382 | 5.62 | 162 | 43 / 0 / 0 |
| `moe_prefill_attn_global` | `cfd48533` | 580,823 | 5.41 | 132 | 43 / 0 / 0 |
| `moe_prefill_ffn_chunk` | `44c5d195` | 762,040 | 9.42 | 168 | 0 / 0 / 0 |
| `dense_decode` | `79ad04f7` | 232,662 | 3.53 | 263 | 0 / 0 / 0 |
| `moe_decode_local` | `d1855687` | 247,315 | 4.38 | 342 | 0 / 0 / 0 |
| `moe_decode_global` | `084610fc` | 260,296 | 4.21 | 310 | 0 / 0 / 0 |

### 4. Step 3 Real-Weight 64-Rank Bring-Up (`trn2.48xlarge`, **Parity-Failing / Unverified**)

> [!WARNING]
> **Parity status: FAILED / UNVERIFIED.** Both prompts emitted high-frequency punctuation tokens (`[251336, 549, 251336, ...]`, `", and,  (  \n, ;, ,  "`) instead of the Bedrock `us.amazon.ergo-1.0` reference (`"The capital of France is Paris."`, [`ergo_bedrock_ref.json`](ergo_bedrock_ref.json)). Latency and memory numbers below are recorded strictly for bring-up tracking and **must not** be cited as validated inference performance until token parity is fixed.

- **Artifact:** [`docs/ergo_trn2_step3_unverified.json`](ergo_trn2_step3_unverified.json)
- **Peak HBM & Load:** `18.575 GiB / 24.0 GiB` per logical core (`19,945,185,280` bytes, `5.425 GiB` free headroom); `10/10` NEFF cache hits (`22.042 s` warm compile, `94 s` S3 download, `2,661.953 s` parallel 64-rank v2 pack + HBM load).
- **Warm B=1 decode speed (unverified tokens):** `49.835 ms/tok` (`20.066 tok/s`) on 62-token prompt; `48.654 ms/tok` (`20.553 tok/s`) on 2,048-token prompt (`15` decode steps after first token).
- **Warm `T=2048` prefill wall time (unverified tokens):** `53,002.176 ms` (`38.64 tok/s`) measured wall time across `63` MoE layers × `128` host-synced `.cpu()` `B=16` chunk calls (`46,136.017 ms` `.cpu()` staging + `55.932 ms` KV repack + `6,810.227 ms` residual host-timer subtraction; pure on-device prefill is not yet measured).

### 5. Early Checkpoint Parity & Live Roadmap

- **Early CPU + `nki.simulate` parity (`PASS` on embed + Layers 0–1):** [`docs/ergo_ref_early_l0_1.json`](ergo_ref_early_l0_1.json) verified unmodified NVIDIA `nemo_automodel` against TrnRT `TP=64` on the 62-token chat prompt (`rel_l2 = 0.0` embed, `0.002111` Layer 0 dense, `0.005509` Layer 1 `v2` FP8-rebased MoE) and `nki.simulate` (`rel_l2 = 0.000559` GQA prefill, `0.0` `v2` MoE for `gather_hw=0/1`).
- **Live gate checklist & guardrails:** See [`docs/ERGO_STATUS.md`](ERGO_STATUS.md) for the current 4-layer `trn2.48xlarge` bisect, 64-layer CPU greedy reference, on-device multi-chunk `1M` prefill, and `ErgoEngine` (`trnrt serve`) integration gates.
