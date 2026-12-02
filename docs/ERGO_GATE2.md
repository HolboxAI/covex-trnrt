# Amazon Ergo on Trainium2: first kernel timing (v1)

This page records the first device timing of [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) kernels on one AWS `trn2.48xlarge`. It is a kernel prototype: it does not load the released weights or serve requests, so there is no AgentX point yet.

| Item | Value |
|---|---|
| Model | Amazon Ergo, 1.1T parameters, 55B active per token, MXFP4 experts |
| Layers | 64: 48 with a 512-token sliding window, 16 with full (global) attention |
| MoE | 256 experts, top 8 per token, hidden size 8,192 |
| Instance | `trn2.48xlarge`, 16 chips, one engine tensor-parallel over 64 logical NeuronCores (LNC 2) |
| Software | Neuron SDK 2.32 |
| Weights | Random, at Ergo's real shapes |
| Correctness | NKI simulator against a PyTorch reference (15 tests); not checked against the released checkpoint |
| Date | 2 Dec 2026 |

## Result

The decode step is projected from one timed layer: 48 × the local-attention layer plus 16 × the global-attention layer. A timed layer is the attention read from the cache, the MoE and three tensor-parallel reductions. The projection leaves out the first dense layer, cache writes, the output head and prefill.

| Concurrency | Context | Decode step, 64 layers (projected) | Decode tok/s per user (projected) | Target | Result |
|---|---|---|---|---|---|
| c1 | 8K | 128.7 ms | 7.8 | ≤ 80 ms | Missed |
| c1 | 128K | 165.0 ms | 6.1 | – | – |
| c4 | – | not timed | – | – | – |
| c8 | – | not timed | – | – | – |
| c16 | 8K | 1,819 ms | 0.55 | ≤ 130 ms | Missed |
| c24 | – | not timed | – | – | – |
| c32 | – | not timed | – | – | – |

The c1 and c16 rows are a decode batch of 1 and 16. They are a ceiling on interactivity at that concurrency, not an AgentX score.

These figures run 8 layers back to back before waiting for the device, as a server would. Timed one layer per call, the steps are 257.2 ms, 293.6 ms and 1,932.7 ms. The targets were set against the one-layer-per-call figures, and both were missed either way.

## Files in the v1 baseline

- Model definition and `TP=64` sharding math: [`trnrt/models/ergo.py`](../trnrt/models/ergo.py)
- NKI MXFP4 MoE v1 kernel and lossless U8 packer: [`trnrt/kernels/ergo_moe_mxfp4.py`](../trnrt/kernels/ergo_moe_mxfp4.py)
- NKI GQA local/global prefill and KV-cache decode kernels: [`trnrt/kernels/ergo_gqa.py`](../trnrt/kernels/ergo_gqa.py)
- Unit and `nki.simulate` parity tests (`15` tests): [`tests/test_ergo_mxfp4.py`](../tests/test_ergo_mxfp4.py)
- Compile and 64-rank device timing harness: [`tools/bench_ergo_gate1_trn2.py`](../tools/bench_ergo_gate1_trn2.py)
- Compile and device results as JSON: [`docs/ergo_gate2_v1_results.json`](ergo_gate2_v1_results.json)

## How to reproduce

Container image (`trn2.48xlarge`, `TP=64`, `LNC=2`):

```text
public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.24.0.1.1.0-neuronx-py313-sdk2.32.0-ubuntu24.04@sha256:be11c204f419a63e2487b2124005156dad091fb9edbfcadf42d81b745e284c12
```

Inside the container (`--privileged --network host --ipc=host -e TRNRT_NUMA_PIN_OPTIONAL=1`):

1. **Unit tests + `nki.simulate` parity:**

```bash
pytest -v tests/test_ergo_mxfp4.py
python tools/bench_ergo_gate1_trn2.py --mode cpu-check --config /opt/ergo-meta/config.json --hidden 512 --experts 16
```

2. **Compile the five graphs:**

```bash
python tools/bench_ergo_gate1_trn2.py --mode cpu-compile \
  --config /opt/ergo-meta/config.json --cache-dir /cache/ergo-gate2 \
  --world 64 --batches 1,16 --extra-cases 1:131072
```

3. **Run the 64-rank device timing benchmark (`trn2.48xlarge`):**

```bash
torchrun --nproc_per_node=64 --master_port=29500 \
  tools/bench_ergo_gate1_trn2.py --mode device \
  --config /opt/ergo-meta/config.json --cache-dir /cache/ergo-gate2 \
  --world 64 --batches 1,16 --extra-cases 1:131072 --warmup 3 --iters 10 --chain 8
```

## Per-layer timings

One layer on the device, 64 ranks, median of 10 runs after 3 warm-up runs. Both physical cores of each logical core were in use (the kernel splits its work across the two-program grid).

| Users (decode batch) | Layer type | Cache length (tokens) | One layer per call, median | One layer per call, P90 | 8 layers back to back, per layer |
|---|---|---|---|---|---|
| 1 | Local | 512 | 3.97 ms | 4.09 ms | 1.98 ms |
| 1 | Global | 8,192 | 4.16 ms | 4.26 ms | 2.12 ms |
| 1 | Global | 131,072 | 6.44 ms | 6.52 ms | 4.39 ms |
| 16 | Local | 512 | 29.93 ms | 30.05 ms | 28.14 ms |
| 16 | Global | 8,192 | 31.01 ms | 31.16 ms | 29.29 ms |

What the numbers show:

- **Cost grows 14× from 1 user to 16.** No work is shared across users in the v1 MoE kernel.
- **A 16× longer cache adds 2.3 ms per global layer,** or 36 ms per step. Attention over long context is not the bottleneck.

## Compile

All five graphs compiled on the first attempt with no spills (232 s in parallel).

| Users (decode batch) | Cache length (tokens) | Compile time | Compiled size | Instructions per core |
|---|---|---|---|---|
| 1 | 512 | 55 s | 0.8 MB | 9,267 |
| 1 | 8,192 | 55 s | 0.9 MB | 9,267 |
| 1 | 131,072 | 55 s | 1.6 MB | 23,561 |
| 16 | 512 | 121 s | 11.9 MB | 148,167 |
| 16 | 8,192 | 128 s | 12.7 MB | 148,167 |

## Why v1 is slow

The v1 MoE kernel handles one (token, expert) pair at a time. For each pair it reloads that expert's packed 4-bit weights, unpacks them in 64 small tiles with table lookups, and runs 192 extra matmuls only to broadcast the block scales. The next version unpacks each selected expert once per step in wide tiles and runs all of its tokens together.

Exact values for every case are in [ergo_gate2_v1_results.json](ergo_gate2_v1_results.json).
