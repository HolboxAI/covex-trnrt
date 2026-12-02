# Amazon Ergo (`MXFP4`, `TP=64`) Gate 2 v1 on Trainium2

Reproducible Gate 2 v1 baseline for **Amazon Ergo** (`Amazon-FMR/Ergo`: `1.1T` total / `55B` active, `H=8192`, `64` layers = `48` sliding-window `W=512` local + `16` global NoPE, `GQA 64Q / 8KV`, `d=128`, `E=256`, `top-8`, `I_moe=4096` -> `Is=64` per rank at `TP=64`) on one AWS `trn2.48xlarge` (`64` logical cores at `LNC=2`).

## Files in the v1 Baseline

- Model definition and `TP=64` sharding math: [`trnrt/models/ergo.py`](../trnrt/models/ergo.py)
- NKI MXFP4 MoE v1 kernel and lossless U8 packer: [`trnrt/kernels/ergo_moe_mxfp4.py`](../trnrt/kernels/ergo_moe_mxfp4.py)
- NKI GQA local/global prefill and KV-cache decode kernels: [`trnrt/kernels/ergo_gqa.py`](../trnrt/kernels/ergo_gqa.py)
- Unit and `nki.simulate` parity tests (`15` tests): [`tests/test_ergo_mxfp4.py`](../tests/test_ergo_mxfp4.py)
- Gate 1 / Gate 2 compile + `64`-rank device harness: [`tools/bench_ergo_gate1_trn2.py`](../tools/bench_ergo_gate1_trn2.py)
- Machine-readable Gate 2 v1 compile and device summary: [`docs/ergo_gate2_v1_results.json`](ergo_gate2_v1_results.json)

## Gate 2 v1 Reproduction Commands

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

2. **Compile all 5 Gate 2 `.neff` graphs (`neuronx-cc`):**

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

## Measured Gate 2 v1 Results

### Compile Summary (`0` Spills Across All 5 Graphs, `232.18 s` Parallel)

| Case | NEFF Bytes | `neuronx-cc` Wall (s) | `curbb_max` | `curbb_sum` | SB Spills | PSUM Score | DRAM Demotions |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B=1, KV=512` | 802,760 | 55.07 | 9,267 | 18,671 | 0 | 0 | 0 |
| `B=1, KV=8192` | 853,679 | 55.07 | 9,267 | 20,051 | 0 | 0 | 0 |
| `B=1, KV=131072` | 1,593,643 | 55.07 | 23,561 | 42,131 | 0 | 0 | 0 |
| `B=16, KV=512` | 11,881,402 | 120.61 | 148,167 | 298,502 | 0 | 0 | 0 |
| `B=16, KV=8192` | 12,658,119 | 127.53 | 148,167 | 320,582 | 0 | 0 | 0 |

### Device Latency (`trn2.48xlarge`, `TP=64`, `LNC=2`)

Both physical NeuronCores per logical core (`LNC=2`) were already active via `platform.nki_grid()` and `range(pid, n_pairs, npg)` (`curbb_sum >= 2 * curbb_max`).

| Case | Single-Sync Median (`us/layer`) | Single-Sync P90 (`us/layer`) | Chained (`chain=8`, `us/layer`) |
|---|---:|---:|---:|
| `B=1, KV=512` | 3,971.0 | 4,085.7 | 1,976.0 |
| `B=1, KV=8192` | 4,162.5 | 4,258.5 | 2,118.3 |
| `B=1, KV=131072` | 6,438.2 | 6,523.1 | 4,386.6 |
| `B=16, KV=512` | 29,928.3 | 30,052.3 | 28,138.4 |
| `B=16, KV=8192` | 31,010.3 | 31,160.5 | 29,287.1 |

### 64-Layer Component Projection (`48 * local + 16 * global`, Lower Bound)

| Metric | `B=1, 8K` | `B=1, 128K` | `B=16, 8K` | Pass Budget (`sync <= 80 ms / 130 ms`) |
|---|---:|---:|---:|---|
| Single-Call Sync | 257.21 ms | 293.62 ms | 1,932.72 ms | **FAIL** |
| Dependent Chained (`chain=8`) | 128.74 ms | 165.03 ms | 1,819.24 ms | Reference only (fails sync gate) |

The v1 MoE kernel unpacks E2M1 nibbles (`nc_n_gather`), looks up E8M0 scales (`nc_n_gather`), and runs scale-broadcast matmuls inside `for c in range(64)` per `(token, expert)` pair (`192` extra scale matmuls/pair plus scalar-row `down_proj` passes), causing the component budget failure.
