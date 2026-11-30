<!-- Target `main`. The title reads "<area>: <what changes>". Label non-runtime PRs `no-perf-change`. -->

## What and why

<!-- One optimization per PR. Which flag or preset gates it? -->

- Flag / preset:
- Graphs changed (`trnrt/kernels/`, `trnrt/models/`, `trnrt/__main__.py`): <!-- no / yes + graph_equiv.py or device evidence -->

## Benchmark

<!-- Required unless labeled `no-perf-change`. See CONTRIBUTING-COVEX.md and benchmarks/README.md. -->

- Commit / Neuron SDK / instance:
- Build & serve command:
- Acceptance mode (`real` or `synth_2.518506`):
- Results JSON & PNG: `benchmarks/results/`

| Concurrency | Stock `main` (P90 tok/s/u, M tok/$) | This PR (P90 tok/s/u, M tok/$) | Delta (M tok/$) | Cache hit % |
|---|---|---|---|---|
| | | | | |

## Accuracy

<!-- 5-shot strict GSM8K (all 1,319 problems, >= 97.0%) + benchmarks/accuracy/needle.py on real acceptance -->

## Checklist

- [ ] `make check` passes (lint, type-check, and CPU test suite)
- [ ] Canonical 1-hour AgentX run (`duration_s >= 3500`), `>= +3%` M tok/$ win, `<= 2%` regression elsewhere
- [ ] `benchmarks/results/<date>-<slug>.json` and `.png` committed (`python tools/plot_agentx_curve.py`)
- [ ] Top table in `README.md` and `COVEX_CHANGES.md` updated
- [ ] Every commit signed off (`git commit -s`) and free of hardcoded AWS account/bucket/path values
