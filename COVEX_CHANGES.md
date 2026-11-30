# COVEX changes vs stock RunAnywhere TrnRT

Every runtime optimization merged into `main` on top of `RunanywhereAI/trnrt`, tracked in one table. `main` currently matches the upstream `0b018e4` (25 Nov 2026) baseline until the first feature branch clears the AgentX Pareto gate ([CONTRIBUTING-COVEX.md](CONTRIBUTING-COVEX.md)).

| Change | Flag / preset (off = stock) | Concurrency | Stock TrnRT (P90 tok/s/u, M tok/$) | COVEX (P90 tok/s/u, M tok/$) | GSM8K (5-shot EM) | Commit / PR |
|---|---|---|---|---|---|---|
| Baseline (`RunanywhereAI/trnrt` `0b018e4`, 25 Nov 2026) | `--preset auto` | c1–c32 | 66.3 → 10.7, 2.08M → 8.13M | Baseline | 97.42%–97.57% ([docs/RESULTS.md](docs/RESULTS.md#against-h100-and-h200-inferencex-agentx-and-8k1k)) | `0b018e4` |
