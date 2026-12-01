# COVEX changes vs stock RunAnywhere TrnRT

Every runtime optimization merged into `main` on top of `RunanywhereAI/trnrt`, tracked in one table. `main` currently matches the upstream `0b018e4` (25 Nov 2026) baseline until the first feature branch clears the AgentX Pareto gate ([CONTRIBUTING-COVEX.md](CONTRIBUTING-COVEX.md)).

| Change | Flag / preset (off = stock) | Concurrency | Stock TrnRT (P90 tok/s/u, M tok/$) | COVEX (P90 tok/s/u, M tok/$) | GSM8K (5-shot EM) | Commit / PR |
|---|---|---|---|---|---|---|
| Baseline (`RunanywhereAI/trnrt` `0b018e4`, 25 Nov 2026) | `--preset auto` | c1–c32 | 66.3 → 10.7, 2.08M → 8.13M | Baseline | 97.42%–97.57% ([docs/RESULTS.md](docs/RESULTS.md#against-h100-and-h200-inferencex-agentx-and-8k1k)) | `0b018e4` |
| Strided dominated checkpoints + LPM + TLRU + 24 GiB host cache | `--preset throughput --host-cache-gb 24 --host-cache-save-once --schedule-policy lpm --radix-eviction-policy tlru --radix-eviction-policy-config '{"threshold":4096,"next_prompt_estimate":2048}'` + `TRNRT_PRESERVE_STRIDED_CKPTS=8192` | c32 | 10.80, 8.218M *(same-box)* / 10.7, 8.01M *(`main`)* | **10.83, 8.857M** (`+7.78%` same-box, `+10.57%` vs `main`, `92.22%` cache hit, TTFT P50 `-11.5%`) | 97.57% (1,319 problems, strict-match) + `PASS needle` | Pending PR #2 |

### Measurement Notes & Caveats (`lpm-tlru-strided-ckpt`)
- **Same-box A/B headline (`+7.78%`):** Same-host (`trn2.48xlarge`, 1 engine / 8 chips, other half idle) sequential A/B gave `8.857M` vs `8.218M` (`+7.78%` M tok/$, `10.829` vs `10.798` P90 tok/s/u, `92.22%` vs `91.51%` engine cache hit); comparing directly against published `main` (`8.01M`) is `+10.57%` (~2.6 pp is box-to-box baseline variance).
- **Shipped for `c32` only (`c24` kept at stock):** Same-box `c24` measured `8.108M` / `11.274` P90 (`91.98%` hit) vs stock `8.182M` / `11.463` P90 (`92.11%` hit) — `-0.90%` same-box (`-0.27%` vs `main`), because `--schedule-policy lpm` only reorders queue admissions when `concurrency > max_running (24)`. Keep stock `throughput` at `c24`.
- **H200 context:** At `c32` capacity-block `$ / tok` only, Trn2 moves from `0.81x` to `0.90x` H200 (`8.86M` vs `9.87M`), while H200 delivers `50.1` P90 tok/s/user vs Trn2's `10.83` tok/s/user.
- **Caveats:** One 1-hour run per side (`agentx-harness==1.0.12`, `--cpuset-cpus=0-39,48-87,96-135,144-183`); load generated from a 48-vCPU `c7i.12xlarge` rather than a `c7i.48xlarge` pinned to 48 logical CPUs; `needle.py` passed by verifying all answers (`90,112 / 90,287` prompt tokens resumed across device + host cache), while host-tier restore count is not separately exposed on `/metrics`.
