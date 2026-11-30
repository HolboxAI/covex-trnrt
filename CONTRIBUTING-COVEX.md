# COVEX TrnRT contribution rules

The goal of `HolboxAI/covex-trnrt` is single-purpose: **push GLM-5.3-Flash higher and further right on the measured InferenceX AgentX Pareto curve (`P90 tok/s/user`, `M tok/$`) than stock RunAnywhere TrnRT, without regressing accuracy.**

`main` starts equal to RunAnywhere's 25 Nov 2026 source baseline ([docs/RESULTS.md](docs/RESULTS.md#against-h100-and-h200-inferencex-agentx-and-8k1k)). Unmeasured or uncompiled work stays on feature branches until a valid AgentX curve clears the PR gate.

## 1. Branches and hygiene

- **No direct pushes to `main`.** Every change enters through a pull request targeting `main`.
- **Branch naming:** `feat/<topic>`, `fix/<topic>`, `docs/<topic>`. Do not commit to `upstream-development` (mirrors `RunanywhereAI/trnrt` `development`).
- **PR titles:** `<area>: <what changes>` (checked by `pr-checks.yml`), with DCO sign-off (`git commit -s`).
- **No hardcoded cloud identifiers:** Never commit AWS account IDs, S3 bucket names, IAM instance profiles, PRM tags, or local paths. Read them from environment variables (`COVEX_S3_BUCKET`, `AWS_PROFILE`, `COVEX_IAM_INSTANCE_PROFILE`). Keep local scratch outputs under `reports/` (gitignored).

## 2. Merge gate for runtime and performance PRs

`.github/workflows/covex-agentx-gate.yml` runs [`tools/check_agentx_gate.py`](tools/check_agentx_gate.py) and [`tools/plot_agentx_curve.py`](tools/plot_agentx_curve.py) on every PR to `main`, posts the rendered Pareto curve PNG + delta table on the PR, and blocks merge (`exit 1`) unless all of the following pass:

1. **Canonical AgentX run (`duration_s >= 3500`):**
   - Run 1 engine (8 Trainium2 chips, half a `trn2.48xlarge`, `$2.235/chip-hr` Capacity Block) with `agentx-harness==1.0.12` per [`benchmarks/README.md`](benchmarks/README.md). Short 300s–600s smoke runs are for iteration only and are rejected by CI.
2. **Beats `main` / RunAnywhere baseline:**
   - At least one tested concurrency improves `m_tok_per_dollar` by **`>= +3.0%`** over `main` at the same concurrency (or improves `p90_tok_s` by **`>= +5.0%`** with `>= 0.0%` `m_tok_per_dollar` delta).
3. **No regressions:**
   - No tested concurrency regresses vs. `main` by more than **`2.0%`** in `m_tok_per_dollar` or **`5.0%`** in `p90_tok_s`.
4. **Accuracy holds (`GSM8K >= 97.0%` + needle pass):**
   - Full 1,319-problem 5-shot strict GSM8K (`benchmarks/accuracy/gsm8k.sh`) and `benchmarks/accuracy/needle.py` on the real-acceptance build (`latency`, `balanced`, `throughput`, or custom profile without `--spec-synth-al`).
   - Runs using InferenceX's golden acceptance (`--spec-synth-al 2.518506`) must set `"al_mode": "synth_2.518506"` and pair with accuracy measured on the same build under real acceptance.
5. **Committed result JSON + curve PNG:**
   - Commit `benchmarks/results/<YYYY-MM-DD>-<slug>.json` and render its companion plot:
     ```bash
     python tools/plot_agentx_curve.py \
       --results benchmarks/results/<YYYY-MM-DD>-<slug>.json \
       --out benchmarks/results/<YYYY-MM-DD>-<slug>.png
     ```
   - Update the top table in [README.md](README.md) and add a row to [COVEX_CHANGES.md](COVEX_CHANGES.md).
6. **Flag / preset isolation:**
   - Gate kernel or scheduling changes behind a preset or `TRNRT_*` flag so stock behavior remains intact (`157/157` `tools/graph_equiv.py` when flags are off).

### Result JSON schema

```json
{
  "label": "COVEX feat/my-change",
  "commit": "<40-char-git-sha>",
  "pricing": "aws_capacity_block_2.235",
  "al_mode": "real",
  "accuracy": {
    "gsm8k_em": 0.9742,
    "problems": 1319,
    "needle_pass": true
  },
  "points": [
    {
      "concurrency": 24,
      "p90_tok_s": 16.4,
      "m_tok_per_dollar": 10.2,
      "duration_s": 3600.0,
      "valid_submission": true,
      "cache_hit_pct": 94.8
    }
  ]
}
```

## 3. Non-performance PRs (`no-perf-change`)

Docs, CI, tests, and tooling PRs that do not alter runtime behavior take the `no-perf-change` label. If a `no-perf-change` PR touches any traced path (`pyproject.toml` `[tool.ruff.format].exclude` or `trnrt/__main__.py`), the PR description must include `tools/graph_equiv.py` proof that compiled graphs are unchanged.
