#!/usr/bin/env bash
# Run one Ergo AgentX point against a 64-rank (16-chip) Trn2 Ergo endpoint, then score it.
#
#   TOKENIZER=/models/Ergo benchmarks/agentx/client_ergo.sh [--dry-run] CONCURRENCY URL OUT_DIR
#
# Run on a separate CPU host; report the client core count alongside the score.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
dry=0
if [ "${1:-}" = "--dry-run" ]; then dry=1; shift; fi
[ $# -eq 3 ] || { echo "usage: TOKENIZER=DIR $0 [--dry-run] CONCURRENCY URL OUT_DIR" >&2; exit 2; }
conc=$1 url=${2%/} out=$3
point="ergo-c${conc}"
: "${TOKENIZER:?set TOKENIZER to the real Ergo tokenizer directory}"
AGENTX=${AGENTX:-agentx}
AGENTX_PYTHON=${AGENTX_PYTHON:-python3}
MODEL=${MODEL:-ergo}
CHIPS=${CHIPS:-16}
TP_SIZE=${TP_SIZE:-64}
PROFILE_SECONDS=${PROFILE_SECONDS:-3600}
WANT_VERSION=1.0.12

WAIT=${PREFLIGHT_WAIT:-3600}
pre=(python3 -I "$here/../preflight.py" "agentx-c${conc}" "$url" --wait "$WAIT" --tp-size "$TP_SIZE" --skip-preset-check --skip-acceptance-check)
if [ "$dry" = 0 ]; then
  [ ! -e "$out" ] || { echo "$out exists: give each run a new directory" >&2; exit 2; }
  v=$("$AGENTX_PYTHON" -c 'import importlib.metadata as m; print(m.version("agentx-harness"))' 2>/dev/null || echo none)
  [ "$v" = "$WANT_VERSION" ] || { echo "agentx-harness $v installed; required $WANT_VERSION" >&2; exit 2; }
  "${pre[@]}" || exit 2
fi

pin=()
[ -z "${CPUS:-}" ] || pin=(taskset -c "$CPUS")
cmd=(${pin[@]+"${pin[@]}"} "$AGENTX" profile --url "$url" --endpoint /v1/chat/completions --model "$MODEL"
  --tokenizer "$TOKENIZER" --tokenizer-trust-remote-code --max-context-length 1048576 --concurrency "$conc"
  --benchmark-duration "$PROFILE_SECONDS"
  --public-dataset semianalysis_cc_traces_weka_062126 --output-artifact-dir "$out/artifacts")
[ "$dry" = 0 ] || echo "+ ${pre[*]}"
echo "point $point: Ergo AgentX at concurrency $conc (${CHIPS} chips, tp=${TP_SIZE})"
echo "+ ${cmd[*]}"
[ "$dry" = 1 ] && exit 0
mkdir -p "$out"
"${cmd[@]}" 2>&1 | tee "$out/harness.log"
python3 -I "$here/score.py" "$out/artifacts" --chips "$CHIPS" --label "$point" | tee "$out/score.json"
