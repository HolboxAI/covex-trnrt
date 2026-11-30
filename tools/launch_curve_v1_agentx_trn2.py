#!/usr/bin/env python3
"""Stage and (when explicitly approved with --go) benchmark Curve v1 end-to-end with AgentX on ONE trn2.48xlarge.

Compares BOTH engines side by side on the SAME `trn2.48xlarge` using ONE `--preset throughput` S3 compile cache
(`$OUT/cache` + `$OUT/nki`, pinned HF revision `eb9eb208eb0d988989d07a6a12d0fdeb5f52574a`):
  - Engine 0 (cores 0..31,  port 8001): Stock `--preset throughput` (16 GiB/rank, fcfs, lru)
  - Engine 1 (cores 32..63, port 8002): COVEX Curve v1 (`--preset throughput` + `--host-cache-gb 18`
    + `--host-cache-save-once` + `--schedule-policy lpm` + `--radix-eviction-policy tlru` +
    `TRNRT_PRESERVE_STRIDED_CKPTS=8192`)

Pairs the `trn2.48xlarge` server with ONE `c7i.24xlarge` (96 vCPU) load client in the same AZ & VPC security group,
pinning `agentx-harness==1.0.12` to 48 dedicated vCPUs per engine (`taskset -c 0-47` vs `taskset -c 48-95`) across
concurrencies `16,24,32` in parallel, then plots the measured curves via `tools/plot_agentx_curve.py`.

Use `--dry-run` locally ($0) to stage bundles, manifests, and shell scripts and validate syntax.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile

try:
    from covex_aws_tags import tag_specifications
except ImportError:
    from tools.covex_aws_tags import tag_specifications

PROFILE = os.environ.get("AWS_PROFILE", "")
REGION = "us-east-2"
S3_BUCKET = os.environ["COVEX_S3_BUCKET"]
S3_BASE_PREFIX = "covex-curve-v1/agentx"
AMI_ID = "ami-040afe1fbd4796e10"  # Deep Learning AMI Neuron (Ubuntu 24.04)
HF_MODEL = "zai-org/GLM-5.3-Flash"
HF_REVISION = "eb9eb208eb0d988989d07a6a12d0fdeb5f52574a"
SERVER_INSTANCE_TYPE = "trn2.48xlarge"
CLIENT_INSTANCE_TYPE = "c7i.24xlarge"  # 96 vCPU = 48 dedicated vCPUs per engine
AZ_CANDIDATES = ("us-east-2b", "us-east-2a", "us-east-2c")
SERVER_MAX_SPOT_BID = "11.50"
CLIENT_MAX_SPOT_BID = "2.20"
DEFAULT_WALL_LIMIT_SECONDS = 16200  # 4.5 hr hard watchdog (covers ~45m startup + 3x1hr AgentX points + buffer)
SERVER_EBS_GB = 1200
CLIENT_EBS_GB = 200

SERVER_USER_DATA_TEMPLATE = r"""#!/bin/bash
set -euo pipefail
root=@@S3_ROOT@@
cache_s3=@@CACHE_S3_PREFIX@@
run_id=@@RUN_ID@@
hf_token_s3=@@HF_TOKEN_S3@@
export AWS_DEFAULT_REGION=@@REGION@@
read -r uptime _ < /proc/uptime
left_seconds=$((@@WALL_LIMIT@@ - ${uptime%.*}))
if ((left_seconds <= 0)); then shutdown -h now; exit 1; fi
(sleep "$left_seconds"; shutdown -h now) >/var/log/covex-curve-v1-server-watchdog.log 2>&1 &
exec > /var/log/covex-curve-v1-server.log 2>&1

token="$(curl -fsS --max-time 5 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)"
instance_id="$(curl -fsS --max-time 5 -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-id)"
private_ip="$(curl -fsS --max-time 5 -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/local-ipv4)"
[[ "$instance_id" =~ ^i-[a-f0-9]+$ ]]
out="/var/tmp/covex-curve-v1-server-$run_id-$instance_id"
prefix="$root/server/$instance_id"
mkdir -p "$out" /data/trnrt/cache /data/trnrt/nki /models/GLM-5.3-Flash
printf 'RUNNING\n' > "$out/STATUS"

sync_results() {
  local failures=0
  for f in STATUS SERVERS_READY.json engine0.stats.json engine1.stats.json; do
    if [[ -f "$out/$f" ]]; then
      timeout 30 aws s3 cp "$out/$f" "$prefix/$f" --only-show-errors || failures=$((failures+1))
    fi
  done
  timeout 30 aws s3 cp /var/log/covex-curve-v1-server.log "$prefix/server.log" --only-show-errors || failures=$((failures+1))
  return "$((failures>0))"
}

(while true; do sync_results || true; sleep 30; done) &
uploader=$!

finish() {
  rc=$?
  trap - EXIT TERM INT
  kill "$uploader" 2>/dev/null || true
  docker stop -t 30 engine0 engine1 2>/dev/null || true
  if ! grep -q '^RUN_EXIT=' "$out/STATUS" 2>/dev/null; then
    printf 'RUN_EXIT=%s\n' "$rc" >> "$out/STATUS"
  fi
  sync_results || echo "FINAL SERVER UPLOAD FAILED" >&2
  shutdown -h now
  exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM INT

stage="$(mktemp -d /var/tmp/curvev1srv.XXXXXXXX)"
cd "$stage"
aws s3 cp @@SOURCE_S3_KEY@@ sources.tgz --only-show-errors
echo "@@SOURCE_SHA@@  sources.tgz" | sha256sum -c -
tar xzf sources.tgz
git clone -q trnrt.bundle covex-trnrt
test "$(git -C covex-trnrt rev-parse HEAD)" = "@@TRNRT_HEAD@@"

HF_TOKEN="${HF_TOKEN:-}"
if [[ -n "$hf_token_s3" ]]; then
  HF_TOKEN="$(aws s3 cp "$hf_token_s3" - --only-show-errors | tr -d '\r\n')"
fi

echo "=== Verifying and syncing compile cache ($cache_s3) ==="
aws s3 cp "${cache_s3%/}/CACHE_READY.json" "$out/CACHE_READY.json" --only-show-errors
aws s3 sync "${cache_s3%/}/cache/" /data/trnrt/cache/ --only-show-errors
aws s3 sync "${cache_s3%/}/nki/" /data/trnrt/nki/ --only-show-errors

echo "=== Building TrnRT image ==="
cd covex-trnrt
trnrt_ver="$(python3 -c 'import re; t=open("trnrt/__init__.py").read(); print(re.search("__version__\\s*=\\s*\"([^\"]+)\"", t).group(1))')"
docker build -f docker/Dockerfile \
  --build-arg TRNRT_VERSION="$trnrt_ver" \
  --build-arg TRNRT_REVISION="@@TRNRT_HEAD@@" \
  -t trnrt:curve-v1 .

echo "=== Downloading GLM-5.3-Flash (rev @@HF_REVISION@@) ==="
pip install -q -U huggingface_hub
HF_TOKEN="$HF_TOKEN" python3 -c '
from huggingface_hub import snapshot_download
snapshot_download(repo_id=@@HF_MODEL@@, revision=@@HF_REVISION@@, local_dir="/models/GLM-5.3-Flash")
'

cat <<'SERVE_EOF' > "$out/serve_dual.sh"
#!/bin/bash
set -euo pipefail
out="$1"
docker rm -f engine0 engine1 2>/dev/null || true
sync
echo 1 > /proc/sys/vm/drop_caches

mem_avail_gib() {
  awk '/MemAvailable:/ {printf "%d\n", int($2 / 1048576)}' /proc/meminfo
}
shm_avail_gib() {
  df -BG --output=avail /dev/shm | tail -1 | tr -dc '0-9'
}

wait_port() {
  local port=$1 name=$2
  for i in $(seq 1 360); do
    if ! docker ps --format '{{.Names}}' | grep -qx "$name"; then
      echo "$name exited unexpectedly" >&2
      docker logs --tail 80 "$name" || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "$name healthy on :$port"
      return 0
    fi
    sleep 10
  done
  echo "$name timed out waiting for /health on :$port" >&2
  return 1
}

shm_pre="$(shm_avail_gib)"
mem_before_e0="$(mem_avail_gib)"
echo "Pre-Engine0: MemAvailable=${mem_before_e0} GiB, /dev/shm avail=${shm_pre} GiB"
if (( shm_pre < 450 )); then
  echo "Refusing startup: /dev/shm avail=${shm_pre} GiB < 450 GiB required" >&2
  exit 1
fi

t0=$(date +%s)
echo "=== Starting Engine 0 (Stock throughput, cores 0-31, port 8001) ==="
docker run -d --name engine0 --privileged --network host --ipc=host \
  -v /data/trnrt:/data/trnrt \
  -v /data/trnrt/cache:/cache \
  -v /data/trnrt/nki:/var/tmp/nki-intermediate-cache \
  -v /models/GLM-5.3-Flash:/model \
  -e NEURON_LIBTORCH_CACHE_ROOT=/cache \
  -e NEURON_LIBTORCH_ASSERT_CACHE_HIT=1 \
  -e TRNRT_START_LOCK=/data/trnrt/trnrt-start-lock-8000 \
  -e TRNRT_START_LOCK_OWNER=engine0 \
  -e TRNRT_DMA_HW=1 \
  trnrt:curve-v1 engine \
    --model /model --preset throughput --core-base 0 --host 0.0.0.0 --port 8001 --served-model-name glm
wait_port 8001 engine0
t_e0=$(( $(date +%s) - t0 ))

sync
echo 1 > /proc/sys/vm/drop_caches
mem_after_e0="$(mem_avail_gib)"
e0_foot=$(( mem_before_e0 > mem_after_e0 ? mem_before_e0 - mem_after_e0 : 0 ))
proj_after_e1=$(( mem_after_e0 - e0_foot ))
max_hc=$(( (proj_after_e1 - 640) / 32 ))
host_gb_1=18
if (( max_hc < host_gb_1 )); then
  host_gb_1=$max_hc
fi
echo "Post-Engine0: MemAvailable=${mem_after_e0} GiB (e0_foot=${e0_foot} GiB, proj_after_e1=${proj_after_e1} GiB -> Engine1 host_cache_gb=${host_gb_1})"
if (( host_gb_1 < 8 )); then
  echo "Refusing Engine 1 startup: projected MemAvailable insufficient for even 8 GiB host cache" >&2
  exit 1
fi

echo "=== Starting Engine 1 (COVEX Curve v1, cores 32-63, port 8002, host_cache_gb=${host_gb_1}) ==="
docker run -d --name engine1 --privileged --network host --ipc=host \
  -v /data/trnrt:/data/trnrt \
  -v /data/trnrt/cache:/cache \
  -v /data/trnrt/nki:/var/tmp/nki-intermediate-cache \
  -v /models/GLM-5.3-Flash:/model \
  -e NEURON_LIBTORCH_CACHE_ROOT=/cache \
  -e NEURON_LIBTORCH_ASSERT_CACHE_HIT=1 \
  -e TRNRT_START_LOCK=/data/trnrt/trnrt-start-lock-8000 \
  -e TRNRT_START_LOCK_OWNER=engine1 \
  -e TRNRT_DMA_HW=1 \
  -e TRNRT_PRESERVE_STRIDED_CKPTS=8192 \
  trnrt:curve-v1 engine \
    --model /model --preset throughput --core-base 32 --host 0.0.0.0 --port 8002 --served-model-name glm \
    --host-cache-gb "$host_gb_1" --host-cache-save-once \
    --schedule-policy lpm --radix-eviction-policy tlru \
    --radix-eviction-policy-config '{"threshold": 4096, "next_prompt_estimate": 2048}'
wait_port 8002 engine1
t_e1=$(( $(date +%s) - t0 - t_e0 ))

mem_after_e1="$(mem_avail_gib)"
shm_post="$(shm_avail_gib)"
req_mem=$(( 512 + 32 * host_gb_1 + 128 ))
echo "Post-Engine1: MemAvailable=${mem_after_e1} GiB (required >= ${req_mem} GiB), /dev/shm avail=${shm_post} GiB"
if (( mem_after_e1 < req_mem || shm_post < 450 )); then
  echo "OOM guard failed post-warmup: MemAvailable=${mem_after_e1}<${req_mem} or /dev/shm=${shm_post}<450" >&2
  exit 1
fi
cat <<MEM_EOF > "$out/mem_guard.json"
{"host_gb_1": ${host_gb_1}, "mem_before_e0_gib": ${mem_before_e0}, "mem_after_e0_gib": ${mem_after_e0}, "mem_after_e1_gib": ${mem_after_e1}, "req_mem_gib": ${req_mem}, "shm_avail_gib": ${shm_post}, "engine0_up_s": ${t_e0}, "engine1_up_s": ${t_e1}}
MEM_EOF
printf 'ENGINE0_UP_S=%s\nENGINE1_UP_S=%s\n' "$t_e0" "$t_e1"
SERVE_EOF
chmod +x "$out/serve_dual.sh"

bash "$out/serve_dual.sh" "$out"
python3 -c '
import json, pathlib
out = pathlib.Path("'"$out"'")
mg = json.loads((out / "mem_guard.json").read_text())
(out / "SERVERS_READY.json").write_text(json.dumps({
    "server_instance_id": "'"$instance_id"'",
    "private_ip": "'"$private_ip"'",
    "stock_url": "http://'"$private_ip"':8001",
    "covex_url": "http://'"$private_ip"':8002",
    "hf_revision": @@HF_REVISION@@,
    **mg,
}, indent=2) + "\n")
'
aws s3 cp "$out/SERVERS_READY.json" "$root/SERVERS_READY.json" --only-show-errors

echo "=== Serving dual engines; waiting for $root/CLIENT_DONE ==="
while true; do
  if aws s3 ls "$root/CLIENT_DONE" >/dev/null 2>&1; then
    echo "CLIENT_DONE observed"
    break
  fi
  curl -fsS http://127.0.0.1:8001/v1/stats > "$out/engine0.stats.json" 2>/dev/null || true
  curl -fsS http://127.0.0.1:8002/v1/stats > "$out/engine1.stats.json" 2>/dev/null || true
  sleep 20
done

curl -fsS http://127.0.0.1:8001/v1/stats > "$out/engine0.stats.json" 2>/dev/null || true
curl -fsS http://127.0.0.1:8002/v1/stats > "$out/engine1.stats.json" 2>/dev/null || true
docker logs engine0 > "$out/engine0.log" 2>&1 || true
docker logs engine1 > "$out/engine1.log" 2>&1 || true
aws s3 cp "$out/engine0.log" "$prefix/engine0.log" --only-show-errors || true
aws s3 cp "$out/engine1.log" "$prefix/engine1.log" --only-show-errors || true
printf 'RUN_EXIT=0\n' >> "$out/STATUS"
"""

CLIENT_USER_DATA_TEMPLATE = r"""#!/bin/bash
set -euo pipefail
root=@@S3_ROOT@@
run_id=@@RUN_ID@@
concs=@@CONCURRENCIES@@
export AWS_DEFAULT_REGION=@@REGION@@
read -r uptime _ < /proc/uptime
left_seconds=$((@@WALL_LIMIT@@ - ${uptime%.*}))
if ((left_seconds <= 0)); then shutdown -h now; exit 1; fi
(sleep "$left_seconds"; shutdown -h now) >/var/log/covex-curve-v1-client-watchdog.log 2>&1 &
exec > /var/log/covex-curve-v1-client.log 2>&1

token="$(curl -fsS --max-time 5 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)"
instance_id="$(curl -fsS --max-time 5 -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-id)"
[[ "$instance_id" =~ ^i-[a-f0-9]+$ ]]
out="/var/tmp/covex-curve-v1-client-$run_id-$instance_id"
prefix="$root/client/$instance_id"
mkdir -p "$out/artifacts" /data/tokenizer
printf 'RUNNING\n' > "$out/STATUS"

sync_results() {
  timeout 60 aws s3 sync "$out/" "$prefix/" --only-show-errors || true
  timeout 30 aws s3 cp /var/log/covex-curve-v1-client.log "$prefix/client.log" --only-show-errors || true
}
(while true; do sync_results || true; sleep 30; done) &
uploader=$!

finish() {
  rc=$?
  trap - EXIT TERM INT
  kill "$uploader" 2>/dev/null || true
  printf 'DONE rc=%s\n' "$rc" | aws s3 cp - "$root/CLIENT_DONE" --only-show-errors || true
  if ! grep -q '^RUN_EXIT=' "$out/STATUS" 2>/dev/null; then
    printf 'RUN_EXIT=%s\n' "$rc" >> "$out/STATUS"
  fi
  sync_results || true
  shutdown -h now
  exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM INT

stage="$(mktemp -d /var/tmp/curvev1cli.XXXXXXXX)"
cd "$stage"
aws s3 cp @@SOURCE_S3_KEY@@ sources.tgz --only-show-errors
echo "@@SOURCE_SHA@@  sources.tgz" | sha256sum -c -
tar xzf sources.tgz
git clone -q trnrt.bundle covex-trnrt
test "$(git -C covex-trnrt rev-parse HEAD)" = "@@TRNRT_HEAD@@"

echo "=== Installing agentx-harness==1.0.12 + plotting + tokenizer ==="
pip3 install -q agentx-harness==1.0.12 huggingface_hub matplotlib httpx
git clone -q --depth 1 https://github.com/SemiAnalysisAI/InferenceX.git "$stage/InferenceX" || true
python3 -c '
from huggingface_hub import hf_hub_download
for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
    try:
        hf_hub_download(repo_id=@@HF_MODEL@@, revision=@@HF_REVISION@@, filename=fn, local_dir="/data/tokenizer")
    except Exception as exc:
        print("warn:", fn, exc)
'

echo "=== Waiting for $root/SERVERS_READY.json ==="
for _ in $(seq 1 360); do
  if aws s3 cp "$root/SERVERS_READY.json" "$out/SERVERS_READY.json" --only-show-errors 2>/dev/null; then
    break
  fi
  sleep 15
done
test -f "$out/SERVERS_READY.json"
server_ip="$(python3 -c 'import json; print(json.load(open("'"$out"'/SERVERS_READY.json"))["private_ip"])')"
for port in 8001 8002; do
  for _ in $(seq 1 60); do
    curl -fsS "http://${server_ip}:${port}/health" >/dev/null 2>&1 && break
    sleep 5
  done
  curl -fsS "http://${server_ip}:${port}/health"
done

cat <<'SCORE_EOF' > "$out/score_and_plot.py"
import json, os, pathlib, subprocess, sys
out, repo, infx_root = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
concs = [int(x) for x in sys.argv[4].split(",") if x]
engine_hr_usd = 8.0 * 2.235

def score_infx(tag, c, d):
    infx_pkg = infx_root / "inferencex-e2e"
    if not (infx_pkg / "infx" / "results" / "agentic").exists():
        return
    env = dict(os.environ, PYTHONPATH=str(infx_pkg))
    for cmd in ([sys.executable, "-m", "infx.results.agentic", str(d)],):
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        (out / "artifacts" / f"infx_{tag}_c{c}.log").write_text((res.stdout or "") + "\n" + (res.stderr or ""))

for tag in ("stock", "covex"):
    pts = []
    for c in concs:
        d = out / "artifacts" / f"{tag}_c{c}"
        if not d.exists():
            continue
        score_infx(tag, c, d)
        jsons = sorted(d.rglob("*aiperf*.json")) + sorted(d.rglob("*.json"))
        row = {"concurrency": c, "artifact_files": [str(p.relative_to(out)) for p in jsons[:8]]}
        for jp in jsons:
            try:
                obj = json.loads(jp.read_text())
            except Exception:
                continue
            itl_p90, tok_s = None, None
            if isinstance(obj, dict):
                itl = obj.get("inter_token_latency") or obj.get("tpot") or obj.get("time_per_output_token") or {}
                if isinstance(itl, dict) and "p90" in itl:
                    itl_p90 = float(itl["p90"])
                tot = obj.get("total_token_throughput") or obj.get("output_token_throughput") or {}
                if isinstance(tot, dict) and "avg" in tot:
                    tok_s = float(tot["avg"])
            if itl_p90 and itl_p90 > 0 and tok_s and tok_s > 0:
                row["p90_tok_s"] = round(1000.0 / itl_p90, 3)
                row["m_tok_per_dollar"] = round(tok_s * 3600.0 / engine_hr_usd / 1e6, 4)
                break
        if "p90_tok_s" in row and "m_tok_per_dollar" in row:
            pts.append(row)
    res_path = out / f"{tag}_results.json"
    res_path.write_text(json.dumps({"tag": tag, "points": pts}, indent=2) + "\n")
    if pts:
        subprocess.run([sys.executable, str(repo / "tools" / "plot_agentx_curve.py"),
                        "--results", str(res_path), "--label", f"Measured ({tag} throughput)",
                        "--out", str(out / f"{tag}_agentx_curve.png")], check=False)
SCORE_EOF

cat <<'RUN_EOF' > "$out/run_agentx_sweep.sh"
#!/bin/bash
set -euo pipefail
server_ip="$1"
concs_csv="$2"
out="$3"
repo="$4"
infx_root="$5"
IFS=',' read -ra CONCS <<< "$concs_csv"

for c in "${CONCS[@]}"; do
  echo "=== AgentX c=$c parallel (Engine 0 :8001 on vCPU 0-47 vs Engine 1 :8002 on vCPU 48-95) ==="
  curl -fsS "http://${server_ip}:8001/v1/stats" > "$out/artifacts/stock_c${c}_stats_pre.json" 2>/dev/null || true
  curl -fsS "http://${server_ip}:8002/v1/stats" > "$out/artifacts/covex_c${c}_stats_pre.json" 2>/dev/null || true

  taskset -c 0-47 agentx profile \
    --url "http://${server_ip}:8001" \
    --endpoint /v1/chat/completions \
    --model glm \
    --tokenizer /data/tokenizer --tokenizer-trust-remote-code \
    --max-context-length 1048576 \
    --concurrency "$c" \
    --public-dataset semianalysis_cc_traces_weka_062126 \
    --output-artifact-dir "$out/artifacts/stock_c${c}" &
  p0=$!

  taskset -c 48-95 agentx profile \
    --url "http://${server_ip}:8002" \
    --endpoint /v1/chat/completions \
    --model glm \
    --tokenizer /data/tokenizer --tokenizer-trust-remote-code \
    --max-context-length 1048576 \
    --concurrency "$c" \
    --public-dataset semianalysis_cc_traces_weka_062126 \
    --output-artifact-dir "$out/artifacts/covex_c${c}" &
  p1=$!

  wait "$p0" "$p1"
  curl -fsS "http://${server_ip}:8001/v1/stats" > "$out/artifacts/stock_c${c}_stats_post.json" 2>/dev/null || true
  curl -fsS "http://${server_ip}:8002/v1/stats" > "$out/artifacts/covex_c${c}_stats_post.json" 2>/dev/null || true
  python3 "$out/score_and_plot.py" "$out" "$repo" "$infx_root" "$concs_csv" || true
done
RUN_EOF
chmod +x "$out/run_agentx_sweep.sh"

bash "$out/run_agentx_sweep.sh" "$server_ip" "$concs" "$out" "$stage/covex-trnrt" "$stage/InferenceX"
python3 "$out/score_and_plot.py" "$out" "$stage/covex-trnrt" "$stage/InferenceX" "$concs"
printf 'RUN_EXIT=0\n' >> "$out/STATUS"
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def stage_bundle(
    *,
    out_dir: Path,
    run_id: str,
    repo_root: Path,
    cache_s3_prefix: str,
    concurrencies: str,
    wall_limit_seconds: int,
    hf_token_s3: str,
) -> dict:
    if _git(repo_root, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{repo_root} has uncommitted tracked changes")
    trnrt_head = _git(repo_root, "rev-parse", "HEAD")

    out_dir.mkdir(parents=True, exist_ok=True)
    s3_root = f"s3://{S3_BUCKET}/{S3_BASE_PREFIX}/{run_id}"
    manifest = {
        "run_id": run_id,
        "trnrt_commit": trnrt_head,
        "preset": "throughput",
        "hf_model": HF_MODEL,
        "hf_revision": HF_REVISION,
        "cache_s3_prefix": cache_s3_prefix,
        "concurrencies": [int(x) for x in concurrencies.split(",") if x],
        "ami_id": AMI_ID,
        "server_instance_type": SERVER_INSTANCE_TYPE,
        "client_instance_type": CLIENT_INSTANCE_TYPE,
        "client_vcpus_per_engine": 48,
        "region": REGION,
        "server_max_spot_bid_usd_per_hour": SERVER_MAX_SPOT_BID,
        "client_max_spot_bid_usd_per_hour": CLIENT_MAX_SPOT_BID,
        "wall_limit_seconds": wall_limit_seconds,
        "s3_root": s3_root,
    }
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        bundle_path = tmp_p / "trnrt.bundle"
        subprocess.run(["git", "-C", str(repo_root), "bundle", "create", str(bundle_path), "HEAD"], check=True)
        archive = tmp_p / "sources.tgz"
        with archive.open("wb") as fd, gzip.GzipFile(filename="", fileobj=fd, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w|") as tar:
                info = tar.gettarinfo(str(bundle_path), arcname="trnrt.bundle")
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                with bundle_path.open("rb") as fsrc:
                    tar.addfile(info, fsrc)
        source_bytes = archive.read_bytes()

    source_sha = hashlib.sha256(source_bytes).hexdigest()
    source_name = f"sources-{source_sha[:16]}.tgz"
    (out_dir / source_name).write_bytes(source_bytes)
    s3_key = f"{S3_BASE_PREFIX}/{run_id}/inputs/{source_name}"
    s3_source_uri = f"s3://{S3_BUCKET}/{s3_key}"

    subs = {
        "S3_ROOT": shlex.quote(s3_root),
        "CACHE_S3_PREFIX": shlex.quote(cache_s3_prefix),
        "RUN_ID": shlex.quote(run_id),
        "HF_TOKEN_S3": shlex.quote(hf_token_s3),
        "CONCURRENCIES": shlex.quote(concurrencies),
        "REGION": shlex.quote(REGION),
        "WALL_LIMIT": str(wall_limit_seconds),
        "SOURCE_S3_KEY": shlex.quote(s3_source_uri),
        "SOURCE_SHA": source_sha,
        "TRNRT_HEAD": trnrt_head,
        "HF_MODEL": json.dumps(HF_MODEL),
        "HF_REVISION": json.dumps(HF_REVISION),
    }

    srv_ud = SERVER_USER_DATA_TEMPLATE
    cli_ud = CLIENT_USER_DATA_TEMPLATE
    for k, v in subs.items():
        srv_ud = srv_ud.replace(f"@@{k}@@", v)
        cli_ud = cli_ud.replace(f"@@{k}@@", v)
    assert "@@" not in srv_ud and "@@" not in cli_ud
    assert len(srv_ud.encode("utf-8")) < 16384
    assert len(cli_ud.encode("utf-8")) < 16384

    srv_path = out_dir / "server_user_data.sh"
    cli_path = out_dir / "client_user_data.sh"
    serve_dual_path = out_dir / "serve_dual.sh"
    sweep_path = out_dir / "run_agentx_sweep.sh"
    srv_path.write_text(srv_ud)
    cli_path.write_text(cli_ud)
    serve_dual_path.write_text(
        srv_ud.split("cat <<'SERVE_EOF' > \"$out/serve_dual.sh\"\n", 1)[1].split("\nSERVE_EOF\n", 1)[0]
    )
    sweep_path.write_text(
        cli_ud.split("cat <<'RUN_EOF' > \"$out/run_agentx_sweep.sh\"\n", 1)[1].split("\nRUN_EOF\n", 1)[0]
    )
    for p in (srv_path, cli_path, serve_dual_path, sweep_path):
        subprocess.run(["bash", "-n", str(p)], check=True)

    manifest["source_sha256"] = source_sha
    manifest["source_s3_key"] = s3_key
    manifest["server_user_data_sha256"] = hashlib.sha256(srv_ud.encode("utf-8")).hexdigest()
    manifest["client_user_data_sha256"] = hashlib.sha256(cli_ud.encode("utf-8")).hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "manifest": manifest,
        "source_path": str(out_dir / source_name),
        "server_user_data_path": str(srv_path),
        "client_user_data_path": str(cli_path),
    }


def _spot_quote(ec2, instance_type: str, az: str, now) -> float | None:
    hist = ec2.describe_spot_price_history(
        InstanceTypes=[instance_type],
        ProductDescriptions=["Linux/UNIX"],
        StartTime=now,
        Filters=[{"Name": "availability-zone", "Values": [az]}],
    )
    prices = [float(x["SpotPrice"]) for x in hist.get("SpotPriceHistory", []) if x.get("AvailabilityZone") == az]
    return prices[0] if prices else None


def launch_aws(staged: dict, out_dir: Path) -> dict:
    """Launch ONE trn2.48xlarge server + ONE c7i.24xlarge client in the same AZ & VPC default SG."""
    import boto3
    from botocore.exceptions import ClientError

    manifest = staged["manifest"]
    session = boto3.Session(profile_name=PROFILE or None, region_name=REGION)
    ec2 = session.client("ec2")
    s3 = session.client("s3")

    if not manifest["cache_s3_prefix"].startswith("s3://"):
        raise ValueError("--cache-s3-prefix must be an S3 URI ending in the compiled cache directory")

    active_resp = ec2.describe_instances(
        Filters=[{"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "shutting-down"]}]
    )
    busy = [
        {"id": inst["InstanceId"], "type": inst["InstanceType"], "state": inst["State"]["Name"]}
        for res in active_resp.get("Reservations", [])
        for inst in res.get("Instances", [])
    ]
    if busy:
        raise RuntimeError(f"Refusing launch while active/shutting-down instances exist in {REGION}: {busy}")

    now = datetime.now(timezone.utc)
    usable = []
    for az in AZ_CANDIDATES:
        q_srv = _spot_quote(ec2, SERVER_INSTANCE_TYPE, az, now)
        q_cli = _spot_quote(ec2, CLIENT_INSTANCE_TYPE, az, now)
        if (
            q_srv is not None
            and q_cli is not None
            and q_srv <= float(SERVER_MAX_SPOT_BID)
            and q_cli <= float(CLIENT_MAX_SPOT_BID)
        ):
            usable.append((q_srv + q_cli, q_srv, q_cli, az))
    if not usable:
        raise RuntimeError(f"No AZ has both {SERVER_INSTANCE_TYPE} and {CLIENT_INSTANCE_TYPE} under bid caps in {AZ_CANDIDATES}")
    usable.sort(key=lambda x: x[0])

    s3.upload_file(staged["source_path"], S3_BUCKET, manifest["source_s3_key"])
    s3.put_object(
        Bucket=S3_BUCKET,
        Key=f"{S3_BASE_PREFIX}/{manifest['run_id']}/inputs/manifest.json",
        Body=(out_dir / "manifest.json").read_bytes(),
    )

    img = ec2.describe_images(ImageIds=[AMI_ID])["Images"][0]
    root_dev = img["RootDeviceName"]
    srv_ud_text = Path(staged["server_user_data_path"]).read_text()
    cli_ud_text = Path(staged["client_user_data_path"]).read_text()

    last_err = None
    for _, q_srv, q_cli, az in usable:
        subnet = ec2.describe_subnets(
            Filters=[{"Name": "availability-zone", "Values": [az]}, {"Name": "default-for-az", "Values": ["true"]}]
        )["Subnets"][0]
        subnet_id, vpc_id = subnet["SubnetId"], subnet["VpcId"]
        sg_id = ec2.describe_security_groups(
            Filters=[{"Name": "vpc-id", "Values": [vpc_id]}, {"Name": "group-name", "Values": ["default"]}]
        )["SecurityGroups"][0]["GroupId"]
        try:
            srv_resp = ec2.run_instances(
                ImageId=AMI_ID,
                InstanceType=SERVER_INSTANCE_TYPE,
                MinCount=1,
                MaxCount=1,
                IamInstanceProfile={"Name": os.environ.get("COVEX_IAM_INSTANCE_PROFILE", "trnrt-bench-ec2")},
                SubnetId=subnet_id,
                SecurityGroupIds=[sg_id],
                MetadataOptions={"HttpTokens": "required"},
                BlockDeviceMappings=[
                    {
                        "DeviceName": root_dev,
                        "Ebs": {
                            "VolumeSize": SERVER_EBS_GB,
                            "VolumeType": "gp3",
                            "Iops": 10000,
                            "Throughput": 1000,
                            "DeleteOnTermination": True,
                        },
                    }
                ],
                InstanceMarketOptions={
                    "MarketType": "spot",
                    "SpotOptions": {
                        "MaxPrice": SERVER_MAX_SPOT_BID,
                        "SpotInstanceType": "one-time",
                        "InstanceInterruptionBehavior": "terminate",
                    },
                },
                InstanceInitiatedShutdownBehavior="terminate",
                ClientToken=f"covex-cv1srv-{manifest['server_user_data_sha256'][:16]}-{az}",
                TagSpecifications=tag_specifications(f"covex-curve-v1-server-{manifest['run_id']}"),
                UserData=srv_ud_text,
            )
            srv_id = srv_resp["Instances"][0]["InstanceId"]
        except ClientError as exc:
            last_err = exc
            if exc.response.get("Error", {}).get("Code", "") in (
                "InsufficientInstanceCapacity",
                "MaxSpotInstanceCountExceeded",
            ):
                continue
            raise

        try:
            cli_resp = ec2.run_instances(
                ImageId=AMI_ID,
                InstanceType=CLIENT_INSTANCE_TYPE,
                MinCount=1,
                MaxCount=1,
                IamInstanceProfile={"Name": os.environ.get("COVEX_IAM_INSTANCE_PROFILE", "trnrt-bench-ec2")},
                SubnetId=subnet_id,
                SecurityGroupIds=[sg_id],
                MetadataOptions={"HttpTokens": "required"},
                BlockDeviceMappings=[
                    {
                        "DeviceName": root_dev,
                        "Ebs": {
                            "VolumeSize": CLIENT_EBS_GB,
                            "VolumeType": "gp3",
                            "Iops": 6000,
                            "Throughput": 500,
                            "DeleteOnTermination": True,
                        },
                    }
                ],
                InstanceMarketOptions={
                    "MarketType": "spot",
                    "SpotOptions": {
                        "MaxPrice": CLIENT_MAX_SPOT_BID,
                        "SpotInstanceType": "one-time",
                        "InstanceInterruptionBehavior": "terminate",
                    },
                },
                InstanceInitiatedShutdownBehavior="terminate",
                ClientToken=f"covex-cv1cli-{manifest['client_user_data_sha256'][:16]}-{az}",
                TagSpecifications=tag_specifications(f"covex-curve-v1-client-{manifest['run_id']}"),
                UserData=cli_ud_text,
            )
            cli_id = cli_resp["Instances"][0]["InstanceId"]
        except Exception:
            ec2.terminate_instances(InstanceIds=[srv_id])
            raise

        info = {
            "az": az,
            "subnet_id": subnet_id,
            "security_group_id": sg_id,
            "server_instance_id": srv_id,
            "server_type": SERVER_INSTANCE_TYPE,
            "server_spot_quote_usd_per_hour": q_srv,
            "client_instance_id": cli_id,
            "client_type": CLIENT_INSTANCE_TYPE,
            "client_spot_quote_usd_per_hour": q_cli,
            "wall_limit_seconds": manifest["wall_limit_seconds"],
            "s3_root": manifest["s3_root"],
            "run_id": manifest["run_id"],
        }
        (out_dir / "launch.json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps(info, indent=2), flush=True)
        return info

    raise RuntimeError(f"No AZ succeeded for server+client Spot launch: {last_err}")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--go", action="store_true")
    parser.add_argument(
        "--cache-s3-prefix",
        default="s3://covex-runs-bucket/covex-curve-v1/cache/DRYRUN/i-dryrun",
        help="S3 prefix holding cache/, nki/, and CACHE_READY.json from launch_curve_v1_compile_cpu.py",
    )
    parser.add_argument("--concurrencies", default="16,24,32", help="Comma-separated AgentX concurrencies")
    parser.add_argument("--wall-limit-seconds", type=int, default=DEFAULT_WALL_LIMIT_SECONDS)
    parser.add_argument("--hf-token-s3", default="", help="Optional S3 URI of plain-text HF_TOKEN")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (repo_root / "reports" / f"curve-v1-agentx-{args.run_id}")
    staged = stage_bundle(
        out_dir=out_dir,
        run_id=args.run_id,
        repo_root=repo_root,
        cache_s3_prefix=args.cache_s3_prefix,
        concurrencies=args.concurrencies,
        wall_limit_seconds=int(args.wall_limit_seconds),
        hf_token_s3=args.hf_token_s3,
    )
    print(
        json.dumps({"dry_run": bool(args.dry_run), "out_dir": str(out_dir), "manifest": staged["manifest"]}, indent=2),
        flush=True,
    )
    if args.go:
        launch_aws(staged, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
