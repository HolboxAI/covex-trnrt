#!/usr/bin/env python3
"""Stage and (when explicitly approved with --go) launch ONE budget-capped trn2.48xlarge Spot instance in us-east-2
running TrnRT's pinned SDK 2.32 container (neuronx-cc 2.27, LNL 2.11) with all 8 chips (/dev/neuron0..7) mounted:
  Gate 4w32 FIRST: mk_kda_moe_layer world=32 across 8 chips (T=24,32; cc=1 split_h=1 vs split XLA funcol)
  Then in parallel on disjoint LNC2 cores (0 and 8):
    1. ffn_half_dedupe vs ffn_half_pb parity, break-even, and MTP thresholds (T=24,30,32,36,42; rsp=0,1,2; uniform+skewed)
    4w1. mk_kda_moe_layer whole-layer compute-only (world=1, cc=0; T=24,32; ffn_mode=0,1; cc_mode=0,1,2)
  Followed by bounded (<=60s/NEFF) neuron-explorer summary capture on largest NEFFs from Gate 1 & Gate 4w1.

Use --dry-run locally ($0) to stage the git bundle, manifest, and user_data.sh and validate syntax.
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

try:  # run as a script (tools/ is on sys.path) or imported as tools.<name>
    from covex_aws_tags import tag_specifications
except ImportError:
    from tools.covex_aws_tags import tag_specifications

PROFILE = os.environ.get("AWS_PROFILE", "")
REGION = "us-east-2"
S3_BUCKET = os.environ["COVEX_S3_BUCKET"]
S3_BASE_PREFIX = "covex-sdk232-gate"
AMI_ID = "ami-040afe1fbd4796e10"  # Deep Learning AMI Neuron (Ubuntu 24.04)
SDK232_IMAGE = (
    "public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:"
    "0.24.0.1.1.0-neuronx-py313-sdk2.32.0-ubuntu24.04"
    "@sha256:be11c204f419a63e2487b2124005156dad091fb9edbfcadf42d81b745e284c12"
)
AZ_CANDIDATES = ("us-east-2a", "us-east-2b", "us-east-2c")
MAX_SPOT_BID = "8.60"
WALL_LIMIT_SECONDS = 2700  # 45 min hard watchdog (~$6.45 cap at $8.5964/hr)

USER_DATA_TEMPLATE = r"""#!/bin/bash
set -euo pipefail
root=@@S3_ROOT@@
run_id=@@RUN_ID@@
export AWS_DEFAULT_REGION=@@REGION@@
read -r uptime _ < /proc/uptime
left_seconds=$((@@WALL_LIMIT@@ - ${uptime%.*}))
if ((left_seconds <= 0)); then shutdown -h now; exit 1; fi
(sleep "$left_seconds"; shutdown -h now) >/var/log/covex-sdk232-watchdog.log 2>&1 &
exec > /var/log/covex-sdk232-gate.log 2>&1

token="$(curl -fsS --max-time 5 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)"
instance_id="$(curl -fsS --max-time 5 -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-id)"
[[ "$instance_id" =~ ^i-[a-f0-9]+$ ]]
out="/var/tmp/covex-sdk232-$run_id-$instance_id"
prefix="$root/$instance_id"
mkdir -p "$out" "$out/mk_kda_moe_w32_gate" "$out/ffn_dedupe_gate" "$out/mk_kda_moe_w1_gate" "$out/profiles" "$out/tmp_g4_w32" "$out/tmp_g1" "$out/tmp_g4"
printf 'RUNNING\n' > "$out/STATUS"

sync_results() {
  local failures=0
  for f in STATUS manifest.json mk_kda_moe_w32_gate/summary.json ffn_dedupe_gate/summary.json mk_kda_moe_w1_gate/summary.json profiles/profiler_info.txt; do
    if [[ -f "$out/$f" ]]; then
      timeout 30 aws s3 cp "$out/$f" "$prefix/$f" --only-show-errors || failures=$((failures+1))
    fi
  done
  timeout 60 aws s3 sync "$out/" "$prefix/" --only-show-errors \
    --exclude '*/lnl_cache*/*' --exclude '*.neff' --exclude 'tmp*/*' --exclude '*/tmp_r*/*' --exclude 'profiles/*.ntff' || failures=$((failures+1))
  timeout 30 aws s3 cp /var/log/covex-sdk232-gate.log "$prefix/run.log" --only-show-errors || failures=$((failures+1))
  return "$((failures>0))"
}

(while true; do sync_results || true; sleep 30; done) &
uploader=$!

finish() {
  rc=$?
  trap - EXIT TERM INT
  kill "$uploader" 2>/dev/null || true
  if ! grep -q '^RUN_EXIT=' "$out/STATUS" 2>/dev/null; then
    printf 'RUN_EXIT=%s\n' "$rc" >> "$out/STATUS"
  fi
  sync_results || echo "FINAL UPLOAD FAILED" >&2
  shutdown -h now
  exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM INT

stage="$(mktemp -d /var/tmp/sdk232.XXXXXXXX)"
cd "$stage"
aws s3 cp @@SOURCE_S3_KEY@@ sources.tgz --only-show-errors
echo "@@SOURCE_SHA@@  sources.tgz" | sha256sum -c -
tar xzf sources.tgz
git clone -q trnrt.bundle covex-trnrt
test "$(git -C covex-trnrt rev-parse HEAD)" = "@@TRNRT_HEAD@@"

echo "=== Pulling TrnRT pinned SDK 2.32 container ==="
docker pull @@SDK232_IMAGE@@

echo "=== Running SDK 2.32 hardware gate container ==="
cat <<'GATES_EOF' > "$out/run_gates.sh"
#!/bin/bash
set -uo pipefail
cd /workspace/covex-trnrt
pip install --no-cache-dir -q transformers==5.17.0 tokenizers==0.23.3
pip install --no-cache-dir --no-deps --no-build-isolation /workspace/covex-trnrt
TRNRT_VER="$(python -c "import trnrt; print(trnrt.__version__)")"
TRNRT_VERSION="$TRNRT_VER" python /workspace/covex-trnrt/docker/check_image.py --device
chk_rc=$?
echo "=== [Gate 4w32 FIRST] mk_kda_moe_layer world=32 across 8 chips ==="
setsid timeout -k 30 900 env TMPDIR=/out/tmp_g4_w32 python -B tools/bench_mk_kda_moe_trn2.py --mode device --world 32 --T 24,32 --out /out/mk_kda_moe_w32_gate > /out/gate4_mk_w32.log 2>&1 &
g4w32_pid=$!
wait "$g4w32_pid"
mk_w32_rc=$?
if (( mk_w32_rc != 0 )); then
  kill -9 -- -"$g4w32_pid" 2>/dev/null || true
  sleep 2
fi
echo "GATE4_W32_RC=$mk_w32_rc"
tail -n 40 /out/gate4_mk_w32.log || true

echo "=== Launching Gate 1 and Gate 4w1 in parallel on disjoint cores ==="
mkdir -p /out/tmp_g1 /out/tmp_g4
NEURON_RT_VISIBLE_CORES=0 TMPDIR=/out/tmp_g1 python -B tools/bench_ffn_half_dedupe_trn2.py --mode device --T 24,30,32,36,42 --pb-rsp-list 0,2 --rsp-list 0,1,2 --routing uniform,skewed --H 4096 --E 288 --Is 64 --out /out/ffn_dedupe_gate > /out/gate1_ffn_dedupe.log 2>&1 &
p1=$!
NEURON_RT_VISIBLE_CORES=8 TMPDIR=/out/tmp_g4 python -B tools/bench_mk_kda_moe_trn2.py --mode device --world 1 --T 24,32 --out /out/mk_kda_moe_w1_gate > /out/gate4_mk_w1.log 2>&1 &
p4=$!

wait "$p1"; ffn_rc=$?
echo "GATE1_RC=$ffn_rc"
tail -n 30 /out/gate1_ffn_dedupe.log || true
wait "$p4"; mk_w1_rc=$?
echo "GATE4_W1_RC=$mk_w1_rc"
tail -n 30 /out/gate4_mk_w1.log || true

printf "CHECK_IMAGE_RC=%s\nMK_W32_RC=%s\nFFN_GATE_RC=%s\nMK_W1_RC=%s\n" "$chk_rc" "$mk_w32_rc" "$ffn_rc" "$mk_w1_rc" > /out/CONTAINER_RCS

echo "=== Optional bounded (<=60s) neuron-explorer summary capture ==="
{
  printf "neuron-explorer=%s\n" "$(command -v neuron-explorer || echo missing)"
} > /out/profiles/profiler_info.txt 2>&1 || true
if command -v neuron-explorer >/dev/null 2>&1; then
  for pair in "ffn:/out/ffn_dedupe_gate/lnl_cache" "mk_w1:/out/mk_kda_moe_w1_gate/lnl_cache"; do
    gprefix="${pair%%:*}"
    gdir="${pair#*:}"
    if [[ -d "$gdir" ]]; then
      idx=0
      while IFS= read -r neff; do
        [[ -n "$neff" ]] || continue
        idx=$((idx + 1))
        tag="${gprefix}_${idx}"
        echo "Profiling ${tag}: ${neff}" >> /out/profiles/profiler_info.txt
        NEURON_RT_VISIBLE_CORES=0 timeout 60 neuron-explorer capture -n "$neff" -s "/out/profiles/${tag}.ntff" >> /out/profiles/profiler_info.txt 2>&1 || true
        timeout 60 neuron-explorer view -n "$neff" -s "/out/profiles/${tag}.ntff" --output-format summary-json > "/out/profiles/${tag}_summary.json" 2>> /out/profiles/profiler_info.txt || true
      done < <(find "$gdir" -name '*.neff' -type f -exec stat -c '%s %n' {} + 2>/dev/null | sort -rn | head -n 2 | awk '{print $2}')
    fi
  done
fi
exit 0
GATES_EOF
chmod +x "$out/run_gates.sh"

set +e
docker run --rm --ipc=host \
  --device=/dev/neuron0 --device=/dev/neuron1 --device=/dev/neuron2 --device=/dev/neuron3 \
  --device=/dev/neuron4 --device=/dev/neuron5 --device=/dev/neuron6 --device=/dev/neuron7 \
  -v "$stage/covex-trnrt:/workspace/covex-trnrt" \
  -v "$out:/out" \
  -e TRNRT_DMA_HW=1 \
  -e NEURON_PLATFORM_TARGET_OVERRIDE=trn2 \
  -e NEURON_LOGICAL_NC_CONFIG=2 \
  @@SDK232_IMAGE@@ bash /out/run_gates.sh
docker_rc=$?
set -e

if [[ -f "$out/CONTAINER_RCS" ]]; then
  cat "$out/CONTAINER_RCS" >> "$out/STATUS"
fi
chk_rc="$(awk -F= '/^CHECK_IMAGE_RC=/{print $2}' "$out/STATUS" 2>/dev/null || echo 1)"
mk_w32_rc="$(awk -F= '/^MK_W32_RC=/{print $2}' "$out/STATUS" 2>/dev/null || echo 1)"
ffn_rc="$(awk -F= '/^FFN_GATE_RC=/{print $2}' "$out/STATUS" 2>/dev/null || echo 1)"
mk_w1_rc="$(awk -F= '/^MK_W1_RC=/{print $2}' "$out/STATUS" 2>/dev/null || echo 1)"
run_exit=0
if (( docker_rc != 0 || chk_rc != 0 || mk_w32_rc != 0 || ffn_rc != 0 || mk_w1_rc != 0 )); then
  for code in "$chk_rc" "$mk_w32_rc" "$ffn_rc" "$mk_w1_rc" "$docker_rc"; do
    if (( code != 0 )); then
      run_exit="$code"
      break
    fi
  done
fi
printf 'RUN_EXIT=%s\n' "$run_exit" >> "$out/STATUS"
cat "$out/STATUS"
exit "$run_exit"
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def stage_bundle(*, out_dir: Path, run_id: str, repo_root: Path) -> dict:
    """Create a deterministic tar.gz git bundle of clean `covex-trnrt` HEAD plus `user_data.sh`."""
    if _git(repo_root, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{repo_root} has uncommitted tracked changes")
    trnrt_head = _git(repo_root, "rev-parse", "HEAD")

    out_dir.mkdir(parents=True, exist_ok=True)
    s3_root = f"s3://{S3_BUCKET}/{S3_BASE_PREFIX}/{run_id}"
    manifest = {
        "run_id": run_id,
        "trnrt_commit": trnrt_head,
        "ami_id": AMI_ID,
        "sdk232_image": SDK232_IMAGE,
        "instance_type": "trn2.48xlarge",
        "region": REGION,
        "max_spot_bid_usd_per_hour": MAX_SPOT_BID,
        "wall_limit_seconds": WALL_LIMIT_SECONDS,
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
        "RUN_ID": shlex.quote(run_id),
        "REGION": shlex.quote(REGION),
        "WALL_LIMIT": str(WALL_LIMIT_SECONDS),
        "SOURCE_S3_KEY": shlex.quote(s3_source_uri),
        "SOURCE_SHA": source_sha,
        "TRNRT_HEAD": trnrt_head,
        "SDK232_IMAGE": shlex.quote(SDK232_IMAGE),
    }
    user_data = USER_DATA_TEMPLATE
    for k, v in subs.items():
        user_data = user_data.replace(f"@@{k}@@", v)
    assert "@@" not in user_data
    assert len(user_data.encode("utf-8")) < 16384

    user_data_path = out_dir / "user_data.sh"
    user_data_path.write_text(user_data)
    subprocess.run(["bash", "-n", str(user_data_path)], check=True)
    gates_script = user_data.split("cat <<'GATES_EOF' > \"$out/run_gates.sh\"\n", 1)[1].split("\nGATES_EOF\n", 1)[0]
    gates_check_path = out_dir / "run_gates.sh"
    gates_check_path.write_text(gates_script)
    subprocess.run(["bash", "-n", str(gates_check_path)], check=True)

    manifest["source_sha256"] = source_sha
    manifest["source_s3_key"] = s3_key
    manifest["s3_root"] = s3_root
    manifest["user_data_sha256"] = hashlib.sha256(user_data.encode("utf-8")).hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"manifest": manifest, "source_path": str(out_dir / source_name), "user_data_path": str(user_data_path)}


def launch_aws(staged: dict, out_dir: Path) -> dict:
    """Launch ONE Spot trn2.48xlarge only after confirming zero active/shutting-down instances in us-east-2."""
    import boto3
    from botocore.exceptions import ClientError

    manifest = staged["manifest"]
    session = boto3.Session(profile_name=PROFILE or None, region_name=REGION)
    ec2 = session.client("ec2")
    s3 = session.client("s3")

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

    spot_resp = ec2.describe_spot_instance_requests(
        Filters=[{"Name": "state", "Values": ["open", "active"]}]
    )
    open_spots = [
        {"sir": r["SpotInstanceRequestId"], "state": r["State"], "type": r.get("LaunchSpecification", {}).get("InstanceType")}
        for r in spot_resp.get("SpotInstanceRequests", [])
        if r.get("LaunchSpecification", {}).get("InstanceType") == "trn2.48xlarge"
    ]
    if open_spots:
        raise RuntimeError(f"Refusing launch while open/active trn2.48xlarge Spot requests exist in {REGION}: {open_spots}")

    now = datetime.now(timezone.utc)
    usable = []
    for az in AZ_CANDIDATES:
        hist = ec2.describe_spot_price_history(
            InstanceTypes=["trn2.48xlarge"],
            ProductDescriptions=["Linux/UNIX"],
            StartTime=now,
            Filters=[{"Name": "availability-zone", "Values": [az]}],
        )
        prices = [float(x["SpotPrice"]) for x in hist.get("SpotPriceHistory", []) if x.get("AvailabilityZone") == az]
        quote = prices[0] if prices else None
        if quote is not None and quote <= float(MAX_SPOT_BID):
            usable.append((az, quote))
    if not usable:
        raise RuntimeError(f"No trn2.48xlarge Spot capacity <= ${MAX_SPOT_BID}/hr in {AZ_CANDIDATES}")

    usable.sort(key=lambda x: x[1])
    s3.upload_file(staged["source_path"], S3_BUCKET, manifest["source_s3_key"])
    s3.put_object(
        Bucket=S3_BUCKET,
        Key=f"{S3_BASE_PREFIX}/{manifest['run_id']}/inputs/manifest.json",
        Body=(out_dir / "manifest.json").read_bytes(),
    )

    img = ec2.describe_images(ImageIds=[AMI_ID])["Images"][0]
    root_dev = img["RootDeviceName"]
    user_data_text = Path(staged["user_data_path"]).read_text()

    last_err = None
    for az, quote in usable:
        subnet_id = ec2.describe_subnets(
            Filters=[{"Name": "availability-zone", "Values": [az]}, {"Name": "default-for-az", "Values": ["true"]}]
        )["Subnets"][0]["SubnetId"]
        client_token = f"covex-sdk232-{manifest['user_data_sha256'][:18]}-{az}"
        try:
            resp = ec2.run_instances(
                ImageId=AMI_ID,
                InstanceType="trn2.48xlarge",
                MinCount=1,
                MaxCount=1,
                IamInstanceProfile={"Name": os.environ.get("COVEX_IAM_INSTANCE_PROFILE", "trnrt-bench-ec2")},
                SubnetId=subnet_id,
                MetadataOptions={"HttpTokens": "required"},
                BlockDeviceMappings=[
                    {
                        "DeviceName": root_dev,
                        "Ebs": {"VolumeSize": 200, "VolumeType": "gp3", "Iops": 6000, "Throughput": 500, "DeleteOnTermination": True},
                    }
                ],
                InstanceMarketOptions={
                    "MarketType": "spot",
                    "SpotOptions": {
                        "MaxPrice": MAX_SPOT_BID,
                        "SpotInstanceType": "one-time",
                        "InstanceInterruptionBehavior": "terminate",
                    },
                },
                InstanceInitiatedShutdownBehavior="terminate",
                ClientToken=client_token,
                TagSpecifications=tag_specifications(f"covex-sdk232-gate-{manifest['run_id']}"),
                UserData=user_data_text,
            )
            inst_id = resp["Instances"][0]["InstanceId"]
            info = {
                "instance_id": inst_id,
                "region": REGION,
                "az": az,
                "subnet_id": subnet_id,
                "spot_quote_usd_per_hour": quote,
                "max_spot_bid_usd_per_hour": MAX_SPOT_BID,
                "wall_limit_seconds": WALL_LIMIT_SECONDS,
                "s3_prefix": f"{manifest['s3_root']}/{inst_id}/",
                "run_id": manifest["run_id"],
            }
            (out_dir / "launch.json").write_text(json.dumps(info, indent=2) + "\n")
            print(json.dumps(info, indent=2), flush=True)
            return info
        except ClientError as exc:
            last_err = exc
            if exc.response.get("Error", {}).get("Code", "") in ("InsufficientInstanceCapacity", "MaxSpotInstanceCountExceeded"):
                continue
            raise
    raise RuntimeError(f"All AZs rejected RunInstances: {last_err}")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--go", action="store_true")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = (args.out_dir or (repo_root / "reports" / f"sdk232-{args.run_id}")).resolve()
    staged = stage_bundle(out_dir=out_dir, run_id=args.run_id, repo_root=repo_root)
    print(json.dumps({"dry_run": args.dry_run, "out_dir": str(out_dir), "manifest": staged["manifest"]}, indent=2))
    if args.go:
        launch_aws(staged, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
