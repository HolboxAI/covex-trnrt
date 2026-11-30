#!/usr/bin/env python3
"""Stage and (when explicitly approved with --go) launch ONE cheap x86 CPU Spot instance in us-east-2
(`r7i.2xlarge` / `c7i.8xlarge`) running TrnRT's pinned SDK 2.32 container WITHOUT Neuron devices:

  1. Runs isolated FX->HLO bisect (`compile_gate_ab_cpu.py --phase bisect`) so any `xla/shape.h:848`
     or compiler bug is pinpointed in seconds for pennies (~$0.03-$0.08).
  2. Captures & compiles every Gate A + Gate B `.neff` (`--target=trn2`, `LNC=2`) via `command.txt`
     and syncs `bisect_summary.json`, `compile_summary.json`, `fxgraphs/`, `logs/`, and compiled
     `neff_cache.tgz` to S3 for instant reuse on `trn2.48xlarge`.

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

try:
    from covex_aws_tags import tag_specifications
except ImportError:
    from tools.covex_aws_tags import tag_specifications

PROFILE = os.environ.get("AWS_PROFILE", "")
REGION = "us-east-2"
S3_BUCKET = os.environ["COVEX_S3_BUCKET"]
S3_BASE_PREFIX = "covex-cpu-compile"
AMI_ID = "ami-040afe1fbd4796e10"  # Deep Learning AMI Neuron (Ubuntu 24.04)
SDK232_IMAGE = (
    "public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:"
    "0.24.0.1.1.0-neuronx-py313-sdk2.32.0-ubuntu24.04"
    "@sha256:be11c204f419a63e2487b2124005156dad091fb9edbfcadf42d81b745e284c12"
)
INSTANCE_TYPES = ("r7i.2xlarge", "c7i.8xlarge")
AZ_CANDIDATES = ("us-east-2a", "us-east-2b", "us-east-2c")
MAX_SPOT_BID = "0.55"
WALL_LIMIT_SECONDS = 1800  # 30 min hard watchdog (~$0.27 ceiling; typical bisect+compile ~5-10 min = ~$0.03-$0.08)

USER_DATA_TEMPLATE = r"""#!/bin/bash
set -euo pipefail
root=@@S3_ROOT@@
run_id=@@RUN_ID@@
export AWS_DEFAULT_REGION=@@REGION@@
read -r uptime _ < /proc/uptime
left_seconds=$((@@WALL_LIMIT@@ - ${uptime%.*}))
if ((left_seconds <= 0)); then shutdown -h now; exit 1; fi
(sleep "$left_seconds"; shutdown -h now) >/var/log/covex-cpu-compile-watchdog.log 2>&1 &
exec > /var/log/covex-cpu-compile.log 2>&1

token="$(curl -fsS --max-time 5 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)"
instance_id="$(curl -fsS --max-time 5 -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-id)"
[[ "$instance_id" =~ ^i-[a-f0-9]+$ ]]
out="/var/tmp/covex-cpu-compile-$run_id-$instance_id"
prefix="$root/$instance_id"
mkdir -p "$out" "$out/bisect" "$out/gates"
printf 'RUNNING\n' > "$out/STATUS"

sync_results() {
  local failures=0
  for f in STATUS CONTAINER_RCS bisect/bisect_summary.json gates/compile_summary.json; do
    if [[ -f "$out/$f" ]]; then
      timeout 30 aws s3 cp "$out/$f" "$prefix/$f" --only-show-errors || failures=$((failures+1))
    fi
  done
  timeout 60 aws s3 sync "$out/bisect/fxgraphs/" "$prefix/bisect/fxgraphs/" --only-show-errors || true
  timeout 60 aws s3 sync "$out/bisect/logs/" "$prefix/bisect/logs/" --only-show-errors || true
  timeout 60 aws s3 sync "$out/gates/fxgraphs/" "$prefix/gates/fxgraphs/" --only-show-errors || true
  timeout 60 aws s3 sync "$out/gates/logs/" "$prefix/gates/logs/" --only-show-errors || true
  if [[ -f "$out/neff_cache.tgz" ]]; then
    timeout 120 aws s3 cp "$out/neff_cache.tgz" "$prefix/neff_cache.tgz" --only-show-errors || failures=$((failures+1))
  fi
  timeout 30 aws s3 cp /var/log/covex-cpu-compile.log "$prefix/run.log" --only-show-errors || failures=$((failures+1))
  return "$((failures>0))"
}

(while true; do sync_results || true; sleep 20; done) &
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

stage="$(mktemp -d /var/tmp/cpucomp.XXXXXXXX)"
cd "$stage"
aws s3 cp @@SOURCE_S3_KEY@@ sources.tgz --only-show-errors
echo "@@SOURCE_SHA@@  sources.tgz" | sha256sum -c -
tar xzf sources.tgz
git clone -q trnrt.bundle covex-trnrt
test "$(git -C covex-trnrt rev-parse HEAD)" = "@@TRNRT_HEAD@@"

echo "=== Pulling TrnRT pinned SDK 2.32 container ==="
docker pull @@SDK232_IMAGE@@

cat <<'RUN_EOF' > "$out/run_compile.sh"
#!/bin/bash
set -uo pipefail
cd /workspace/covex-trnrt
pip install --no-cache-dir -q transformers==5.17.0 tokenizers==0.23.3
pip install --no-cache-dir --no-deps --no-build-isolation /workspace/covex-trnrt

echo "=== Phase 1: Isolated FX->HLO Bisect ==="
python -B tools/compile_gate_ab_cpu.py --phase bisect --out /out/bisect
bisect_rc=$?
echo "BISECT_RC=${bisect_rc}"

gates_rc=0
if (( @@COMPILE_GATES@@ == 1 )); then
  echo "=== Phase 2: Full Gate A + Gate B FX->HLO + .neff Compile ==="
  python -B tools/compile_gate_ab_cpu.py --phase gates --compile-neff --out /out/gates
  gates_rc=$?
  echo "GATES_COMPILE_RC=${gates_rc}"
  if [[ -d /out/gates/lnl_cache/neuron ]]; then
    tar -C /out/gates/lnl_cache -czf /out/neff_cache.tgz neuron || true
  fi
fi

printf "BISECT_RC=%s\nGATES_COMPILE_RC=%s\n" "$bisect_rc" "$gates_rc" > /out/CONTAINER_RCS
exit "$((bisect_rc != 0 ? bisect_rc : gates_rc))"
RUN_EOF
chmod +x "$out/run_compile.sh"

set +e
docker run --rm --ipc=host \
  -v "$stage/covex-trnrt:/workspace/covex-trnrt" \
  -v "$out:/out" \
  -e NEURON_PLATFORM_TARGET_OVERRIDE=trn2 \
  -e NEURON_LOGICAL_NC_CONFIG=2 \
  -e NEURON_LIBTORCH_CPU_COMPILE=1 \
  @@SDK232_IMAGE@@ bash /out/run_compile.sh
docker_rc=$?
set -e

if [[ -f "$out/CONTAINER_RCS" ]]; then
  cat "$out/CONTAINER_RCS" >> "$out/STATUS"
fi
printf 'DOCKER_RC=%s\nRUN_EXIT=%s\n' "$docker_rc" "$docker_rc" >> "$out/STATUS"
cat "$out/STATUS"
exit "$docker_rc"
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def stage_bundle(*, out_dir: Path, run_id: str, repo_root: Path, compile_gates: bool) -> dict:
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
        "instance_types": list(INSTANCE_TYPES),
        "region": REGION,
        "max_spot_bid_usd_per_hour": MAX_SPOT_BID,
        "wall_limit_seconds": WALL_LIMIT_SECONDS,
        "compile_gates": bool(compile_gates),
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
        "COMPILE_GATES": "1" if compile_gates else "0",
    }
    user_data = USER_DATA_TEMPLATE
    for k, v in subs.items():
        user_data = user_data.replace(f"@@{k}@@", v)
    assert "@@" not in user_data
    assert len(user_data.encode("utf-8")) < 16384

    user_data_path = out_dir / "user_data.sh"
    user_data_path.write_text(user_data)
    subprocess.run(["bash", "-n", str(user_data_path)], check=True)
    comp_script = user_data.split("cat <<'RUN_EOF' > \"$out/run_compile.sh\"\n", 1)[1].split("\nRUN_EOF\n", 1)[0]
    comp_path = out_dir / "run_compile.sh"
    comp_path.write_text(comp_script)
    subprocess.run(["bash", "-n", str(comp_path)], check=True)

    manifest["source_sha256"] = source_sha
    manifest["source_s3_key"] = s3_key
    manifest["s3_root"] = s3_root
    manifest["user_data_sha256"] = hashlib.sha256(user_data.encode("utf-8")).hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"manifest": manifest, "source_path": str(out_dir / source_name), "user_data_path": str(user_data_path)}


def launch_aws(staged: dict, out_dir: Path) -> dict:
    """Launch ONE cheap x86 CPU Spot instance after confirming zero active instances in us-east-2."""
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

    now = datetime.now(timezone.utc)
    usable = []
    for itype in INSTANCE_TYPES:
        for az in AZ_CANDIDATES:
            hist = ec2.describe_spot_price_history(
                InstanceTypes=[itype],
                ProductDescriptions=["Linux/UNIX"],
                StartTime=now,
                Filters=[{"Name": "availability-zone", "Values": [az]}],
            )
            prices = [float(x["SpotPrice"]) for x in hist.get("SpotPriceHistory", []) if x.get("AvailabilityZone") == az]
            quote = prices[0] if prices else None
            if quote is not None and quote <= float(MAX_SPOT_BID):
                usable.append((quote, itype, az))
    if not usable:
        raise RuntimeError(f"No Spot capacity <= ${MAX_SPOT_BID}/hr for {INSTANCE_TYPES} in {AZ_CANDIDATES}")

    usable.sort(key=lambda x: x[0])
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
    for quote, itype, az in usable:
        subnet_id = ec2.describe_subnets(
            Filters=[{"Name": "availability-zone", "Values": [az]}, {"Name": "default-for-az", "Values": ["true"]}]
        )["Subnets"][0]["SubnetId"]
        client_token = f"covex-cpucomp-{manifest['user_data_sha256'][:16]}-{az}"
        try:
            resp = ec2.run_instances(
                ImageId=AMI_ID,
                InstanceType=itype,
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
                TagSpecifications=tag_specifications(f"covex-cpu-compile-{manifest['run_id']}"),
                UserData=user_data_text,
            )
            inst_id = resp["Instances"][0]["InstanceId"]
            info = {
                "instance_id": inst_id,
                "instance_type": itype,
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
    raise RuntimeError(f"All Spot candidates rejected RunInstances: {last_err}")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--go", action="store_true")
    parser.add_argument("--bisect-only", action="store_true", help="Run bisect only without full Gate A/B neuronx-cc compile")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = (args.out_dir or (repo_root / "reports" / f"cpu-compile-{args.run_id}")).resolve()
    staged = stage_bundle(out_dir=out_dir, run_id=args.run_id, repo_root=repo_root, compile_gates=(not args.bisect_only))
    print(json.dumps({"dry_run": args.dry_run, "out_dir": str(out_dir), "manifest": staged["manifest"]}, indent=2))
    if args.go:
        launch_aws(staged, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
