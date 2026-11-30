#!/usr/bin/env python3
"""Bundle local Track B (covex-trnrt) and Track A Step 2A (covex-neuron + nki-library) and launch ONE
budget-capped trn2.48xlarge Spot instance in us-east-2 to run both Trn2 hardware gates."""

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
import sys
import tarfile
import tempfile

try:  # run as a script (tools/ is on sys.path) or imported as tools.<name>
    from covex_aws_tags import tag_specifications
except ImportError:
    from tools.covex_aws_tags import tag_specifications

PROFILE = os.environ.get("AWS_PROFILE", "")
REGION = "us-east-2"
S3_BUCKET = os.environ["COVEX_S3_BUCKET"]
S3_BASE_PREFIX = "covex-hw-gates"
AMI_ID = "ami-040afe1fbd4796e10"  # Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.33.1
AZ_CANDIDATES = ("us-east-2a", "us-east-2b", "us-east-2c")
MAX_SPOT_BID = "8.60"
WALL_LIMIT_SECONDS = 1500  # 25 min hard watchdog (~$3.58 max ceiling at $8.60/hr)

PAYLOAD_TEMPLATE = r"""#!/bin/bash
set -euo pipefail
root=@@S3_ROOT@@
run_id=@@RUN_ID@@
export AWS_DEFAULT_REGION=@@REGION@@
read -r uptime _ < /proc/uptime
left_seconds=$((@@WALL_LIMIT@@ - ${uptime%.*}))
if ((left_seconds <= 0)); then shutdown -h now; exit 1; fi
(sleep "$left_seconds"; shutdown -h now) >/var/log/covex-hw-gates-watchdog.log 2>&1 &
exec > /var/log/covex-hw-gates.log 2>&1

token="$(curl -fsS --max-time 5 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)"
instance_id="$(curl -fsS --max-time 5 -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-id)"
[[ "$instance_id" =~ ^i-[a-f0-9]+$ ]]
out="/home/ubuntu/hw-gates-$run_id-$instance_id"
prefix="$root/$instance_id"
install -d -m 0755 -o ubuntu -g ubuntu "$out"
printf 'RUNNING\n' > "$out/STATUS"

sync_results() {
  local failures=0
  for f in STATUS manifest.json glm53_ffn_dedupe/summary.json llama8_step2a/summary.json; do
    if [[ -f "$out/$f" ]]; then
      timeout 30 aws s3 cp "$out/$f" "$prefix/$f" --only-show-errors || failures=$((failures+1))
    fi
  done
  timeout 60 aws s3 sync "$out/" "$prefix/" --only-show-errors \
    --exclude '*/compiler/*' --exclude '*.neff' --exclude 'tmp/*' || failures=$((failures+1))
  timeout 30 aws s3 cp /var/log/covex-hw-gates.log "$prefix/run.log" --only-show-errors || failures=$((failures+1))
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

sudo -iu ubuntu env OUT_DIR="$out" INPUT_S3=@@SOURCE_S3_KEY@@ SHA_EXPECTED=@@SOURCE_SHA@@ \
  TRNRT_HEAD=@@TRNRT_HEAD@@ COVEX_HEAD=@@COVEX_HEAD@@ NKI_HEAD=@@NKI_HEAD@@ bash <<'BOOT'
set -euo pipefail
stage="$(mktemp -d "$HOME/hwgates.XXXXXXXX")"
cd "$stage"
aws s3 cp "$INPUT_S3" sources.tgz --only-show-errors
echo "$SHA_EXPECTED  sources.tgz" | sha256sum -c -
tar xzf sources.tgz

git clone -q trnrt.bundle covex-trnrt
git clone -q covex.bundle covex-neuron
git clone -q nkilib.bundle nki-library
test "$(git -C covex-trnrt rev-parse HEAD)" = "$TRNRT_HEAD"
test "$(git -C covex-neuron rev-parse HEAD)" = "$COVEX_HEAD"
test "$(git -C nki-library rev-parse HEAD)" = "$NKI_HEAD"

base=/opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0
base_site="$("$base/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
"$base/bin/python" -m venv "$stage/venv"
venv_site="$("$stage/venv/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n' "$base_site" > "$venv_site/99_neuron_base.pth"
"$stage/venv/bin/python" -c 'import ml_dtypes' >/dev/null 2>&1 || "$stage/venv/bin/python" -m pip install -q ml_dtypes
"$stage/venv/bin/python" -c 'import torch, numpy, ml_dtypes, nki; from nki.compiler.driver import compile_to_bir; print("env ok", nki.__file__)'

export PATH="$base/bin:$PATH"

set +e
mkdir -p "$OUT_DIR/glm53_ffn_dedupe" "$OUT_DIR/tmp_g1" "$OUT_DIR/nc_g1"
echo "=== GATE 1: GLM-5.3-Flash ffn_half_dedupe vs ffn_half_pb ==="
TRNRT_DMA_HW=1 PYTHONPATH="$stage/covex-trnrt" TMPDIR="$OUT_DIR/tmp_g1" NEURON_COMPILE_CACHE_URL="$OUT_DIR/nc_g1" \
  "$stage/venv/bin/python" -B "$stage/covex-trnrt/tools/bench_ffn_half_dedupe_trn2.py" \
  --mode device --T 16,24,36,48,72 --H 4096 --E 288 --Is 64 --out "$OUT_DIR/glm53_ffn_dedupe"
g1_rc=$?

mkdir -p "$OUT_DIR/llama8_step2a" "$OUT_DIR/tmp_g2" "$OUT_DIR/nc_g2"
echo "=== GATE 2: Llama-3.1-8B Step 2A transformer_tkg TP=8 ==="
PYTHONPATH="$stage/nki-library/src/nkilib_src:$stage/nki-library/src:$stage/covex-neuron" TMPDIR="$OUT_DIR/tmp_g2" NEURON_COMPILE_CACHE_URL="$OUT_DIR/nc_g2" \
  "$stage/venv/bin/python" -B "$stage/covex-neuron/tests/covex/bench_step2a_layer_trn2.py" \
  --mode device --model llama8 --tp 8 --out "$OUT_DIR/llama8_step2a"
g2_rc=$?
set -e

{
  printf 'GATE1_RC=%s\n' "$g1_rc"
  printf 'GATE2_RC=%s\n' "$g2_rc"
  printf 'RUN_EXIT=%s\n' "$(( (g1_rc != 0) || (g2_rc != 0) ))"
} > "$OUT_DIR/STATUS"
cat "$OUT_DIR/STATUS"
BOOT
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _create_bundle(repo: Path, dest_bundle: Path, sha: str) -> None:
    subprocess.run(["git", "-C", str(repo), "bundle", "create", str(dest_bundle), "HEAD"], check=True)


def stage_bundle(*, out_dir: Path, run_id: str, root: Path) -> dict:
    trnrt_repo = root / "covex-trnrt"
    covex_repo = root / "covex-neuron"
    nki_repo = root / "nki-library"
    for r in (trnrt_repo, covex_repo, nki_repo):
        if _git(r, "status", "--porcelain", "--untracked-files=no"):
            raise RuntimeError(f"{r} has uncommitted tracked changes")

    trnrt_head = _git(trnrt_repo, "rev-parse", "HEAD")
    covex_head = _git(covex_repo, "rev-parse", "HEAD")
    nki_head = _git(nki_repo, "rev-parse", "HEAD")

    out_dir.mkdir(parents=True, exist_ok=True)
    s3_root = f"s3://{S3_BUCKET}/{S3_BASE_PREFIX}/{run_id}"
    manifest = {
        "run_id": run_id,
        "trnrt_commit": trnrt_head,
        "covex_commit": covex_head,
        "nki_commit": nki_head,
        "wall_limit_seconds": WALL_LIMIT_SECONDS,
        "max_spot_bid_usd_per_hour": MAX_SPOT_BID,
    }
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        _create_bundle(trnrt_repo, tmp_p / "trnrt.bundle", trnrt_head)
        _create_bundle(covex_repo, tmp_p / "covex.bundle", covex_head)
        _create_bundle(nki_repo, tmp_p / "nkilib.bundle", nki_head)
        archive = tmp_p / "sources.tgz"
        with archive.open("wb") as fd, gzip.GzipFile(filename="", fileobj=fd, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w|") as tar:
                for arcname, src in (
                    ("trnrt.bundle", tmp_p / "trnrt.bundle"),
                    ("covex.bundle", tmp_p / "covex.bundle"),
                    ("nkilib.bundle", tmp_p / "nkilib.bundle"),
                ):
                    info = tar.gettarinfo(str(src), arcname=arcname)
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ""
                    with src.open("rb") as fsrc:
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
        "SOURCE_SHA": shlex.quote(source_sha),
        "TRNRT_HEAD": shlex.quote(trnrt_head),
        "COVEX_HEAD": shlex.quote(covex_head),
        "NKI_HEAD": shlex.quote(nki_head),
    }
    payload = PAYLOAD_TEMPLATE
    for k, v in subs.items():
        payload = payload.replace(f"@@{k}@@", v)
    assert "@@" not in payload
    assert len(payload.encode("utf-8")) < 16384

    payload_path = out_dir / "payload.sh"
    payload_path.write_text(payload)
    subprocess.run(["bash", "-n", str(payload_path)], check=True)

    manifest["source_sha256"] = source_sha
    manifest["source_s3_key"] = s3_key
    manifest["s3_root"] = s3_root
    manifest["payload_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"manifest": manifest, "source_path": str(out_dir / source_name), "payload_path": str(payload_path)}


def launch_aws(staged: dict, out_dir: Path) -> dict:
    import boto3
    from botocore.exceptions import ClientError

    manifest = staged["manifest"]
    session = boto3.Session(profile_name=PROFILE or None, region_name=REGION)
    ec2 = session.client("ec2")
    s3 = session.client("s3")

    running = ec2.describe_instances(
        Filters=[
            {"Name": "instance-type", "Values": ["trn2.48xlarge"]},
            {"Name": "instance-state-name", "Values": ["pending", "running"]},
        ]
    )
    busy = [inst["InstanceId"] for res in running.get("Reservations", []) for inst in res.get("Instances", [])]
    if busy:
        raise RuntimeError(f"trn2.48xlarge already active in {REGION}: {busy}")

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
        ok = quote is not None and quote <= float(MAX_SPOT_BID)
        print(f"[aws] {REGION} {az}: spot_quote={quote} -> {'try' if ok else 'skip'}", flush=True)
        if ok:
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
    payload_text = Path(staged["payload_path"]).read_text()

    last_err = None
    for az, quote in usable:
        subnet_id = ec2.describe_subnets(
            Filters=[{"Name": "availability-zone", "Values": [az]}, {"Name": "default-for-az", "Values": ["true"]}]
        )["Subnets"][0]["SubnetId"]
        client_token = f"covex-hw-{manifest['payload_sha256'][:20]}-{az}"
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
                TagSpecifications=tag_specifications(f"covex-hw-gates-{manifest['run_id']}"),
                UserData=payload_text,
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
    root = Path(os.environ.get("COVEX_WORKSPACE_ROOT", Path(__file__).resolve().parents[2]))
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--go", action="store_true")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = (args.out_dir or (root / "covex-trnrt" / "reports" / args.run_id)).resolve()
    staged = stage_bundle(out_dir=out_dir, run_id=args.run_id, root=root)
    print(json.dumps({"dry_run": args.dry_run, "out_dir": str(out_dir), "manifest": staged["manifest"]}, indent=2))
    if args.go:
        launch_aws(staged, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
