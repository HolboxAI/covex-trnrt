#!/usr/bin/env python3
"""Stage and (when explicitly approved with --go) build ONE Curve v1 `--preset throughput` TrnRT compile cache on x86 CPU.

Runs the exact `docs/DEPLOY.md` Step 3 pipeline inside TrnRT's pinned SDK 2.32 container on an `r7i.16xlarge` Spot
host (`512 GiB` RAM, up to 16 concurrent `neuronx-cc` workers at `--mem-per-compile-gb 30`):
  1. `trnrt compile shapes zai-org/GLM-5.3-Flash --revision eb9eb208eb0d988989d07a6a12d0fdeb5f52574a --out /data/trnrt`
  2. `trnrt compile decisions --model zai-org/GLM-5.3-Flash --revision eb9eb208eb0d988989d07a6a12d0fdeb5f52574a --out /data/trnrt`
  3. `trnrt compile capture --out /data/trnrt -- --model /data/trnrt/shapes --preset throughput`
  4. `trnrt compile compile --out /data/trnrt --work-root /data/trnrt/work --mem-per-compile-gb 30`
  5. `trnrt compile strip --out /data/trnrt`

Uploads `/data/trnrt/cache/`, `/data/trnrt/nki/` (`/var/tmp/nki-intermediate-cache`), `/data/trnrt/shapes/`, and
`CACHE_READY.json` to S3, then self-terminates. Use `--dry-run` locally ($0) to stage and validate syntax.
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
S3_BASE_PREFIX = "covex-curve-v1/cache"
AMI_ID = "ami-040afe1fbd4796e10"  # Deep Learning AMI Neuron (Ubuntu 24.04)
HF_MODEL = "zai-org/GLM-5.3-Flash"
HF_REVISION = "eb9eb208eb0d988989d07a6a12d0fdeb5f52574a"
INSTANCE_TYPES = ("r7i.16xlarge",)
AZ_CANDIDATES = ("us-east-2a", "us-east-2b", "us-east-2c")
MAX_SPOT_BID = "2.20"
WALL_LIMIT_SECONDS = 7200  # 120 min hard watchdog ($4.40 max cap at $2.20/hr bid)
ROOT_EBS_GB = 600

USER_DATA_TEMPLATE = r"""#!/bin/bash
set -euo pipefail
root=@@S3_ROOT@@
run_id=@@RUN_ID@@
hf_token_s3=@@HF_TOKEN_S3@@
export AWS_DEFAULT_REGION=@@REGION@@
read -r uptime _ < /proc/uptime
left_seconds=$((@@WALL_LIMIT@@ - ${uptime%.*}))
if ((left_seconds <= 0)); then shutdown -h now; exit 1; fi
(sleep "$left_seconds"; shutdown -h now) >/var/log/covex-curve-v1-compile-watchdog.log 2>&1 &
exec > /var/log/covex-curve-v1-compile.log 2>&1

token="$(curl -fsS --max-time 5 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)"
instance_id="$(curl -fsS --max-time 5 -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-id)"
[[ "$instance_id" =~ ^i-[a-f0-9]+$ ]]
out="/var/tmp/covex-curve-v1-compile-$run_id-$instance_id"
prefix="$root/$instance_id"
mkdir -p "$out" /data/trnrt/nki /data/trnrt/work
printf 'RUNNING\n' > "$out/STATUS"

sync_results() {
  local failures=0
  for f in STATUS CONTAINER_RCS CACHE_READY.json; do
    if [[ -f "$out/$f" ]]; then
      timeout 30 aws s3 cp "$out/$f" "$prefix/$f" --only-show-errors || failures=$((failures+1))
    fi
  done
  timeout 60 aws s3 cp /var/log/covex-curve-v1-compile.log "$prefix/run.log" --only-show-errors || failures=$((failures+1))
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
  sync_results || echo "FINAL LOG UPLOAD FAILED" >&2
  shutdown -h now
  exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM INT

stage="$(mktemp -d /var/tmp/curvev1comp.XXXXXXXX)"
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

cd covex-trnrt
trnrt_ver="$(python3 -c 'import re; t=open("trnrt/__init__.py").read(); print(re.search("__version__\\s*=\\s*\"([^\"]+)\"", t).group(1))')"
echo "=== Building TrnRT image version=${trnrt_ver} rev=@@TRNRT_HEAD@@ ==="
docker build -f docker/Dockerfile \
  --build-arg TRNRT_VERSION="$trnrt_ver" \
  --build-arg TRNRT_REVISION="@@TRNRT_HEAD@@" \
  -t trnrt:curve-v1 .

cat <<'BUILD_EOF' > "$out/build_throughput_cache.sh"
#!/bin/bash
set -euo pipefail
OUT=/data/trnrt
MODEL=@@HF_MODEL@@
REV=@@HF_REVISION@@
mkdir -p "$OUT/nki" "$OUT/work"
trnrt_run() {
  local extra=()
  if [[ -n "${HF_TOKEN:-}" ]]; then
    extra+=(-e HF_TOKEN="$HF_TOKEN")
  fi
  docker run --rm --ipc=host "${extra[@]}" \
    -v "$OUT:$OUT" -v "$OUT/nki:/var/tmp/nki-intermediate-cache" \
    trnrt:curve-v1 "$@"
}

t0=$(date +%s)
echo "=== [1/5] compile shapes ==="
trnrt_run compile shapes "$MODEL" --revision "$REV" --out "$OUT"
echo "=== [2/5] compile decisions ==="
trnrt_run compile decisions --model "$MODEL" --revision "$REV" --out "$OUT"
echo "=== [3/5] compile capture (--preset throughput) ==="
trnrt_run compile capture --out "$OUT" -- --model "$OUT/shapes" --preset throughput
echo "=== [4/5] compile compile (--mem-per-compile-gb 30) ==="
trnrt_run compile compile --out "$OUT" --work-root "$OUT/work" --mem-per-compile-gb 30
echo "=== [5/5] compile strip ==="
trnrt_run compile strip --out "$OUT"
elapsed=$(( $(date +%s) - t0 ))
chown -R "$(id -u):$(id -g)" "$OUT"

neff_count="$(find "$OUT/cache" -name '*.neff' 2>/dev/null | wc -l | tr -d ' ')"
nki_count="$(find "$OUT/nki" -type f 2>/dev/null | wc -l | tr -d ' ')"
printf 'COMPILE_ELAPSED_S=%s\nNEFF_COUNT=%s\nNKI_COUNT=%s\n' "$elapsed" "$neff_count" "$nki_count"
BUILD_EOF
chmod +x "$out/build_throughput_cache.sh"

set +e
HF_TOKEN="$HF_TOKEN" bash "$out/build_throughput_cache.sh"
build_rc=$?
set -e

if ((build_rc == 0)); then
  echo "=== Uploading $prefix/cache/ and $prefix/nki/ and $prefix/shapes/ to S3 ==="
  aws s3 sync /data/trnrt/cache/ "$prefix/cache/" --only-show-errors
  aws s3 sync /data/trnrt/nki/ "$prefix/nki/" --only-show-errors
  aws s3 sync /data/trnrt/shapes/ "$prefix/shapes/" --only-show-errors
  python3 -c '
import json, pathlib
out = pathlib.Path("'"$out"'")
neffs = len(list(pathlib.Path("/data/trnrt/cache").rglob("*.neff")))
nkis = sum(1 for p in pathlib.Path("/data/trnrt/nki").rglob("*") if p.is_file())
(out / "CACHE_READY.json").write_text(json.dumps({
    "preset": "throughput",
    "hf_model": @@HF_MODEL@@,
    "hf_revision": @@HF_REVISION@@,
    "trnrt_commit": "@@TRNRT_HEAD@@",
    "s3_cache_prefix": "'"$prefix"'",
    "neff_count": neffs,
    "nki_file_count": nkis,
}, indent=2) + "\n")
'
  aws s3 cp "$out/CACHE_READY.json" "$prefix/CACHE_READY.json" --only-show-errors
fi

printf 'BUILD_RC=%s\nRUN_EXIT=%s\n' "$build_rc" "$build_rc" >> "$out/STATUS"
cat "$out/STATUS"
exit "$build_rc"
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def stage_bundle(*, out_dir: Path, run_id: str, repo_root: Path, hf_token_s3: str) -> dict:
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
        "ami_id": AMI_ID,
        "instance_types": list(INSTANCE_TYPES),
        "root_ebs_gb": ROOT_EBS_GB,
        "region": REGION,
        "max_spot_bid_usd_per_hour": MAX_SPOT_BID,
        "wall_limit_seconds": WALL_LIMIT_SECONDS,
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
        "RUN_ID": shlex.quote(run_id),
        "HF_TOKEN_S3": shlex.quote(hf_token_s3),
        "REGION": shlex.quote(REGION),
        "WALL_LIMIT": str(WALL_LIMIT_SECONDS),
        "SOURCE_S3_KEY": shlex.quote(s3_source_uri),
        "SOURCE_SHA": source_sha,
        "TRNRT_HEAD": trnrt_head,
        "HF_MODEL": json.dumps(HF_MODEL),
        "HF_REVISION": json.dumps(HF_REVISION),
    }
    user_data = USER_DATA_TEMPLATE
    for k, v in subs.items():
        user_data = user_data.replace(f"@@{k}@@", v)
    assert "@@" not in user_data
    assert len(user_data.encode("utf-8")) < 16384

    user_data_path = out_dir / "user_data.sh"
    user_data_path.write_text(user_data)
    subprocess.run(["bash", "-n", str(user_data_path)], check=True)
    build_script = user_data.split("cat <<'BUILD_EOF' > \"$out/build_throughput_cache.sh\"\n", 1)[1].split(
        "\nBUILD_EOF\n", 1
    )[0]
    build_path = out_dir / "build_throughput_cache.sh"
    build_path.write_text(build_script)
    subprocess.run(["bash", "-n", str(build_path)], check=True)

    manifest["source_sha256"] = source_sha
    manifest["source_s3_key"] = s3_key
    manifest["user_data_sha256"] = hashlib.sha256(user_data.encode("utf-8")).hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"manifest": manifest, "source_path": str(out_dir / source_name), "user_data_path": str(user_data_path)}


def launch_aws(staged: dict, out_dir: Path) -> dict:
    """Launch ONE high-RAM x86 CPU Spot instance after confirming zero active instances in us-east-2."""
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
        client_token = f"covex-cv1comp-{manifest['user_data_sha256'][:16]}-{az}"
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
                        "Ebs": {
                            "VolumeSize": ROOT_EBS_GB,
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
                        "MaxPrice": MAX_SPOT_BID,
                        "SpotInstanceType": "one-time",
                        "InstanceInterruptionBehavior": "terminate",
                    },
                },
                InstanceInitiatedShutdownBehavior="terminate",
                ClientToken=client_token,
                TagSpecifications=tag_specifications(f"covex-curve-v1-compile-{manifest['run_id']}"),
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
            if exc.response.get("Error", {}).get("Code", "") in (
                "InsufficientInstanceCapacity",
                "MaxSpotInstanceCountExceeded",
            ):
                continue
            raise
    raise RuntimeError(f"All Spot candidates rejected RunInstances: {last_err}")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--go", action="store_true")
    parser.add_argument("--hf-token-s3", default="", help="Optional S3 URI of plain-text HF_TOKEN for Hub range reads")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (repo_root / "reports" / f"curve-v1-compile-{args.run_id}")
    staged = stage_bundle(out_dir=out_dir, run_id=args.run_id, repo_root=repo_root, hf_token_s3=args.hf_token_s3)
    print(
        json.dumps({"dry_run": bool(args.dry_run), "out_dir": str(out_dir), "manifest": staged["manifest"]}, indent=2),
        flush=True,
    )
    if args.go:
        launch_aws(staged, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
