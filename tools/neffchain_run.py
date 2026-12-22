#!/usr/bin/env python3
"""Run a neffchain plan directory on the trn1 box (device-resident chain).

    python3 tools/neffchain_run.py PLANDIR OUTDIR [--timeout S]

PLANDIR holds plan.txt + the NEFFs + init files it references (see
tools/neurond/neffchain.cpp for the plan format). An optional PLANDIR/pre.sh
runs on the box first (cwd = the plan dir; e.g. an offline neuronx-cc
reference compile); an optional PLANDIR/post.sh runs after the chain with the
output dir as $1 (e.g. box-side checks against data that never leaves the box). Transport:
  local  -> s3://<bucket>/nd_direct/<id>.tgz        (local aws cli)
  box    <- aws s3 cp (box role GET), builds neffchain from the shipped
            source if missing/stale, runs, tars OUTDIR
  box    -> presigned PUT (box role has no PutObject; client presigns)
  local  <- s3 cp, untar into OUTDIR
Control via SSM send-command (instance NEURON_INSTANCE, default the
neuron-trn1-glm box). Prints the box stdout (timing lines).
"""
import base64
import json
import os
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path

BUCKET = "912935854432-neuron-build"
PREFIX = "nd_direct"
INST = os.environ.get("NEURON_INSTANCE", "i-0adbefb8af607c610")
REG = os.environ.get("AWS_REGION", "us-east-1")
AWS = "/snap/bin/aws" if Path("/snap/bin/aws").exists() else "aws"
VENV_PY = "/tmp/opencode/venv/bin/python"
SRC = Path(__file__).resolve().parent / "neurond" / "neffchain.cpp"
BOXDIR = os.environ.get("NEFFCHAIN_BOXDIR", "/home/ubuntu/work/nd_direct")      # per-agent dir: own neffchain build
# device runs of several agents share the box: every device command takes this lock (released between runs)
LOCK = os.environ.get("NEFFCHAIN_LOCK", "flock -w 7200 /home/ubuntu/work/DEVICE.lock")


def presign_put(key: str) -> str:
    code = ("import boto3;print(boto3.client('s3',region_name='us-east-1')"
            f".generate_presigned_url('put_object',Params={{'Bucket':'{BUCKET}',"
            f"'Key':'{key}'}},ExpiresIn=7200))")
    return subprocess.check_output([VENV_PY, "-c", code], text=True).strip()


def ssm(script: str, timeout: int) -> tuple[str, str, str]:
    b64 = base64.b64encode(script.encode()).decode()
    params = json.dumps({"commands": [f"echo {b64} | base64 -d | bash"],
                         "executionTimeout": [str(timeout)]})
    cid = subprocess.check_output(
        [AWS, "ssm", "send-command", "--region", REG, "--instance-ids", INST,
         "--document-name", "AWS-RunShellScript", "--parameters", params,
         "--timeout-seconds", "60", "--query", "Command.CommandId", "--output", "text"],
        text=True).strip()
    t0 = time.time()
    while True:
        time.sleep(3)
        r = subprocess.run(
            [AWS, "ssm", "get-command-invocation", "--region", REG, "--command-id", cid,
             "--instance-id", INST, "--output", "json"], capture_output=True, text=True)
        if r.returncode == 0:
            j = json.loads(r.stdout)
            if j["Status"] in ("Success", "Failed", "Cancelled", "TimedOut"):
                return j["Status"], j["StandardOutputContent"], j["StandardErrorContent"]
        if time.time() - t0 > timeout + 120:
            return "LocalTimeout", "", ""


def run(plandir: Path, outdir: Path, timeout: int = 900, pre_timeout: int | None = None) -> str:
    """timeout: the neffchain device run (and post.sh); pre_timeout: pre.sh (default = timeout)."""
    pre_timeout = pre_timeout or timeout
    plandir, outdir = Path(plandir), Path(outdir)
    rid = time.strftime("%H%M%S") + "_" + uuid.uuid4().hex[:6]
    tgz = outdir.parent / f".{outdir.name}_{rid}.tgz"
    outdir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(plandir, arcname="plan")
        tf.add(SRC, arcname="neffchain.cpp")
    subprocess.run([AWS, "s3", "cp", "--quiet", str(tgz), f"s3://{BUCKET}/{PREFIX}/{rid}.tgz"],
                   check=True)
    tgz.unlink()
    url = presign_put(f"{PREFIX}/{rid}.out.tgz")
    url_b64 = base64.b64encode(url.encode()).decode()
    script = f"""#!/bin/bash
set -u
unset NEURON_LOGICAL_NC_CONFIG
export PATH=$PATH:/usr/local/bin
mkdir -p {BOXDIR}/runs
cd {BOXDIR}/runs
R={rid}
mkdir -p $R && cd $R
ok=0
for t in 1 2 3 4 5; do
  aws s3 cp --quiet s3://{BUCKET}/{PREFIX}/$R.tgz in.tgz && tar xzf in.tgz && ok=1 && break
  sleep 2
done
[ $ok = 1 ] || {{ echo "FETCH FAIL"; exit 1; }}
if [ ! -x {BOXDIR}/neffchain ] || ! cmp -s neffchain.cpp {BOXDIR}/neffchain.cpp; then
  cp neffchain.cpp {BOXDIR}/neffchain.cpp
  g++ -std=c++20 -O2 -I/opt/aws/neuron/include -o {BOXDIR}/neffchain {BOXDIR}/neffchain.cpp \\
      -L/opt/aws/neuron/lib -lnrt -pthread -Wl,-rpath,/opt/aws/neuron/lib 2>&1 | tail -5
fi
mkdir -p out
if [ -f plan/pre.sh ]; then (cd plan && timeout {pre_timeout} bash pre.sh) > out/pre.log 2>&1; echo "pre rc=$?"; tail -5 out/pre.log; fi
NEFFCHAIN_VERBOSE=1 {LOCK} timeout {timeout} {BOXDIR}/neffchain plan/plan.txt out > stdout.txt 2> stderr.txt
echo "rc=$?"
cp stdout.txt stderr.txt out/ 2>/dev/null
if [ -f plan/post.sh ]; then (cd plan && LOCK="{LOCK}" timeout {timeout} bash post.sh ../out) > out/post.log 2>&1; echo "post rc=$?"; tail -40 out/post.log; fi
tar czf out.tgz out
U=$(echo {url_b64} | base64 -d)
curl -sS -X PUT -T out.tgz "$U" >/dev/null && echo PUT_OK
tail -c 6000 stdout.txt; tail -c 3000 stderr.txt
"""
    status, so, se = ssm(script, timeout + pre_timeout + 120)
    print(f"[ssm {status}]")
    print(so[-8000:])
    if se.strip():
        print("[stderr]", se[-3000:])
    res = outdir.parent / f".{outdir.name}_{rid}.out.tgz"
    for _ in range(10):
        r = subprocess.run([AWS, "s3", "cp", "--quiet", f"s3://{BUCKET}/{PREFIX}/{rid}.out.tgz",
                            str(res)])
        if r.returncode == 0:
            break
        time.sleep(3)
    else:
        raise RuntimeError("result fetch failed")
    with tarfile.open(res) as tf:
        for m in tf.getmembers():
            if m.isfile():
                m.name = Path(m.name).name
                tf.extract(m, outdir, filter="data")
    res.unlink()
    return so


if __name__ == "__main__":
    a = sys.argv[1:]
    to = 900
    if "--timeout" in a:
        i = a.index("--timeout")
        to = int(a[i + 1])
        del a[i:i + 2]
    run(Path(a[0]), Path(a[1]), to)
