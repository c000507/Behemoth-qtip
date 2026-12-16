#!/bin/bash
# residual_add device test driver: resadd_synth emitters -> trn1
# (neurond/neuronctl) -> numpy compare.
#
# Ops tested (all inside device-validated emitter domains, n>128):
#   residual_add        y = a + b          (op65 ADD 0x8004, single container)
#   residual_add_scaled y = a + b*scale[col] (ew MULT -> op65 ADD chain)
#
# RMW contract (memory 35): output0 is a separate HBM variable; the driver
# feeds mul out0 into add input1 (host-mediated ping-pong), never aliases.
#
# Prereqs:
#   - trn1 box running (i-0adbefb8af607c610), neurond up:
#       bash /home/ubuntu/work/neurond/start.sh   (via SSM)
#   - /tmp/opencode/venv with boto3 (neuronctl presign)
#   - /tmp/opencode/neuronctl built
#
# Usage: bash tools/resadd_device.sh [outdir]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/tmp/resadd_device}"

python3 "$REPO/tools/hip_frontend_test.py" "$OUT" >/dev/null
OPS="$OUT/ops"

run_op() {  # run_op <name> <neff> <inputs...>
    local name="$1"; shift
    local neff="$1"; shift
    rm -rf "$OPS/dev_$name"
    /tmp/opencode/neuronctl run "$neff" "$@" --iters 1 \
        --out "$OPS/dev_$name" --timeout 200 >/dev/null
}

# residual_add: y = a + b
run_op resadd "$OPS/resadd/resadd.neff" \
    "$OPS/resadd/input0" "$OPS/resadd/input1"

# residual_add_scaled chain: mul(b, s_tiled) -> t; add(a, t) -> y
run_op scmul "$OPS/resadd_scaled/mul/resadd_scaled_mul.neff" \
    "$OPS/resadd_scaled/input1.f32" "$OPS/resadd_scaled/s_tiled.f32"
run_op scadd "$OPS/resadd_scaled/add/resadd_scaled_add.neff" \
    "$OPS/resadd_scaled/input0.f32" "$OPS/dev_scmul/out0"

python3 - "$OPS" <<'EOF'
import json, sys
import numpy as np
ops = sys.argv[1]
target = json.load(open(f"{ops}/manifest.json"))["maxdiff_target"]
ok = True
# residual_add
status = json.load(open(f"{ops}/dev_resadd/status.json"))
assert status["status"] == "ok", f"resadd device status: {status}"
y_dev = np.fromfile(f"{ops}/dev_resadd/out0", dtype=np.float32)
y_ref = np.load(f"{ops}/resadd/y_ref.npy").ravel()
d = np.abs(y_dev - y_ref)
p = d.max() < target
ok &= p
print(f"resadd     status=ok latency={status['latency_avg_us']:.1f}us "
      f"maxdiff {d.max():.3e} (target < {target})  "
      f"mean|y| {np.abs(y_ref).mean():.3f}  {'PASS' if p else 'FAIL'}")
# residual_add_scaled chain
for stage in ("dev_scmul", "dev_scadd"):
    status = json.load(open(f"{ops}/{stage}/status.json"))
    assert status["status"] == "ok", f"{stage} device status: {status}"
status = json.load(open(f"{ops}/dev_scadd/status.json"))
y_dev = np.fromfile(f"{ops}/dev_scadd/out0", dtype=np.float32)
y_ref = np.load(f"{ops}/resadd_scaled/y_ref.npy").ravel()
d = np.abs(y_dev - y_ref)
p = d.max() < target
ok &= p
print(f"resadd_scaled status=ok latency={status['latency_avg_us']:.1f}us "
      f"maxdiff {d.max():.3e} (target < {target})  "
      f"mean|y| {np.abs(y_ref).mean():.3f}  {'PASS' if p else 'FAIL'}")
print("RESADD DEVICE TEST PASS" if ok else "RESADD DEVICE TEST FAIL")
sys.exit(0 if ok else 1)
EOF