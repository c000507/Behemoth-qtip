#!/bin/bash
# HIP frontend Phase 4 device test driver: ops.hip primitives -> class-A
# emitters -> trn1 (neurond/neuronctl) -> numpy compare.
#
# Ops tested (all inside device-validated emitter domains):
#   rmsnorm  (128,128) eps 1e-6  -> emit_rmsnorm
#   dequant  (128,128)            -> emit_dequant      (expect bit-exact)
#   softmax  (128,128)            -> emit_softmax
#   silu     n=1024               -> emit_silu         (ACT sigmoid LUT)
#
# Prereqs:
#   - trn1 box running (i-0adbefb8af607c610), neurond up:
#       bash /home/ubuntu/work/neurond/start.sh   (via SSM)
#   - /tmp/opencode/venv with boto3 (neuronctl presign)
#   - /tmp/opencode/neuronctl built
#
# Usage: bash tools/hip_frontend_ops_device.sh [outdir]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/tmp/hip_frontend_ops_e2e}"

python3 "$REPO/tools/hip_frontend_test.py" "$OUT" >/dev/null
OPS="$OUT/ops"

run_op() {  # run_op <name> <neff> <inputs...>
    local name="$1"; shift
    local neff="$1"; shift
    rm -rf "$OPS/dev_$name"
    timeout 200 /tmp/opencode/neuronctl run "$neff" "$@" --iters 1 \
        --out "$OPS/dev_$name" >/dev/null
}

run_op rms  "$OPS/rmsnorm/rms.neff"  "$OPS/rmsnorm/input0"
run_op deq  "$OPS/dequant/deq.neff"  "$OPS/dequant/input0" "$OPS/dequant/input1"
run_op smax "$OPS/softmax/smax.neff" "$OPS/softmax/input0"
run_op silu "$OPS/silu/silu.neff"    "$OPS/silu/input0" "$OPS/silu/input1"

python3 - "$OPS" <<'EOF'
import json, sys
import numpy as np
ops = sys.argv[1]
target = json.load(open(f"{ops}/manifest.json"))["maxdiff_target"]
pairs = [("rmsnorm", "dev_rms"), ("dequant", "dev_deq"), ("softmax", "dev_smax"),
         ("silu", "dev_silu")]
ok = True
for op, dev in pairs:
    status = json.load(open(f"{ops}/{dev}/status.json"))
    assert status["status"] == "ok", f"{op} device status: {status}"
    y_dev = np.fromfile(f"{ops}/{dev}/out0", dtype=np.float32)
    y_ref = np.load(f"{ops}/{op}/y_ref.npy").ravel()
    d = np.abs(y_dev - y_ref)
    passed = d.max() < target
    ok &= passed
    print(f"{op:9s} status=ok latency={status['latency_avg_us']:.1f}us "
          f"maxdiff {d.max():.3e} (target < {target})  "
          f"mean|y| {np.abs(y_ref).mean():.3f}  {'PASS' if passed else 'FAIL'}")
print("OPS DEVICE TEST PASS" if ok else "OPS DEVICE TEST FAIL")
sys.exit(0 if ok else 1)
EOF