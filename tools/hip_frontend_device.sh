#!/bin/bash
# HIP frontend Phase 1+2 device test driver.
#
# Full chain: parse projection.hip -> Matmul IR -> host weight reconstruct ->
# emit_matmul_synth (class A, no cc/jax) -> trn1 (neurond/neuronctl) -> numpy
# compare. Shape M=64 K=384 N=128 (design doc 5, Phase 2 exit criterion).
#
# Prereqs:
#   - trn1 box running (i-0adbefb8af607c610), neurond up:
#       bash /home/ubuntu/work/neurond/start.sh   (via SSM)
#   - /tmp/opencode/venv with boto3 (neuronctl presign)
#   - /tmp/opencode/neuronctl built (g++ -std=c++20 -O2 tools/neurond/neuronctl.cpp)
#
# Usage: bash tools/hip_frontend_device.sh [outdir]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/tmp/hip_frontend_e2e}"
DEV="${OUT}_dev"

python3 "$REPO/tools/hip_frontend_test.py" "$OUT"

rm -rf "$DEV"
/tmp/opencode/neuronctl run "$OUT/proj.neff" "$OUT/in0" "$OUT/in1" \
    --iters 1 --out "$DEV" --timeout 200

python3 - "$OUT" "$DEV" <<'EOF'
import json, sys
import numpy as np
out, dev = sys.argv[1], sys.argv[2]
status = json.load(open(f"{dev}/status.json"))
assert status["status"] == "ok", f"device status: {status}"
y_dev = np.fromfile(f"{dev}/out0", dtype=np.float32)
y_ref = np.load(f"{out}/y_ref.npy").ravel()
d = np.abs(y_dev - y_ref)
target = json.load(open(f"{out}/manifest.json"))["maxdiff_target"]
print(f"device: status=ok latency={status['latency_avg_us']}us")
print(f"maxdiff {d.max():.3e} (target < {target})  mean|y| {np.abs(y_ref).mean():.3f}")
print("DEVICE TEST PASS" if d.max() < target else "DEVICE TEST FAIL")
sys.exit(0 if d.max() < target else 1)
EOF