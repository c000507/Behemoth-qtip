#!/bin/bash
# HIP frontend device test driver (Phase 1+2 fold path + Phase 3 row-scale op).
#
# Full chain: parse projection.hip -> Matmul IR -> host weight reconstruct ->
# class-A emitters (no cc/jax) -> trn1 (neurond/neuronctl) -> numpy compare.
# Shape M=64 K=384 N=128 (design doc 5).
#   fold path:    emit_matmul_synth, xs pre-scaled into x (Phase 2)
#   op path:      emit_matmul_synth -> emit_elementwise y *= xs[row] (Phase 3,
#                 scale_output's row-scale epilogue as a device op)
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

# Phase 3: row-scale epilogue op chain (matmul -> elementwise y *= xs[row])
rm -rf "$DEV/op"
/tmp/opencode/neuronctl run "$OUT/op/mm/projop_mm.neff" "$OUT/op/mm/in0" "$OUT/op/mm/in1" \
    --iters 1 --out "$DEV/op/mm" --timeout 200
/tmp/opencode/neuronctl run "$OUT/op/ew/projop_ew.neff" "$DEV/op/mm/out0" "$OUT/op/ew/in1" \
    --iters 1 --out "$DEV/op/ew" --timeout 200

python3 - "$OUT/op" "$DEV/op" <<'EOF'
import json, sys
import numpy as np
out, dev = sys.argv[1], sys.argv[2]
for stage in ("mm", "ew"):
    status = json.load(open(f"{dev}/{stage}/status.json"))
    assert status["status"] == "ok", f"device status {stage}: {status}"
y_dev = np.fromfile(f"{dev}/ew/out0", dtype=np.float32)
y_ref = np.load(f"{out}/y_ref.npy").ravel()
d = np.abs(y_dev - y_ref)
target = json.load(open(f"{out}/manifest.json"))["maxdiff_target"]
print(f"op-chain device: mm+ew status=ok")
print(f"row-scale epilogue maxdiff {d.max():.3e} (target < {target})  "
      f"mean|y| {np.abs(y_ref).mean():.3f}")
print("ROW-SCALE EPILOGUE DEVICE TEST PASS" if d.max() < target
      else "ROW-SCALE EPILOGUE DEVICE TEST FAIL")
sys.exit(0 if d.max() < target else 1)
EOF