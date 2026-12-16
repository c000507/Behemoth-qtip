#!/bin/bash
# HIP frontend Phase 3 device test driver: split-K merge.
#
# Full chain: parse projection.hip -> split-K plan (K cut on split_width=512)
# -> per-partition emit_matmul_synth (class A) -> trn1 (neurond/neuronctl) ->
# sum partials host-side -> numpy compare. Shape M=64 K=1024 N=128 -> 2
# partitions of 512 (device-proven buckets 64_512_128).
#
# The merge (sum of partials) is done host-side: a device-side multi-input add
# needs a DVE ADD op that is not yet decoded (docs/hip-frontend-design.md risk
# #4). Partials are device-produced; the sum verifies the split-K contract.
#
# Prereqs (same as hip_frontend_device.sh):
#   - trn1 box running, neurond up: bash /home/ubuntu/work/neurond/start.sh
#   - /tmp/opencode/venv with boto3 (neuronctl presign)
#   - /tmp/opencode/neuronctl built
#
# Usage: bash tools/hip_frontend_splitk_device.sh [outdir]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/tmp/hip_splitk_e2e}"
DEV="${OUT}_dev"

# local test emits partitions + y_ref (also runs Phase 1+2 local tests)
python3 "$REPO/tools/hip_frontend_test.py" "$OUT"

# run each partition through neuronctl
python3 - "$OUT" "$DEV" <<'PYEOF'
import json, subprocess, sys
from pathlib import Path
out, dev = Path(sys.argv[1]), Path(sys.argv[2])
dev.mkdir(parents=True, exist_ok=True)
m = json.load(open(out / "splitk" / "manifest.json"))
for i, part in enumerate(m["part_files"]):
    d = dev / f"part{i:02d}"
    r = subprocess.run(["/tmp/opencode/neuronctl", "run", part["neff"],
                        part["in0"], part["in1"], "--iters", "1",
                        "--out", str(d), "--timeout", "200"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[part{i}] FAILED: {(r.stdout or r.stderr).strip()[-300:]}")
        sys.exit(f"neuronctl failed on partition {i}")
    st = json.load(open(d / "status.json"))
    assert st["status"] == "ok", f"partition {i} status: {st}"
    print(f"[part{i}] M={part['M']} K={part['K']} N={part['N']} "
          f"status=ok latency={st['latency_avg_us']}us")
PYEOF

# sum partials + compare vs numpy
python3 - "$OUT" "$DEV" <<'PYEOF'
import json, sys
from pathlib import Path
import numpy as np
out, dev = Path(sys.argv[1]), Path(sys.argv[2])
m = json.load(open(out / "splitk" / "manifest.json"))
y_ref = np.load(out / "splitk" / "y_ref.npy").ravel()
total = np.zeros_like(y_ref)
for i, part in enumerate(m["part_files"]):
    st = json.load(open(dev / f"part{i:02d}" / "status.json"))
    assert st["status"] == "ok", f"partition {i} status: {st}"
    total += np.fromfile(dev / f"part{i:02d}" / "out0", dtype=np.float32)
d = np.abs(total - y_ref)
tgt = m["maxdiff_target"]
print(f"device split-K: {m['parts']} parts widths={m['widths']} "
      f"maxdiff {d.max():.3e} (target < {tgt})  mean|y| {np.abs(y_ref).mean():.3f}")
ok = d.max() < tgt
print("DEVICE SPLIT-K TEST PASS" if ok else "DEVICE SPLIT-K TEST FAIL")
sys.exit(0 if ok else 1)
PYEOF