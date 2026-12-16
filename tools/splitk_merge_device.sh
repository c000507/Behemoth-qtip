#!/bin/bash
# Device-side split-K merge test driver (trn1, neurond/neuronctl mailbox).
#
# M=64 K=1024 N=128, split_width=512 -> 2 partitions of 512 (device-proven
# 64_512_128 buckets). Partials run on device; the merge is an op65 ADD
# chain ON DEVICE (S-1 ADDs, host-mediated ping-pong per memory 35 RMW
# contract: each ADD's output0 is a separate HBM variable fed back as the
# next input0). Final y compared vs numpy sum-of-partials (maxdiff < 1e-4)
# AND vs the host-side merge_partials() of the same device partials.
#
# Contrast: hip_frontend_splitk_device.sh sums partials host-side
# (merge_partials, maxdiff 9.775e-06). This driver keeps the merge on the
# device (splitk_merge_synth.py, op65 ADD 0x8004).
#
# Prereqs:
#   - trn1 box running (i-0adbefb8af607c610), neurond up:
#       bash /home/ubuntu/work/neurond/start.sh   (via SSM)
#   - /tmp/opencode/venv with boto3 (neuronctl presign)
#   - /tmp/opencode/neuronctl built
#
# Usage: bash tools/splitk_merge_device.sh [outdir]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/tmp/splitk_merge_e2e}"
DEV="${OUT}_dev"
rm -rf "$OUT" "$DEV"
mkdir -p "$OUT" "$DEV"

# ---- local: partitions + ADD chain + y_ref + manifest ----
python3 - "$OUT" "$REPO" <<'PYEOF'
import sys
from pathlib import Path
out, repo = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(Path(repo) / "tools"))
import splitk_merge_synth as sm

import os
M = int(os.environ.get("SPLITK_M", 64))
K = int(os.environ.get("SPLITK_K", 1024))
N = int(os.environ.get("SPLITK_N", 128))
codes, codebook, bs, ws, xq, xs = sm.synthetic_splitk_inputs(M, K, N)
m = sm.build_splitk_merge(M, K, N, codes, codebook, bs, ws, xq, xs,
                          outdir=out, name="splitk_merge")
print(f"[build] parts={m['parts']} widths={m['widths']} "
      f"adds={len(m['adds'])} n={m['n']}")
PYEOF

# ---- device: partitions + ADD chain (retry once after 30s on failure) ----
python3 - "$OUT" "$DEV" <<'PYEOF'
import json, subprocess, sys, time
from pathlib import Path
out, dev = Path(sys.argv[1]), Path(sys.argv[2])
m = json.load(open(out / "manifest.json"))

def run_neff(neff, inputs, tag):
    d = dev / tag
    for attempt in (1, 2):
        r = subprocess.run(["/tmp/opencode/neuronctl", "run", str(neff),
                            *[str(p) for p in inputs], "--iters", "1",
                            "--out", str(d), "--timeout", "200"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            st = json.load(open(d / "status.json"))
            if st["status"] == "ok":
                return st
        print(f"[{tag}] attempt {attempt} failed: "
              f"{(r.stdout or r.stderr).strip()[-300:]}")
        if attempt == 1:
            time.sleep(30)  # odd device failure -> retry once after 30s
    sys.exit(f"neuronctl failed on {tag}")

# partitions: each -> its own HBM output0 (separate variable per partial)
for i, part in enumerate(m["part_files"]):
    st = run_neff(part["neff"], [part["in0"], part["in1"]], f"part{i:02d}")
    print(f"[part{i}] M={part['M']} K={part['K']} N={part['N']} "
          f"status=ok latency={st['latency_avg_us']}us")

# ADD chain: acc = part00/out0; add_i(acc, part_i/out0) -> acc (ping-pong)
acc = dev / "part00" / "out0"
for i, add in enumerate(m["adds"]):
    st = run_neff(add, [acc, dev / f"part{i+1:02d}" / "out0"], f"add{i}")
    print(f"[add{i}] n={m['n']} status=ok latency={st['latency_avg_us']}us")
    acc = dev / f"add{i}" / "out0"
(dev / "y_dev").write_bytes(acc.read_bytes())
PYEOF

# ---- compare: device merge vs numpy y_ref + host-side merge ----
python3 - "$OUT" "$DEV" "$REPO" <<'PYEOF'
import json, sys
from pathlib import Path
out, dev, repo = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(repo / "tools"))
import numpy as np
import hip_frontend as hf
import splitk_merge_synth as sm

m = json.load(open(out / "manifest.json"))
y_ref = np.load(out / "y_ref.npy").ravel()
y_dev = np.fromfile(dev / "y_dev", dtype=np.float32)
assert y_dev.shape == y_ref.shape, f"{y_dev.shape} != {y_ref.shape}"
d = np.abs(y_dev - y_ref)
# host-side merge of the SAME device partials (consistency cross-check)
partials = [dev / f"part{i:02d}" / "out0" for i in range(m["parts"])]
y_host = hf.merge_partials(partials).ravel()
dh = np.abs(y_host - y_ref)
tgt = m["maxdiff_target"]
ok = d.max() < tgt
print(f"device split-K merge: {m['parts']} parts widths={m['widths']} "
      f"n={m['n']} adds={len(m['adds'])}")
print(f"  device ADD chain vs numpy y_ref : maxdiff {d.max():.3e} "
      f"(target < {tgt})  mean|y| {np.abs(y_ref).mean():.3f}")
print(f"  host merge_partials vs y_ref    : maxdiff {dh.max():.3e}")
print(f"  device vs host merge            : "
      f"maxdiff {np.abs(y_dev - y_host).max():.3e}")
print("DEVICE SPLIT-K MERGE TEST PASS" if ok else
      "DEVICE SPLIT-K MERGE TEST FAIL")
sys.exit(0 if ok else 1)
PYEOF