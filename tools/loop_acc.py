#!/usr/bin/env python3
"""Box side: accuracy of serve runs (tools/loop_serve.py jobs named acc_<run>, teacher-forced, ylog) against the f32
teacher-forced reference over the same fp8 weights (tools/loop_ref.py, /home/ubuntu/work/loopdata/ref): logits rel-L2,
KL(ref || dev), top-1, and the sha256 of the hidden states.   loop_acc.py run1,run2,...   -> LOOP_OUT/acc_ana.json"""

import json, sys, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import loop_box as lb
runs = sys.argv[1].split(",")
P = ["wiki_a", "wiki_b", "code_py", "code_cpp"]
names = [p + "_E" for p in P] + [p + "_D" for p in P]
REF = Path("/home/ubuntu/work/loopdata/ref")
head = lb.Head(lm=True)
def lsm(x):
    x = x.astype(np.float64); m = x.max(-1, keepdims=True); return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))
res = {}
refs = {n: np.load(REF / f"{n}.npy")[:64] for n in names}
for r in runs:
    f = lb.OUT / f"acc_{r}" / "y.npy"
    if not f.exists():
        print("MISSING", r); continue
    Y = np.load(f)
    h = hashlib.sha256(Y.tobytes()).hexdigest()[:16]
    rels, top1, kls, nlls = [], [], [], []
    per = {}
    rj = json.loads((lb.OUT / f"acc_{r}" / "result.json").read_text())
    toks = rj["tokens"]
    rnames = rj.get("force") or names        # any B / row order: the row's teacher-forced continuation names its reference
    rowsha = {}
    for b, n in enumerate(rnames):
        rowsha.setdefault(n, []).append(hashlib.sha256(Y[b].tobytes()).hexdigest()[:12])
        lg = head.logits(Y[b]); ref = refs[n]
        rel = np.linalg.norm(lg - ref, axis=1) / np.linalg.norm(ref, axis=1)
        ls_d, ls_r = lsm(lg), lsm(ref)
        kl = (np.exp(ls_r) * (ls_r - ls_d)).sum(1)
        t1 = lg.argmax(1) == ref.argmax(1)
        rels += list(rel); kls += list(kl); top1 += list(t1)
        per[n] = dict(rel=float(rel.mean()), kl=float(kl.mean()), top1=float(t1.mean()))
    res[r] = dict(sha=h, rel_mean=float(np.mean(rels)), rel_p50=float(np.median(rels)), rel_p95=float(np.percentile(rels, 95)), rel_max=float(np.max(rels)),
                  kl_mean=float(np.mean(kls)), top1=float(np.mean(top1)), n=len(rels), per=per, dev_tokens_sha=hashlib.sha256(json.dumps(toks).encode()).hexdigest()[:16])
    res[r]["rowsha"] = rowsha
    print(f"ROWSHA {r:8s} " + " ".join(f"{n}:{'/'.join(sorted(set(v)))}x{len(v)}" for n, v in sorted(rowsha.items())), flush=True)
    print(f"ACC {r:8s} y sha {h}  logits rel-L2 vs f32 ref (same fp8 weights): mean {res[r]['rel_mean']:.4f} p50 {res[r]['rel_p50']:.4f} p95 {res[r]['rel_p95']:.4f} "
          f"max {res[r]['rel_max']:.3f}  KL {res[r]['kl_mean']:.5f}  top-1 {100 * res[r]['top1']:.1f} %  (n={len(rels)})", flush=True)
(lb.OUT / "acc_ana.json").write_text(json.dumps(res, indent=1))
