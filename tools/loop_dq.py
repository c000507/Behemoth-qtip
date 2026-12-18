#!/usr/bin/env python3
"""Prefill-row logits vs the f32 reference for a set of prefill result dirs (the PF_DQ bisect), box side.
usage: loop_dq.py REFDIR OUT.json NAME=PFDIR:PROMPT[,PROMPT...] ...
For each prompt: logits of the last prompt token from the saved `y_last` (final norm + lm_head on the host) against
REFDIR/<prompt>_<tag>.npy row 0 (the reference logits after the full prompt). Prints rel-L2, top-1 / top-5 agreement."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_prep as rp  # noqa: E402

normf = rp.bf16_rows(rp.safetensor("model.norm.weight"))
head = rp.safetensor("lm_head.weight")


def logits(y):
    h = rp.rms(np.asarray(y, np.float64)[None], normf)[0].astype(np.float32)
    o = np.empty(head.shape[0], np.float32)
    for i in range(0, head.shape[0], 8192):
        o[i:i + 8192] = rp.bf16_rows(head[i:i + 8192]) @ h
    return o


ref = Path(sys.argv[1])
res = {}
for spec in sys.argv[3:]:
    name, rest = spec.split("=")
    d, prompts = rest.split(":")
    for p in prompts.split(","):
        tag = p
        rf = ref / f"{tag}_D.npy"
        lr = np.load(rf, mmap_mode="r")[0].astype(np.float32)
        y = np.fromfile(Path(d) / tag / "y_last", np.float32)
        lg = logits(y)
        t, tr = np.argsort(-lg)[:5], np.argsort(-lr)[:5]
        r = dict(rel_l2=float(np.linalg.norm(lg - lr) / np.linalg.norm(lr)), top1_eq=bool(t[0] == tr[0]),
                 top5=len(set(t) & set(tr)), ref_gap=float(np.sort(lr)[-1] - np.sort(lr)[-2]))
        res[f"{name}/{tag}"] = r
        print(f"{name:10s} {tag:10s} logits rel-L2 {r['rel_l2']:.3e} top1 {'==' if r['top1_eq'] else '!='} top5 {r['top5']}/5 ref gap {r['ref_gap']:.3f}", flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
