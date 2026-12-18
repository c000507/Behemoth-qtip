#!/usr/bin/env python3
"""Metrics of the loop validation (box side, numpy only): loop_ana.py ANA.json

ANA.json: {"prompts": [name], "ngen", "out": results dir, "ref": dir with <prompt>_D.npy / <prompt>_E.npy,
           "dev_free": {prompt: job dir (row 0 = the free-run)}, "dev_tf": {prompt: job dir (teacher forced on E)},
           "eng": {prompt: [64 engine tokens]}}
Definitions (all per prompt, 64 generated tokens, greedy):
  D = device free-run tokens, E = engine tokens, R(.) = the f32 reference (same fp8 weights) teacher-forced on a sequence.
  prefix(D,E)       exact-match prefix of the two free-running generations
  prefix(D,R)       first step j where argmax R_D[j] != D[j]  (= exact-match prefix against the reference's own free run)
  prefix(E,R)       the same for the engine
  tf top1 (dev|E)   device logits under teacher forcing on E: argmax == argmax R_E[j]  (and == E[j])
  logits rel-L2     |dev_j - ref_j| / |ref_j| averaged over j (same context)
  ppl               exp(mean NLL of the sequence under the logits of the named model)
"""
import json
import sys
from pathlib import Path

import numpy as np


def lse(x):
    m = x.max(-1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))[..., 0]


def nll(lg, toks):
    toks = np.asarray(toks)
    return float(np.mean(lse(lg.astype(np.float64)) - lg.astype(np.float64)[np.arange(len(toks)), toks]))


def prefix(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


def rel(a, b):
    return np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)


def main(ana):
    n = ana["ngen"]
    res = {}
    for p in ana["prompts"]:
        r = {}
        E = ana["eng"][p][:n]
        jf = json.loads((Path(ana["dev_free"][p]) / "result.json").read_text())
        D = jf["tokens"][0][:n]
        lgD = np.load(Path(ana["dev_free"][p]) / "logits0.npy")[:n]
        refD = np.load(Path(ana["ref"]) / f"{p}_D.npy")[:n]
        refE = np.load(Path(ana["ref"]) / f"{p}_E.npy")[:n]
        r["prefix_D_E"] = prefix(D, E)
        r["prefix_D_R"] = prefix(D, [int(x) for x in refD.argmax(1)])
        r["prefix_E_R"] = prefix(E, [int(x) for x in refE.argmax(1)])
        r["same_tokens_D_E"] = int(sum(int(a == b) for a, b in zip(D, E)))
        # device vs reference on the device's own context (free-run)
        r["free_top1_dev_vs_ref"] = float(np.mean(lgD.argmax(1) == refD.argmax(1)))
        r["free_logits_rel_l2_mean"] = float(rel(lgD, refD).mean())
        r["free_logits_rel_l2_max"] = float(rel(lgD, refD).max())
        r["ppl_D_under_dev"] = float(np.exp(nll(lgD, D)))
        r["ppl_D_under_ref"] = float(np.exp(nll(refD, D)))
        if p in ana["dev_tf"]:
            lgE = np.load(Path(ana["dev_tf"][p]) / "logits0.npy")[:n]
            r["tf_top1_dev_vs_E"] = float(np.mean(lgE.argmax(1) == np.asarray(E)))
            r["tf_top1_dev_vs_refE"] = float(np.mean(lgE.argmax(1) == refE.argmax(1)))
            r["tf_top1_ref_vs_E"] = float(np.mean(refE.argmax(1) == np.asarray(E)))
            r["tf_logits_rel_l2_mean"] = float(rel(lgE, refE).mean())
            r["tf_logits_rel_l2_max"] = float(rel(lgE, refE).max())
            r["tf_logits_rel_l2_first"] = float(rel(lgE, refE)[0])
            r["ppl_E_under_dev"] = float(np.exp(nll(lgE, E)))
            r["ppl_E_under_ref"] = float(np.exp(nll(refE, E)))
            # margin of the reference at the steps where device and reference disagree
            dis = np.nonzero(lgE.argmax(1) != refE.argmax(1))[0]
            gaps = []
            for j in dis:
                t = np.sort(refE[j])[::-1]
                gaps.append(float(t[0] - t[1]))
            r["tf_disagree_steps"] = [int(x) for x in dis]
            r["tf_disagree_ref_gap"] = gaps
        res[p] = r
    Path(ana["out"]).write_text(json.dumps(res, indent=1))
    keys = sorted({k for r in res.values() for k in r if not k.startswith("tf_disagree")})
    print("metric".ljust(28) + "".join(p.rjust(11) for p in ana["prompts"]))
    for k in keys:
        print(k.ljust(28) + "".join((f"{res[p][k]:.4g}" if k in res[p] else "-").rjust(11) for p in ana["prompts"]))
    for p in ana["prompts"]:
        print(p, "disagree steps", res[p].get("tf_disagree_steps"), "ref gaps", [round(g, 3) for g in res[p].get("tf_disagree_ref_gap", [])])


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()))
