#!/usr/bin/env python3
"""Accuracy metrics of the device loop against the bf16-checkpoint reference (host side, torch CPU).

usage: loop_eval_ana.py ANA.json
  ANA.json: {"model": dir with model.safetensors.index.json (lm_head / final norm),
             "ref": dir with bf16/ and fp8/ (tools/loop_ref16.py output: <name>__<label>.npy, final-normed hidden [64, H]),
             "dev": [ {"label": "C", "rows": [names], "y": path to y.npy [B, 64, H] (raw last-layer outputs of the device),
                       "tokens": the 64 tokens each row targets (list per row)} ],
             "out": result json}
For every (prompt, label) the 64 positions j predict token tokens[j]. Models: ref16 = bf16 weights fp32 compute, ref8 = the same
with the engine's fp8 weight quantisation, dev = device hidden state -> final rms norm -> bf16 lm_head in fp32 on the host.
Reported per prompt and pooled over all steps:
  floor  = ref8 vs ref16   (weight quantisation only)
  total  = dev  vs ref16   (weights + everything our kernels do)
  ours   = dev  vs ref8    (same weights: our kernels / activations / KV)
metrics: logits rel-L2 |a - b| / |b|, top-1 agreement, KL(b || a) (nats), NLL of the target tokens (perplexity)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loop_ref16 import Ckpt, rms  # noqa: E402


def lsm(x):
    return x - torch.logsumexp(x, -1, keepdim=True)


def main(ana):
    ck = Ckpt(ana["model"])
    head = ck.get("lm_head.weight")                         # [V, H] f32
    normf = ck.get("model.norm.weight")
    ref = Path(ana["ref"])
    res = {}
    pool = {}
    for dv in ana["dev"]:
        Y = torch.from_numpy(np.load(dv["y"]))
        lab = dv["label"]
        for b, nm in enumerate(dv["rows"]):
            nv = int(dv["valid"][b]) if dv.get("valid") else 64          # steps with a real target (an engine stream may end early on EOS)
            tok = torch.as_tensor(dv["tokens"][b][:64])
            hid = {"ref16": torch.from_numpy(np.load(ref / "bf16" / f"{nm}__{lab}.npy")),
                   "ref8": torch.from_numpy(np.load(ref / "fp8" / f"{nm}__{lab}.npy")),
                   "dev": rms(Y[b], normf)}
            emu = ref / "fp8+aq+kv+pb" / f"{nm}__{lab}.npy"
            if emu.exists():                                  # emulation of the by-design approximations (loop_ref16 fp8+aq+kv+pb)
                hid["emu"] = torch.from_numpy(np.load(emu))
            hid = {k: h[:nv] for k, h in hid.items()}
            tok = tok[:nv]
            lg = {k: h @ head.T for k, h in hid.items()}
            lp = {k: lsm(v) for k, v in lg.items()}
            r = {}
            for k in lg:
                r[f"ppl_{k}"] = float(torch.exp(-lp[k][torch.arange(nv), tok].mean()))
                r[f"nll_{k}_steps"] = [float(x) for x in -lp[k][torch.arange(nv), tok]]
            pairs = [("floor", "ref8", "ref16"), ("total", "dev", "ref16"), ("ours", "dev", "ref8")]
            if "emu" in hid:
                pairs += [("design", "emu", "ref8"), ("emu_total", "emu", "ref16"), ("resid", "dev", "emu")]
            for tag, a, bq in pairs:
                rel = ((lg[a] - lg[bq]).norm(dim=1) / lg[bq].norm(dim=1))
                kl = (lp[bq].exp() * (lp[bq] - lp[a])).sum(1)
                agree = (lg[a].argmax(1) == lg[bq].argmax(1))
                r[f"{tag}_rel"] = [float(x) for x in rel]
                r[f"{tag}_kl"] = [float(x) for x in kl]
                r[f"{tag}_top1"] = [bool(x) for x in agree]
                hrel = ((hid[a] - hid[bq]).norm(dim=1) / hid[bq].norm(dim=1))
                r[f"{tag}_hrel"] = [float(x) for x in hrel]
            # greedy: first position where the model's argmax differs from the target token (target = the sequence that
            # was generated: for label D / E = the device / engine free run) -> exact-match prefix against each model
            for k in lg:
                am = lg[k].argmax(1)
                mism = (am != tok).nonzero()
                r[f"prefix_{k}"] = int(mism[0]) if len(mism) else nv
            # gap of ref16 at the steps where dev and ref16 disagree on top-1
            g16 = lg["ref16"].topk(2, dim=1).values
            r["ref16_gap"] = [float(x) for x in (g16[:, 0] - g16[:, 1])]
            tg = dv.get("tag", "dev")
            res[f"{tg}:{nm}__{lab}"] = r
            pool.setdefault(f"{tg}:{lab}", []).append(r)
            print(dv.get("tag", "dev"), nm, lab, "ppl ref16 %.3f ref8 %.3f dev %.3f | rel floor %.3f total %.3f ours %.3f | top1 floor %.3f total %.3f" % (
                r["ppl_ref16"], r["ppl_ref8"], r["ppl_dev"], np.mean(r["floor_rel"]), np.mean(r["total_rel"]), np.mean(r["ours_rel"]),
                np.mean(r["floor_top1"]), np.mean(r["total_top1"])), flush=True)
    summ = {}
    for lab, rs in pool.items():
        s = {"n_prompts": len(rs)}
        for tag in [t for t in ("floor", "total", "ours", "design", "emu_total", "resid") if f"{t}_rel" in rs[0]]:
            rel = np.concatenate([x[f"{tag}_rel"] for x in rs])
            kl = np.concatenate([x[f"{tag}_kl"] for x in rs])
            hr = np.concatenate([x[f"{tag}_hrel"] for x in rs])
            t1 = np.concatenate([x[f"{tag}_top1"] for x in rs])
            first = np.array([x[f"{tag}_rel"][0] for x in rs])
            s[tag] = dict(rel_mean=float(rel.mean()), rel_p50=float(np.percentile(rel, 50)), rel_p95=float(np.percentile(rel, 95)),
                          rel_max=float(rel.max()), hid_rel_mean=float(hr.mean()), kl_mean=float(kl.mean()), kl_p95=float(np.percentile(kl, 95)),
                          top1=float(t1.mean()), rel_step0_mean=float(first.mean()))
        for k in [k for k in ("ref16", "ref8", "emu", "dev") if f"ppl_{k}" in rs[0]]:
            s[f"nll_{k}"] = float(np.mean(np.concatenate([x[f"nll_{k}_steps"] for x in rs])))
            s[f"ppl_{k}_geo"] = float(np.exp(s[f"nll_{k}"]))
            s[f"prefix_{k}_mean"] = float(np.mean([x[f"prefix_{k}"] for x in rs]))
        summ[lab] = s
    json.dump({"per": res, "summary": summ}, open(ana["out"], "w"))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()))
