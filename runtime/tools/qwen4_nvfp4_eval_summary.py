#!/usr/bin/env python3
"""Token-weighted summary of qwen4_nvfp4_eval.py result files: per candidate overall and per prompt family."""
import json, sys, re, collections
rows = {}
for f in sys.argv[1:]:
    rows.update(json.load(open(f)))
cands = sorted({c for r in rows.values() for c in r["cands"]})
def agg(names, c):
    rs = [rows[n]["cands"][c] for n in names if c in rows[n]["cands"]]
    if not rs: return None
    N = sum(r["n"] for r in rs)
    w = lambda k, src=None: sum((r if src is None else r[src])[k] * r["n"] for r in rs) / N
    o = dict(prompts=len(rs), tokens=N, kl_mean=w("kl_mean"), kl_p50=sorted(r["kl_p50"] for r in rs)[len(rs) // 2], top1_agree=w("top1_agree"),
             nll_ref=w("nll_ref"), nll=w("nll"), top1_acc_ref=w("top1_acc_ref"), top1_acc=w("top1_acc"),
             res_rel_last=sum(r["res_rel"][-1] for r in rs) / len(rs), router_same=sum(sum(r["router_same"]) / len(r["router_same"]) for r in rs) / len(rs))
    if "mtp" in rs[0]:
        o.update(mtp_kl=w("kl_mean", "mtp"), mtp_agree=w("top1_agree", "mtp"), mtp_accept_ref=w("mtp_accept_ref"), mtp_accept=w("mtp_accept"))
    return o
fams = collections.defaultdict(list)
for n in rows: fams[re.sub(r"\d+\.i32$", "", n)].append(n)
groups = [("ALL", list(rows))] + sorted(fams.items())
for g, names in groups:
    print(f"== {g} ({len(names)} prompts)")
    for c in cands:
        o = agg(names, c)
        if o: print(f"  {c:6s} tok {o['tokens']:6d} KL {o['kl_mean']:.4f} (median-of-p50 {o['kl_p50']:.4f}) top1-agree {o['top1_agree']:.4f} NLL {o['nll_ref']:.4f}->{o['nll']:.4f} ({(o['nll']/o['nll_ref']-1)*100:+.2f}%) acc {o['top1_acc_ref']:.4f}->{o['top1_acc']:.4f} res_rel(L39) {o['res_rel_last']:.3f} router-set-same {o['router_same']:.3f}"
                     + (f" | MTP KL {o['mtp_kl']:.4f} agree {o['mtp_agree']:.4f} accept {o['mtp_accept_ref']:.4f}->{o['mtp_accept']:.4f}" if "mtp_kl" in o else ""))
if len(sys.argv) > 1:
    c = "nvfp4"
    L = len(next(iter(rows.values()))["cands"][next(iter(next(iter(rows.values()))["cands"]))]["res_rel"])
    for c in cands:
        rs = [r["cands"][c] for r in rows.values() if c in r["cands"]]
        print(f"res_rel by layer [{c}]:", " ".join("%.3f" % (sum(r["res_rel"][i] for r in rs) / len(rs)) for i in range(0, L, 3)), "(every 3rd layer)")
        print(f"router_same by layer [{c}]:", " ".join("%.2f" % (sum(r["router_same"][i] for r in rs) / len(rs)) for i in range(0, L, 3)))
