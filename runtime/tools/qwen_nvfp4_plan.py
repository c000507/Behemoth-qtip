#!/usr/bin/env python3
"""Build cumulative sweep plans from single-group sensitivity results.
usage: qwen_nvfp4_plan.py single.jsonl --out plan.json [--fracs 0.1,0.2,...] [--split cal] [--order kld_per_param|kld]"""
import argparse, json
P = {"q": 5120 * 12288, "k": 5120 * 1024, "v": 5120 * 1024, "o": 6144 * 5120, "qkv": 5120 * 10240, "z": 5120 * 6144,
     "out": 6144 * 5120, "gate": 5120 * 17408, "up": 5120 * 17408, "down": 5120 * 17408}
ap = argparse.ArgumentParser()
ap.add_argument("single"); ap.add_argument("--out", required=True)
ap.add_argument("--fracs", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
ap.add_argument("--split", default="cal"); ap.add_argument("--order", default="kld_per_param")
a = ap.parse_args()
rows = []
for l in open(a.single):
    j = json.loads(l)
    if not j["groups"] or len(j["groups"]) != 1: continue
    g = j["groups"][0]; k = j["sets"][a.split]["kld"]
    rows.append((g, k, P[g.split(".")[1]]))
rows.sort(key=lambda r: r[1] / r[2] if a.order == "kld_per_param" else r[1])
tot = sum(r[2] for r in rows); plan = []; acc = 0; sel = []; fi = 0
fr = [float(x) for x in a.fracs.split(",")]
for g, k, p in rows:
    sel.append(g); acc += p
    while fi < len(fr) and acc / tot >= fr[fi] - 1e-9:
        plan.append({"name": "path_%s_%02d" % (a.order, round(fr[fi] * 100)), "groups": list(sel)}); fi += 1
json.dump(plan, open(a.out, "w")); print(len(rows), "groups,", len(plan), "plan points; total quantisable params %.2fB" % (tot / 1e9))
