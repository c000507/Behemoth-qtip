#!/usr/bin/env python3
"""Paired comparison of two QWEN_SPPL_DUMP runs (serving decode path, teacher forced, top-64 candidates only).
usage: cmp_sppl.py DIR_A DIR_B
Per prediction: NLL lower bound from top-64 (lse64 - target logit; target outside top-64 -> 64th logit),
top-1 agreement, KL(A||B) over A's top-64 renormalised (ids missing in B -> B's 64th logit).
CI: bootstrap over blocks of 100 consecutive steps of one sequence.
"""
import sys, os, glob, json
import numpy as np

REC = np.dtype([("b", "<i4"), ("t", "<i4"), ("tgt", "<i4"), ("top", [("id", "<i4"), ("lg", "<f4")], (64,))])
rng = np.random.default_rng(7)


def stats(r):
    lg = r["top"]["lg"].astype(np.float64)
    ids = r["top"]["id"]
    mx = lg[:, :1]
    lse = mx[:, 0] + np.log(np.exp(lg - mx).sum(1))
    hit = ids == r["tgt"][:, None]
    tl = np.where(hit.any(1), (lg * hit).sum(1), lg[:, -1])
    return lse - tl, hit.any(1), lse


def kl(a, b, lseA, lseB):
    pa = np.exp(a["top"]["lg"].astype(np.float64) - lseA[:, None])
    out = np.empty(len(a))
    for i in range(len(a)):
        m = dict(zip(b["top"]["id"][i].tolist(), b["top"]["lg"][i].tolist()))
        lo = float(b["top"]["lg"][i, -1])
        q = np.exp(np.array([m.get(t, lo) for t in a["top"]["id"][i].tolist()]) - lseB[i])
        out[i] = (pa[i] * (np.log(np.maximum(pa[i], 1e-30)) - np.log(np.maximum(q, 1e-30)))).sum()
    return np.maximum(out, 0)


def boot(x, groups, reps=2000):
    ug = np.unique(groups)
    s = np.array([x[groups == g].sum() for g in ug]); c = np.array([(groups == g).sum() for g in ug], float)
    idx = rng.integers(0, len(ug), size=(reps, len(ug)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    A, B = sys.argv[1], sys.argv[2]
    allr = []
    print(f"{'file':16s} {'n':>6s} {'pplA_lb':>8s} {'pplB_lb':>8s} {'dppl%':>7s} {'95%CI':>17s} {'missA':>6s} {'missB':>6s} {'top1':>6s} {'KL64':>7s}")
    pool = []
    for fa in sorted(glob.glob(os.path.join(A, "*.sp"))):
        fb = os.path.join(B, os.path.basename(fa))
        if not os.path.exists(fb):
            continue
        a, b = np.fromfile(fa, dtype=REC), np.fromfile(fb, dtype=REC)
        n = min(len(a), len(b)); a, b = a[:n], b[:n]
        assert (a["b"] == b["b"]).all() and (a["t"] == b["t"]).all() and (a["tgt"] == b["tgt"]).all()
        nA, hA, lA = stats(a); nB, hB, lB = stats(b)
        ag = a["top"]["id"][:, 0] == b["top"]["id"][:, 0]
        k = kl(a, b, lA, lB)
        g = a["b"].astype(np.int64) * 1000 + a["t"] // 100 + hash(fa) % 997 * 10**7
        pool.append((nA, nB, hA, hB, ag, k, g))
    for name, parts in [(os.path.basename(f)[:-3], [p]) for f, p in zip(sorted(glob.glob(os.path.join(A, "*.sp"))), pool)] + [("ALL", pool)]:
        nA, nB, hA, hB, ag, k, g = [np.concatenate([p[i] for p in parts]) for i in range(7)]
        d = nB - nA
        lo, hi = boot(d, g)
        r = dict(name=name, n=len(d), ppl_a=float(np.exp(nA.mean())), ppl_b=float(np.exp(nB.mean())),
                 dppl_pct=float((np.exp(d.mean()) - 1) * 100), dppl_pct_ci=[(np.exp(lo) - 1) * 100, (np.exp(hi) - 1) * 100],
                 miss_a=float(1 - hA.mean()), miss_b=float(1 - hB.mean()), top1=float(ag.mean()), top1_ci=boot(ag.astype(float), g),
                 kl=float(k.mean()), kl_ci=boot(k, g))
        allr.append(r)
        print(f"{name:16s} {r['n']:6d} {r['ppl_a']:8.4f} {r['ppl_b']:8.4f} {r['dppl_pct']:+7.2f} [{r['dppl_pct_ci'][0]:+6.2f},{r['dppl_pct_ci'][1]:+6.2f}] "
              f"{r['miss_a']:6.3f} {r['miss_b']:6.3f} {r['top1']:6.3f} {r['kl']:7.4f}")
    if "--json" in sys.argv:
        json.dump(allr, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)


if __name__ == "__main__":
    main()
