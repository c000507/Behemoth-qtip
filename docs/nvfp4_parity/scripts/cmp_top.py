#!/usr/bin/env python3
"""Paired comparison of two QWEN_DUMP_TOP runs (prefill path, full-vocab lse + top-64 per position).
usage: cmp_top.py DIR_A DIR_B [--json out.json]
A = reference (FP8), B = candidate (NVFP4). Per file and pooled:
  NLL_A, NLL_B (nats/token), ppl, paired dNLL = B - A with block-bootstrap 95% CI (blocks of 256 positions),
  top-1 agreement, KLD(A||B) approx from top-64 (+ tail bucket), top-1 of A in B's top-5.
"""
import sys, os, glob, json
import numpy as np

REC = np.dtype([("lse", "<f4"), ("tl", "<f4"), ("top", [("id", "<i4"), ("lg", "<f4")], (64,))])
BLOCK = 256
rng = np.random.default_rng(12345)


def load(p):
    return np.fromfile(p, dtype=REC)


def per_pos(a, b):
    nA = (a["lse"] - a["tl"]).astype(np.float64)
    nB = (b["lse"] - b["tl"]).astype(np.float64)
    idA, lgA = a["top"]["id"], a["top"]["lg"].astype(np.float64)
    idB, lgB = b["top"]["id"], b["top"]["lg"].astype(np.float64)
    agree = idA[:, 0] == idB[:, 0]
    top5 = (idB[:, :5] == idA[:, :1]).any(1)
    # KL(A||B) over A's top-64 + one tail bucket. q for ids missing from B's top-64: B's 64th logit (upper bound on q)
    pA = np.exp(lgA - a["lse"][:, None])
    n = len(a)
    qB = np.empty_like(pA)
    for i in range(n):
        m = dict(zip(idB[i].tolist(), lgB[i].tolist()))
        lo = lgB[i, -1]
        qB[i] = [m.get(t, lo) for t in idA[i].tolist()]
    qB = np.exp(qB - b["lse"][:, None])
    qB = np.minimum(qB, 1.0)
    sA, sB = pA.sum(1), qB.sum(1)
    tA, tB = np.clip(1 - sA, 1e-12, 1), np.clip(1 - sB, 1e-12, 1)
    kl = (pA * (np.log(np.maximum(pA, 1e-30)) - np.log(np.maximum(qB, 1e-30)))).sum(1) + tA * (np.log(tA) - np.log(tB))
    return nA, nB, agree, top5, np.maximum(kl, 0)


def boot_ci(x, reps=2000):
    n = len(x)
    nb = max(1, n // BLOCK)
    blocks = np.array([x[i * BLOCK:(i + 1) * BLOCK].mean() for i in range(nb)])
    w = np.array([len(x[i * BLOCK:(i + 1) * BLOCK]) for i in range(nb)], dtype=float)
    idx = rng.integers(0, nb, size=(reps, nb))
    m = (blocks[idx] * w[idx]).sum(1) / w[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(name, nA, nB, ag, t5, kl):
    d = nB - nA
    lo, hi = boot_ci(d)
    klo, khi = boot_ci(kl)
    alo, ahi = boot_ci(ag.astype(float))
    return dict(name=name, n=int(len(d)), nll_a=float(nA.mean()), nll_b=float(nB.mean()),
                ppl_a=float(np.exp(nA.mean())), ppl_b=float(np.exp(nB.mean())),
                dnll=float(d.mean()), dnll_ci=[lo, hi], dppl_pct=float((np.exp(d.mean()) - 1) * 100),
                dppl_pct_ci=[(np.exp(lo) - 1) * 100, (np.exp(hi) - 1) * 100],
                top1=float(ag.mean()), top1_ci=[alo, ahi], top1_in_top5=float(t5.mean()),
                kl_mean=float(kl.mean()), kl_ci=[klo, khi], kl_p99=float(np.percentile(kl, 99)),
                kl_median=float(np.median(kl)))


def main():
    A, B = sys.argv[1], sys.argv[2]
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    rows, pool = [], [[], [], [], [], []]
    for fa in sorted(glob.glob(os.path.join(A, "*.top"))):
        fb = os.path.join(B, os.path.basename(fa))
        if not os.path.exists(fb):
            continue
        a, b = load(fa), load(fb)
        n = min(len(a), len(b))
        if n < 16:
            continue
        r = per_pos(a[:n], b[:n])
        for k in range(5):
            pool[k].append(r[k])
        rows.append(summarize(os.path.basename(fa)[:-4], *r))
    allr = summarize("ALL", *[np.concatenate(p) for p in pool])
    # file-level paired test across files (each file one unit)
    dd = np.array([r["dnll"] for r in rows])
    print(f"{'file':16s} {'n':>6s} {'pplA':>8s} {'pplB':>8s} {'dppl%':>7s} {'95%CI':>17s} {'top1':>6s} {'KL':>7s} {'KLp99':>6s}")
    for r in rows + [allr]:
        print(f"{r['name']:16s} {r['n']:6d} {r['ppl_a']:8.4f} {r['ppl_b']:8.4f} {r['dppl_pct']:+7.2f} "
              f"[{r['dppl_pct_ci'][0]:+6.2f},{r['dppl_pct_ci'][1]:+6.2f}] {r['top1']:6.3f} {r['kl_mean']:7.4f} {r['kl_p99']:6.3f}")
    print(f"files with dNLL>0: {(dd > 0).sum()}/{len(dd)}")
    if out:
        json.dump(dict(files=rows, all=allr), open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
