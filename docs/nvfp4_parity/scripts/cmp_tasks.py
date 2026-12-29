#!/usr/bin/env python3
"""Paired task comparison: cmp_tasks.py DIR_A DIR_B [--json out]. Accuracy, paired diff with 95% bootstrap CI, exact McNemar p."""
import sys, os, json, math
import numpy as np

rng = np.random.default_rng(3)


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def wilson(k, n):
    if n == 0:
        return (0, 0)
    p = k / n; z = 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    A, B = sys.argv[1], sys.argv[2]
    out = []
    print(f"{'task':14s} {'n':>5s} {'A':>7s} {'B':>7s} {'B-A':>7s} {'95%CI':>17s} {'A-only':>6s} {'B-only':>6s} {'McNemar p':>9s}")
    for t in ["gsm8k", "mmlu", "arc", "humaneval", "ifeval", "tool", "sampled", "sampled_think", "needle"]:
        pa, pb = os.path.join(A, t + ".jsonl"), os.path.join(B, t + ".jsonl")
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        a, b = load(pa), load(pb)
        ids = sorted(set(a) & set(b), key=str)
        x = np.array([a[i]["score"] for i in ids], float); y = np.array([b[i]["score"] for i in ids], float)
        d = y - x
        bs = d[rng.integers(0, len(d), size=(4000, len(d)))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        bo, co = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        r = dict(task=t, n=len(ids), a=x.mean(), b=y.mean(), diff=d.mean(), ci=[lo, hi], a_only=bo, b_only=co, p=mcnemar(bo, co),
                 a_wilson=wilson(int(x.sum()), len(x)), b_wilson=wilson(int(y.sum()), len(y)))
        if t.startswith("sampled"):
            for k in ("loop", "malformed", "distinct4"):
                r[k + "_a"] = float(np.mean([a[i][k] for i in ids])); r[k + "_b"] = float(np.mean([b[i][k] for i in ids]))
            r["len_a"] = float(np.mean([a[i]["completion_tokens"] for i in ids])); r["len_b"] = float(np.mean([b[i]["completion_tokens"] for i in ids]))
            r["finish_len_a"] = sum(a[i].get("finish") == "length" for i in ids); r["finish_len_b"] = sum(b[i].get("finish") == "length" for i in ids)
        if t == "tool":
            r["valid_a"] = float(np.mean([a[i]["valid"] for i in ids])); r["valid_b"] = float(np.mean([b[i]["valid"] for i in ids]))
        if t == "needle":
            for ch in sorted({a[i]["chars"] for i in ids}):
                sub = [i for i in ids if a[i]["chars"] == ch]
                r[f"ctx{ch}"] = dict(tokens=int(np.mean([a[i]["prompt_tokens"] for i in sub])), a=sum(a[i]["score"] for i in sub),
                                     b=sum(b[i]["score"] for i in sub), n=len(sub))
        out.append(r)
        print(f"{t:14s} {r['n']:5d} {r['a']:7.4f} {r['b']:7.4f} {r['diff']:+7.4f} [{lo:+.4f},{hi:+.4f}] {bo:6d} {co:6d} {r['p']:9.3g}")
        extra = {k: v for k, v in r.items() if k.endswith(("_a", "_b")) or k.startswith("ctx")}
        if extra:
            print("   ", json.dumps(extra, default=float))
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
