#!/usr/bin/env python3
"""Per-kernel table of a rocprofv3 --kernel-trace --output-format rocpd run of qwen_eval --bench-tail (QWEN_BENCH_NOFORK=1): one row per
prefill pass (groups of the GEMM stream separated by idle gaps), ms per GPU by category."""
import sqlite3, sys, re
from collections import Counter
# usage: pf2_prof.py db [gap_ms=12] [detail_group_idx ...]   (per agent: groups of the main (GEMM) stream separated by idle gaps)
db = sys.argv[1]; GAP = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0
detail = [int(x) for x in sys.argv[3:]]
c = sqlite3.connect(db)
CATS = [("gemm", r"w8a8_big|w4a8_big|w8a8_big2|cijk|Cijk"), ("b|a gemv", r"bf16_gemv_any"), ("act_quant", r"act_quant|norm_quant"),
        ("flash", r"flash"), ("dseq", r"dseq"), ("delta other", r"dconv|dring|dprep|dnorm|delta"),
        ("ar_wait", r"ar_wait"), ("ar_push/add", r"ar_push|ar_pull|ar_round|ar_flag|residual_add|ar_add|add_local"),
        ("norm/ew", r"zc_norm|sv_cast|qk_norm_rope|gateup|embed|copy_u16|scatter"), ]
def cat(n):
    for k, p in CATS:
        if re.search(p, n): return k
    return "other"
for ag in sorted(set(r[0] for r in c.execute("select agent_abs_index from kernels"))):
    allk = list(c.execute("select start,end,name,stream_id from kernels where agent_abs_index=? order by start", (ag,)))
    sc = Counter(k[3] for k in allk if re.search("w8a8_big", k[2]))
    if not sc: continue
    main = sc.most_common(1)[0][0]
    ks = [k for k in allk if k[3] == main]; side = [k for k in allk if k[3] != main and re.search("ar_", k[2])]
    groups = [[ks[0]]]
    for k in ks[1:]:
        if (k[0] - groups[-1][-1][1]) / 1e6 > GAP: groups.append([k])
        else: groups[-1].append(k)
    print("== agent", ag, "main stream", main, "groups", len(groups))
    for gi, g in enumerate(groups):
        if len(g) < 300: continue
        t0, t1 = g[0][0], g[-1][1]
        span = (t1 - t0) / 1e6; busy = sum(k[1] - k[0] for k in g) / 1e6
        sd = sum(min(k[1], t1) - max(k[0], t0) for k in side if k[1] > t0 and k[0] < t1) / 1e6
        tm = Counter()
        for k in g: tm[cat(k[2])] += (k[1] - k[0]) / 1e6
        cols = " ".join("%s %.1f" % (n, tm[n]) for n, _ in CATS + [("other", 0)])
        print("g%-3d n=%6d span %8.1f busy %8.1f idle %6.1f side-stream %6.1f | %s" % (gi, len(g), span, busy, span - busy, sd, cols))
        if gi in detail:
            nm = Counter(); cn = Counter()
            for k in g: nm[k[2][:100]] += (k[1] - k[0]) / 1e6; cn[k[2][:100]] += 1
            for n, v in nm.most_common(25): print("      %8.2f ms %6d  %6.1f us  %s" % (v, cn[n], 1e3 * v / cn[n], n))
            gaps = Counter()
            for i in range(len(g) - 1): gaps[(g[i][2][:40], g[i+1][2][:40])] += (g[i+1][0] - g[i][1]) / 1e6
            for (a, b), v in gaps.most_common(6): print("      gap %7.2f ms  %s -> %s" % (v, a, b))
