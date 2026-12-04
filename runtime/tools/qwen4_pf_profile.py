#!/usr/bin/env python3
"""Per-kernel table of a rocprofv3 --kernel-trace --output-format rocpd run (qwen_eval --bench-tail, QWEN_BENCH_NOFORK=1) of Qwen4 prefill.
usage: qwen4_pf_profile.py db [gap_ms=8] [min_span_ms=100] [group_idx_to_detail ...]
Per GPU (agent): passes = groups of kernels separated by idle gaps > gap_ms; per pass: span, busy, idle and a per-kernel-name table (all streams)."""
import sqlite3, sys, re
from collections import Counter
db = sys.argv[1]; GAP = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
MINSPAN = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
detail = [int(x) for x in sys.argv[4:]]
c = sqlite3.connect(db)
def short(n):
    n = n.replace("(anonymous namespace)::", ""); n = re.sub(r"\(.*", "", n); n = re.sub(r"^void ", "", n); n = n.replace("behemoth::", ""); n = re.sub(r"<.*", "", n)
    return n[:60]
for ag in sorted(set(r[0] for r in c.execute("select agent_abs_index from kernels"))):
    ks = list(c.execute("select start,end,name,stream_id from kernels where agent_abs_index=? order by start", (ag,)))
    groups = [[ks[0]]]; tend = ks[0][1]
    for k in ks[1:]:
        if (k[0] - tend) / 1e6 > GAP: groups.append([k]); tend = k[1]
        else: groups[-1].append(k); tend = max(tend, k[1])
    print("== agent", ag, "groups", len(groups))
    for gi, g in enumerate(groups):
        t0 = g[0][0]; t1 = max(k[1] for k in g); span = (t1 - t0) / 1e6
        if span < MINSPAN: continue
        busy = sum(k[1] - k[0] for k in g) / 1e6
        print("g%-3d n=%6d span %8.1f ms busy(sum of kernels) %8.1f" % (gi, len(g), span, busy))
        if gi in detail:
            nm = Counter(); cn = Counter()
            for k in g: nm[short(k[2])] += (k[1] - k[0]) / 1e6; cn[short(k[2])] += 1
            for n, v in nm.most_common(40): print("   %8.2f ms %5.1f%% %6d  %7.1f us  %s" % (v, 100 * v / span, cn[n], 1e3 * v / cn[n], n))
            # idle between consecutive kernels (single stream view)
            idle = 0.0; end = g[0][1]
            for k in g[1:]:
                if k[0] > end: idle += k[0] - end
                end = max(end, k[1])
            print("   idle (no kernel running) %.1f ms" % (idle / 1e6))
