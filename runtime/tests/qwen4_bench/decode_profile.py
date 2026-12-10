# per-graph kernel table of a rocpd db: per agent, graphs with >= minn nodes. usage: prof6.py db [minn]
import sqlite3, sys, re
from collections import OrderedDict, defaultdict
c = sqlite3.connect(sys.argv[1]); minn = int(sys.argv[2]) if len(sys.argv) > 2 else 20
def short(n):
    n = n.replace('(anonymous namespace)::', '').replace('behemoth::', '').replace('void ', '')
    return re.sub(r'\(.*', '', n)[:60]
for ag, in c.execute("select distinct agent_abs_index from kernels order by 1").fetchall():
  for gid, in c.execute("select graph_exec_id from kernels where agent_abs_index=? and graph_exec_id!=0 group by graph_exec_id order by min(start)", (ag,)).fetchall():
    ks = list(c.execute("select start,end,name,graph_node_id from kernels where agent_abs_index=? and graph_exec_id=? order by start", (ag, gid)))
    nodes = sorted(set(k[3] for k in ks)); n = len(nodes)
    if n < minn: continue
    L = len(ks) // n
    if L < 3: continue
    # per launch spans (skip first and last)
    spans = []; busy = []
    for li in range(1, L - 1):
        part = ks[li * n:(li + 1) * n]
        spans.append((part[-1][1] - part[0][0]) / 1e3); busy.append(sum(k[1] - k[0] for k in part) / 1e3)
    sp = sorted(spans)[len(spans) // 2]; bz = sorted(busy)[len(busy) // 2]
    print("=== agent %d graph %d: %d nodes, %d launches, median span %.0f us, busy %.0f us, gaps %.0f us (%.2f us/node)" % (ag, gid, n, L, sp, bz, sp - bz, (sp - bz) / n))
    agg = OrderedDict()
    for k in ks[n:(L - 1) * n]:
        a = agg.setdefault(short(k[2]), [0, 0.0]); a[0] += 1; a[1] += (k[1] - k[0]) / 1e3
    LL = L - 2
    for nm, (cn, t) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        if t / LL < 3: continue
        print("  %8.1f us (%4.1f%%) %5.1f x %7.2f us  %s" % (t / LL, 100 * t / LL / sp, cn / LL, t / cn, nm))
