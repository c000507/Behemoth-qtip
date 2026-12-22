#!/usr/bin/env python3
"""rowgroup_win.py PROFILE.json T0_US T1_US: compact timeline of a neuron-profile json export (box side).
PE as bursts of MATMUL / LDWEIGHTS (gap > 0.3 us splits), every other instruction as is, DMA transfers grouped by
(semaphore, instruction) with first start / last end / MB / engines."""
import json
import sys
from collections import defaultdict

j = json.load(open(sys.argv[1]))
lo, hi = float(sys.argv[2]) * 1e3, float(sys.argv[3]) * 1e3
ins = j["instruction"]
t0 = min(i["timestamp"] for i in ins)
ev = []
burst = None
for i in sorted(ins, key=lambda i: i["timestamp"]):
    s, e = i["timestamp"] - t0, i["timestamp"] - t0 + i["duration"]
    op = str(i.get("opcode"))
    if op in ("MATMUL", "LDWEIGHTS"):
        if burst and s - burst[1] <= 300:
            burst[1] = max(burst[1], e)
            burst[2] += 1
            burst[3] += i["duration"]
        else:
            if burst:
                ev.append((burst[0], "PE   burst %7.2f us, %4d LW/MM, busy %6.2f" % ((burst[1] - burst[0]) / 1e3, burst[2], burst[3] / 1e3)))
            burst = [s, e, 1, i["duration"]]
        continue
    eng = str(i.get("engine") or i.get("queue") or "?")[:6]
    ev.append((s, "%-6s %-16s %6.2f  %s" % (eng, op[:16], i["duration"] / 1e3, str(i.get("operands"))[:110])))
if burst:
    ev.append((burst[0], "PE   burst %7.2f us, %4d LW/MM, busy %6.2f" % ((burst[1] - burst[0]) / 1e3, burst[2], burst[3] / 1e3)))
g = defaultdict(lambda: [1e30, 0, 0, set(), 0])
for d in j.get("dma", []):
    if d.get("queue_type") != "software_dynamic":
        continue
    k = (d.get("semaphore_id"), d.get("packet_aggregation_id"))
    s = d["timestamp"] - t0
    r = g[k]
    r[0], r[1], r[2] = min(r[0], s), max(r[1], s + d["duration"]), r[2] + d.get("transfer_size", 0)
    r[3].add(d.get("dma_engine"))
    r[4] += 1
for (sem, agg), r in g.items():
    ev.append((r[0], "DMA  sem %-3s agg %-6s -> %8.2f (%6.2f us) %7.3f MB %4d pkts %2d engines  %5.0f GB/s" % (
        sem, agg, r[1] / 1e3, (r[1] - r[0]) / 1e3, r[2] / 1e6, r[4], len(r[3]), r[2] / max(r[1] - r[0], 1))))
for s, txt in sorted(ev):
    if lo <= s < hi:
        print("%8.2f %s" % (s / 1e3, txt))
