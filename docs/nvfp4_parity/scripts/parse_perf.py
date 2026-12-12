#!/usr/bin/env python3
"""parse_perf.py DIR [DIR...]: median [min-max] over repeats. Prefill: warm run of each size (2nd of pair). Decode: kbench lines."""
import sys, re, glob, os, json, statistics as st

out = {}
for d in sys.argv[1:]:
    tag = os.path.basename(d.rstrip("/")).removeprefix("perf_")
    pf, dc, loads = {}, {}, []
    for f in sorted(glob.glob(os.path.join(d, "prefill_*.log"))):
        seen = {}
        for l in open(f):
            m = re.match(r"load ([\d.]+) s", l)
            if m:
                loads.append(float(m.group(1)))
            m = re.match(r"prefill (\d+) tokens: [\d.]+ s \(([\d.]+) tok/s\)", l)
            if m:
                n = int(m.group(1)); seen[n] = seen.get(n, 0) + 1
                if seen[n] == 2:
                    pf.setdefault(n, []).append(float(m.group(2)))
    for f in sorted(glob.glob(os.path.join(d, "decode_*.log"))):
        for l in open(f):
            m = re.match(r"kbench ctx\s+(\d+) B\s+(\d+) k (\d): step ([\d.]+) ms, ([\d.]+) tok/step/seq, [\d.]+ tok/s/seq, agg ([\d.]+) tok/s", l)
            if m:
                k = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
                dc.setdefault(k, []).append((float(m.group(6)), float(m.group(5))))
    r = {"load_s": loads, "prefill": {}, "decode": {}}
    print(f"== {tag}: load {['%.1f' % x for x in loads]}")
    for n in sorted(pf):
        v = pf[n]; r["prefill"][n] = v
        print(f"  prefill {n:6d}: median {st.median(v):8.0f} tok/s  [{min(v):.0f}-{max(v):.0f}] n={len(v)}")
    for k in sorted(dc):
        v = [x[0] for x in dc[k]]; t = [x[1] for x in dc[k]]; r["decode"]["%d/%d/%d" % k] = dc[k]
        print(f"  decode ctx {k[0]:5d} B {k[1]:2d} mtp-k {k[2]}: agg median {st.median(v):7.1f} tok/s [{min(v):.1f}-{max(v):.1f}]  tok/step/seq {st.median(t):.2f}  n={len(v)}")
    out[tag] = r
if os.environ.get("PERF_JSON"):
    json.dump(out, open(os.environ["PERF_JSON"], "w"), indent=1)
