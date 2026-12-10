#!/usr/bin/env python3
"""results.md from a qwen4_bench run dir. usage: summarize.py OUT [OUT_BEFORE]  (with OUT_BEFORE: before -> after columns)"""
import glob
import os
import re
import statistics
import sys


def rd(p):
    try:
        return open(p, errors="replace").read()
    except OSError:
        return ""


def prefill(d):
    """{(chunk, 'cold', ctx): tok/s, (chunk, 'tail', ctx, rows): ms}"""
    r = {}
    for p in glob.glob(os.path.join(d, "prefill_c*.log")):
        c = int(re.search(r"prefill_c(\d+)", p).group(1))
        t = rd(p)
        for m in re.finditer(r"tail impl \d+ cold ctx\s+(\d+): ([\d.]+) s, (\d+) tok/s", t):
            r[(c, "cold", int(m.group(1)))] = (float(m.group(2)), int(m.group(3)))
        for m in re.finditer(r"ctx\s+(\d+) rows\s+(\d+): ([\d.]+) ms, (\d+) tok/s", t):
            r[(c, "tail", int(m.group(1)), int(m.group(2)))] = (float(m.group(3)), int(m.group(4)))
    return r


def decode(d):
    """{(ctx, B, k): [step ms per rep]}"""
    r = {}
    for p in sorted(glob.glob(os.path.join(d, "decode_r*.log"))):
        for m in re.finditer(r"kbench ctx\s+(\d+) B\s+(\d+) k (\d): step ([\d.]+) ms", rd(p)):
            r.setdefault((int(m.group(1)), int(m.group(2)), int(m.group(3))), []).append(float(m.group(4)))
    return r


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def main():
    d = sys.argv[1]
    d0 = sys.argv[2] if len(sys.argv) > 2 else None
    out = []
    P = out.append
    P("# Qwen4-35B-A3B bench: %s%s\n" % (d, (" (before: %s)" % d0) if d0 else ""))
    gi = rd(os.path.join(d, "gpuinfo.log"))
    if gi:
        P("## Setup\n```\n" + "\n".join(l for l in gi.splitlines() if re.match(r"(date|tree|qwen_eval|stack|[0-9a-f]{40})", l)) + "\n```\n")
    # prefill
    pf = prefill(d)
    pf0 = prefill(d0) if d0 else {}
    if pf:
        chunks = sorted({k[0] for k in pf})
        ctxs = sorted({k[2] for k in pf if k[1] == "cold"})
        P("## Prefill (qwen_eval --bench-tail, pg19 text, TP2, MTP head loaded)\n")
        P("Cold prefill tok/s (whole prompt, chunk = rows per pass):\n")
        P("| ctx | " + " | ".join("chunk %d" % c for c in chunks) + " |")
        P("|---|" + "---|" * len(chunks))
        for x in ctxs:
            cells = []
            for c in chunks:
                v = pf.get((c, "cold", x))
                v0 = pf0.get((c, "cold", x))
                cells.append(("%d" % v[1] if v else "-") if not v0 else "%d -> %d" % (v0[1], v[1] if v else 0))
            P("| %d | %s |" % (x, " | ".join(cells)))
        P("\nTails (ms for R new rows after ctx, best of 3, forked cached prefix):\n")
        rowsl = sorted({k[3] for k in pf if k[1] == "tail"})
        tctx = sorted({k[2] for k in pf if k[1] == "tail"})
        P("| ctx | " + " | ".join("%d rows c%d" % (R, c) for c in chunks for R in rowsl) + " |")
        P("|---|" + "---|" * (len(chunks) * len(rowsl)))
        for x in tctx:
            cells = []
            for c in chunks:
                for R in rowsl:
                    v = pf.get((c, "tail", x, R))
                    v0 = pf0.get((c, "tail", x, R))
                    cells.append(("%.1f" % v[0] if v else "-") if not v0 else "%.1f -> %.1f" % (v0[0], v[0] if v else 0))
            P("| %d | %s |" % (x, " | ".join(cells)))
        P("")
    # decode
    dc = decode(d)
    dc0 = decode(d0) if d0 else {}
    if dc:
        nrep = max(len(v) for v in dc.values())
        P("## Decode step ms (qwen_eval --bench-ks, QBENCH_DISTINCT=64, %d process reps: median [min..max])\n" % nrep)
        ks = sorted({k[2] for k in dc})
        P("| ctx | B | " + " | ".join("k=%d" % k for k in ks) + " | plain tok/s agg |")
        P("|---|---|" + "---|" * (len(ks) + 1))
        for (x, b) in sorted({(k[0], k[1]) for k in dc}):
            cells = []
            for k in ks:
                v = dc.get((x, b, k))
                v0 = dc0.get((x, b, k))
                if not v:
                    cells.append("-")
                    continue
                s = "%.2f [%.2f..%.2f]" % (med(v), min(v), max(v))
                if v0:
                    s = "%.2f -> %s" % (med(v0), s)
                cells.append(s)
            p = dc.get((x, b, 0))
            P("| %d | %d | %s | %s |" % (x, b, " | ".join(cells), ("%.0f" % (1e3 * b / med(p))) if p else "-"))
        g = rd(os.path.join(d, "decode_gpu.log"))
        sc = [int(x) for x in re.findall(r"sclk (\d+)", g)]
        tj = [float(x) for x in re.findall(r"hotspot ([\d.]+)", g)]
        pw = [float(x) for x in re.findall(r"power ([\d.]+)", g)]
        if sc or tj:
            P("\nGPU during decode: sclk %s..%s MHz, hotspot %s..%s C, power %s..%s W (samples every 5 s, both GPUs)" % (
                min(sc, default="-"), max(sc, default="-"), min(tj, default="-"), max(tj, default="-"), min(pw, default="-"), max(pw, default="-")))
        P("")
    # acceptance
    t = rd(os.path.join(d, "accept_k3.log"))
    if t:
        P("## MTP acceptance per draft depth (greedy, k=3 chained drafts, alone; conditional d_j = P(d_j ok | d_<j ok))\n")
        P("| prompts | d1 | d2 | d3 | tokens/step |")
        P("|---|---|---|---|---|")
        for blk in t.split("== mtp-test group")[1:]:
            name = re.search(r"mtp_([a-z]+)", blk)
            m = re.search(r"depth acceptance \(alone\):(.*)", blk)
            ts = re.search(r"mtp test \(alone\).*?([\d.]+) tok/step", blk)
            if name and m:
                ds = re.findall(r"d\d ([\d.]+)", m.group(1))
                P("| %s | %s | %s |" % (name.group(1), " | ".join(ds + ["-"] * (3 - len(ds))), ts.group(1) if ts else "-"))
        P("")
    # MTP identity
    lines = []
    for p in sorted(glob.glob(os.path.join(d, "mtpid_k*.log"))):
        k = re.search(r"_k(\d)", p).group(1)
        for m in re.finditer(r"mtp test \((alone|batched)\): (\d+) prompts x (\d+) greedy tokens: (\d+) identical", rd(p)):
            lines.append("| %s | %s | %s | %s/%s |" % (k, m.group(2), m.group(1), m.group(4), m.group(2)))
    for p in sorted(glob.glob(os.path.join(d, "btest_*.log"))):
        m = re.search(r"batch test: (\d+) prompts x (\d+) greedy tokens: (\d+) identical", rd(p))
        if m:
            lines.append("| plain | %s | batched | %s/%s |" % (m.group(1), m.group(3), m.group(1)))
    if lines:
        P("## Greedy identity (MTP vs plain, batched vs alone)\n")
        P("| k | B | mode | identical |")
        P("|---|---|---|---|")
        out.extend(lines)
        P("")
    # quality
    q = []
    for n in ("short", "long", "1500"):
        m = re.search(r"serve ppl .*?: ([\d.]+) \(", rd(os.path.join(d, "q_sp_%s.log" % n)))
        if m:
            q.append("serve-ppl %s: %s" % (n, m.group(1)))
    for p in sorted(glob.glob(os.path.join(d, "q_ppl_*.log"))):
        m = re.search(r"ppl (\d+) tokens: ([\d.]+)", rd(p))
        if m:
            q.append("%s: ppl %s (%s tokens)" % (os.path.basename(p)[6:-4], m.group(2), m.group(1)))
    q += rd(os.path.join(d, "q_kld.log")).splitlines()
    for m in re.finditer(r"prefix test N (\d+) P (\d+): (.*)", rd(os.path.join(d, "q_prefix.log"))):
        q.append("prefix test %s/%s: %s" % m.groups())
    q += [l for l in rd(os.path.join(d, "q_split.log")).splitlines() if l.startswith("split-test")]
    for n in ("q_ktests.log", "q_stests.log"):
        t = rd(os.path.join(d, n)).strip().splitlines()
        if t:
            q.append("%s: %s" % (n, t[-1]))
    if q:
        P("## Quality\n```\n" + "\n".join(q) + "\n```\n")
    # server
    s = []
    for n in ("e2e_agent.log", "e2e_cold.log", "e2e_mixed.log"):
        s += [l for l in rd(os.path.join(d, n)).splitlines() if l.startswith("e2e") or "error" in l]
    s += [l for l in rd(os.path.join(d, "s_rate.log")).splitlines()]
    for n in (1, 4, 16):
        s += [l for l in rd(os.path.join(d, "s_load%d.log" % n)).splitlines() if l.startswith("n ")]
    for n in ("s_tools.log", "s_so.log", "s_tstream.log", "s_mm.log", "s_needle.log", "s_mtp_stats.log"):
        t = rd(os.path.join(d, n)).strip().splitlines()
        if t:
            s.append("%s: %s" % (n, t[-1]))
            s += ["  " + l for l in t if re.search(r"ttft|WRONG|FAIL", l) and not l.startswith("FAILS 0")][:8]
    if s:
        P("## Server (prod flags, test server)\n```\n" + "\n".join(s) + "\n```\n")
    pol = []
    for p in sorted(glob.glob(os.path.join(d, "policy_*.log"))):
        name = os.path.basename(p)[7:-4]
        for l in rd(p).splitlines():
            m = re.match(r"e2e agent conc (\d+): .*?([\d.]+) tok/s agg.*?TTFT p50 ([\d.]+).*?ITL p50 ([\d.]+) p95 ([\d.]+) p99 ([\d.]+)", l)
            if m:
                pol.append((name,) + m.groups())
    if pol:
        P("## MTP policy (server, agent load, 256 tokens, temperature 0)\n")
        P("| policy | conc | tok/s agg | TTFT p50 s | ITL p50 / p95 / p99 ms |")
        P("|---|---|---|---|---|")
        for x in pol:
            P("| %s | %s | %s | %s | %s / %s / %s |" % x)
        P("")
    t = rd(os.path.join(d, "soak.log"))
    if t:
        P("## Soak\n```\n" + "\n".join([l for l in t.splitlines() if l.startswith(("soak:", "kv_pages", "probe", "FAIL"))][:40]) + "\n```\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
