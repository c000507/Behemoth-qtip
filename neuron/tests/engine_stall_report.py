#!/usr/bin/env python3
"""Decode-stall / TTFT report of a neuron_server run with BEHEMOTH_NEURON_STEP_LOG=1 and engine_http_bench.py result files.

  engine_stall_report.py --log server.log [--bench mix_c8.json ...] [--label NAME]
Prints (1) engine steps that carry decode rows: wall p50 / p90 / p99 / max, split into pure decode and mixed (prefill chunk + decode) steps,
the worker's prefill_tokens per mixed step; (2) per-stream inter-token gaps from the client's SSE timestamps (all streams of the
bench files, the gap before a stream's first token excluded): p50 / p99 / max; (3) TTFT p50 / p99 per prompt length; (4) aggregate tok/s.
"""
import argparse
import json
import re
from pathlib import Path


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else float("nan")


def steps_of(log):
    out = []
    for ln in Path(log).read_text(errors="replace").splitlines():
        m = re.match(r"step rows=(\d+) drafts=\d+ accepted=\d+ tokens=(\d+) wall_ms=([\d.]+) (\{.*\})", ln)
        if m:
            try:
                p = json.loads(m.group(4))
            except ValueError:
                continue
            out.append((float(m.group(3)), p))
    return out


def fmt(v):
    return "p50 %.1f / p90 %.1f / p99 %.1f / max %.1f ms (n=%d)" % (pct(v, .5), pct(v, .9), pct(v, .99), max(v) if v else float("nan"), len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log")
    ap.add_argument("--bench", nargs="*", default=[])
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    print(f"== {a.label}")
    if a.log:
        st = steps_of(a.log)
        dec = [(w, p) for w, p in st if p.get("decode_rows", 0) > 0]
        pure = [w for w, p in dec if not p.get("prefill_rows")]
        mixed = [w for w, p in dec if p.get("prefill_rows")]
        pf_only = [w for w, p in st if p.get("prefill_rows") and not p.get("decode_rows")]
        print("decode-bearing steps (the stall every decode stream sees):", fmt([w for w, _ in dec]))
        print("  pure decode:", fmt(pure))
        print("  mixed (prefill chunk + decode):", fmt(mixed))
        mt = [p.get("prefill_tokens", 0) for _, p in dec if p.get("prefill_rows")]
        if mt:
            print("  prefill tokens in a mixed step: mean %.0f max %d" % (sum(mt) / len(mt), max(mt)))
        print("prefill-only steps:", fmt(pf_only))
        rs = [p["worker"]["rescore"] for _, p in dec if "rescore" in p.get("worker", {})]
        if rs:
            n = [p["worker"].get("rescored_n", 0) for _, p in dec if "rescore" in p.get("worker", {})]
            print("candidate-head host rescoring per decode step: mean %.3f ms, p99 %.2f, max %.2f; rescored rows/step mean %.2f" %
                  (sum(rs) / len(rs), pct(rs, .99), max(rs), sum(n) / len(n)))
    gaps, ttft, toks, wall = [], {}, 0, 0.0
    for f in a.bench:
        j = json.loads(Path(f).read_text())
        for rd in j["rounds"]:
            toks += rd["tokens"]
            wall += rd["wall"]
            for r in rd["requests"]:
                ts = r.get("ts") or []
                gaps += [(b - a_) * 1e3 for a_, b in zip(ts, ts[1:])]
                n = (r.get("usage") or {}).get("prompt_tokens")
                if r.get("ttft") is not None and n:
                    ttft.setdefault(min((224, 704, 1312, 1952), key=lambda x: abs(x - n)), []).append(r["ttft"] * 1e3)
    if gaps:
        print("inter-token gaps over all streams (client side):", fmt(gaps))
    for k in sorted(ttft):
        print(f"TTFT prompts ~{k}: p50 {pct(ttft[k], .5):.0f} / p99 {pct(ttft[k], .99):.0f} ms (n={len(ttft[k])})")
    if wall:
        print(f"aggregate: {toks} tokens in {wall:.1f} s = {toks / wall:.1f} tok/s")


if __name__ == "__main__":
    main()
