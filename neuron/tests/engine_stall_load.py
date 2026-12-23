#!/usr/bin/env python3
"""Decode streams under prompt arrivals (docs/neuron-engine-integration.md 3.4): --bg background streams (224-token prompts, long
completions) are decoding when --inject prompts of the --lens sizes arrive, one every --gap seconds. Output in the format of
engine_http_bench.py (per-request chunk timestamps), so engine_stall_report.py reads it: the background streams' inter-token gaps are the
stall a decoding user sees while prompts are prefilled; the injected requests' TTFT is what chunking costs the newcomers.

  engine_stall_load.py --text-dir DIR --out stag.json [--bg 4 --inject 4 --lens 1952,1312,1952,704 --gap 0.4 --rounds 2]
"""
import argparse
import json
import threading
import time
from pathlib import Path

import engine_http_bench as eb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--text-dir", required=True)
    ap.add_argument("--bg", type=int, default=4)
    ap.add_argument("--bg-tokens", type=int, default=300)
    ap.add_argument("--inject", type=int, default=4)
    ap.add_argument("--lens", default="1952,1312,1952,704")
    ap.add_argument("--gap", type=float, default=0.4)
    ap.add_argument("--delay", type=float, default=3.0, help="seconds after the background streams started")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--salt", type=int, default=700)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    corpus = eb.texts(a.text_dir)
    lens = [int(x) for x in a.lens.split(",")]
    rounds = []
    m0 = eb.get(a.url, "/metrics")
    for rd in range(a.rounds):
        n = a.bg + a.inject
        res = [None] * n
        th = []
        t0 = time.time()

        def body(i, ln, mt):
            return {"model": "model", "stream": True, "temperature": 0.0, "max_tokens": mt, "stream_options": {"include_usage": True},
                    "messages": [{"role": "user", "content": eb.calibrated_prompt(a.url, corpus, i, ln, rd + a.salt, 3.3)}]}
        bodies = [body(i, 224, a.bg_tokens) for i in range(a.bg)] + [body(a.bg + j, lens[j % len(lens)], a.max_tokens) for j in range(a.inject)]

        def go(i, at):
            time.sleep(max(0, at - time.time()))
            eb.one(a.url, bodies[i], i, res)
        t0 = time.time()
        for i in range(n):
            at = t0 + (0 if i < a.bg else a.delay + (i - a.bg) * a.gap)
            th.append(threading.Thread(target=go, args=(i, at)))
        for t in th:
            t.start()
        for t in th:
            t.join()
        wall = time.time() - t0
        toks = 0
        for r in res:
            k = (r.get("usage") or {}).get("completion_tokens", r["chunks"])
            r["completion_tokens"] = k
            toks += k
        rounds.append({"round": rd, "wall": wall, "tokens": toks, "agg_tok_s": toks / wall, "requests": res})
        print(f"round {rd}: wall {wall:.2f}s aggregate {toks / wall:.1f} tok/s; injected TTFT "
              + " ".join(f"{r['ttft'] * 1e3:.0f}" for r in res[a.bg:] if r.get("ttft")) + " ms", flush=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "rounds": rounds, "metrics_before": m0, "metrics_after": eb.get(a.url, "/metrics")}))


if __name__ == "__main__":
    main()
