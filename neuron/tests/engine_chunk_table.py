#!/usr/bin/env python3
"""Summary table of the chunked-prefill runs (tools/engine_chunk_job.py output dirs): engine_chunk_table.py OUTDIR... (each holds res_<variant>/).
Per variant: mixed-step wall (engine step log: steps with a prefill chunk AND decode rows, whole run) p50 / p99 / max, client inter-token gaps of the
8-stream mixed load (p50 / p99 / max), of the staggered-arrival load, TTFT p50 / p99 per prompt length (mixed load), aggregate tok/s."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine_stall_report import pct, steps_of  # noqa: E402

ORDER = ["old", "c128", "c256", "c512", "c1024", "c256s", "c512s"]


def gaps_ttft(f, first=None):
    j = json.loads(Path(f).read_text())
    g, tt, toks, wall = [], {}, 0, 0.0
    for rd in j["rounds"]:
        toks += rd["tokens"]
        wall += rd["wall"]
        for k, r in enumerate(rd["requests"]):
            ts = r.get("ts") or []
            if first is None or k < first:
                g += [(b - a) * 1e3 for a, b in zip(ts, ts[1:])]
            n = (r.get("usage") or {}).get("prompt_tokens")
            if r.get("ttft") is not None and n:
                tt.setdefault(min((224, 704, 1312, 1952), key=lambda x: abs(x - n)), []).append(r["ttft"] * 1e3)
    return g, tt, toks / wall, wall


def main():
    dirs = {}
    for d in sys.argv[1:]:
        for p in Path(d).glob("res_*"):
            dirs[p.name[4:]] = p
    print("| variant | mixed step wall p50 / p99 / max (ms) | mixed-load gap p50 / p99 / max | staggered: bg-stream gap p99 / max | TTFT p50 / p99 224 | 704 | 1,312 | 1,952 | agg tok/s mixed / staggered / decode-bound |")
    print("|---|---|---|---|---|---|---|---|---|")
    for v in ORDER:
        if v not in dirs:
            continue
        p = dirs[v]
        st = steps_of(p / "server.log")
        mx = [w for w, q in st if q.get("prefill_rows") and q.get("decode_rows")]
        g, tt, agg, _ = gaps_ttft(p / "mix_c8.json")
        gs, _, aggs, _ = gaps_ttft(p / "stag.json", first=4)
        lb = json.loads((p / "long_c8.json").read_text())
        aggl = sum(r["tokens"] for r in lb["rounds"]) / sum(r["wall"] for r in lb["rounds"])
        row = [v, "%.0f / %.0f / %.0f" % (pct(mx, .5), pct(mx, .99), max(mx)) if mx else "-",
               "%.0f / %.0f / %.0f" % (pct(g, .5), pct(g, .99), max(g)), "%.0f / %.0f" % (pct(gs, .99), max(gs))]
        row += ["%.0f / %.0f" % (pct(tt[n], .5), pct(tt[n], .99)) for n in (224, 704, 1312, 1952)]
        row.append("%.1f / %.1f / %.1f" % (agg, aggs, aggl))
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
