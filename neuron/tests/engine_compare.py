#!/usr/bin/env python3
"""Compare two neuron_server runs (BEHEMOTH_DIAGNOSTIC_DIR files: exact prompt + delivered token ids per request) on the same prompts.

  engine_compare.py REF_DIAG_DIR NEW_DIAG_DIR
Requests are matched by their message text. Prints per request: prompt tokens, generated tokens, first divergence (generated index) and
the number of equal leading tokens; a summary of identical streams. Requests that appear several times (rounds) are matched in order.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def load(d):
    out = defaultdict(list)
    for p in sorted(Path(d).glob("chatcmpl-*.json"), key=lambda p: p.stat().st_mtime):
        j = json.loads(p.read_text())
        if j["request"].get("temperature", 0) != 0:               # sampled requests are not expected to repeat
            continue
        key = j["request"]["messages"][-1]["content"]
        n = j["prompt_tokens"]
        out[key].append({"file": p.name, "prompt_tokens": n, "gen": j["tokens"][n:], "finish": j.get("finish_reason")})
    return out


def self_check(d):
    """prompts that appear several times in ONE run (alone / in different batches / in different rows) must give identical streams"""
    out = load(d)
    bad = n = 0
    for key, rs in out.items():
        if len(rs) < 2:
            continue
        n += 1
        rs = sorted(rs, key=lambda r: -len(r["gen"]))          # the longest stream is the reference; shorter ones (probes with max_tokens 1, cancelled requests, EOS) are compared on their common prefix
        ref = rs[0]["gen"]
        for r in rs[1:]:
            m = min(len(ref), len(r["gen"]))
            dv = next((i for i in range(m) if ref[i] != r["gen"][i]), None)
            if dv is not None:
                bad += 1
                print(f"MISMATCH prompt_tokens {r['prompt_tokens']}: {rs[0]['file']} vs {r['file']} diverge at {dv} (lengths {len(ref)} {len(r['gen'])})")
    print(f"repeated prompts: {n}, mismatching repeats (equal on the common prefix): {bad}")


def main():
    if sys.argv[1] == "--self":
        return self_check(sys.argv[2])
    ref, new = load(sys.argv[1]), load(sys.argv[2])
    same = tot = 0
    rows = []
    for key, rs in ref.items():
        for k, r in enumerate(rs):
            ns = new.get(key, [])
            if k >= len(ns):
                continue
            n = ns[k]
            a, b = r["gen"], n["gen"]
            d = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
            if d is None and len(a) != len(b):
                d = min(len(a), len(b))
            tot += 1
            same += d is None
            rows.append({"prompt_tokens": r["prompt_tokens"], "n_ref": len(a), "n_new": len(b), "diverge_at": d,
                         "ref_tok": a[d] if d is not None and d < len(a) else None, "new_tok": b[d] if d is not None and d < len(b) else None,
                         "ref_file": r["file"], "new_file": n["file"]})
    for r in sorted(rows, key=lambda r: r["prompt_tokens"]):
        print(json.dumps(r))
    print(f"identical streams: {same}/{tot}")
    json.dump(rows, open(Path(sys.argv[2]) / "compare.json", "w"))


if __name__ == "__main__":
    main()
