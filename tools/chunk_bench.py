#!/usr/bin/env python3
"""Device-level check and timing of chunked prefill (box side, one DirectSession = one weight copy; docs/neuron-engine-integration.md 3.4):

  chunk_bench.py --plan serve/plan.txt --B 8 [--lens 224,704,1312,1952] [--chunks 0,1024,512,256,128] [--reps 3] --out RESULT.json

For every prompt length and chunk size (0 = the whole prompt in one call) the prompt (seeded real-range token ids) is prefilled into row 0
as chunks of that many tokens (the engine's chunk size), 3 repetitions; per run: wall time, device time, host input, throughput, sha1 of the
last-token hidden state y0 and (once per length and chunk size) of the row's whole decode KV cache after the cache copy, then the first
token and 16 greedy decode tokens. All hashes / tokens must equal the whole-prompt run's: the chunked path runs the same NEFFs on the same
data in the same order (bit-identical by construction; this checks it on the device). Then the interleaving check: row 1 decodes while row 0
is prefilled in chunks with one decode step between chunks; row 0's hashes / tokens and row 1's tokens must equal their solo runs.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direct_session as ds  # noqa: E402


def elog(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def prompt(seed, n):
    rng = np.random.default_rng(seed)
    return [1] + [int(x) for x in rng.integers(1000, 100000, n - 1)]


def cache_hash(s, row):
    """sha1 over every decode-cache buffer of `row` (40 layers x 2 cores x K^T / V of both kinds): what the cache copy wrote."""
    import prefill_stream as ps
    shA = ps.attn_inputs(ps.Cfg(T0=0, kv8=True, S=s.S))[1]
    h = hashlib.sha1()
    for l in range(s.L):
        for r in range(2):
            rd = []
            for pi_, di in ((11, 3), (12, 4), (13, 12), (14, 20)):
                rb = 4 * int(np.prod(shA[pi_]))
                rd.append((f"L{l}_r{r}_{di}", row * rb, rb))
            for a in s.d.rmany(rd):
                h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def prefill_chunked(s, row, toks, chunk, between=None):
    n = len(toks)
    step = n if chunk <= 0 else chunk
    ts, dev, hin, pos = [], 0.0, 0.0, 0
    t0 = time.time()
    while pos < n:
        c = toks[pos:pos + step]
        fin = pos + len(c) >= n
        t1 = time.time()
        info = s.prefill(row, c, pos, fin)
        ts.append(time.time() - t1)
        dev += info["prefill_dev"]
        hin += info["host_in"]
        pos += len(c)
        if between and not fin:
            between()
    return dict(wall=time.time() - t0, dev=dev, host_in=hin, chunks=len(ts), chunk_ms=[round(x * 1e3, 1) for x in ts])


def first_tokens(s, row, k=16):
    tok, _ = s.head([row])
    out = [tok[0]]
    for _ in range(k):
        t, _ = s.decode({row: out[-1]})
        out.append(t[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--lens", default="224,704,1312,1952")
    ap.add_argument("--chunks", default="0,1024,512,256,128")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir", default="/home/ubuntu/work/eng/model")
    a = ap.parse_args()
    import loop_box as lb
    lb.log = elog
    s = ds.DirectSession(a.plan, a.B, 2048, 40, 5, 16, Path(a.plan).parent, log=elog)
    res = {"runs": [], "ok": True}
    lens = [int(x) for x in a.lens.split(",")]
    chunks = [int(x) for x in a.chunks.split(",")]
    ref = {}
    # warm
    prefill_chunked(s, 0, prompt(1, 224), 0)
    for n in lens:
        toks = prompt(1000 + n, n)
        for c in chunks:
            walls = []
            for rep in range(a.reps):
                s.free(0)
                r = prefill_chunked(s, 0, toks, c)
                r["tok_s"] = n / r["wall"]
                walls.append(r)
            y0h = hashlib.sha1(s.y0[0].tobytes()).hexdigest()[:16]
            ch = cache_hash(s, 0)
            ft = first_tokens(s, 0)
            key = n
            if c == 0:
                ref[key] = (y0h, ch, ft)
            ok = (y0h, ch, ft) == ref[key]
            res["ok"] &= ok
            w = sorted(x["wall"] for x in walls)[len(walls) // 2]
            row = dict(n=n, chunk=c, chunks=walls[0]["chunks"], wall_ms=w * 1e3, tok_s=n / w, dev_ms=np.median([x["dev"] for x in walls]) * 1e3,
                       host_in_ms=np.median([x["host_in"] for x in walls]) * 1e3, max_chunk_ms=max(walls[0]["chunk_ms"]), y0=y0h, cache=ch,
                       tokens=ft, equal_to_whole=ok)
            res["runs"].append(row)
            elog("RUN", json.dumps(row))
    # interleaving: row 1 decodes between the chunks of row 0's prompt
    n0, n1 = 1952, 704
    p0, p1 = prompt(77, n0), prompt(78, n1)
    s.free(0), s.free(1)
    s.prefill(1, p1)
    solo1 = [s.head([1])[0][0]]
    for _ in range(40):
        solo1.append(s.decode({1: solo1[-1]})[0][0])
    s.free(1)
    s.free(0)
    prefill_chunked(s, 0, p0, 0)
    y0w, chw, ftw = hashlib.sha1(s.y0[0].tobytes()).hexdigest()[:16], cache_hash(s, 0), first_tokens(s, 0)
    s.free(0), s.free(1)
    s.prefill(1, p1)
    il = [s.head([1])[0][0]]
    stalls = []

    def between():
        t = time.time()
        il.append(s.decode({1: il[-1]})[0][0])
        stalls.append((time.time() - t) * 1e3)

    r = prefill_chunked(s, 0, p0, 256, between)
    y0c, chc, ftc = hashlib.sha1(s.y0[0].tobytes()).hexdigest()[:16], cache_hash(s, 0), first_tokens(s, 0)
    while len(il) < len(solo1):
        il.append(s.decode({1: il[-1]})[0][0])
    inter = dict(row0_equal=(y0c, chc, ftc) == (y0w, chw, ftw), row1_equal=il[:len(solo1)] == solo1[:len(il)], row1_steps=len(il),
                 chunks=r["chunks"], decode_between_ms=float(np.mean(stalls)), prefill_wall_ms=r["wall"] * 1e3)
    res["interleave"] = inter
    res["ok"] &= inter["row0_equal"] and inter["row1_equal"]
    elog("INTERLEAVE", json.dumps(inter))
    Path(a.out).write_text(json.dumps(res, indent=1))
    elog("ALL EQUAL" if res["ok"] else "MISMATCH")
    s.close()


if __name__ == "__main__":
    main()
