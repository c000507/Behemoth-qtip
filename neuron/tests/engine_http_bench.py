#!/usr/bin/env python3
"""Streaming load client for neuron_server (OpenAI chat API): N concurrent requests of mixed prompt length, per-request TTFT, tokens/s per
stream, aggregate tokens/s, and the engine's /metrics. Prompts are real text (files of --text-dir, cut by characters to a target size).

  engine_http_bench.py --url http://127.0.0.1:18080 --text-dir DIR --conc 4 --lens 224,704,1312,1952 --max-tokens 64 --out result.json
Each request is greedy (temperature 0). The same --lens / --seed give the same prompts for every backend, so the completions can be
compared: the output JSON has the full completion text per request. --cancel i:n cancels request i (closes its socket) after n chunks.
"""
import argparse
import http.client
import json
import threading
import time
from pathlib import Path
from urllib.parse import urlparse


def texts(d):
    return [p.read_text() for p in sorted(Path(d).glob("*.txt"))]


def make_prompt(corpus, i, n_tokens, cpt=3.3, rd=0, start_chars=None):
    t = corpus[i % len(corpus)]
    chars = int(n_tokens * cpt) - 60              # cpt chars per token (calibrate with usage.prompt_tokens); the chat template adds ~20 tokens
    # another slice per round: no prefix-cache hits; start_chars (calibration): the slice start is computed for that length, so the text is a prefix of the same slice
    sc = start_chars if start_chars is not None else chars
    start = ((i // len(corpus)) + 5 * rd) * 997 % max(1, len(t) - sc) if len(t) > sc else 0
    return f"Continue and summarise the following text.\n\n{t[start:start + chars]}"


def probe_tokens(url, prompt, model="model"):
    """prompt_tokens the server counts for this message (non-streaming, max_tokens 1)."""
    u = urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps({"model": model, "temperature": 0, "max_tokens": 1,
                                                          "messages": [{"role": "user", "content": prompt}]}), {"Content-Type": "application/json"})
    r = c.getresponse()
    j = json.loads(r.read())
    c.close()
    return (j.get("usage") or {}).get("prompt_tokens")


def calibrated_prompt(url, corpus, i, n_tokens, rd, cpt, tol=0.015):
    """make_prompt scaled until the server counts n_tokens * (1 - tol) .. n_tokens prompt tokens (texts differ a lot in chars per token)."""
    sc = int(n_tokens * 3.9) - 60                 # the slice start is fixed for this target; only the length changes (tokens are monotone in it)
    for _ in range(6):
        p = make_prompt(corpus, i, n_tokens, cpt, rd, start_chars=sc)
        n = probe_tokens(url, p)
        if n is not None and n_tokens * (1 - tol) <= n <= n_tokens:
            return p
        cpt = cpt * (n_tokens * (1 - tol / 2) / n) if n else cpt * 0.75       # None: the server refused the probe (context limit)
    return p


def one(url, body, idx, res, cancel_after=None):
    u = urlparse(url)
    t0 = time.time()
    r = {"i": idx, "t_start": t0, "chunks": 0, "text": "", "ttft": None, "t_last": None}
    try:
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        resp = c.getresponse()
        r["status"] = resp.status
        buf = b""
        done = False
        while not done:
            chunk = resp.read1(65536)
            if not chunk:
                break
            buf += chunk
            while b"\n\n" in buf:
                ev, buf = buf.split(b"\n\n", 1)
                for line in ev.split(b"\n"):
                    if not line.startswith(b"data: "):
                        continue
                    d = line[6:]
                    if d == b"[DONE]":
                        done = True
                        continue
                    j = json.loads(d)
                    if j.get("usage"):
                        r["usage"] = j["usage"]
                        r["timings"] = j.get("timings")
                    for ch in j.get("choices", []):
                        c_ = ch.get("delta", {}).get("content")
                        if c_:
                            now = time.time()
                            if r["ttft"] is None:
                                r["ttft"] = now - t0
                            r["t_last"] = now
                            r["chunks"] += 1
                            r.setdefault("ts", []).append(round(now - t0, 4))      # arrival time of every content chunk (inter-token gaps)
                            r["text"] += c_
                        if ch.get("finish_reason"):
                            r["finish"] = ch["finish_reason"]
            if cancel_after and r["chunks"] >= cancel_after:
                r["cancelled_by_client"] = True
                break
        c.close()
    except Exception as e:  # noqa: BLE001
        r["error"] = f"{type(e).__name__}: {e}"
    r["t_end"] = time.time()
    res[idx] = r


def get(url, path):
    u = urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
    c.request("GET", path)
    return json.loads(c.getresponse().read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--text-dir", required=True)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--lens", default="224,704,1312,1952")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=1, help="repeat the whole set this many times in sequence (steady state)")
    ap.add_argument("--cancel", default="", help="i:n,... cancel request i after n content chunks")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="model")
    ap.add_argument("--salt", type=int, default=0, help="shifts the text slices (distinct prompts per invocation: no prefix-cache hits)")
    ap.add_argument("--only", default="", help="send only these request indices (same prompts as in the full set, e.g. to test row independence)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--calibrate", action="store_true", help="probe the server's token count and rescale each prompt to the target (prompt_tokens in [0.985, 1] x len)")
    ap.add_argument("--cpt", type=float, default=3.3, help="characters per token of the corpus")
    a = ap.parse_args()
    corpus = texts(a.text_dir)
    lens = [int(x) for x in a.lens.split(",")]
    only = {int(x) for x in a.only.split(",") if x}
    cancels = {int(x.split(":")[0]): int(x.split(":")[1]) for x in a.cancel.split(",") if x}
    results = []
    m0 = get(a.url, "/metrics")
    for rd in range(a.rounds):
        res = [None] * a.conc
        th = []
        for i in range(a.conc):
            if only and i not in only:
                res[i] = {"i": i, "skipped": True, "chunks": 0, "ttft": None, "t_last": None, "t_start": 0}
                continue
            body = {"model": a.model, "stream": True, "temperature": a.temperature, "top_p": a.top_p, "max_tokens": a.max_tokens,
                    "stream_options": {"include_usage": True},
                    "messages": [{"role": "user", "content": (calibrated_prompt(a.url, corpus, i, lens[i % len(lens)], rd + a.salt, a.cpt) if a.calibrate
                                                                    else make_prompt(corpus, i, lens[i % len(lens)], a.cpt, rd + a.salt))}]}
            th.append(threading.Thread(target=one, args=(a.url, body, i, res, cancels.get(i))))
        t0 = time.time()
        for t in th:
            t.start()
        for t in th:
            t.join()
        wall = time.time() - t0
        toks = 0
        res = [r for r in res if not r.get("skipped")]
        for r in res:
            n = (r.get("usage") or {}).get("completion_tokens", r["chunks"])
            r["completion_tokens"] = n
            toks += n
            if r.get("ttft") is not None and r.get("t_last") and n > 1:
                r["tok_s"] = (n - 1) / (r["t_last"] - r["t_start"] - r["ttft"])
        results.append({"round": rd, "wall": wall, "tokens": toks, "agg_tok_s": toks / wall, "requests": res})
        ok = [r for r in res if r.get("tok_s")]
        print(f"round {rd}: conc {a.conc} wall {wall:.2f}s tokens {toks} aggregate {toks / wall:.1f} tok/s; "
              f"TTFT " + " ".join(f"{r['ttft'] * 1e3:.0f}" for r in res if r.get("ttft")) + " ms; per-stream tok/s "
              + " ".join(f"{r['tok_s']:.1f}" for r in ok) + f"; prompt tokens " + " ".join(str((r.get('usage') or {}).get('prompt_tokens')) for r in res)
              + (f"; errors {[r['error'] for r in res if r.get('error')]}" if any(r.get("error") for r in res) else ""), flush=True)
    m1 = get(a.url, "/metrics")
    Path(a.out).write_text(json.dumps({"args": vars(a), "rounds": results, "metrics_before": m0, "metrics_after": m1}))


if __name__ == "__main__":
    main()
