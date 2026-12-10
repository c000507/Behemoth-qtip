#!/usr/bin/env python3
"""End-to-end load against the OpenAI server (streaming): TTFT and inter-token latency percentiles, throughput.

Scenarios
  agent : code-agent style. All streams share a long prefix (system prompt + tools + repo source as tool results,
          --prefix-tokens approx) and send a short unique tail (a question); the prefix is warmed once (prefix cache).
          Every stream sends --reqs requests back to back.
  cold  : like agent but every request has its own prefix (no cache hits): prefill-heavy.
  mixed : --conc decode streams (agent requests, long outputs) while a prefill injector sends cold --inject-tokens
          prompts every --inject-every seconds; reports decode ITL inside / outside prefill bursts and the injected TTFT.

usage: e2e_load.py --port 8031 --conc 1,4,8,16,32 [--scenario agent] [--prefix-tokens 8000] [--max-tokens 256]
                   [--reqs 2] [--temperature 0] [--json out.json]
Prints one line per concurrency level: 'e2e <scenario> conc N: ...' (parsed by summarize.py).
"""
import argparse
import http.client
import json
import os
import random
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", ".."))


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": r}}}
         for n, d, p, r in [
             ("bash", "Run a shell command", {"command": {"type": "string"}}, ["command"]),
             ("read", "Read a file", {"path": {"type": "string"}}, ["path"]),
             ("edit", "Replace text in a file", {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
              ["path", "old", "new"])]]

QUESTIONS = ["Explain what the function at the top of the last file does, in 5 sentences.",
             "Suggest one concrete refactoring of the code above and show the new code.",
             "Write a unit test for one function in the files above.",
             "List three possible bugs in the code above with line references.",
             "Summarise the responsibilities of each file shown above.",
             "Write a docstring for the longest function above.",
             "How would you add logging to the code above? Show the diff.",
             "Which parts of the code above are performance sensitive and why?"]


def source_text(n_chars, salt=0):
    files = []
    for d in ("src", "tools"):
        p = os.path.join(SRC, d)
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                if f.endswith((".cpp", ".py", ".inc", ".hip")):
                    files.append(os.path.join(p, f))
    random.Random(salt).shuffle(files)
    out, n = [], 0
    for f in files:
        t = open(f, errors="replace").read()
        out.append((f, t))
        n += len(t)
        if n >= n_chars:
            break
    return out


def agent_messages(prefix_tokens, salt, tail):
    """system + tool calls reading files (~prefix_tokens tokens, ~3.2 chars per token for code) + a user question."""
    files = source_text(int(prefix_tokens * 3.2), salt)
    budget = int(prefix_tokens * 3.2)
    msgs = [{"role": "system", "content": "You are a coding agent working in /repo. Use the tools when needed; answer concisely."},
            {"role": "user", "content": "I will show you some files of the repository first."}]
    for i, (f, t) in enumerate(files):
        t = t[:max(0, budget)]
        budget -= len(t)
        cid = "c%d" % i
        msgs.append({"role": "assistant", "content": None,
                     "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": f})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": t})
        if budget <= 0:
            break
    msgs.append({"role": "user", "content": tail})
    return msgs


class Req:
    __slots__ = ("t0", "t_first", "times", "ntok", "cached", "prompt", "err", "kind", "finish")

    def __init__(self, kind):
        self.kind = kind
        self.t0 = self.t_first = None
        self.times = []
        self.ntok = 0
        self.cached = 0
        self.prompt = 0
        self.err = None
        self.finish = None


def stream_req(host, port, model, msgs, max_tokens, temperature, kind="agent", tools=None, timeout=1800):
    r = Req(kind)
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens, "stream": True, "temperature": temperature,
            "stream_options": {"include_usage": True}, "reasoning_effort": "off"}
    if tools:
        body["tools"] = tools
    try:
        c = http.client.HTTPConnection(host, port, timeout=timeout)
        r.t0 = time.time()
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        resp = c.getresponse()
        if resp.status != 200:
            r.err = "HTTP %d %s" % (resp.status, resp.read()[:200])
            return r
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                u = d["usage"]
                r.ntok = u.get("completion_tokens", r.ntok)
                r.prompt = u.get("prompt_tokens", 0)
                r.cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            ch = d.get("choices") or []
            if not ch:
                continue
            if ch[0].get("finish_reason"):
                r.finish = ch[0]["finish_reason"]
            dl = ch[0].get("delta") or {}
            if dl.get("content") or dl.get("reasoning_content") or dl.get("tool_calls"):
                now = time.time()
                if r.t_first is None:
                    r.t_first = now
                r.times.append(now)
        c.close()
    except Exception as e:  # noqa: BLE001
        r.err = repr(e)
    return r


def summarize(reqs, wall, label):
    ok = [r for r in reqs if r.err is None and r.t_first is not None]
    errs = len(reqs) - len(ok)
    ttft = [r.t_first - r.t0 for r in ok]
    itl = []
    tpot = []
    for r in ok:
        itl += [b - a for a, b in zip(r.times, r.times[1:])]
        if r.ntok > 1 and len(r.times) > 1:
            tpot.append((r.times[-1] - r.t_first) / (r.ntok - 1))
    ntok = sum(r.ntok for r in ok)
    ptok = sum(r.prompt for r in ok)
    cached = sum(r.cached for r in ok)
    s = {"label": label, "requests": len(reqs), "errors": errs, "wall_s": wall, "out_tokens": ntok, "out_tok_s": ntok / wall if wall else 0,
         "prompt_tokens": ptok, "cached_tokens": cached,
         "ttft_p50": pct(ttft, 50), "ttft_p95": pct(ttft, 95), "ttft_p99": pct(ttft, 99), "ttft_max": max(ttft) if ttft else float("nan"),
         "itl_p50_ms": 1e3 * pct(itl, 50), "itl_p95_ms": 1e3 * pct(itl, 95), "itl_p99_ms": 1e3 * pct(itl, 99),
         "tpot_ms_med": 1e3 * statistics.median(tpot) if tpot else float("nan"),
         "per_stream_tok_s_med": statistics.median([1e3 / max(1e-9, x * 1e3) for x in tpot]) if tpot else float("nan")}
    return s


def fmt(s):
    return ("%s: %d req (%d err), %.1f s, %d out tok -> %.1f tok/s agg, per-stream %.1f tok/s (TPOT %.2f ms); "
            "TTFT p50 %.3f p95 %.3f p99 %.3f max %.3f s; ITL p50 %.1f p95 %.1f p99 %.1f ms; prompt %d tok, cached %d") % (
        s["label"], s["requests"], s["errors"], s["wall_s"], s["out_tokens"], s["out_tok_s"], s["per_stream_tok_s_med"], s["tpot_ms_med"],
        s["ttft_p50"], s["ttft_p95"], s["ttft_p99"], s["ttft_max"], s["itl_p50_ms"], s["itl_p95_ms"], s["itl_p99_ms"],
        s["prompt_tokens"], s["cached_tokens"])


def run_level(a, conc, scenario):
    reqs = []
    lock = threading.Lock()

    def stream(i):
        for j in range(a.reqs):
            tail = "[%d.%d] %s" % (i, j, QUESTIONS[(i + j) % len(QUESTIONS)])
            salt = 0 if scenario == "agent" else 1000 + conc * 100 + i * 10 + j + a.salt
            r = stream_req(a.host, a.port, a.model, agent_messages(a.prefix_tokens, salt, tail), a.max_tokens, a.temperature,
                           tools=TOOLS)
            with lock:
                reqs.append(r)
    t0 = time.time()
    th = [threading.Thread(target=stream, args=(i,)) for i in range(conc)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return reqs, time.time() - t0


def run_mixed(a, conc):
    """conc long-output decode streams + a cold-prefill injector."""
    stop = threading.Event()
    dec, inj = [], []
    lock = threading.Lock()

    def dstream(i):
        j = 0
        while not stop.is_set():
            r = stream_req(a.host, a.port, a.model, agent_messages(a.prefix_tokens, 0, "[m%d.%d] %s" % (i, j, QUESTIONS[(i + j) % 8])),
                           a.max_tokens, a.temperature, tools=TOOLS)
            j += 1
            with lock:
                dec.append(r)

    def injector():
        k = 0
        while not stop.is_set():
            r = stream_req(a.host, a.port, a.model, agent_messages(a.inject_tokens, 5000 + k + a.salt, "Summarise the files above."), 16,
                           a.temperature, kind="inject", tools=TOOLS)
            k += 1
            with lock:
                inj.append(r)
            stop.wait(a.inject_every)
    shorts = []

    def shorter():  # short cold prompts (~300 tokens, 16 out) every 2 s: their TTFT while long prefills and decodes share the GPUs
        k = 0
        while not stop.is_set():
            msgs = [{"role": "user", "content": "[s%d.%d] " % (a.salt, k) + " ".join(QUESTIONS) + " Answer the first question briefly."}]
            r = stream_req(a.host, a.port, a.model, msgs, 16, a.temperature, kind="short")
            k += 1
            with lock:
                shorts.append(r)
            stop.wait(2.0)
    t0 = time.time()
    th = [threading.Thread(target=dstream, args=(i,)) for i in range(conc)]
    for t in th:
        t.start()
    time.sleep(3)
    ti = threading.Thread(target=injector)
    ti.start()
    tsh = threading.Thread(target=shorter)
    tsh.start()
    time.sleep(a.mixed_s)
    stop.set()
    for t in th + [ti, tsh]:
        t.join()
    wall = time.time() - t0
    # decode ITL inside injected prefill windows (t_send .. t_first of an injected request) vs outside
    wins = [(r.t0, r.t_first) for r in inj if r.t_first]
    inside, outside = [], []
    for r in dec:
        if r.err:
            continue
        for x, y in zip(r.times, r.times[1:]):
            (inside if any(w0 <= y <= w1 for w0, w1 in wins) else outside).append(y - x)
    s = summarize(dec, wall, "e2e mixed conc %d decode" % conc)
    si = summarize(inj, wall, "e2e mixed conc %d inject %d tok" % (conc, a.inject_tokens))
    s["itl_in_prefill_p50_ms"] = 1e3 * pct(inside, 50)
    s["itl_in_prefill_p99_ms"] = 1e3 * pct(inside, 99)
    s["itl_outside_p50_ms"] = 1e3 * pct(outside, 50)
    s["itl_outside_p99_ms"] = 1e3 * pct(outside, 99)
    ss = summarize(shorts, wall, "e2e mixed conc %d short prompts" % conc)
    return s, si, ss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8031)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--conc", default="1,4,8,16,32")
    ap.add_argument("--scenario", default="agent", choices=["agent", "cold", "mixed"])
    ap.add_argument("--prefix-tokens", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reqs", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--inject-tokens", type=int, default=16000)
    ap.add_argument("--inject-every", type=float, default=4.0)
    ap.add_argument("--mixed-s", type=float, default=60.0)
    ap.add_argument("--salt", type=int, default=int(time.time()) % 100000)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    res = []
    if a.scenario == "agent":  # warm the shared prefix (prefix cache)
        stream_req(a.host, a.port, a.model, agent_messages(a.prefix_tokens, 0, "Say OK."), 4, 0.0, tools=TOOLS)
    for conc in [int(x) for x in a.conc.split(",")]:
        if a.scenario == "mixed":
            s, si, ss = run_mixed(a, conc)
            print(fmt(s) + "; decode ITL inside prefill p50 %.1f p99 %.1f ms, outside p50 %.1f p99 %.1f ms" % (
                s["itl_in_prefill_p50_ms"], s["itl_in_prefill_p99_ms"], s["itl_outside_p50_ms"], s["itl_outside_p99_ms"]), flush=True)
            print(fmt(si), flush=True)
            print(fmt(ss), flush=True)
            res += [s, si, ss]
            continue
        reqs, wall = run_level(a, conc, a.scenario)
        s = summarize(reqs, wall, "e2e %s conc %d" % (a.scenario, conc))
        print(fmt(s), flush=True)
        for r in reqs:
            if r.err:
                print("  error:", r.err, flush=True)
        res.append(s)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
