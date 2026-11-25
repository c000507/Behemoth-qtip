#!/usr/bin/env python3
"""Prefix-cache benchmarks / replay client for tools/qwen_openai_server.py (docs/QWEN35_STATUS.md "Prefix cache").

Modes (all greedy, streaming, TTFT = first content/reasoning/tool delta):
  turn2  --lens 2000,8000,32000,100000 : turn 1 = unique session line + ~L tokens of file text (32 new tokens),
                                         turn 2 = turn 1 + reply + a short question; prints both TTFTs.
  agent  --target 100000               : agentic tool loop: system prompt + tools, a task, then the model's
                                         tool calls answered with real file contents (growing history) until
                                         the prompt reaches the target; per turn prompt / cached tokens / TTFT /
                                         output; --dump FILE writes the turns (compare cache on vs off with --compare).
  itl    --streams 4                   : background streams decode while turn-2 requests (restores) and long
                                         prompts (saves) run; inter-token latency percentiles per window.
Text comes from --corpus (files, default the runtime sources).
"""
import argparse
import glob
import hashlib
import json
import os
import random
import statistics
import threading
import time
import urllib.request


def stream_chat(url, body, timeout=3600):
    """-> dict(ttft, times[], text, tool_calls, usage)."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    out = {"ttft": None, "times": [], "text": "", "reasoning": "", "tool_calls": [], "usage": {}, "finish": None}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: "):
                continue
            d = line[6:]
            if d == b"[DONE]":
                break
            j = json.loads(d)
            if j.get("usage"):
                out["usage"] = j["usage"]
            for ch in j.get("choices", []):
                de = ch.get("delta", {})
                got = False
                if de.get("content"):
                    out["text"] += de["content"]
                    got = True
                if de.get("reasoning_content"):
                    out["reasoning"] += de["reasoning_content"]
                    got = True
                for tc in de.get("tool_calls") or []:
                    got = True
                    i = tc.get("index", 0)
                    while len(out["tool_calls"]) <= i:
                        out["tool_calls"].append({"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    o = out["tool_calls"][i]
                    if tc.get("id"):
                        o["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        o["function"]["name"] = fn["name"]
                    if fn.get("arguments"):
                        o["function"]["arguments"] += fn["arguments"]
                if got:
                    now = time.time()
                    if out["ttft"] is None:
                        out["ttft"] = now - t0
                    out["times"].append(now)
                if ch.get("finish_reason"):
                    out["finish"] = ch["finish_reason"]
    out["total"] = time.time() - t0
    return out


def corpus_text(paths, nchars, seed=0):
    files = []
    for p in paths:
        files += sorted(glob.glob(p, recursive=True))
    files = [f for f in files if os.path.isfile(f)]
    rnd = random.Random(seed)
    rnd.shuffle(files)
    out, n = [], 0
    for f in files:
        try:
            t = open(f, errors="replace").read()
        except OSError:
            continue
        out.append(f"=== {f} ===\n{t}\n")
        n += len(t)
        if n >= nchars:
            break
    return "".join(out)[:nchars]


def get_stats(url):
    try:
        with urllib.request.urlopen(url + "/stats", timeout=10) as r:
            return json.loads(r.read()).get("prefix_cache", {})
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def mode_turn2(a):
    rows = []
    for L in [int(x) for x in a.lens.split(",")]:
        sess = f"Session {random.randrange(1 << 30):08x}. "
        text = corpus_text(a.corpus, int(L * a.chars_per_token), seed=L)
        m1 = [{"role": "user", "content": sess + "Read this:\n" + text + "\nWhat is this code about? One sentence."}]
        body = {"model": "x", "max_tokens": 32, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        r1 = stream_chat(a.url, dict(body, messages=m1))
        m2 = m1 + [{"role": "assistant", "content": r1["text"]},
                   {"role": "user", "content": "Summarize the code so far in one sentence."}]
        r2 = stream_chat(a.url, dict(body, messages=m2))
        u1, u2 = r1["usage"], r2["usage"]
        rows.append((L, u1.get("prompt_tokens"), r1["ttft"], u2.get("prompt_tokens"),
                     (u2.get("prompt_tokens_details") or {}).get("cached_tokens"), r2["ttft"]))
        print(f"turn1 {u1.get('prompt_tokens')} tok ttft {r1['ttft']:.2f}s | turn2 {u2.get('prompt_tokens')} tok, cached "
              f"{(u2.get('prompt_tokens_details') or {}).get('cached_tokens')}, ttft {r2['ttft']:.2f}s", flush=True)
    print(json.dumps({"turn2": rows, "stats": get_stats(a.url)}))


TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a source file of the repository and return its contents.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "file path"}},
                   "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "grep", "description": "Search the repository for a regular expression; returns matching lines.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}}]


def mode_agent(a):
    files = []
    for p in a.corpus:
        files += sorted(glob.glob(p, recursive=True))
    files = [f for f in files if os.path.isfile(f)]
    rnd = random.Random(7)
    sysmsg = ("You are a coding agent working in a C++/HIP inference runtime repository. Use the tools to read files "
              "before answering. Always call exactly one tool per turn until told to stop. Be brief.\n" +
              corpus_text(a.corpus, int(a.system_tokens * a.chars_per_token), seed=99))
    msgs = [{"role": "system", "content": sysmsg},
            {"role": "user", "content": f"[run {a.tag}] Review the prefix cache and DeltaNet code paths of this runtime. "
                                        "Read the relevant files one by one with read_file."}]
    turns = []
    order = list(files)
    rnd.shuffle(order)
    fi = 0
    while True:
        body = {"model": "x", "max_tokens": a.max_tokens, "temperature": 0, "tools": TOOLS, "messages": msgs,
                "chat_template_kwargs": {"enable_thinking": a.thinking}}
        r = stream_chat(a.url, body)
        u = r["usage"]
        pt, ct = u.get("prompt_tokens", 0), (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        out = r["reasoning"] + "|" + r["text"] + "|" + json.dumps([t["function"] for t in r["tool_calls"]])
        turns.append({"prompt": pt, "cached": ct, "ttft": r["ttft"], "total": r["total"],
                      "completion": u.get("completion_tokens"), "out": out,
                      "hash": hashlib.sha1(out.encode()).hexdigest()[:12]})
        print(f"turn {len(turns):2d}: prompt {pt:6d} cached {ct:6d} ttft {r['ttft'] or 0:7.2f}s total {r['total']:6.1f}s "
              f"out {u.get('completion_tokens')} tok {turns[-1]['hash']} calls {[t['function']['name'] for t in r['tool_calls']]}",
              flush=True)
        if pt >= a.target or len(turns) >= a.max_turns:
            break
        # the assistant turn as an OpenAI client sends it back (reasoning dropped, tool calls as JSON strings)
        am = {"role": "assistant", "content": r["text"]}
        if r["tool_calls"]:
            am["tool_calls"] = r["tool_calls"]
        msgs.append(am)
        # tool result: the requested file if it exists, else the next corpus file (real code, 1-8k tokens)
        content = None
        for tc in r["tool_calls"]:
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except ValueError:
                args = {}
            path = args.get("path", "")
            if path and os.path.isfile(path) and os.path.getsize(path) < 60000:
                content = open(path, errors="replace").read()
        if content is None:
            f = order[fi % len(order)]
            fi += 1
            content = f"(file {f})\n" + open(f, errors="replace").read()[:int(a.result_tokens * a.chars_per_token)]
        if r["tool_calls"]:
            for tc in r["tool_calls"]:
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": content})
                content = "(see above)"
        else:
            msgs.append({"role": "user", "content": "Continue: call read_file on the next relevant file.\n" + content})
    hits = [t for t in turns[1:] if t["cached"]]
    print(f"agent: {len(turns)} turns, final prompt {turns[-1]['prompt']}, later turns with a hit {len(hits)}/{len(turns) - 1}, "
          f"cached/prompt {sum(t['cached'] for t in turns) / max(1, sum(t['prompt'] for t in turns)):.3f}, "
          f"ttft mean {statistics.mean(t['ttft'] or 0 for t in turns):.2f}s")
    print(json.dumps({"stats": get_stats(a.url)}))
    if a.dump:
        json.dump(turns, open(a.dump, "w"), indent=1)


def mode_itl(a):
    stop = threading.Event()
    gaps = []  # (time, gap)
    lock = threading.Lock()

    def bg(i):
        while not stop.is_set():
            body = {"model": "x", "max_tokens": 1500, "temperature": 0.8, "seed": i,
                    "messages": [{"role": "user", "content": f"Stream {i}: write a long story about a lighthouse keeper."}],
                    "chat_template_kwargs": {"enable_thinking": False}}
            r = stream_chat(a.url, body)
            with lock:  # step gaps: MTP emits several tokens per step (SSE chunks < 3 ms apart = one step)
                last = None
                for t in r["times"]:
                    if last is not None and t - last >= 0.003:
                        gaps.append((t, t - last))
                    if last is None or t - last >= 0.003:
                        last = t

    th = [threading.Thread(target=bg, args=(i,), daemon=True) for i in range(a.streams)]
    for t in th:
        t.start()
    time.sleep(15)
    events = []
    for L in [int(x) for x in a.lens.split(",")]:
        sess = f"Session {random.randrange(1 << 30):08x}. "
        text = corpus_text(a.corpus, int(L * a.chars_per_token), seed=L + 1)
        m1 = [{"role": "user", "content": sess + text + "\nOne sentence: what is this?"}]
        body = {"model": "x", "max_tokens": 1, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.time()
        r1 = stream_chat(a.url, dict(body, messages=m1))
        t1 = time.time()
        events.append(("cold prefill + save", L, t0, t1))
        time.sleep(8)
        m2 = m1 + [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": "Again, shorter."}]
        t2 = time.time()
        r2 = stream_chat(a.url, dict(body, messages=m2))
        t3 = time.time()
        events.append((f"restore (cached {(r2['usage'].get('prompt_tokens_details') or {}).get('cached_tokens')})", L, t2, t3))
        time.sleep(8)
    stop.set()

    def pct(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")

    with lock:
        allg = [g for _, g in gaps]
        base = [g for t, g in gaps if not any(e[2] - 0.5 <= t <= e[3] + 0.5 for e in events)]
        print(f"ITL all: p50 {pct(allg, .5) * 1e3:.1f} p90 {pct(allg, .9) * 1e3:.1f} p99 {pct(allg, .99) * 1e3:.1f} ms "
              f"({len(allg)} gaps); outside events p50 {pct(base, .5) * 1e3:.1f} p90 {pct(base, .9) * 1e3:.1f} "
              f"max {max(base) * 1e3 if base else 0:.0f} ms")
        for name, L, t0, t1 in events:
            w = [g for t, g in gaps if t0 <= t <= t1 + 0.2]
            print(f"  {name:28s} L {L:6d}: {t1 - t0:6.2f}s, ITL in window p50 {pct(w, .5) * 1e3:.1f} max "
                  f"{max(w) * 1e3 if w else 0:.0f} ms ({len(w)} gaps)")
    print(json.dumps({"stats": get_stats(a.url)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["turn2", "agent", "itl", "compare"])
    ap.add_argument("--url", default="http://127.0.0.1:8027")
    ap.add_argument("--corpus", nargs="+", default=["src_tree/runtime/src/*.cpp", "src_tree/runtime/src/*.hip",
                                                    "src_tree/runtime/include/behemoth/*.hpp"])
    ap.add_argument("--chars-per-token", type=float, default=3.2)
    ap.add_argument("--lens", default="2000,8000,32000,100000")
    ap.add_argument("--target", type=int, default=100000)
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--system-tokens", type=int, default=6000)
    ap.add_argument("--result-tokens", type=int, default=6000)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--tag", default="a")
    ap.add_argument("--dump")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.mode == "turn2":
        mode_turn2(a)
    elif a.mode == "agent":
        mode_agent(a)
    elif a.mode == "itl":
        mode_itl(a)
    else:
        x, y = (json.load(open(f)) for f in a.compare)
        same = sum(1 for p, q in zip(x, y) if p["hash"] == q["hash"])
        print(f"compare: {len(x)} / {len(y)} turns, identical outputs {same} of {min(len(x), len(y))}")
        for i, (p, q) in enumerate(zip(x, y)):
            print(f"  turn {i + 1:2d}: prompt {p['prompt']:6d}/{q['prompt']:6d} cached {p['cached']:6d}/{q['cached']:6d} "
                  f"ttft {p['ttft'] or 0:6.2f}/{q['ttft'] or 0:6.2f}s {'same' if p['hash'] == q['hash'] else 'DIFF'}")


if __name__ == "__main__":
    main()
