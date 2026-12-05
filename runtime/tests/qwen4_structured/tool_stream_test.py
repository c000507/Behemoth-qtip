#!/usr/bin/env python3
"""Streaming tool-call checks for the Qwen4 server: SSE gaps, incremental arguments == non-stream, openai client,
parallel calls, tool call after thinking, long cold prefill keep-alive, structured outputs unaffected.
usage: tool_stream_test.py [--port 8031] [--only long,openai,parallel,think,prefill,so]"""
import argparse, http.client, json, random, sys, time, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8031)
ap.add_argument("--only", default="long,openai,parallel,think,prefill,so"); ap.add_argument("--prefill-chars", type=int, default=240000)
a = ap.parse_args(); only = a.only.split(","); fails = 0
WRITE = {"type": "function", "function": {"name": "write_file", "description": "Write a file",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}
EXTRA = [WRITE, {"type": "function", "function": {"name": "get_weather", "description": "weather", "parameters": {"type": "object",
         "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]

def stream_raw(body):
    """-> (events: parsed data objects, max_gap_s, first_byte_s, n_keepalive, total_s)"""
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=900)
    t0 = time.time(); c.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=True)), {"Content-Type": "application/json"})
    r = c.getresponse(); last = t0; gaps = []; ev = []; ka = 0; first = None
    while True:
        line = r.fp.readline()
        now = time.time()
        if not line: break
        if first is None: first = now - t0
        gaps.append(now - last); last = now
        line = line.decode().strip()
        if line.startswith(":"): ka += 1
        elif line.startswith("data: ") and line != "data: [DONE]": ev.append(json.loads(line[6:]))
    return ev, max(gaps), first, ka, time.time() - t0

def accum(events):
    calls = {}; content = ""; fin = None
    for o in events:
        for ch in o["choices"]:
            d = ch["delta"]; content += d.get("content") or ""; fin = ch.get("finish_reason") or fin
            for tc in d.get("tool_calls") or []:
                c = calls.setdefault(tc["index"], {"id": None, "name": None, "args": ""})
                if tc.get("id"): c["id"] = tc["id"]
                f = tc.get("function") or {}
                if f.get("name"): c["name"] = f["name"]
                c["args"] += f.get("arguments") or ""
    return [calls[i] for i in sorted(calls)], content, fin

def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())

def ok(cond, msg):
    global fails
    print(("PASS " if cond else "FAIL ") + msg, flush=True); fails += (not cond)

if "long" in only:
    body = {"messages": [{"role": "user", "content": "Write a complete, long single-file HTML5 snake game with CSS and JavaScript (at least 700 lines, with comments, "
            "a scoreboard, levels, sound toggle and a settings panel). Save it with write_file as /app/index.html. Output only the tool call."}],
            "tools": [WRITE], "tool_choice": "required", "temperature": 0, "max_tokens": 9000, "chat_template_kwargs": {"enable_thinking": False}}
    ev, gap, first, ka, tot = stream_raw(body)
    calls, content, fin = accum(ev)
    n = ev[-1].get("usage") or {}
    print(f"long: {tot:.1f}s total, first byte {first:.2f}s, max gap {gap:.2f}s, keepalives {ka}, chunks {len(ev)}, args chars {sum(len(c['args']) for c in calls)}, finish {fin}")
    ok(gap < 4.0, "max SSE gap < 4 s")
    ok(len(calls) == 1 and calls[0]["name"] == "write_file" and fin == "tool_calls", "one write_file call, finish tool_calls")
    try:
        sa = json.loads(calls[0]["args"]); ok(True, f"streamed arguments parse as JSON ({len(sa['content'])} chars content)")
    except Exception as e:
        sa = None; ok(False, f"streamed arguments JSON: {e}")
    ns = post(dict(body, stream=False))
    na = ns["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    print("completion tokens (non-stream)", ns["usage"]["completion_tokens"])
    ok(calls[0]["args"] == na, "streamed arguments == non-stream arguments (string equal)")
    if calls[0]["args"] != na: print("  parsed equal:", sa == json.loads(na))

if "openai" in only:
    from openai import OpenAI
    cl = OpenAI(base_url=f"http://127.0.0.1:{a.port}/v1", api_key="x")
    msgs = [{"role": "user", "content": "Create /tmp/a.txt containing the words hello world, and tell me the weather in Paris for 3 days."}]
    st = cl.chat.completions.create(model="m", messages=msgs, tools=EXTRA, temperature=0, stream=True, max_tokens=3000, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    acc = {}; fin = None
    for chunk in st:
        for ch in chunk.choices:
            fin = ch.finish_reason or fin
            for tc in ch.delta.tool_calls or []:
                c = acc.setdefault(tc.index, {"name": "", "args": ""}); c["name"] += tc.function.name or ""; c["args"] += tc.function.arguments or ""
    ns = cl.chat.completions.create(model="m", messages=msgs, tools=EXTRA, temperature=0, max_tokens=3000, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    nc = [(t.function.name, json.loads(t.function.arguments)) for t in ns.choices[0].message.tool_calls or []]
    sc = [(acc[i]["name"], json.loads(acc[i]["args"])) for i in sorted(acc)]
    print("openai stream:", sc, fin); print("openai non-stream:", nc)
    ok(len(sc) >= 2 and fin == "tool_calls", "openai-python stream: parallel calls parsed, finish tool_calls")
    ok(sc == nc, "openai-python stream == non-stream")

if "parallel" in only:
    body = {"messages": [{"role": "user", "content": "Get the weather for Paris (3 days) and for Berlin (1 day), and write 'x' to /tmp/x.txt. Use three tool calls."}],
            "tools": EXTRA, "temperature": 0, "max_tokens": 3000, "chat_template_kwargs": {"enable_thinking": False}}
    ev, gap, first, ka, tot = stream_raw(body); calls, content, fin = accum(ev)
    ns = post(dict(body, stream=False))["choices"][0]["message"]["tool_calls"]
    print("parallel:", [(c["name"], c["args"]) for c in calls])
    ok(len(calls) == len(ns) and len(calls) >= 3 and all(c["id"] for c in calls) and len({c["id"] for c in calls}) == len(calls), f"{len(calls)} parallel calls, unique ids")
    ok([json.loads(c["args"]) for c in calls] == [json.loads(t["function"]["arguments"]) for t in ns], "parallel args == non-stream")

if "think" in only:
    body = {"messages": [{"role": "user", "content": "What is the weather in Tokyo? Think about it first, then call the tool."}], "tools": EXTRA,
            "temperature": 0.6, "max_tokens": 4000}
    ev, gap, first, ka, tot = stream_raw(body); calls, content, fin = accum(ev)
    rs = "".join((ch["delta"].get("reasoning_content") or "") for o in ev for ch in o["choices"])
    print(f"think: reasoning {len(rs)} chars, calls {[(c['name'], c['args']) for c in calls]} finish {fin}")
    ok(len(rs) > 0 and len(calls) >= 1 and fin == "tool_calls" and json.loads(calls[0]["args"]).get("city"), "tool call after thinking (streamed)")

if "prefill" in only:
    rnd = random.Random(time.time()); words = ["alpha", "bravo", "delta", "omega", "river", "stone", "cloud", "light", "forest", "metal", "garden", "window"]
    text = " ".join(rnd.choice(words) + str(rnd.randint(0, 99999)) for _ in range(a.prefill_chars // 9))
    body = {"messages": [{"role": "user", "content": text + "\n\nHow many sentences did the text above have? Answer in one word."}], "temperature": 0, "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False}}
    ev, gap, first, ka, tot = stream_raw(body)
    print(f"prefill: {tot:.1f}s total, first byte {first:.2f}s, max gap {gap:.2f}s, keepalives {ka}, prompt tokens {(ev[-1].get('usage') or {}).get('prompt_tokens')}")
    ok(gap < 4.0, "long cold prefill: max SSE gap < 4 s" + (" (prefill was < 4 s: weak test)" if tot < 4 else ""))

if "so" in only:
    sch = {"type": "object", "properties": {"a": {"type": "integer", "minimum": 1, "maximum": 5}, "b": {"enum": ["x", "y"]}}, "required": ["a", "b"], "additionalProperties": False}
    body = {"messages": [{"role": "user", "content": "Give me a and b."}], "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": sch}},
            "temperature": 0.5, "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}}
    ev, gap, first, ka, tot = stream_raw(body); calls, content, fin = accum(ev)
    try: v = json.loads(content); good = v["a"] in range(1, 6) and v["b"] in ("x", "y")
    except Exception: good = False
    ok(good, f"structured output stream unaffected ({content!r})")
print("FAILS", fails); sys.exit(1 if fails else 0)
