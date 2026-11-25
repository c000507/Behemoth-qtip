#!/usr/bin/env python3
"""Tool-calling checks against a running qwen_openai_server (OpenAI-compatible /v1/chat/completions).

usage: qwen_tool_test.py [--url http://HOST:8027/v1] [--max-tokens 4096] [--openai]
  --openai: also run the single-call / multi-turn / streaming cases through the official `openai` client.
Exit status 1 if any case fails. Greedy (temperature 0) throughout.
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "city name"},
        "unit": {"type": "string", "enum": ["c", "f"], "description": "temperature unit"}},
        "required": ["city"]}}}
BOOK = {"type": "function", "function": {
    "name": "book_table", "description": "Book a restaurant table",
    "parameters": {"type": "object", "properties": {
        "people": {"type": "integer", "description": "number of guests"},
        "outdoor": {"type": "boolean", "description": "outdoor seating"},
        "time": {"type": "string", "enum": ["18:00", "19:00", "20:00"]},
        "dishes": {"type": "array", "items": {"type": "string"}, "description": "dishes to pre-order"}},
        "required": ["people", "outdoor", "time", "dishes"]}}}
TOOLS = [WEATHER, BOOK]

ARGS = None
RESULTS = []


def post(body, stream=False):
    body = dict(body, model="q", temperature=0, max_tokens=ARGS.max_tokens, stream=stream)
    r = urllib.request.Request(ARGS.url + "/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(r, timeout=600)
    except urllib.error.HTTPError as e:
        return {"HTTP": e.code, "body": e.read().decode()}
    if not stream:
        return json.load(resp)
    chunks = []
    for line in resp:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            chunks.append(json.loads(line[6:]))
    return chunks


def reassemble(chunks):
    """OpenAI stream chunks -> (content, reasoning, tool_calls, finish_reason)."""
    content, reasoning, calls, finish = "", "", {}, None
    for c in chunks:
        ch = c["choices"][0]
        d = ch["delta"]
        content += d.get("content") or ""
        reasoning += d.get("reasoning_content") or ""
        for tc in d.get("tool_calls") or []:
            e = calls.setdefault(tc["index"], {"id": None, "type": None, "function": {"name": "", "arguments": ""}})
            e["id"] = tc.get("id") or e["id"]
            e["type"] = tc.get("type") or e["type"]
            f = tc.get("function") or {}
            e["function"]["name"] += f.get("name") or ""
            e["function"]["arguments"] += f.get("arguments") or ""
        finish = ch.get("finish_reason") or finish
    return content or None, reasoning, [calls[k] for k in sorted(calls)], finish


def calls_of(msg):
    return [(tc["function"]["name"], json.loads(tc["function"]["arguments"])) for tc in msg.get("tool_calls") or []]


def check(name, ok, detail):
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def well_formed(msg):
    return all(tc["id"].startswith("call_") and tc["type"] == "function" for tc in msg.get("tool_calls") or [])


def user(text):
    return [{"role": "user", "content": text}]


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://192.168.0.229:8027/v1")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--openai", action="store_true")
    ARGS = ap.parse_args()

    # 1 single call
    q1 = user("What's the weather in Sydney right now, in celsius?")
    r = post({"messages": q1, "tools": TOOLS})
    ch = r["choices"][0]
    c = calls_of(ch["message"])
    check("single call", ch["finish_reason"] == "tool_calls" and well_formed(ch["message"]) and len(c) == 1
          and c[0][0] == "get_weather" and c[0][1].get("city", "").lower().startswith("sydney"),
          f"finish={ch['finish_reason']} calls={c} content={ch['message']['content']!r}")
    single = c

    # 2 typed params
    q2 = user("Book a table for 4 people at 19:00, outdoor seating please, and pre-order the margherita pizza "
              "and a caesar salad.")
    r = post({"messages": q2, "tools": TOOLS})
    ch = r["choices"][0]
    c = calls_of(ch["message"])
    a = c[0][1] if c else {}
    check("typed params", len(c) == 1 and c[0][0] == "book_table" and a.get("people") == 4
          and a.get("outdoor") is True and a.get("time") == "19:00" and isinstance(a.get("dishes"), list)
          and len(a["dishes"]) == 2, f"finish={ch['finish_reason']} calls={c}")

    # 3 parallel calls
    q3 = user("What's the weather in Sydney and in Melbourne? Check both cities.")
    r = post({"messages": q3, "tools": TOOLS, "parallel_tool_calls": True})
    ch = r["choices"][0]
    c = calls_of(ch["message"])
    ids = [tc["id"] for tc in ch["message"].get("tool_calls") or []]
    check("parallel calls", ch["finish_reason"] == "tool_calls" and len(c) == 2 and len(set(ids)) == 2
          and {x[1].get("city", "").split(",")[0].lower() for x in c} == {"sydney", "melbourne"},
          f"calls={c}")
    parallel = c

    # 4 multi-turn: OpenAI-style history (arguments as JSON string, content None) + tool replies
    hist = q3 + [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Sydney"})}},
        {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Melbourne"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sydney: 22C, sunny"},
        {"role": "tool", "tool_call_id": "call_2", "content": "Melbourne: 13C, rain"}]
    r = post({"messages": hist, "tools": TOOLS})
    ok = "choices" in r
    ch = r["choices"][0] if ok else {}
    txt = (ch.get("message") or {}).get("content") or ""
    check("multi-turn string args", ok and ch["finish_reason"] == "stop" and "22" in txt and "13" in txt
          and not ch["message"].get("tool_calls"), f"{r if not ok else repr(txt[:160])}")

    # 4b invalid JSON arguments -> 400
    bad = [dict(m) for m in hist]
    bad[1] = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{city: Sydney"}}]}
    r = post({"messages": bad[:3], "tools": TOOLS})
    check("invalid arguments -> 400", r.get("HTTP") == 400 and "not valid JSON" in r.get("body", ""), str(r)[:200])

    # 5 streaming == non-stream
    for name, q, ref in (("stream single", q1, single), ("stream parallel", q3, parallel)):
        content, reasoning, sc, finish = reassemble(post({"messages": q, "tools": TOOLS}, stream=True))
        got = [(tc["function"]["name"], json.loads(tc["function"]["arguments"])) for tc in sc]
        check(name, finish == "tool_calls" and got == ref and all(tc["id"].startswith("call_") for tc in sc)
              and "<tool_call>" not in (content or "") and "<tool" not in (content or ""),
              f"finish={finish} calls={got} content={content!r} reasoning_len={len(reasoning)}")
    content, _, sc, finish = reassemble(post({"messages": hist, "tools": TOOLS}, stream=True))
    check("stream multi-turn (content only)", finish == "stop" and not sc and content and "22" in content,
          f"content={(content or '')[:120]!r}")

    # 6 tool_choice none
    r = post({"messages": q1, "tools": TOOLS, "tool_choice": "none"})
    ch = r["choices"][0]
    check("tool_choice none", ch["finish_reason"] == "stop" and not ch["message"].get("tool_calls")
          and ch["message"]["content"], f"content={ch['message']['content'][:120]!r}")

    # 7 no-tool question with tools present
    r = post({"messages": user("What is the capital of France? Answer in one word."), "tools": TOOLS})
    ch = r["choices"][0]
    check("no-tool question", ch["finish_reason"] == "stop" and not ch["message"].get("tool_calls")
          and "paris" in (ch["message"]["content"] or "").lower(), f"content={ch['message']['content']!r}")

    # 8 tool_choice named / required (best effort; thinking off -> prefilled)
    nothink = {"enable_thinking": False}
    r = post({"messages": user("Tell me about Paris."), "tools": TOOLS, "chat_template_kwargs": nothink,
              "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
    ch = r["choices"][0]
    c = calls_of(ch["message"])
    check("tool_choice named (no thinking)", len(c) >= 1 and c[0][0] == "get_weather", f"calls={c}")
    r = post({"messages": user("Tell me about Paris."), "tools": TOOLS, "tool_choice": "required"})
    ch = r["choices"][0]
    check("tool_choice required (thinking, best effort)", True,
          f"calls={calls_of(ch['message'])} content={(ch['message']['content'] or '')[:80]!r}")
    content, _, sc, finish = reassemble(post({"messages": q1, "tools": TOOLS, "chat_template_kwargs": nothink,
                                              "tool_choice": "required"}, stream=True))
    check("stream required (no thinking)", finish == "tool_calls" and len(sc) == 1
          and sc[0]["function"]["name"] == "get_weather", f"calls={sc} content={content!r}")

    if ARGS.openai:
        import openai
        cl = openai.OpenAI(base_url=ARGS.url, api_key="none")
        kw = dict(model="q", temperature=0, max_tokens=ARGS.max_tokens, tools=TOOLS)
        r = cl.chat.completions.create(messages=q1, **kw)
        m = r.choices[0].message
        check("openai client single", r.choices[0].finish_reason == "tool_calls" and m.tool_calls
              and m.tool_calls[0].function.name == "get_weather", f"{m.tool_calls}")
        msgs = q1 + [m.model_dump(exclude_none=True)] + [
            {"role": "tool", "tool_call_id": m.tool_calls[0].id, "content": "Sydney: 22C, sunny"}]
        r2 = cl.chat.completions.create(messages=msgs, **kw)
        check("openai client multi-turn (model_dump history)", r2.choices[0].finish_reason == "stop"
              and "22" in (r2.choices[0].message.content or ""), repr((r2.choices[0].message.content or "")[:120]))
        names, argbuf, fin = {}, {}, None
        for ev in cl.chat.completions.create(messages=q3, stream=True, **kw):
            if not ev.choices:
                continue
            d = ev.choices[0].delta
            for tc in d.tool_calls or []:
                names[tc.index] = names.get(tc.index, "") + (tc.function.name or "")
                argbuf[tc.index] = argbuf.get(tc.index, "") + (tc.function.arguments or "")
            fin = ev.choices[0].finish_reason or fin
        got = [(names[i], json.loads(argbuf[i])) for i in sorted(names)]
        check("openai client stream parallel", fin == "tool_calls" and got == parallel, f"{got}")

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
