#!/usr/bin/env python3
"""Structured-output tests against the Qwen4 server. usage: so_test.py [--port 8031] [--n 4] [--only conf,invalid,mixed,speed]"""
import argparse, json, sys, threading, time, urllib.request, urllib.error, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jsonschema
from schemas import SCHEMAS
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8031); ap.add_argument("--n", type=int, default=3)
ap.add_argument("--only", default="conf,invalid,mixed,speed"); a = ap.parse_args()
URL = f"http://127.0.0.1:{a.port}/v1/chat/completions"
PROMPTS = {
 "person": "Invent a person and describe them.", "nested": "Make a record for a user with tags and a few scores.",
 "enum": "Pick a t-shirt colour and size for a customer and say if the order is ok.",
 "anyof": "Give a value v and a payload w of your choice.", "ranges": "Give a percentage, a negative offset and a big id.",
 "optional": "Describe an item with a name; add more fields only if you like.", "array_top": "List 3 key/number pairs."}

def post(body, stream=False, timeout=600):
    body = dict(body, stream=stream)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), time.time() - t0
    if not stream:
        return r.status, json.loads(r.read()), time.time() - t0
    content, reasoning, usage, fin = "", "", None, None
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        o = json.loads(line[6:])
        if o.get("usage"): usage = o["usage"]
        for c in o["choices"]:
            d = c["delta"]; content += d.get("content") or ""; reasoning += d.get("reasoning_content") or ""
            fin = c.get("finish_reason") or fin
    return 200, {"choices": [{"message": {"content": content, "reasoning_content": reasoning}, "finish_reason": fin}], "usage": usage}, time.time() - t0

def rf(name): return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": SCHEMAS[name]}}
def req(name, temp, think, extra=None):
    b = {"messages": [{"role": "user", "content": PROMPTS[name]}], "response_format": rf(name), "temperature": temp,
         "max_tokens": 4000 if think else 600}
    if not think: b["chat_template_kwargs"] = {"enable_thinking": False}
    b.update(extra or {}); return b
only = a.only.split(","); fails = 0
def check(name, code, o):
    global fails
    if code != 200: print("  HTTP", code, o); fails += 1; return False
    ch = o["choices"][0]; txt = ch["message"]["content"] or ""
    try:
        jsonschema.validate(json.loads(txt), SCHEMAS[name]); return True
    except Exception as e:
        print("  NONCONFORM", name, ch["finish_reason"], repr(txt[:160]), str(e)[:80]); fails += 1; return False
if "conf" in only:
    tot = ok = 0
    for name in SCHEMAS:
        for i in range(a.n):
            for stream in (False, True):
                for think, temp in ((False, 0.0), (False, 0.8), (True, 0.6)):
                    code, o, dt = post(req(name, temp, think), stream); tot += 1; ok += check(name, code, o)
        print(f"conf {name}: running {ok}/{tot}", flush=True)
    print(f"CONFORMANCE {ok}/{tot}")
if "invalid" in only:
    bad = [{"type": "json_schema", "json_schema": {"schema": {"type": "object", "pattern": "^a+$"}}},
           {"type": "json_schema", "json_schema": {"schema": {"type": "frob"}}},
           {"type": "json_schema", "json_schema": {"name": "x"}},
           {"type": "json_schema", "json_schema": {"schema": {"$ref": "#/$defs/nope"}}},
           {"type": "bogus"}, "str"]
    for b in bad:
        code, o, _ = post({"messages": [{"role": "user", "content": "hi"}], "response_format": b, "max_tokens": 8})
        print("invalid ->", code, (o.get("error") or {}).get("message", "")[:100]); fails += code != 400
    code, o, _ = post({"messages": [{"role": "user", "content": "Say hi as JSON with key a"}], "response_format": {"type": "json_object"},
                       "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0})
    try: v = json.loads(o["choices"][0]["message"]["content"]); assert isinstance(v, dict); print("json_object ok", v)
    except Exception as e: print("json_object FAIL", o, e); fails += 1
if "mixed" in only:
    res = {}
    def run(k, body, st):
        res[k] = post(body, st)
    ths = []
    for k in range(4):
        name = list(SCHEMAS)[k]
        body = req(name, 0.7, False) if k % 2 == 0 else {"messages": [{"role": "user", "content": "Write two sentences about the sea."}],
                                                        "max_tokens": 120, "temperature": 0.7, "chat_template_kwargs": {"enable_thinking": False}}
        ths.append(threading.Thread(target=run, args=(k, body, k % 3 == 0)))
    [t.start() for t in ths]; [t.join() for t in ths]
    for k in range(4):
        code, o, dt = res[k]; name = list(SCHEMAS)[k]
        if k % 2 == 0: print("mixed constrained", name, "OK" if check(name, code, o) else "FAIL")
        else: print("mixed free", code, repr(o["choices"][0]["message"]["content"][:60]))
if "speed" in only:
    def rate(body, n=3):
        out = []
        for _ in range(n):
            code, o, dt = post(body); u = o["usage"]["completion_tokens"]; out.append((u, dt, u / dt))
        return out
    long_schema = {"type": "object", "properties": {"items": {"type": "array", "minItems": 12, "maxItems": 12, "items": {"type": "object",
                   "properties": {"id": {"type": "integer"}, "title": {"type": "string"}, "note": {"type": "string"}}, "required": ["id", "title", "note"],
                   "additionalProperties": False}}}, "required": ["items"], "additionalProperties": False}
    msg = [{"role": "user", "content": "Make a list of 12 books with id, title and a one-sentence note."}]
    base = {"messages": msg, "temperature": 0.0, "max_tokens": 700, "chat_template_kwargs": {"enable_thinking": False}}
    free = rate(base)
    con = rate(dict(base, response_format={"type": "json_schema", "json_schema": {"name": "b", "schema": long_schema}}))
    print("tok/s free   ", [(u, round(r, 1)) for u, _, r in free])
    print("tok/s schema ", [(u, round(r, 1)) for u, _, r in con])
print("FAILS", fails)
