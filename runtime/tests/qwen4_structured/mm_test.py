#!/usr/bin/env python3
"""Image input tests against the Qwen4 server (vision enabled). usage: mm_test.py [--port 8031] [--only basic,multi,history,cache,errors,ttft,plain]"""
import argparse, base64, http.client, io, json, sys, time, urllib.request, urllib.error
from PIL import Image, ImageDraw, ImageFont
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8031); ap.add_argument("--only", default="basic,multi,history,cache,errors,ttft,plain")
a = ap.parse_args(); only = a.only.split(","); fails = 0
def ok(c, m):
    global fails
    print(("PASS " if c else "FAIL ") + m, flush=True); fails += (not c)
def font(sz):
    try: return ImageFont.load_default(size=sz)
    except TypeError: return ImageFont.load_default()
def img(w, h, shapes, text=None, tsz=64, bg="white"):
    im = Image.new("RGB", (w, h), bg); d = ImageDraw.Draw(im)
    for kind, box, col in shapes:
        (d.ellipse if kind == "circle" else d.rectangle if kind == "square" else d.polygon)(box, fill=col)
    if text: d.text((w // 20, h - tsz * 2), text, fill="black", font=font(tsz))
    b = io.BytesIO(); im.save(b, "PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
def post(body, port=None, stream=False):
    req = urllib.request.Request(f"http://127.0.0.1:{port or a.port}/v1/chat/completions", json.dumps(dict(body, stream=False)).encode(), {"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=600); return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
def ask(parts, extra=None, history=None):
    msgs = (history or []) + [{"role": "user", "content": parts}]
    code, o = post(dict({"messages": msgs, "temperature": 0, "max_tokens": 600, "chat_template_kwargs": {"enable_thinking": False}}, **(extra or {})))
    return code, o, (o["choices"][0]["message"]["content"] if code == 200 else json.dumps(o))
def part(url): return {"type": "image_url", "image_url": {"url": url}}
def txt(t): return {"type": "text", "text": t}
S1 = img(512, 512, [("circle", (40, 60, 240, 260), "red"), ("square", (290, 60, 490, 260), "blue")], "TIGER 7")
# the prefix cache only keeps prompts >= 512 tokens: the history / cache tests use 800x800 images (625 tokens)
L1 = img(800, 800, [("circle", (60, 90, 380, 410), "red"), ("square", (450, 90, 770, 410), "blue")], "TIGER 7", 96)
L2 = img(800, 800, [("circle", (60, 90, 380, 410), "green"), ("square", (450, 90, 770, 410), "orange")], "TIGER 7", 96)
if "basic" in only:
    code, o, t = ask([part(S1), txt("Describe the shapes with their colors and say which one is on the left. Also read the text.")])
    print("basic:", t[:300].replace("\n", " "))
    low = t.lower()
    ok(code == 200 and "red" in low and "blue" in low and ("tiger" in low and "7" in low), "single image: colors + text read")
    ok("left" in low and low.find("red") < low.find("blue") + 400, "single image: answer mentions the left shape")
    print("usage:", o["usage"])
if "multi" in only:
    A = img(400, 300, [], "A = 17", 90); B = img(400, 300, [], "B = 25", 90)
    code, o, t = ask([part(A), part(B), txt("What is the sum of the two numbers shown in the two images? Answer with the number only.")])
    print("multi:", t[:200]); ok("42" in t, "two images in one message: sum 42")
    code, o, t = ask([txt("First image:"), part(A), txt("Second image:"), part(B), txt("Which image shows the larger number, the first or the second?")])
    print("order:", t[:200].replace("\n", " ")); ok("second" in t.lower(), "image order respected (second is larger)")
if "history" in only:
    code, o1, t1 = ask([part(L1), txt("What colors are the two shapes?")])
    hist = [{"role": "user", "content": [part(L1), txt("What colors are the two shapes?")]}, {"role": "assistant", "content": t1}]
    code, o2, t2 = ask([txt("Now answer: what was the text at the bottom?")], history=hist)
    print("history turn 2:", t2[:150].replace("\n", " "), "| cached", o2["usage"]["prompt_tokens_details"]["cached_tokens"], "of", o2["usage"]["prompt_tokens"])
    ok("tiger" in t2.lower(), "follow-up turn with the image in history")
    ok(o2["usage"]["prompt_tokens_details"]["cached_tokens"] > 200, "prefix cache hit across turns with an image (no re-prefill of the image)")
if "cache" in only:
    q = [txt("Describe the colors of the two shapes in one short sentence.")]
    c1, o1, t1 = ask([part(L1)] + q); c2, o2, t2 = ask([part(L2)] + q); c3, o3, t3 = ask([part(L1)] + q)
    print("S1:", t1[:120]); print("S2:", t2[:120]); print("S1 again:", t3[:120], "| cached", o3["usage"]["prompt_tokens_details"]["cached_tokens"])
    ok("red" in t1.lower() and "green" in t2.lower() and "red" not in t2.lower(), "same text, different image: different answer (no stale cache hit)")
    ok(o2["usage"]["prompt_tokens_details"]["cached_tokens"] < 400, "different image: no cache hit into the image tokens (cached %d of %d)" % (o2["usage"]["prompt_tokens_details"]["cached_tokens"], o2["usage"]["prompt_tokens"]))
    ok(t3 == t1 and o3["usage"]["prompt_tokens_details"]["cached_tokens"] > 200, "same image again: identical answer and a cache hit")
if "errors" in only:
    cases = {"bad base64": [part("data:image/png;base64,@@@@")], "not an image": [part("data:image/png;base64," + base64.b64encode(b"hello").decode())],
             "bad scheme": [part("ftp://x/y.png")], "too many": [part(S1)] * 20,
             "video": [{"type": "video_url", "video_url": {"url": "http://x/y.mp4"}}]}
    for k, parts in cases.items():
        code, o, t = ask(parts + [txt("hi")]); print("error case", k, "->", code, (o.get("error") or {}).get("message", "")[:90]); ok(code == 400, f"{k}: HTTP 400")
    huge = img(5000, 400, [("square", (0, 0, 4000, 300), "red")])
    code, o, t = ask([part(huge), txt("What color is the big shape? One word.")]); print("5000x400 (aspect 12.5, downscaled by pixel limit?) ->", code, t[:60]); ok(code == 200 and "red" in t.lower(), "wide image accepted")
if "ttft" in only:
    for (w, h) in [(512, 512), (1024, 768), (1536, 1152)]:
        for label in ("cold", "warm"):
            im = img(w, h, [("circle", (w // 10, h // 10, w // 2, h // 2), "purple")], f"SIZE {w}", max(24, w // 12)) if label == "cold" else im
            body = {"messages": [{"role": "user", "content": [part(im), txt("What color is the circle? One word.")]}], "temperature": 0, "max_tokens": 8,
                    "chat_template_kwargs": {"enable_thinking": False}, "stream": True}
            c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=600); t0 = time.time()
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}); r = c.getresponse(); first = None; txt_ = ""
            while True:
                ln = r.fp.readline()
                if not ln: break
                ln = ln.decode().strip()
                if ln.startswith("data: ") and ln != "data: [DONE]":
                    o = json.loads(ln[6:])
                    for ch in o["choices"]:
                        if ch["delta"].get("content") and first is None: first = time.time() - t0
                        txt_ += ch["delta"].get("content") or ""
            print(f"ttft {w}x{h} {label}: {first:.2f}s -> {txt_!r}", flush=True)
if "plain" in only:
    code, o, t = ask([txt("Reply with the single word: pong")]); ok(code == 200 and "pong" in t.lower(), "text-only request unchanged")
print("FAILS", fails); sys.exit(1 if fails else 0)
