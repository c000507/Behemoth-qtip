import base64, http.client, io, json, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
def mk(w, h, seed):
    rng = np.random.default_rng(seed); a = (rng.random((h // 8, w // 8, 3)) * 255).astype(np.uint8)
    im = Image.fromarray(a).resize((w, h)); d = ImageDraw.Draw(im); d.rectangle((w // 4, h // 4, w // 2, h // 2), fill="red"); b = io.BytesIO(); im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
def stream(body):
    c = http.client.HTTPConnection("127.0.0.1", 8031, timeout=600); t0 = time.time(); c.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=True)), {"Content-Type": "application/json"})
    r = c.getresponse(); last = t0; gap = 0; txt = ""; calls = ""; ka = 0
    while True:
        ln = r.fp.readline(); now = time.time()
        if not ln: break
        gap = max(gap, now - last); last = now; ln = ln.decode().strip()
        if ln.startswith(":"): ka += 1
        if ln.startswith("data: ") and ln != "data: [DONE]":
            for ch in json.loads(ln[6:])["choices"]:
                d = ch["delta"]; txt += d.get("content") or ""
                for tc in d.get("tool_calls") or []: calls += (tc.get("function") or {}).get("arguments") or ""
    return txt, calls, gap, ka, time.time() - t0
img = mk(1792, 1280, int(time.time()))
base = {"temperature": 0, "max_tokens": 300, "chat_template_kwargs": {"enable_thinking": False}}
# 1. stream, fresh big image: encode (~10 s) must not silence the stream
t, c, gap, ka, tot = stream(dict(base, messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img}}, {"type": "text", "text": "What color is the filled rectangle? One word."}]}]))
print(f"stream fresh 1792x1280: total {tot:.1f}s max gap {gap:.2f}s keepalives {ka} answer {t!r}", "PASS" if gap < 4 and "red" in t.lower() else "FAIL")
# 2. image + json schema
sch = {"type": "object", "properties": {"color": {"enum": ["red", "green", "blue"]}, "count": {"type": "integer", "minimum": 0, "maximum": 9}}, "required": ["color", "count"], "additionalProperties": False}
t, c, gap, ka, tot = stream(dict(base, messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img}}, {"type": "text", "text": "Dominant filled shape color and how many filled rectangles?"}]}],
                                response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": sch}}))
try: v = json.loads(t); good = v["color"] in ("red", "green", "blue") and 0 <= v["count"] <= 9
except Exception: good = False
print("image + json_schema:", t, "PASS" if good else "FAIL")
# 3. image + tool call
tools = [{"type": "function", "function": {"name": "report_color", "description": "report", "parameters": {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}}}]
t, c, gap, ka, tot = stream(dict(base, tools=tools, tool_choice="required", messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img}}, {"type": "text", "text": "Report the color of the filled rectangle with the tool."}]}]))
print("image + tool call args:", c, "PASS" if "red" in c.lower() else "FAIL")
