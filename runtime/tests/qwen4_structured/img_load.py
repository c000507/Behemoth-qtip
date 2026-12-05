import base64, io, json, sys, time, urllib.request
import numpy as np
from PIL import Image
n = int(sys.argv[1]); w, h = 2048, 1536
rng = np.random.default_rng(int(time.time()))
for i in range(n):
    a = (rng.random((h // 8, w // 8, 3)) * 255).astype(np.uint8)
    im = Image.fromarray(a).resize((w, h), Image.BICUBIC); b = io.BytesIO(); im.save(b, "PNG")
    url = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Describe briefly."}]}],
            "temperature": 0, "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8031/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600).read()
    print(f"image request {i}: {time.time()-t0:.1f}s", flush=True)
