#!/usr/bin/env python3
"""Cancel a request MID-PREFILL on a real server (chunked prefill): with decode streams running, a 1,952-token request is closed after
--cancel-ms (inside its prefill, which takes ~2 s); a second long request queued behind it must then run exact on the freed row, the
running streams must not notice, and the pools must be empty at the end.
  engine_cancel_prefill.py --text-dir DIR --out RESULT.json [--cancel-ms 600]
Checks (printed, exit status 1 on failure): texts of the queued request and of the background streams equal their solo runs;
/metrics after: active_requests 0, kv_pages_free == kv_pages_total, backend_restarts 0.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import engine_http_bench as eb


def body(prompt, mt):
    return {"model": "model", "stream": True, "temperature": 0.0, "max_tokens": mt, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prompt}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--text-dir", required=True)
    ap.add_argument("--cancel-ms", type=float, default=600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    corpus = eb.texts(a.text_dir)
    P = {k: eb.calibrated_prompt(a.url, corpus, i, n, 900, 3.3) for i, (k, n) in enumerate((("bg0", 224), ("bg1", 224), ("victim", 1952), ("queued", 1312)))}
    solo = {}
    for k in ("bg0", "bg1", "queued"):
        r = [None]
        eb.one(a.url, body(P[k], 120 if k.startswith("bg") else 32), 0, r)
        solo[k] = r[0]["text"]
    res = {}

    def go(k, mt, cancel_after_s=None):
        r = [None]
        if cancel_after_s is None:
            eb.one(a.url, body(P[k], mt), 0, r)
        else:                                   # raw socket close after a delay, before the first token
            import http.client
            from urllib.parse import urlparse
            u = urlparse(a.url)
            c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
            c.request("POST", "/v1/chat/completions", json.dumps(body(P[k], mt)), {"Content-Type": "application/json"})
            time.sleep(cancel_after_s)
            c.close()
            r[0] = {"text": "", "cancelled": True}
        res[k] = r[0]
    th = [threading.Thread(target=go, args=("bg0", 120)), threading.Thread(target=go, args=("bg1", 120))]
    for t in th:
        t.start()
    time.sleep(2.0)                                         # both decoding
    th += [threading.Thread(target=go, args=("victim", 32, a.cancel_ms / 1e3))]
    th[-1].start()
    time.sleep(0.15)
    th += [threading.Thread(target=go, args=("queued", 32))]  # queued behind the victim's prefill; starts when the victim is cancelled
    th[-1].start()
    for t in th:
        t.join()
    time.sleep(1.0)
    m = eb.get(a.url, "/metrics")
    ok = True
    for k in ("bg0", "bg1", "queued"):
        same = res[k]["text"] == solo[k] and bool(solo[k])
        ok &= same
        print(f"{k}: text identical to its solo run: {same} ({len(solo[k])} chars)")
    for key, want in (("active_requests", 0), ("backend_restarts", 0)):
        print(f"{key} = {m.get(key)} (want {want})")
        ok &= m.get(key) == want
    print(f"kv_pages_free {m.get('kv_pages_free')} / {m.get('kv_pages_total')}")
    ok &= m.get("kv_pages_free") == m.get("kv_pages_total")
    Path(a.out).write_text(json.dumps({"ok": ok, "metrics": m, "args": vars(a)}))
    print("PASS cancel mid-prefill" if ok else "FAIL cancel mid-prefill")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
