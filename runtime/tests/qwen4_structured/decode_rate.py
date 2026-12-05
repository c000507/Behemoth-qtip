#!/usr/bin/env python3
"""Single-stream decode tok/s on 8031 (long greedy story), N runs. usage: decode_rate.py [N] [PORT]"""
import json, sys, time, urllib.request
n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8031
for i in range(n):
    body = {"messages": [{"role": "user", "content": f"Write a very long story about a lighthouse keeper (variant {i}). Keep going."}],
            "temperature": 0, "max_tokens": 1500, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300).read())
    dt = time.time() - t0; u = r["usage"]["completion_tokens"]
    print(f"decode run {i}: {u} tok in {dt:.2f}s = {u/dt:.1f} tok/s", flush=True)
