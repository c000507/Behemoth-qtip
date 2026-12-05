#!/usr/bin/env python3
"""Encode latency of the CPU tower. usage: vision_bench.py MODEL_DIR THREADS [CPUS e.g. 24-31,56-63] [WxH ...]"""
import io, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import qwen4_vision as qv
from PIL import Image
md, th = sys.argv[1], int(sys.argv[2])
cpus = None
if len(sys.argv) > 3 and sys.argv[3] != "-":
    cpus = set()
    for part in sys.argv[3].split(","):
        a, _, b = part.partition("-"); cpus |= set(range(int(a), int(b or a) + 1))
sizes = [tuple(map(int, s.split("x"))) for s in sys.argv[4:]] or [(512, 512), (1024, 768), (2048, 1536)]
vm = qv.VisionManager(md, th, cpus, max_pixels=1 << 24)
rng = np.random.default_rng(1)
for w, h in sizes:
    a = (rng.random((h, w, 3)) * 255).astype(np.uint8)
    b = io.BytesIO(); Image.fromarray(a).save(b, "PNG")
    url = "data:image/png;base64," + __import__("base64").b64encode(b.getvalue()).decode()
    t0 = time.time(); pr = vm.prepare(url); t1 = time.time()
    emb = vm.encode(pr); t2 = time.time()
    print(f"{w}x{h}: grid {pr['grid']} -> {pr['n']} tokens; prepare {1e3*(t1-t0):.0f} ms, encode {1e3*(t2-t1):.0f} ms  (threads {th})", flush=True)
