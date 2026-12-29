#!/usr/bin/env python3
"""Calibration capture for expert GPTQ on the CPU reference (qwen4_ref.py, FP8 model): per token window the MoE input
(the hyper-connection-mixed, normalised row every routed expert and the shared expert read) and the router's top-k expert
ids of every trunk layer. Output <out>/<window>.pt = {"x": fp16 [L][T][H], "idx": int16 [L][T][K]}.

  qwen4_nvfp4_capture.py --ref-tools DIR --model FP8DIR --ids a.i32 ... --out DIR [--layers N] [--threads 12]
"""
import argparse, os, sys, time
import numpy as np
import torch
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument("--ref-tools", required=True); ap.add_argument("--model", required=True); ap.add_argument("--ids", nargs="+", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--layers", type=int); ap.add_argument("--threads", type=int, default=12)
a = ap.parse_args()
torch.set_num_threads(a.threads)
sys.path.insert(0, a.ref_tools)
import qwen4_ref as R
os.makedirs(a.out, exist_ok=True)
for f in a.ids:
    op = os.path.join(a.out, os.path.basename(f).replace(".i32", ".pt"))
    if os.path.exists(op):
        continue
    ids = torch.from_numpy(np.fromfile(f, dtype=np.int32).astype(np.int64))
    m = R.Qwen4Ref(a.model, max_layers=a.layers)
    xs, orig = [], m.moe
    def moe(x, i, pre="mlp."):
        xs.append(x.half())
        return orig(x, i, pre)
    m.moe = moe
    t0 = time.time()
    with torch.no_grad():
        cap = m.forward(ids, verbose=False)
    idx = torch.stack([cap[f"L{i}.router_idx"].to(torch.int16) for i in range(m.NL)])
    torch.save({"x": torch.stack(xs), "idx": idx}, op + ".tmp")
    os.replace(op + ".tmp", op)
    print(os.path.basename(f), ids.shape[0], "tokens %.0fs" % (time.time() - t0), flush=True)
