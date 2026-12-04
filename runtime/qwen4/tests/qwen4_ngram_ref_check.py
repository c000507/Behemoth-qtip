#!/usr/bin/env python3
"""Bit-exact check of the C++ n-gram host path (hash rows + dequantised table rows) against the stage-0 Python reference
(runtime/tools/qwen4_ref.py: Qwen4Ref.ngram_ids + NgramTable.rows) on a checkpoint (tiny random one or the real one).

usage: qwen4_ngram_ref_check.py MODEL_DIR REF_DIR TOOL [--layer 1] [--n 3000] [--backing huge|mmap]
  REF_DIR: directory containing qwen4_ref.py;  TOOL: build/qwen4_ngram_tool
Runs the tool in one shot and with random chunking (state carry), with the table in huge-copy and mmap mode, tokens with dense eos."""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("ref_dir")
ap.add_argument("tool")
ap.add_argument("--layer", type=int, default=1)
ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, a.ref_dir)
import qwen4_ref as R  # noqa: E402

ref = R.Qwen4Ref(a.model)
vocab = ref.c["vocab_size"]
eos = ref.eos
rng = np.random.RandomState(a.seed)
fails = 0
for trial, (eos_rate, ) in enumerate([(0.0, ), (0.02, ), (0.3, )]):
    ids = rng.randint(0, vocab, size=a.n).astype(np.int32)
    ids[rng.rand(a.n) < eos_rate] = eos
    if trial == 2:
        ids[:3] = eos
    d = tempfile.mkdtemp()
    ids.tofile(f"{d}/t.i32")
    t = torch.from_numpy(ids.astype(np.int64))
    gid = ref.ngram_ids(t, a.layer).numpy().astype(np.uint32)  # [T, heads]
    ref._ngt = R.NgramTable(ref.ck, f"{R.PFX}layers.{a.layer}.")
    emb = ref._ngt.rows(torch.from_numpy(gid.astype(np.int64))).reshape(a.n, -1).numpy()
    for backing in ("huge", "mmap"):
        for chunks in (0, 3, 11):
            out = f"{d}/o_{backing}_{chunks}"
            cmd = [a.tool, "dump", a.model, "--layer", str(a.layer), "--tokens", f"{d}/t.i32", "--out", out,
                   "--backing", backing] + (["--chunks", str(chunks)] if chunks else [])
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            rows = np.fromfile(out + ".rows", dtype=np.uint32).reshape(a.n, -1)
            e = np.fromfile(out + ".emb", dtype=np.float32).reshape(a.n, -1)
            ok_r = np.array_equal(rows, gid)
            ok_e = e.shape == emb.shape and np.array_equal(e.view(np.uint32), emb.view(np.uint32))
            print(f"eos_rate {eos_rate} {backing} chunks {chunks}: rows {'OK' if ok_r else 'MISMATCH'}, emb bit-exact {'OK' if ok_e else 'MISMATCH'}"
                  f" ({int((rows != gid).sum())} row-id diffs)")
            fails += (not ok_r) + (not ok_e)
print("PASSED" if fails == 0 else f"FAILED ({fails})")
sys.exit(1 if fails else 0)
