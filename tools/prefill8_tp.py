#!/usr/bin/env python3
"""fp8-KV prefill runner (tools/prefill_stream.py Cfg(kv8=True), tools/prefill_kv8.py).

  attn WORK T0 [S]      1 layer, attention only (no MLP), dbg o vs numpy on the device's own q + cache
  time WORK L T0 K [S]  L layers (layer-0 weights shared), K layers per graph, synthetic cache: ms per 128-row block
  chain WORK L NB K     NB chained 128-row blocks of the reference prompt, own fp8 cache, vs f64 (see prefill_prep)
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neffchain_run  # noqa: E402
import prefill_stream as ps  # noqa: E402
import real_layer as rl  # noqa: E402
from direct_plan import ChainPlan  # noqa: E402

CACHE = "/home/ubuntu/work/prefref"
PY = "/opt/aws_neuronx_venv_jax_0_9/bin/python"
MODS = rl.MODULES + ("batch_stream.py", "prefill_stream.py", "prefill_prep.py", "prefill_kv8.py")


def cache_names(l, r):
    return [f"KC{l}_{r}", f"VC{l}_{r}", f"SK{l}_{r}", f"SV{l}_{r}"]


def setup(work, c, L, K, mlp, dbg, share, name):
    p = ChainPlan(work / "plan")
    for m in MODS:
        shutil.copy(rl.TOOLS / m, p.root / m)
    nL = p.neffs._get(name, lambda d: ps.emit_layers(d, c, K, name, dbg, mlp=mlp))
    na, shA = ps.attn_inputs(c)
    nm_, shM = ps.mlp_inputs(c)
    RB = 4 * 128 * c.H
    sizes = {}
    p.lines.append("ccload 2")
    for l in range(L):
        for r in range(2):
            p.lines.append(f"core {r}")
            for tag, sh in (("A", shA), ("M", shM)):
                for i, s_ in enumerate(sh):
                    if i == 0 and (tag == "M" or l > 0):
                        continue
                    nm = f"{tag}{l}_r{r}_{i}"
                    nb = 4 * int(np.prod(s_))
                    sizes[nm] = p.sizes[nm] = nb
                    p.lines.append(f"buf {nm} {nb} {nm}.bin")
            p.buf(f"Y{l}_{r}", RB)
    return p, nL, shA, shM, na, nm_


def steps(p, nL, shA, shM, L, K, nm_, dbg_nf):
    mi = [i for i, x in enumerate(nm_) if i > 0 and x != "ones"]
    for g in range(L // K):
        l0 = g * K
        p.lines.append("par on")
        for r in range(2):
            p.lines.append(f"core {r}")
            ins = [f"A0_r{r}_0" if g == 0 else f"Y{l0 - 1}_{r}"]
            for l in range(l0, l0 + K):
                ins += [f"A{l}_r{r}_{i}" for i in range(1, len(shA))] + [f"M{l}_r{r}_{i}" for i in mi]
            outs = [f"output0=Y{l0 + K - 1}_{r}"] + ([f"output1=DA{r}"] if dbg_nf else [])
            p.step(nL, [f"input{i}={x}" for i, x in enumerate(ins)], outs)
        p.lines.append("par off")


def attn(work, T0, S=None):
    c = ps.Cfg(T0=T0, kv8=True, S=S)
    NTq = c.RT + c.VT
    dbg = [("PT", NTq * 128), ("o", c.NQ * 128)]
    p, nL, shA, shM, na, nm_ = setup(work, c, 1, 1, False, dbg, False, f"pf8a{T0}")
    for r in range(2):
        p.lines.append(f"core {r}")
        p.buf(f"DA{r}", 4 * 128 * sum(nf for _, nf in dbg))
    steps(p, nL, shA, shM, 1, 1, nm_, True)
    ia = {nm: i for i, nm in enumerate(na)}
    for r in range(2):
        p.lines.append(f"core {r}")
        p.out(f"DA{r}")
        for nm, key in zip(cache_names(0, r), ("kc8", "vc8", "sk8", "sv8")):
            p.view(nm, f"A0_r{r}_{ia[key]}", 0, p.sizes[f"A0_r{r}_{ia[key]}"])
            p.out(nm)
    (p.root / "pre.sh").write_text(f"set -e\n{PY} prefill_prep.py ref {CACHE} 1\n{PY} prefill_prep.py prep8 . {CACHE} 1 {T0} {c.S} 1 0 1\n")
    (p.root / "post.sh").write_text(f"{PY} prefill_prep.py post8attn . \"$1\" {T0} {c.S}\nrm -f ./*.bin\n")
    p.write(iters=1, bench=0)
    out = work / "out"
    neffchain_run.run(p.root, out, timeout=300, pre_timeout=1800)
    print((out / "post.log").read_text() if (out / "post.log").exists() else "")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if a[0] == "attn":
        attn(Path(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else None)
