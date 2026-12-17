#!/usr/bin/env python3
"""Batched Devstral decode, TP=2 over both NeuronCores: B sequences per step,
K layers per graph, both all-reduces of every layer inside the graph
(tools/batch_stream.py). Box-side inputs / f64 references:
tools/batch_prep.py (references cached in /home/ubuntu/work/batchref).

usage: python3 tools/batch_tp.py WORKDIR B L K [NP]
  NP distinct prompts (row b = prompt b % NP), default min(B, 4).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_stream as bt  # noqa: E402
import neffchain_run  # noqa: E402
import real_layer as rl  # noqa: E402
from direct_plan import ChainPlan  # noqa: E402

CACHE = "/home/ubuntu/work/batchref"
PRE = r'''set -e
PY=/opt/aws_neuronx_venv_jax_0_9/bin/python
t0=$(date +%s)
$PY batch_prep.py ref {cache} {NP} {L}
$PY batch_prep.py prep . {cache} {B} {L} {NP} {kv8}
echo "prep seconds: $(( $(date +%s) - t0 ))"
'''
POST = r'''/opt/aws_neuronx_venv_jax_0_9/bin/python batch_prep.py post . "$1" {cache} {B} {L} {NP} B{B}_L{L}_K{K}
[ -f "$1/DBG0" ] && /opt/aws_neuronx_venv_jax_0_9/bin/python batch_prep.py dbg . "$1" {B} {kv8}
rm -f ./*.bin
'''


def main(work: Path, B: int, L: int, K: int, NP: int | None = None, dbg=False, kv8=False):
    NP = NP or min(B, 4)
    c = bt.Cfg(B, kv8=kv8, H=5120, NQ=16, NKV=4, S=128, I=16384, POS=127, eps=1e-5, theta=1e9)
    tag8 = "kv8" if kv8 else ""
    p = ChainPlan(work / "plan")
    for mname in rl.MODULES + ("batch_stream.py", "batch_prep.py"):
        shutil.copy(rl.TOOLS / mname, p.root / mname)
    gsz = [K] * (L // K) + ([L % K] if L % K else [])
    DBG = bt.dbg_regions(c) if dbg else ()
    assert not dbg or (L == 1 and K == 1)
    neffs = {k_: p.neffs._get(f"bt{tag8}{B}k{k_}", lambda d, k_=k_: bt.emit(d, c, name=f"bt{tag8}{B}k{k_}", layers=k_,
                                                                             dbg=DBG))
             for k_ in sorted(set(gsz), reverse=True)}
    sh = bt.in_shapes(c)
    sizes = {}
    RB = 4 * B * c.H
    KV = 4 * B * 2 * c.NKV * 128
    p.lines.append("ccload 2")
    for l in range(L):
        for r in range(2):
            p.lines.append(f"core {r}")
            for i, s_ in enumerate(sh):
                if i == 0 and l > 0:
                    continue
                nm = f"L{l}_r{r}_{i}"
                nb = 4 * int(np.prod(s_))
                sizes[nm] = nb
                p.lines.append(f"buf {nm} {nb} {nm}.bin")
            p.buf(f"Y{l}_{r}", RB)
            if not kv8:
                p.buf(f"KV{l}_{r}", KV)
    if dbg:
        for r in range(2):
            p.lines.append(f"core {r}")
            p.buf(f"DBG{r}", 4 * 128 * sum(nf for _, nf in DBG))
            p.out(f"DBG{r}")
    (p.root / "sizes.json").write_text(json.dumps(sizes))
    l0 = 0
    for g, kg in enumerate(gsz):
        p.lines.append("par on")
        for r in range(2):
            p.lines.append(f"core {r}")
            ins = [f"L0_r{r}_0" if g == 0 else f"Y{l0 - 1}_{r}"] + \
                [f"L{l}_r{r}_{i}" for l in range(l0, l0 + kg) for i in range(1, len(sh))]
            p.step(neffs[kg], [f"input{i}={nm}" for i, nm in enumerate(ins)],
                   [f"output0=Y{l0 + kg - 1}_{r}"] + ([] if kv8 else [f"output{1 + j}=KV{l0 + j}_{r}" for j in range(kg)])
                   + ([f"output{1 + (0 if kv8 else kg)}=DBG{r}"] if dbg else []))
        p.lines.append("par off")
        l0 += kg
    for r in range(2):
        p.lines.append(f"core {r}")
        p.view(f"Y{r}", f"Y{L - 1}_{r}", 0, RB)
        p.out(f"Y{r}")
    (p.root / "pre.sh").write_text(PRE.format(cache=CACHE, NP=NP, L=L, B=B, kv8=int(kv8)))
    (p.root / "post.sh").write_text(POST.format(cache=CACHE, NP=NP, L=L, B=B, K=f"{K}{tag8}", kv8=int(kv8)))
    p.write(iters=20, bench=0)
    out = work / "out"
    neffchain_run.run(p.root, out, timeout=300, pre_timeout=5400)
    t = (out / "timing.txt").read_text().splitlines() if (out / "timing.txt").exists() else []
    chain = [x for x in t if x.startswith("chain")]
    if chain:
        tok = float(chain[0].split("avg")[1].split()[0])
        mn = float(chain[0].split("min")[1].split()[0])
        print(f"B={B} L={L} K={K}: step {tok / 1000:.2f} ms (min {mn / 1000:.2f}), {tok / L:.1f} us/layer, "
              f"aggregate {B * 1e6 / tok:.1f} tok/s, per stream {1e6 / tok:.1f} tok/s")
    if (out / "post.log").exists():
        print((out / "post.log").read_text())


if __name__ == "__main__":
    a = sys.argv[1:]
    dbg_, kv8_ = "--dbg" in a, "--kv8" in a
    a = [x for x in a if x not in ("--dbg", "--kv8")]
    main(Path(a[0]), int(a[1]), int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else None, dbg_, kv8_)
