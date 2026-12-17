#!/usr/bin/env python3
"""Prefill of one 128-row block through L Devstral layers, TP=2 (both cores),
two graphs per layer (tools/prefill_stream.py), at context offset T0 (KV
cache [0, T0) from the f64 reference). Box-side: tools/prefill_prep.py,
references cached in /home/ubuntu/work/prefref.

usage: python3 tools/prefill_tp.py WORKDIR L T0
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
PRE = r'''set -e
PY=/opt/aws_neuronx_venv_jax_0_9/bin/python
t0=$(date +%s)
$PY prefill_prep.py ref {cache} {L}
$PY prefill_prep.py prep . {cache} {L} {T0}
echo "prep seconds: $(( $(date +%s) - t0 ))"
'''
POST = r'''/opt/aws_neuronx_venv_jax_0_9/bin/python prefill_prep.py post . "$1" {cache} {L} {T0}
[ -f "$1/DA0" ] && /opt/aws_neuronx_venv_jax_0_9/bin/python prefill_prep.py dbg . "$1" {T0}
rm -f ./*.bin
'''


DBG_A = lambda c: [("PT", (c.RT + c.VT) * 128), ("o", c.NQ * 128)]
DBG_M = lambda c: [("dnr", c.H // 128 * 128)]


def main(work: Path, L: int, T0: int, dbg=False):
    c = ps.Cfg(T0=T0)
    p = ChainPlan(work / "plan")
    for m in rl.MODULES + ("batch_stream.py", "prefill_stream.py", "prefill_prep.py"):
        shutil.copy(rl.TOOLS / m, p.root / m)
    da, dm = (DBG_A(c), DBG_M(c)) if dbg else ((), ())
    assert not dbg or L == 1
    nA = p.neffs._get(f"pfa{T0}", lambda d: ps.emit(d, c, "attn", f"pfa{T0}", da))
    nM = p.neffs._get("pfm", lambda d: ps.emit(d, c, "mlp", "pfm", dm))
    _, shA = ps.attn_inputs(c)
    _, shM = ps.mlp_inputs(c)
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
                    sizes[nm] = nb
                    p.lines.append(f"buf {nm} {nb} {nm}.bin")
            for nm, nb in ((f"H1{l}_{r}", RB), (f"Y{l}_{r}", RB), (f"KN{l}_{r}", 4 * 128 * 4 * 128),
                           (f"VN{l}_{r}", 4 * 128 * 4 * 128)):
                p.buf(nm, nb)
    if dbg:
        for r in range(2):
            p.lines.append(f"core {r}")
            p.buf(f"DA{r}", 4 * 128 * sum(nf for _, nf in da))
            p.buf(f"DM{r}", 4 * 128 * sum(nf for _, nf in dm))
            for nm in (f"DA{r}", f"DM{r}", f"H10_{r}"):
                p.out(nm)
    (p.root / "sizes.json").write_text(json.dumps(sizes))
    for l in range(L):
        for kind in ("A", "M"):
            p.lines.append("par on")
            for r in range(2):
                p.lines.append(f"core {r}")
                if kind == "A":
                    ins = [f"A0_r{r}_0" if l == 0 else f"Y{l - 1}_{r}"] + [f"A{l}_r{r}_{i}" for i in range(1, len(shA))]
                    p.step(nA, [f"input{i}={x}" for i, x in enumerate(ins)],
                           [f"output0=H1{l}_{r}", f"output1=KN{l}_{r}", f"output2=VN{l}_{r}"] +
                           ([f"output3=DA{r}"] if dbg else []))
                else:
                    ins = [f"H1{l}_{r}"] + [f"M{l}_r{r}_{i}" for i in range(1, len(shM))]
                    p.step(nM, [f"input{i}={x}" for i, x in enumerate(ins)],
                           [f"output0=Y{l}_{r}"] + ([f"output1=DM{r}"] if dbg else []))
            p.lines.append("par off")
    for r in range(2):
        p.lines.append(f"core {r}")
        p.view(f"Y{r}", f"Y{L - 1}_{r}", 0, RB)
        p.out(f"Y{r}")
        for l in sorted({0, L - 1}):
            p.out(f"KN{l}_{r}")
            p.out(f"VN{l}_{r}")
    (p.root / "pre.sh").write_text(PRE.format(cache=CACHE, L=L, T0=T0))
    (p.root / "post.sh").write_text(POST.format(cache=CACHE, L=L, T0=T0))
    p.write(iters=10, bench=0)
    out = work / "out"
    neffchain_run.run(p.root, out, timeout=300, pre_timeout=5400)
    t = (out / "timing.txt").read_text().splitlines() if (out / "timing.txt").exists() else []
    chain = [x for x in t if x.startswith("chain")]
    st = lambda key: [float(x.split("avg")[1].split()[0]) for x in t if x.startswith("step") and key in x]
    if chain:
        tok = float(chain[0].split("avg")[1].split()[0])
        a, m = st(f"pfa{T0}"), st("pfm.neff")
        pa = [max(a[i], a[i + 1]) for i in range(0, len(a), 2)]
        pm = [max(m[i], m[i + 1]) for i in range(0, len(m), 2)]
        print(f"L={L} T0={T0}: 128-row block {tok / 1000:.2f} ms -> {128e6 / tok:.0f} tok/s; per layer "
              f"{tok / L:.0f} us = attention graph {np.mean(pa):.0f} + MLP graph {np.mean(pm):.0f} us")
    if (out / "post.log").exists():
        print((out / "post.log").read_text())


def main_k(work: Path, L: int, T0: int, K: int):
    """K layers per graph (attention + MLP merged, ps.build_layers): one launch pair per K layers."""
    c = ps.Cfg(T0=T0)
    p = ChainPlan(work / "plan")
    for m in rl.MODULES + ("batch_stream.py", "prefill_stream.py", "prefill_prep.py"):
        shutil.copy(rl.TOOLS / m, p.root / m)
    assert L % K == 0
    import os
    tag = os.environ.get("PREFILL_RING", "")
    nL = p.neffs._get(f"pfl{T0}k{K}{tag}", lambda d: ps.emit_layers(d, c, K, f"pfl{T0}k{K}{tag}"))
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
                    sizes[nm] = nb
                    p.lines.append(f"buf {nm} {nb} {nm}.bin")
            for nm, nb in ((f"Y{l}_{r}", RB), (f"KN{l}_{r}", 4 * 128 * 4 * 128), (f"VN{l}_{r}", 4 * 128 * 4 * 128)):
                p.buf(nm, nb)
    (p.root / "sizes.json").write_text(json.dumps(sizes))
    mi = [i for i, x in enumerate(nm_) if i > 0 and x != "ones"]
    for g in range(L // K):
        l0 = g * K
        p.lines.append("par on")
        for r in range(2):
            p.lines.append(f"core {r}")
            ins = [f"A0_r{r}_0" if g == 0 else f"Y{l0 - 1}_{r}"]
            for l in range(l0, l0 + K):
                ins += [f"A{l}_r{r}_{i}" for i in range(1, len(shA))] + [f"M{l}_r{r}_{i}" for i in mi]
            outs = [f"output0=Y{l0 + K - 1}_{r}"]
            for j in range(K):
                outs += [f"output{1 + 2 * j}=KN{l0 + j}_{r}", f"output{2 + 2 * j}=VN{l0 + j}_{r}"]
            p.step(nL, [f"input{i}={x}" for i, x in enumerate(ins)], outs)
        p.lines.append("par off")
    for r in range(2):
        p.lines.append(f"core {r}")
        p.view(f"Y{r}", f"Y{L - 1}_{r}", 0, RB)
        p.out(f"Y{r}")
        for l in sorted({0, L - 1}):
            p.out(f"KN{l}_{r}")
            p.out(f"VN{l}_{r}")
    (p.root / "pre.sh").write_text(PRE.format(cache=CACHE, L=L, T0=T0))
    (p.root / "post.sh").write_text(POST.format(cache=CACHE, L=L, T0=T0))
    p.write(iters=10, bench=0)
    out = work / "out"
    neffchain_run.run(p.root, out, timeout=300, pre_timeout=5400)
    t = (out / "timing.txt").read_text().splitlines() if (out / "timing.txt").exists() else []
    chain = [x for x in t if x.startswith("chain")]
    if chain:
        tok = float(chain[0].split("avg")[1].split()[0])
        print(f"L={L} T0={T0} K={K}: 128-row block {tok / 1000:.2f} ms -> {128e6 / tok:.0f} tok/s; "
              f"per layer {tok / L:.0f} us")
    if (out / "post.log").exists():
        print((out / "post.log").read_text())


def main_chain(work: Path, L: int, NB: int, K: int):
    """NB chained 128-row blocks of one prompt (block b at T0 = 128 b); block b's KV cache =
    blocks 0..b-1's new K^T / V outputs, device resident (no f64 cache)."""
    p = ChainPlan(work / "plan")
    for m in rl.MODULES + ("batch_stream.py", "prefill_stream.py", "prefill_prep.py"):
        shutil.copy(rl.TOOLS / m, p.root / m)
    assert L % K == 0
    c0 = ps.Cfg(T0=0)
    na, shA = ps.attn_inputs(c0)
    nm_, shM = ps.mlp_inputs(c0)
    neffs = {b: p.neffs._get(f"pfc{b}k{K}", lambda d, b=b: ps.emit_layers(d, ps.Cfg(T0=128 * b, chain=b > 0), K,
                                                                          f"pfc{b}k{K}")) for b in range(NB)}
    RB = 4 * 128 * c0.H
    KVB = 4 * 128 * 4 * 128
    sizes = {}
    p.lines.append("ccload 2")
    for r in range(2):
        p.lines.append(f"core {r}")
        for b in range(NB):
            p.lines.append(f"buf X{b}_{r} {RB} X{b}.bin")
            p.lines.append(f"buf CS{b}_{r} {4 * 128 * 256} CS{b}.bin")
        for l in range(L):
            for tag, sh in (("A", shA), ("M", shM)):
                for i, s_ in enumerate(sh):
                    if i == 0 or (tag == "A" and i == 2):
                        continue
                    nm = f"{tag}{l}_r{r}_{i}"
                    nb = 4 * int(np.prod(s_))
                    sizes[nm] = nb
                    p.lines.append(f"buf {nm} {nb} {nm}.bin")
            for b in range(NB):
                p.buf(f"Y{l}_{b}_{r}", RB)
                p.buf(f"KN{l}_{b}_{r}", KVB)
                p.buf(f"VN{l}_{b}_{r}", KVB)
    sizes.update({f"A{l}_r{r}_2": 4 * 128 * 256 for l in range(L) for r in range(2)})
    sizes.update({f"A0_r{r}_0": RB for r in range(2)})          # prep also writes block 0's rows
    (p.root / "sizes.json").write_text(json.dumps(sizes))
    mi = [i for i, x in enumerate(nm_) if i > 0 and x != "ones"]
    for b in range(NB):
        for g in range(L // K):
            l0 = g * K
            p.lines.append("par on")
            for r in range(2):
                p.lines.append(f"core {r}")
                ins = [f"X{b}_{r}" if g == 0 else f"Y{l0 - 1}_{b}_{r}"]
                for l in range(l0, l0 + K):
                    ins += [f"CS{b}_{r}" if i == 2 else f"A{l}_r{r}_{i}" for i in range(1, len(shA))]
                    for bb in range(b):
                        ins += [f"KN{l}_{bb}_{r}", f"VN{l}_{bb}_{r}"]
                    ins += [f"M{l}_r{r}_{i}" for i in mi]
                outs = [f"output0=Y{l0 + K - 1}_{b}_{r}"]
                for j in range(K):
                    outs += [f"output{1 + 2 * j}=KN{l0 + j}_{b}_{r}", f"output{2 + 2 * j}=VN{l0 + j}_{b}_{r}"]
                p.step(neffs[b], [f"input{i}={x}" for i, x in enumerate(ins)], outs)
            p.lines.append("par off")
    for r in range(2):
        p.lines.append(f"core {r}")
        for b in range(NB):
            p.view(f"YB{b}_{r}", f"Y{L - 1}_{b}_{r}", 0, RB)
            p.out(f"YB{b}_{r}")
            for l in sorted({0, L - 1}):
                p.out(f"KN{l}_{b}_{r}")
                p.out(f"VN{l}_{b}_{r}")
    (p.root / "pre.sh").write_text(PRE.replace("prefill_prep.py prep . {cache} {L} {T0}",
                                               "prefill_prep.py prepchain . {cache} {L} {NB}").format(cache=CACHE, L=L,
                                                                                                    NB=NB))
    (p.root / "post.sh").write_text(f"/opt/aws_neuronx_venv_jax_0_9/bin/python prefill_prep.py postchain . \"$1\" "
                                    f"{CACHE} {L} {NB}\nrm -f ./*.bin\n")
    p.write(iters=5, bench=0)
    out = work / "out"
    neffchain_run.run(p.root, out, timeout=300, pre_timeout=5400)
    t = (out / "timing.txt").read_text().splitlines() if (out / "timing.txt").exists() else []
    chain = [x for x in t if x.startswith("chain")]
    if chain:
        tok = float(chain[0].split("avg")[1].split()[0])
        print(f"L={L} chained {NB} blocks (K={K}): {128 * NB} tokens in {tok / 1000:.2f} ms -> "
              f"{128 * NB * 1e6 / tok:.0f} tok/s")
    if (out / "post.log").exists():
        print((out / "post.log").read_text())


if __name__ == "__main__":
    kk = [int(x.split("=")[1]) for x in sys.argv if x.startswith("--K=")]
    nb = [int(x.split("=")[1]) for x in sys.argv if x.startswith("--chain=")]
    if nb:
        a = [x for x in sys.argv[1:] if not x.startswith("--")]
        main_chain(Path(a[0]), int(a[1]), nb[0], kk[0] if kk else 5)
        sys.exit()
    if kk:
        a = [x for x in sys.argv[1:] if not x.startswith("--")]
        main_k(Path(a[0]), int(a[1]), int(a[2]), kk[0])
        sys.exit()
    a = [x for x in sys.argv[1:] if x != "--dbg"]
    main(Path(a[0]), int(a[1]), int(a[2]), "--dbg" in sys.argv)
