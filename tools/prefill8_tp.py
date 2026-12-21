#!/usr/bin/env python3
"""fp8-KV prefill runner (tools/prefill_stream.py Cfg(kv8=True), tools/prefill_kv8.py).

  attn WORK T0 [S]      1 layer, attention only (no MLP), dbg o vs numpy on the device's own q + cache
  time WORK L T0 K [S]  L layers (layer-0 weights shared), K layers per graph, synthetic cache: ms per 128-row block
  chain WORK L NB K     NB chained 128-row blocks of the reference prompt, own fp8 cache, vs f64 (see prefill_prep)
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neffchain_run  # noqa: E402
import prefill_stream as ps  # noqa: E402
import real_layer as rl  # noqa: E402
from direct_plan import ChainPlan  # noqa: E402

CACHE = os.environ.get("PF_CACHE", "/home/ubuntu/work/prefref")
ENVX = f"export PF_SEED={os.environ.get('PF_SEED', 4000)}\n"      # box-side prompt seed (prefill_prep.tokens)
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
    c = ps.Cfg(T0=T0, kv8=True, S=S, gin16="", ar16=0, csa=0, arsplit=0, rmsa=0)      # f32 o tiles for the dbg read-out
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


def chain(work, L, NB, K, save=""):
    """NB chained 128-row blocks, own fp8 cache (S = NB * 128 rounded up to 512)."""
    S = max(512, -(-128 * NB // 512) * 512)
    p = ChainPlan(work / "plan")
    for m in MODS:
        shutil.copy(rl.TOOLS / m, p.root / m)
    cs_ = {b: ps.Cfg(T0=128 * b, kv8=True, S=S) for b in range(NB)}
    neffs = {b: p.neffs._get(f"pf8c{b}k{K}", lambda d, b=b: ps.emit_layers(d, cs_[b], K, f"pf8c{b}k{K}"))
             for b in range(NB)}
    na, shA = ps.attn_inputs(cs_[0])
    nm_, shM = ps.mlp_inputs(cs_[0])
    ia = {nm: i for i, nm in enumerate(na)}
    RB = 4 * 128 * cs_[0].H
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
                    p.lines.append(f"buf {nm} {4 * int(np.prod(s_))} {nm}.bin")
                    p.sizes[nm] = 4 * int(np.prod(s_))
            for b in range(NB):
                p.buf(f"Y{l}_{b}_{r}", RB)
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
                    ins += [f"M{l}_r{r}_{i}" for i in mi]
                p.step(neffs[b], [f"input{i}={x}" for i, x in enumerate(ins)], [f"output0=Y{l0 + K - 1}_{b}_{r}"])
            p.lines.append("par off")
    for r in range(2):
        p.lines.append(f"core {r}")
        for b in range(NB):
            p.view(f"YB{b}_{r}", f"Y{L - 1}_{b}_{r}", 0, RB)
            p.out(f"YB{b}_{r}")
        for l in (range(L) if save else sorted({0, L - 1})):
            for nm, key in zip(cache_names(l, r), ("kc8", "vc8", "sk8", "sv8")):
                p.view(nm, f"A{l}_r{r}_{ia[key]}", 0, 4 * int(np.prod(shA[ia[key]])))
                p.out(nm)
    (p.root / "pre.sh").write_text(f"{ENVX}set -e\n{PY} prefill_prep.py ref {CACHE} {L}\n{PY} prefill_prep.py prepchain8 . {CACHE} {L} {NB} {S}\n")
    (p.root / "post.sh").write_text(f"{ENVX}{PY} prefill_prep.py postchain8 . \"$1\" {CACHE} {L} {NB} {S} {save}\nrm -f ./*.bin\n")
    p.write(iters=3, bench=0)
    out = work / "out"
    so = neffchain_run.run(p.root, out, timeout=900, pre_timeout=5400)
    chain_ = [x for x in so.splitlines() if x.startswith("chain")]
    if chain_:
        tok = float(chain_[0].split("avg")[1].split()[0])
        print(f"RESULT chained {NB} blocks, L={L} K={K}: {128 * NB} tokens in {tok / 1000:.1f} ms -> {128 * NB * 1e6 / tok:.0f} tok/s")
    if (out / "post.log").exists():
        print((out / "post.log").read_text())


PROF_SH = """
export PATH=/usr/local/bin:/opt/aws/neuron/bin:$PATH HOME=/home/ubuntu NEURON_RT_VISIBLE_CORES=0-1 NEURON_RT_ROOT_COMM_ID=127.0.0.1:62129
mkdir -p prof.cap && cp {neff} prof.cap/graph.neff && cd prof.cap
$LOCK neuron-profile capture -n graph.neff -s ../prof.ntff --collectives-workers-per-node 2 --collectives-worker-count 2 --num-exec 3 --profile-nth-exec 3 > cap.log 2>&1 || echo capture rc $?
for f in ../prof*.ntff; do b=${{f%.ntff}}; neuron-profile view -n graph.neff -s $f --output-format json --output-file $b.json > view.log 2>&1; done
cd ..
for j in prof*.json; do echo == $j; {py} ana.py $j --seg {seg} --bins {bins} --top 14 --ar 4 --dmasz; done
if [ -n "{win}" ]; then {py} prefill_win.py prof_rank_0_exec_3.json {win} | head -600; fi
rm -f prof*.json prof*.ntff
"""


def timing(work, L, T0, K, S=None, nm="pf8t", prof=False):
    c = ps.Cfg(T0=T0, kv8=True, S=S)
    p, nL, shA, shM, na, nm_ = setup(work, c, L, K, True, (), True, f"{nm}{T0}k{K}")
    steps(p, nL, shA, shM, L, K, nm_, False)
    RB = 4 * 128 * c.H
    for r in range(2):
        p.lines.append(f"core {r}")
        p.view(f"Y{r}", f"Y{L - 1}_{r}", 0, RB)
        p.out(f"Y{r}")
    (p.root / "pre.sh").write_text(f"set -e\n{PY} prefill_prep.py ref {CACHE} 1\n{PY} prefill_prep.py prep8 . {CACHE} {L} {T0} {c.S} 1 1 1\n")
    (p.root / "post.sh").write_text(f"{PY} -c \"import numpy as np,sys;y=np.fromfile(sys.argv[1]+'/Y0',np.float32);print('Y finite',np.isfinite(y).all(),'absmax',np.abs(y).max())\" \"$1\"\nrm -f ./*.bin\n")
    if prof:
        shutil.copy(rl.TOOLS.parent / "deploy/neuron-reap/decode-prof/ana.py", p.root / "ana.py")
        shutil.copy(rl.TOOLS / "prefill_win.py", p.root / "prefill_win.py")
        seg = ",".join(["attn", "mlp"] * K)
        with open(p.root / "post.sh", "a") as f:
            f.write(PROF_SH.format(neff=f"{nm}{T0}k{K}.neff", py=PY, seg=seg, bins=int(os.environ.get("PBIN", "200")), win=os.environ.get("PWIN", "")))
    p.write(iters=10, bench=0)
    out = work / "out"
    so = neffchain_run.run(p.root, out, timeout=1200 if prof else 600, pre_timeout=1800)
    chain = [x for x in so.splitlines() if x.startswith("chain")]
    if chain:
        tok = float(chain[0].split("avg")[1].split()[0])
        print(f"RESULT L={L} T0={T0} K={K}: 128-row block {tok / 1000:.2f} ms -> {128e6 / tok:.0f} tok/s; per layer {tok / L:.0f} us")
    if (out / "post.log").exists():
        print((out / "post.log").read_text())


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if a[0] == "chain":
        chain(Path(a[1]), int(a[2]), int(a[3]), int(a[4]), a[5] if len(a) > 5 else "")
    elif a[0] == "time":
        timing(Path(a[1]), int(a[2]), int(a[3]), int(a[4]), int(a[5]) if len(a) > 5 and a[5] != "-" else None, prof="--prof" in sys.argv)
    elif a[0] == "attn":
        attn(Path(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else None)
