#!/usr/bin/env python3
"""Autoregressive loop on the direct path (Devstral 24B fp8, trn1.2xlarge, TP2): plan builders and box launcher.

  python3 tools/loop_tp.py build WORK [--L 40 --K 5 --B 2 --S 2048 --NB 16] [--st] [--dapp] [--head [--dbglog]] [--serve] [--headonly]
        -> WORK/ship/{dec,pf}/ (NEFFs + serve plans), the box modules and tools/loop_box.py
           --dapp   decd/: device KV append;   --head   dech/: + device head;   --serve   serve/: prefill + decode + head in ONE
           plan (shared weight buffers, device cache copy; driven by tools/loop_serve.py and, as the engine's backend, by
           tools/direct_worker.py); --logits: serve/ also gets a second head NEFF (mark h2) that writes the f32 logits (host sampling);   --st   skip the prefill-only plan
  python3 tools/loop_tp.py run WORK SCRIPT.sh [--timeout S]
        ship WORK/ship + extra files to the box, run SCRIPT.sh there (cwd = shipped dir, in the background),
        poll its log, fetch WORK/out/ (small files only: the job script decides what lands in out/)

Design (docs/neuron-loop.md): position is data. Every decode graph is built for POS = S - 1 and takes a per-row key
mask input; the host moves the freshly written slot S-1 to slot n_past after each step. One decode NEFF per
(B, S, K), one prefill NEFF per 128-row block offset.
"""
import base64
import json
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_stream as bt  # noqa: E402
import neffchain_run as nr  # noqa: E402
import prefill_stream as ps  # noqa: E402
import real_layer as rl  # noqa: E402
from direct_plan import ChainPlan  # noqa: E402

TOOLS = Path(__file__).resolve().parent
# default bf16 GEMM input sites of the decode graph (batch_stream Cfg.gin16): all four since 2026-12-21 (faster and more
# accurate, soaked: docs/neuron-loop.md sections 18, 19); LOOP_G16=none = the fp8-input graph (byte-identical streams).
# The head's 'lm' site: on in the candidate head (the default head, LOOP_HEAD below), opt-in for the old head
# (LOOP_G16=q,o,h,d,lm).
LOOP_G16_DEFAULT = "q,o,h,d"
# streamed-attention schedule switches (batch_stream Cfg.kvopt): same operations on the same operands (hidden states bitwise
# equal on device), B = 8 S = 2048 59.66 -> 57.81 ms, B = 4 S = 32768 119.6 -> 99.7 ms; LOOP_KV=none = the old schedule
LOOP_KV_DEFAULT = "ord,mp,ra"
# decode attention (batch_stream Cfg.attn): 'row' = one row at a time (LOOP_KV schedule), 'rowgroup' = up to 8 rows x 16
# heads on the 128 partitions, group DMAs (docs/neuron-loop.md section 20). Hidden states bitwise equal on device (B = 4,
# 6, 8, 12, 16); rowgroup is the default from B = 4 on (S = 2048, p10: B = 4 -1.8 %, 8 -4.5 %, 16 -10.6 %; B = 4 / S = 32768
# -21.8 %); at B = 2 the two are equal (+0.2 % for rowgroup), so B < 4 keeps the per-row graph. LOOP_ATTN = row | rowgroup.
LOOP_ATTN_MIN_B = 4


def attn_default(B):
    return "rowgroup" if B >= LOOP_ATTN_MIN_B else "row"
# device head (docs/neuron-loop.md section 20): "cand" = the fp8 head also returns per column group (max, index, second
# max) and the host decides among the near-maximal candidates with exact f32 logits of those bf16 lm_head rows
# (tools/loop_head.py HeadCand; shards in the permuted vocabulary order, `loop_head.py prep perm`); LOOP_HEAD=fp8 = the
# old head (device argmax of the fp8 logits is the token; byte-identical NEFF, contiguous shards).
LOOP_HEAD_DEFAULT = "cand"


def head_mode():
    import os
    m = os.environ.get("LOOP_HEAD", LOOP_HEAD_DEFAULT)
    assert m in ("cand", "fp8", "w16"), m      # w16: bf16 lm_head shard on the device (evaluation; `loop_head.py prep w16`)
    return m
MODS = tuple(sorted(set(rl.MODULES + ("batch_stream.py", "batch_prep.py", "prefill_stream.py", "prefill_prep.py",
                                      "prefill_kv8.py", "loop_box.py", "loop_bench.py", "loop_head.py", "loop_serve.py", "loop_soak.py", "direct_session.py", "direct_worker.py", "loop_ref.py", "loop_tok.py", "loop_ana.py", "loop_dq.py",
                                      "loop_acc.py", "loop_headana.py"))))


def dec_plan(root: Path, L, K, B, S, name="ld", dapp=False, head=False, dbglog=False, serve=False, NB=16, Kdec=None,
             share=False, logits_head=False):
    """Kdec: layers per DECODE graph when it differs from the prefill's K (serve plans).
    share: every layer uses layer 0's buffers (weights, scales, KV cache): a TIMING-ONLY plan (loop_bench.py, zero
    buffers) whose device memory does not grow with L - the only way a 32k-context cache fits next to 40 layers."""
    Kd = Kdec or K
    c = bt.Cfg(B, kv8=True, CH=512, H=5120, NQ=16, NKV=4, S=S, I=16384, POS=S - 1, eps=1e-5, theta=1e9)
    c.pmask = True
    c.dapp = dapp
    import os
    c.b16 = set(x for x in os.environ.get("LOOP_B16", "").split(",") if x)       # bf16 transients (bisect knob), default none
    c.gin16 = set(x for x in os.environ.get("LOOP_G16", LOOP_G16_DEFAULT).split(",") if x and x not in ("lm", "none"))   # bf16 GEMM inputs (q,o,h,d)
    c.alias = os.environ.get("LOOP_ALIAS", "0") == "1"                              # in-place all-reduce / residual tiles (SB)
    c.kvopt = set(x for x in os.environ.get("LOOP_KV", LOOP_KV_DEFAULT).split(",") if x and x != "none")   # ord,mp,ra
    c.attn = os.environ.get("LOOP_ATTN", attn_default(B))                            # row | rowgroup (docs section 20)
    if B < 2:         # batch_stream needs M >= 2 (a single stream: B = 2 with an idle row, or the block_stream graph)
        raise ValueError(f"B = {B}: the batched decode graph needs B >= 2 (serve one stream as B = 2 with an idle row)")
    # odd B (3, 5, 7, ..) is supported since 2026-12-22 (docs section 20.6): the PE transposes write even-stride PSUM tiles;
    # batch_stream.emit refuses any graph whose PE transposes would not (check_psum_transposes), so odd B cannot run wrong silently
    assert c.attn in ("row", "rowgroup"), c.attn
    if os.environ.get("LOOP_RING"):                                                  # weight ring slot size in KB (4 slots)
        c.ring = (1024 * int(os.environ["LOOP_RING"]), 4)
    if os.environ.get("LOOP_RG_DMA"):
        c.rg_dma = os.environ["LOOP_RG_DMA"]
    if os.environ.get("LOOP_DAPP_BATCH"):
        c.dapp_batch = int(os.environ["LOOP_DAPP_BATCH"])
    if os.environ.get("LOOP_NSLOT"):
        c.NSLOT = int(os.environ["LOOP_NSLOT"])
    g_ = os.environ.get("LOOP_DAPP_GUARD", "clamp")                                         # clamp (default) | check | none
    c.dapp_guard = None if g_ == "none" else g_
    p = ChainPlan(root)
    key = f"{name}{'d' if dapp else ''}{B}k{K}s{S}{'al' if c.alias else ''}{'b' + ''.join(sorted(c.b16)) if c.b16 else ''}" \
          f"{('rg' + (c.rg_dma if c.rg_dma != bt.RG_DMA_DEFAULT else '')) if c.attn == 'rowgroup' else ('v' + ''.join(sorted(x[0] for x in c.kvopt)) if c.kvopt else '')}" \
          f"{'r' + str(c.ring[0] // 1024) if c.ring else ''}" \
          f"{'g' + ''.join(sorted(c.gin16)) if c.gin16 else ''}{(c.dapp_guard or 'noguard') if (dapp and c.dapp_guard != 'clamp') else ''}"
    key = key.replace(f"k{K}s", f"k{Kd}s")
    neff = p.neffs._get(key, lambda d: bt.emit(d, c, name=key, layers=Kd))
    sh = bt.in_shapes(c)
    SHR = (2, 21, 22) if dapp else (2, 21)
    RB = 4 * B * c.H
    p.lines += ["serve", "ccload 2"]
    SI = (0, 2, 21, 22) if dapp else None        # per-step inputs: ONE buffer SI_r per core (x | cs | mask | aoff), the
    al = lambda v: -(-v // 4096) * 4096          # graph inputs are views of it -> two host writes per step
    off_si, o_ = {}, 0
    if SI:
        for i in SI:
            off_si[i] = o_
            o_ += al(4 * int(np.prod(sh[i])))
    p.si_off, p.si_bytes = off_si, o_
    for r in range(2):
        p.lines.append(f"core {r}")
        if SI:
            p.buf(f"SI_r{r}", o_)
        for i in SHR:
            if SI and i in SI:
                p.view(f"C_r{r}_{i}", f"SI_r{r}", off_si[i], 4 * int(np.prod(sh[i])))
            else:
                p.buf(f"C_r{r}_{i}", 4 * int(np.prod(sh[i])))
        for l in range(1 if share else L):
            for i, s_ in enumerate(sh):
                if i in SHR or (i == 0 and l > 0):
                    continue
                if SI and i == 0 and l == 0:
                    p.view(f"L0_r{r}_0", f"SI_r{r}", off_si[0], 4 * int(np.prod(s_)))
                    continue
                p.buf(f"L{l}_r{r}_{i}", 4 * int(np.prod(s_)))
        for l in range(L):
            p.buf(f"Y{l}_{r}", RB)
    gsz = [Kd] * (L // Kd) + ([L % Kd] if L % Kd else [])
    if serve:
        pf_serve(p, L, K, B, S, NB, sh)
    p.lines.append("mark d0")
    l0 = 0
    for g, kg in enumerate(gsz):
        p.lines.append("par on")
        for r in range(2):
            p.lines.append(f"core {r}")
            ins = [f"L0_r{r}_0" if g == 0 else f"Y{l0 - 1}_{r}"] + \
                [f"C_r{r}_{i}" if i in SHR else f"L{0 if share else l}_r{r}_{i}" for l in range(l0, l0 + kg)
                 for i in range(1, len(sh))]
            p.step(neff, [f"input{i}={nm}" for i, nm in enumerate(ins)], [f"output0=Y{l0 + kg - 1}_{r}"])
        p.lines.append("par off")
        l0 += kg
    p.lines.append("mark d1")
    if SI:
        import json as _json
        (p.root / "si.json").write_text(_json.dumps({**{str(k): v for k, v in off_si.items()}, "bytes": o_}))
    if head:
        head_steps(p, L, B, dbglog)
        p.lines.append("mark h1")
        if logits_head:        # fallback for host sampling: same head + the f32 logits of every row (HDBG). `run d0 h2` / `run d1 h2`
            head_steps(p, L, B, True, second=True)   # also run head 1 first (1.4 ms): the marks are positions in one step list
            p.lines.append("mark h2")
    (p.root / "plan.txt").write_text("\n".join(p.lines) + "\n")
    return p


# decode input index -> prefill (attention / MLP) input index of the SAME bytes: the weights, scales, rope rotation and the
# ones tile are identical in the two graph families (plain row-major fp8 [K, N] + [128, n] f32 tiles), so one set of
# buffers serves both (the old two-process flow kept two 11 GB copies).
PF_SHARED = {"A": {1: 1, 5: 3, 9: 4, 11: 5, 13: 7, 14: 8, 18: 9}, "M": {6: 1, 7: 2, 8: 3, 15: 5, 16: 6, 17: 7, 19: 8}}


def pf_serve(p, L, K, B, S, NB, dsh):
    """prefill graphs in the decode plan: prefill weight inputs are views of the decode weight buffers L{l}_r{r}_{i},
    own buffers only for the block activations, the one-row prefill cache, the causal mask and the sel8 constant; after
    each prompt `cp{b}a` -> `cp{b}b` copies its cache (device -> device) into row b of the decode cache."""
    cs_ = {b: ps.Cfg(T0=128 * b, kv8=True, S=S) for b in range(NB)}
    neffs = {b: p.neffs._get(f"pf8c{b}k{K}s{S}{cs_[b].tag()}",
                             lambda d, b=b: ps.emit_layers(d, cs_[b], K, f"pf8c{b}k{K}s{S}{cs_[b].tag()}"))
             for b in range(NB)}
    na, shA = ps.attn_inputs(cs_[0])
    nm_, shM = ps.mlp_inputs(cs_[0])
    RB = 4 * 128 * cs_[0].H
    mi = [i for i, x in enumerate(nm_) if i > 0 and x != "ones"]
    ng = L // K
    pfi = {"A": {v: k for k, v in PF_SHARED["A"].items()}, "M": {v: k for k, v in PF_SHARED["M"].items()}}
    for r in range(2):
        p.lines.append(f"core {r}")
        p.buf(f"PFMASK_r{r}", 4 * int(np.prod(shA[6])))
        p.buf(f"PFSEL_r{r}", 4 * int(np.prod(shA[10])))
        for b in range(NB):
            p.buf(f"X{b}_r{r}", RB)
            p.buf(f"CS{b}_r{r}", 4 * 128 * 256)
        for l in range(L):
            for i, s_ in enumerate(shA):
                if i in (0, 2):
                    continue
                nb_ = 4 * int(np.prod(s_))
                if i in pfi["A"]:
                    p.view(f"A{l}_r{r}_{i}", f"L{l}_r{r}_{pfi['A'][i]}", 0, nb_)
                elif i == 6:
                    p.view(f"A{l}_r{r}_6", f"PFMASK_r{r}", 0, nb_)
                elif i == 10:
                    p.view(f"A{l}_r{r}_10", f"PFSEL_r{r}", 0, nb_)
                else:
                    p.buf(f"A{l}_r{r}_{i}", nb_)
            for i in mi:
                nb_ = 4 * int(np.prod(shM[i]))
                p.view(f"M{l}_r{r}_{i}", f"L{l}_r{r}_{pfi['M'][i]}", 0, nb_)
            for pi_, di in ((11, 3), (12, 4), (13, 12), (14, 20)):       # decode cache row views (row b of the decode cache)
                rb = p.sizes[f"L{l}_r{r}_{di}"] // B
                assert rb == 4 * int(np.prod(shA[pi_])), (l, pi_, rb)
                for b in range(B):
                    p.view(f"CR{l}_r{r}_{di}_b{b}", f"L{l}_r{r}_{di}", b * rb, rb)
        for g in range(ng):
            p.buf(f"YG{g}_r{r}", RB)
    for b in range(NB):
        p.lines.append(f"mark pb{b}")
        for g in range(ng):
            l0 = g * K
            p.lines.append("par on")
            for r in range(2):
                p.lines.append(f"core {r}")
                ins = [f"X{b}_r{r}" if g == 0 else f"YG{g - 1}_r{r}"]
                for l in range(l0, l0 + K):
                    ins += [f"CS{b}_r{r}" if i == 2 else f"A{l}_r{r}_{i}" for i in range(1, len(shA))]
                    ins += [f"M{l}_r{r}_{i}" for i in mi]
                p.step(neffs[b], [f"input{i}={x}" for i, x in enumerate(ins)], [f"output0=YG{g}_r{r}"])
            p.lines.append("par off")
    p.lines.append(f"mark pb{NB}")
    for b in range(B):
        p.lines.append(f"mark cp{b}a")
        for r in range(2):
            p.lines.append(f"core {r}")
            for l in range(L):
                for pi_, di in ((11, 3), (12, 4), (13, 12), (14, 20)):
                    p.copy(f"A{l}_r{r}_{pi_}", f"CR{l}_r{r}_{di}_b{b}")
        p.lines.append(f"mark cp{b}b")


def head_cfg(B, dbglog=False):
    hc = bt.Cfg(B, H=5120, NQ=16, NKV=4, S=128, I=16384, POS=127, eps=1e-5, theta=1e9)
    hc.head, hc.dbglog = True, dbglog
    import os
    hc.hcand = head_mode() == "cand"
    hc.hw16 = head_mode() == "w16"
    # bf16 normed hidden state into the fp8 lm_head matmul (no fp8 activation error, no quantise chain): always for the
    # candidate head (LOOP_HEAD_LM=0: fp8 input, evaluation only), opt-in for the old head (LOOP_G16=...,lm)
    if "lm" in os.environ.get("LOOP_G16", "").split(",") or (hc.hcand and os.environ.get("LOOP_HEAD_LM", "1") != "0"):
        hc.gin16 = {"lm"}
    return hc


def head_steps(p, L, B, dbglog, second=False):
    """device head after the layer graphs: non-collective NEFF, one per core; input0 = the last layer's output (HX_r when
    L == 0: a head-only plan). Buffers HW (fp8 lm_head shard [H, NV]), HG / HWS / HIO / HGB / HONES (constants), HRES
    (out0 [B, 2] = max logit, 1-based shard index), HDBG (dbglog: logits [B, NV]), HCAND (candidate head: [B, 3 * NG] =
    per column group max | 1-based shard index | second max)."""
    hc = head_cfg(B, dbglog)
    neff = p.neffs._get(f"head{B}{'c' if hc.hcand else ''}{'w' if hc.hw16 else ''}{'g' if dbglog else ''}{'lm16' if hc.gin16 else ''}",
                        lambda d: bt.emit_head(d, hc, name=f"head{B}"))
    hs = bt.head_in_shapes(hc)
    if not second:          # the second head NEFF reuses the first one's buffers (weights, constants, HRES) and adds HDBG
        p.lines.append("ccload off")
    for r in range(2):
        p.lines.append(f"core {r}")
        if not second:
            if L == 0:
                p.buf(f"HX_r{r}", 4 * B * hc.H)
            for nm, sh in zip(("HW", "HONES", "HG", "HWS", "HIO", "HGB"), hs[1:]):
                p.buf(f"{nm}_r{r}", 4 * int(np.prod(sh)))
            p.buf(f"HRES_r{r}", 8 * B)
        if dbglog:
            p.buf(f"HDBG_r{r}", 4 * B * hc.NV)
        if hc.hcand and not second:
            p.buf(f"HCAND_r{r}", 12 * B * hs[6][1])              # hs[6] = (1, NG)
    p.lines.append("par on")
    for r in range(2):
        p.lines.append(f"core {r}")
        x = f"HX_r{r}" if L == 0 else f"Y{L - 1}_{r}"
        ins = [x] + [f"{nm}_r{r}" for nm in ("HW", "HONES", "HG", "HWS", "HIO", "HGB")]
        p.step(neff, [f"input{i}={v}" for i, v in enumerate(ins)],
               [f"output{k_}={v}" for k_, v in enumerate([f"HRES_r{r}"] + ([f"HDBG_r{r}"] if dbglog else []) +
                                                         ([f"HCAND_r{r}"] if hc.hcand else []))])
    p.lines.append("par off")


def pf_plan(root: Path, L, K, S, NB):
    p = ChainPlan(root)
    cs_ = {b: ps.Cfg(T0=128 * b, kv8=True, S=S) for b in range(NB)}
    neffs = {b: p.neffs._get(f"pf8c{b}k{K}s{S}{cs_[b].tag()}",
                             lambda d, b=b: ps.emit_layers(d, cs_[b], K, f"pf8c{b}k{K}s{S}{cs_[b].tag()}"))
             for b in range(NB)}
    na, shA = ps.attn_inputs(cs_[0])
    nm_, shM = ps.mlp_inputs(cs_[0])
    RB = 4 * 128 * cs_[0].H
    mi = [i for i, x in enumerate(nm_) if i > 0 and x != "ones"]
    p.lines += ["serve", "ccload 2"]
    ng = L // K
    for r in range(2):
        p.lines.append(f"core {r}")
        for b in range(NB):
            p.buf(f"X{b}_r{r}", RB)
            p.buf(f"CS{b}_r{r}", 4 * 128 * 256)
        for l in range(L):
            for i, s_ in enumerate(shA):
                if i in (0, 2):
                    continue
                p.buf(f"A{l}_r{r}_{i}", 4 * int(np.prod(s_)))
            for i in mi:
                p.buf(f"M{l}_r{r}_{i}", 4 * int(np.prod(shM[i])))
        for g in range(ng):
            p.buf(f"YG{g}_r{r}", RB)
    for b in range(NB):
        p.lines.append(f"mark pb{b}")
        for g in range(ng):
            l0 = g * K
            p.lines.append("par on")
            for r in range(2):
                p.lines.append(f"core {r}")
                ins = [f"X{b}_r{r}" if g == 0 else f"YG{g - 1}_r{r}"]
                for l in range(l0, l0 + K):
                    ins += [f"CS{b}_r{r}" if i == 2 else f"A{l}_r{r}_{i}" for i in range(1, len(shA))]
                    ins += [f"M{l}_r{r}_{i}" for i in mi]
                p.step(neffs[b], [f"input{i}={x}" for i, x in enumerate(ins)], [f"output0=YG{g}_r{r}"])
            p.lines.append("par off")
    p.lines.append(f"mark pb{NB}")
    (p.root / "plan.txt").write_text("\n".join(p.lines) + "\n")
    return p


def build(work: Path, L=40, K=5, B=2, S=2048, NB=16, st=False, pf0=False, dapp=False, head=False, dbglog=False, serve=False, logits=False,
          headonly=False):
    ship = work / "ship"
    if ship.exists():
        shutil.rmtree(ship)
    ship.mkdir(parents=True)
    dec_plan(ship / "dec", L, K, B, S)
    if dapp:           # device append: one more decode plan (position-as-data DMA destinations)
        dec_plan(ship / "decd", L, K, B, S, dapp=True)
    if serve:          # ONE plan: prefill + decode + head sharing the weight buffers (no process restart between them)
        dec_plan(ship / "serve", L, K, B, S, dapp=True, head=True, dbglog=dbglog, serve=True, NB=NB, logits_head=logits)
    if head:           # device append + device head (final norm, fp8 lm_head, argmax per core shard)
        dec_plan(ship / "dech", L, K, B, S, dapp=True, head=True, dbglog=dbglog)
    if headonly:       # head-only plan (no layers): input HX_r, `run d1 h1` (tools/loop_head.py test / replay)
        dec_plan(ship / "headonly", 0, K, B, S, dapp=True, head=True, dbglog=dbglog)
    if not st:
        pf_plan(ship / "pf", L, K, S, NB)
        if pf0:         # PF_DQ=0: plain kv8 attention in the prefill (the bisect of the handoff prompt-D error)
            import os
            os.environ["PF_DQ"] = "0"
            try:
                pf_plan(ship / "pf0", L, K, S, NB)
            finally:
                del os.environ["PF_DQ"]
    for m in MODS:
        if (TOOLS / m).exists():
            shutil.copy(TOOLS / m, ship / m)
    for m in rl.MODULES:
        shutil.copy(TOOLS / m, ship / m)
    return ship


def run(work: Path, script: str, extra=(), timeout=3600, poll=20):
    """ship WORK/ship (+ extra files {name: path}) and run `script` (bash, cwd = the shipped dir) in the background."""
    ship = work / "ship"
    rid = time.strftime("%H%M%S") + "_" + uuid.uuid4().hex[:6]
    for nm, pth in dict(extra).items():
        shutil.copy(pth, ship / nm)
    (ship / "job.sh").write_text(script)
    tgz = work / f".ship_{rid}.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(ship, arcname="ship")
        tf.add(nr.SRC, arcname="neffchain.cpp")
    subprocess.run([nr.AWS, "s3", "cp", "--quiet", str(tgz), f"s3://{nr.BUCKET}/{nr.PREFIX}/{rid}.tgz"], check=True)
    tgz.unlink()
    url = nr.presign_put(f"{nr.PREFIX}/{rid}.out.tgz")
    url_b64 = base64.b64encode(url.encode()).decode()
    boot = f"""#!/bin/bash
set -u
unset NEURON_LOGICAL_NC_CONFIG
export PATH=$PATH:/usr/local/bin:/opt/aws/neuron/bin
D=/home/ubuntu/work/loop/{rid}
mkdir -p $D && cd $D
ok=0
for t in 1 2 3 4 5; do aws s3 cp --quiet s3://{nr.BUCKET}/{nr.PREFIX}/{rid}.tgz in.tgz && tar xzf in.tgz && ok=1 && break; sleep 2; done
[ $ok = 1 ] || {{ echo "FETCH FAIL"; exit 1; }}
mkdir -p {nr.BOXDIR}
if [ ! -x {nr.BOXDIR}/neffchain ] || ! cmp -s neffchain.cpp {nr.BOXDIR}/neffchain.cpp; then
  cp neffchain.cpp {nr.BOXDIR}/neffchain.cpp
  g++ -std=c++20 -O2 -I/opt/aws/neuron/include -o {nr.BOXDIR}/neffchain {nr.BOXDIR}/neffchain.cpp -L/opt/aws/neuron/lib -lnrt -pthread -Wl,-rpath,/opt/aws/neuron/lib 2>&1 | tail -20
fi
cd ship
export LOOP_OUT=$D/out
mkdir -p $LOOP_OUT
nohup bash -c 'timeout {timeout} bash job.sh > ../job.log 2>&1; echo "rc=$?" > ../done' > /dev/null 2>&1 &
echo started $D
echo {url_b64} > $D/url.b64
"""
    status, so, se = nr.ssm(boot, 300)
    print(f"[start {status}] {so.strip()[-300:]}", se.strip()[-500:])
    D = f"/home/ubuntu/work/loop/{rid}"
    t0 = time.time()
    last = ""
    while time.time() - t0 < timeout + 300:
        time.sleep(poll)
        st_, so, _ = nr.ssm(f"cat {D}/done 2>/dev/null; tail -n 12 {D}/job.log 2>/dev/null | cut -c1-300", 60)
        if so != last:
            print(so.rstrip()[-1800:], flush=True)
            last = so
        if "rc=" in so.split("\n")[0] or so.startswith("rc="):
            break
    pack = f"""cd {D}; tar czf res.tgz out job.log 2>/dev/null; U=$(cat url.b64 | base64 -d); curl -sS -X PUT -T res.tgz "$U" > /dev/null && echo PUT_OK; ls -la res.tgz"""
    status, so, _ = nr.ssm(pack, 300)
    print(so)
    res = work / f".res_{rid}.tgz"
    for _ in range(10):
        r = subprocess.run([nr.AWS, "s3", "cp", "--quiet", f"s3://{nr.BUCKET}/{nr.PREFIX}/{rid}.out.tgz", str(res)])
        if r.returncode == 0:
            break
        time.sleep(3)
    out = work / f"out_{rid}"
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(res) as tf:
        tf.extractall(out, filter="data")
    res.unlink()
    print("results in", out)
    return out, D


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = {}
    for k_ in ("L", "K", "B", "S", "NB"):
        if f"--{k_}" in a:
            i = a.index(f"--{k_}")
            kw[k_] = int(a[i + 1])
            del a[i:i + 2]
    st = "--st" in a
    pf0 = "--pf0" in a
    dapp = "--dapp" in a
    head = "--head" in a
    serve = "--serve" in a
    headonly = "--headonly" in a
    dbglog = "--dbglog" in a
    logits = "--logits" in a
    a = [x for x in a if x not in ("--st", "--pf0", "--dapp", "--head", "--dbglog", "--serve", "--logits", "--headonly")]
    if a[0] == "build":
        ship = build(Path(a[1]), st=st, pf0=pf0, dapp=dapp, head=head, dbglog=dbglog, serve=serve, logits=logits, headonly=headonly, **kw)
        print("built", ship, sorted(p.name for p in (ship / "dec").glob("*.neff")))
    elif a[0] == "run":
        run(Path(a[1]), Path(a[2]).read_text())
