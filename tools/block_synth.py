#!/usr/bin/env python3
"""Whole decode transformer block as ONE NEFF graph (class A, no neuronx-cc).

    y = h1 + W_d^T (silu(hn Wg) * (hn Wu)),  hn = rms(h1) (g2 folded in Wg/Wu)
    h1 = x + attn(rope(q), rope(k), v) Wo,    q/k/v = rms(x) Wcat (g1 folded)

Decode step for M=2 rows (row 0 = the token, row 1 = zero padding: the PE
LDWEIGHTS rows=1 case is degenerate), one KV head shared by NQ query heads
(head dim D=128), S=128 cache rows; the new token sits at position POS and
the caches passed in hold zeros at row POS (an empty slot).

Everything runs in the transposed orientation: activations are [128
partitions = feature, M columns] tiles, so every contraction is a PE
k-accumulated projection (the glm_synth-proven form) and no cross-partition
DVE work is needed:
  rms      x^T via PE identity transposes; sum of squares broadcast to all
           partitions by a ones-matrix matmul; mean+eps on ACT; rsqrt on the
           Pool engine (ALU 29, real there); xn^T = x^T * r on DVE
  qkv+rope as qkv_rope_synth (q pre-scaled by 1/sqrt(D) in the weights)
  scores^T [s, head] = K^T-tile (LW) x q^T (moving); K^T from a PE transpose
           of the cache, new k column inserted by a 1-element ACT copy
  softmax  exp on ACT (no max subtraction: |scores| must stay < ~80), column
           sums via the ones matmul (broadcast), reciprocal + multiply on DVE
  PV       o^T = V-tile (LW) x p^T; the new v row's term = v^T[d] * p[h, POS]
           with p[h, POS] broadcast by a selector-matrix matmul and v^T[d] as
           the ACT per-partition scale pointer
  o-proj   P^T + x^T (residual) -> h1^T; rms again -> hn^T
  MLP      gate^T/up^T projections, silu(g) = g * (tanh(g/2)+1)/2 (tanh is
           in exp_and_others, so one ACT table set serves exp and silu),
           down projection + h1^T residual -> y^T, PE transposes back to [M, H]
DVE ops follow the RAW rule (nisa.VeChain): every DVE op waits for all
previous DVE ops; cross-engine waits ride on 1-element carrier ops.

Inputs:  x [M,H], Wcat [H,(RT+1)*128] (= Wq|Wk|Wv), CS [128,2TP], Kc [S,D],
         Vc [S,D], Wo [NQ*D,H], Wg [H,I], Wu [H,I], Wd [I,H], ones [128,128],
         sel [128,128], R [128,128] (rotate-half matrix)
Outputs: y [M,H], kv [M,2*128] (new k row | new v row, for the cache update)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nisa as n  # noqa: E402
import qkv_rope_synth as qr  # noqa: E402
import rope_synth  # noqa: E402

M, D, S = 2, 128, 128


def _align(v, a=64):
    return -(-v // a) * a


class Prog:
    """Per-engine streams + semaphore counters."""

    def __init__(self, scratch):
        self.pe = bytearray(n.PROLOGUE)
        self.act = bytearray(n.PROLOGUE) + n.slot(35)
        self.pool = bytearray(n.PROLOGUE)
        self.sp = bytearray(n.PROLOGUE) + n.dma_trigger("qSPSpillReload0")
        self.ve = n.VeChain(scratch)
        self.c = {"pe": 0, "act": 0, "pool": 0}

    def pe_group(self, pairs, wait_first, rows, cols, nmov, dst, dn, mode, transpose, signal=True):
        steps = [(lw, a, p) for lw, a in pairs for p in (1, 2)]
        for i, (lw, a, p) in enumerate(steps):
            self.pe += n.ldweights(lw, cols, rows, cols, p, wait=wait_first if i == 0 else None)
            if transpose:
                acc = 1 if p == 1 else 2
            else:
                acc = 1 if i == 0 else (2 if i == len(steps) - 1 else 0)
            last = signal and i == len(steps) - 1
            self.pe += n.matmul(a, nmov, rows, cols, mode, acc, dst, dn, upd=n.SEM_PE if last else None)
        if signal:
            self.c["pe"] += 1
        return self.c["pe"]

    def pe_wait(self, sem, val):
        self.pe += n.slot(160, wait=(sem, val))

    def act_op(self, *a, **kw):
        self.act += n.act(*a, upd=n.SEM_ACT, **kw)
        self.c["act"] += 1
        return self.c["act"]

    def pool_rsqrt(self, src, dst, cnt, wait):
        self.pool += n.pool_rsqrt(src, dst, cnt, wait=wait, upd=n.SEM_POOL)
        self.c["pool"] += 1
        return self.c["pool"]


def layout(H, NQ, I):
    KT, FT = H // 128, I // 128
    RT, VT = NQ + 1, 1
    NC = (RT + VT) * 128
    TP = qr.tpad(M, RT)
    # SB: big operands top-down under the identity, scratch upward
    top = n.IDENT
    big = {}
    for name, per_part in (("x", 4 * H), ("wcat", KT * 4 * NC), ("wo", NQ * 4 * H),
                           ("wg", KT * 4 * I), ("wu", KT * 4 * I), ("wd", FT * 4 * H),
                           ("kc", 4 * D), ("vc", 4 * D), ("ones", 512), ("sel", 512),
                           ("rot", 512)):
        top -= _align(per_part)
        big[name] = top
    s = n.SCRATCH0 + 64
    lay = dict(big)
    for name, size in (("sc", 1), ("xT", KT * M), ("sq", KT * M), ("ms", M), ("r1", M),
                       ("xn", KT * M), ("cs", 2 * TP), ("PT", (RT + VT) * M), ("PTr", RT * M),
                       ("t1", RT * M), ("t2", RT * M), ("rq", RT * M), ("KT", S),
                       ("e", NQ * M), ("rs", NQ * M), ("p", NQ * M), ("oc", NQ * M),
                       ("tmp", NQ * M), ("o", NQ * M), ("Po", KT * M), ("h1", KT * M),
                       ("sq2", KT * M), ("ms2", M), ("r2", M), ("hn", KT * M),
                       ("th", FT * M), ("g", FT * M), ("u", FT * M), ("s", FT * M),
                       ("sg", FT * M), ("a", FT * M), ("dn", KT * M), ("y", KT * M),
                       ("yo", H), ("kvo", 2 * 128)):
        lay[name] = s
        s += _align(4 * size)
    if s > top:
        raise ValueError(f"SB overflow: scratch to {s:#x}, operands from {top:#x}")
    B = [n.PSUM + n.BANK * i for i in range(n.NBANKS)]
    lay.update(p_xT=B[0], p_xs=B[0] + 1024, p_hs=B[0] + 1536, p_qkv=B[1], p_rot=B[1] + 1024, p_KT=B[2],
               p_sc=B[3], p_es=B[3] + 512, p_pv=B[3] + 1024, p_pp=B[2] + 1024,
               p_op=B[4], p_g=B[5], p_u=B[5] + 1024, p_dn=B[6], p_kv=B[6] + 1024, p_y=B[7])
    assert 4 * M * KT <= 1024 and 4 * M * (RT + VT) <= 1024 and 4 * M * FT <= 1024
    assert 4 * H <= n.BANK, "output transposes need H <= 512 per bank"
    return lay, dict(KT=KT, FT=FT, RT=RT, VT=VT, NC=NC, TP=TP)


def build(H, NQ, I, POS, eps):
    lay, g = layout(H, NQ, I)
    KT, FT, RT, VT, NC, TP = (g[k] for k in ("KT", "FT", "RT", "VT", "NC", "TP"))
    L = lay
    P = Prog(L["sc"])
    ve = P.ve
    SD = {nm: n.SEM_DMA0 + i for i, nm in enumerate(
        ("x", "wcat", "cs", "kc", "vc", "wo", "wg", "wu", "wd", "ones", "sel", "rot", "y", "kv"))}
    ID = n.IDENT
    tile = lambda base, t: base + 4 * M * t            # [128, M] tile t of a region

    # ---------------- rms1 on x^T
    P.pe_wait(n.SEM_IDENT, 16)
    for kt in range(KT):
        c_xT = P.pe_group([(L["x"] + 512 * kt + 0x1FC, ID)], (SD["x"], 16) if kt == 0 else None,
                          M, 128, M, tile(L["p_xT"], kt), M, 2, True, signal=kt == KT - 1)
    P.pe_wait(SD["kc"], 16)
    c_KT = P.pe_group([(L["kc"] + 0x1FC, ID)], None, 128, 128, 128, L["p_KT"], 128, 2, True)
    a_xT = P.act_op(L["p_xT"], L["xT"], KT * M, n.F_COPY, wait=(n.SEM_PE, c_xT))
    a_KT = P.act_op(L["p_KT"], L["KT"], S, n.F_COPY, wait=(n.SEM_PE, c_KT))
    ve.op(n.tensor_tensor, L["xT"], L["xT"], L["sq"], KT * M, n.ALU_MUL, ext=(n.SEM_ACT, a_xT))
    d_sq = ve.n
    P.pe_wait(SD["ones"], 16)
    c_xs = P.pe_group([(L["ones"] + 0x1FC, tile(L["sq"], kt)) for kt in range(KT)],
                      (n.SEM_DVE, d_sq), 128, 128, M, L["p_xs"], M, 3, False)
    a_ms = P.act_op(L["p_xs"], L["ms"], M, n.F_COPY, wait=(n.SEM_PE, c_xs), scale=1.0 / H, bias=eps)
    p_r1 = P.pool_rsqrt(L["ms"], L["r1"], M, wait=(n.SEM_ACT, a_ms))
    for kt in range(KT):
        ve.op(n.tensor_tensor, tile(L["xT"], kt), L["r1"], tile(L["xn"], kt), M, n.ALU_MUL,
              ext=(n.SEM_POOL, p_r1) if kt == 0 else None)
    d_xn = ve.n

    # ---------------- qkv + rope (as qkv_rope_synth)
    P.pe_wait(SD["wcat"], 16)
    P.pe_wait(SD["cs"], 16)
    NTq = RT + VT
    for t in range(NTq):
        c_qkv = P.pe_group([(L["wcat"] + kt * 4 * NC + t * 512 + 0x1FC, tile(L["xn"], kt))
                            for kt in range(KT)], (n.SEM_DVE, d_xn) if t == 0 else None,
                           128, 128, M, tile(L["p_qkv"], t), M, 3, False, signal=t == NTq - 1)
    a_PT = P.act_op(L["p_qkv"], L["PT"], NTq * M, n.F_COPY, wait=(n.SEM_PE, c_qkv))
    # rot(q/k)^T = R^T-tile x q^T-tile (R = rotate-half signed permutation, one
    # 128x128 LW per tile) instead of folding R into a second copy of Wq/Wk
    # (saves (NQ+1)*128 weight columns of DMA + projection work)
    P.pe_wait(SD["rot"], 16)
    for t in range(RT):
        c_rot = P.pe_group([(L["rot"] + 0x1FC, tile(L["PT"], t))], (n.SEM_ACT, a_PT) if t == 0 else None,
                           128, 128, M, tile(L["p_rot"], t), M, 3, False, signal=t == RT - 1)
    a_rot = P.act_op(L["p_rot"], L["PTr"], RT * M, n.F_COPY, wait=(n.SEM_PE, c_rot))
    CT, ST = L["cs"], L["cs"] + 4 * TP
    ve.op(n.tensor_tensor, L["PT"], CT, L["t1"], RT * M, n.ALU_MUL, ext=(n.SEM_ACT, a_rot))
    ve.op(n.tensor_tensor, L["PTr"], ST, L["t2"], RT * M, n.ALU_MUL)
    ve.op(n.tensor_tensor, L["t1"], L["t2"], L["rq"], RT * M, n.ALU_ADD)
    d_rope = ve.n
    # new k column (row 0 of the k tile) into K^T column POS
    a_kins = P.act_op(tile(L["rq"], NQ), L["KT"] + 4 * POS, 1, n.F_COPY, wait=(n.SEM_DVE, d_rope))
    assert a_kins > a_KT

    # ---------------- attention
    QC = NQ * M                                               # q columns (head h at 2h)
    c_sc = P.pe_group([(L["KT"] + 0x1FC, L["rq"])], (n.SEM_ACT, a_kins), 128, 128, QC,
                      L["p_sc"], QC, 3, False)
    a_e = P.act_op(L["p_sc"], L["e"], QC, n.F_EXP, wait=(n.SEM_PE, c_sc))
    c_es = P.pe_group([(L["ones"] + 0x1FC, L["e"])], (n.SEM_ACT, a_e), 128, 128, QC,
                      L["p_es"], QC, 3, False)
    ve.op(n.reciprocal, L["p_es"], L["rs"], QC, ext=(n.SEM_PE, c_es))
    ve.op(n.tensor_tensor, L["e"], L["rs"], L["p"], QC, n.ALU_MUL)
    d_p = ve.n
    P.pe_wait(SD["vc"], 16)
    P.pe_wait(SD["sel"], 16)
    c_pv = P.pe_group([(L["vc"] + 0x1FC, L["p"])], (n.SEM_DVE, d_p), 128, 128, QC,
                      L["p_pv"], QC, 3, False)
    c_pp = P.pe_group([(L["sel"] + 0x1FC, L["p"])], None, 128, 128, QC, L["p_pp"], QC, 3, False)
    a_oc = P.act_op(L["p_pv"], L["oc"], QC, n.F_COPY, wait=(n.SEM_PE, c_pv))
    a_tmp = P.act_op(L["p_pp"], L["tmp"], QC, n.F_COPY, wait=(n.SEM_PE, c_pp),
                     scale_ptr=tile(L["PT"], RT))                # v^T[d] (v tile, row 0)
    ve.op(n.tensor_tensor, L["oc"], L["tmp"], L["o"], QC, n.ALU_ADD, ext=(n.SEM_ACT, a_tmp))
    d_o = ve.n

    # ---------------- o-proj + residual
    P.pe_wait(SD["wo"], 16)
    for t in range(KT):
        c_op = P.pe_group([(L["wo"] + h * 4 * H + t * 512 + 0x1FC, tile(L["o"], h)) for h in range(NQ)],
                          (n.SEM_DVE, d_o) if t == 0 else None, 128, 128, M, tile(L["p_op"], t), M, 3,
                          False, signal=t == KT - 1)
    a_Po = P.act_op(L["p_op"], L["Po"], KT * M, n.F_COPY, wait=(n.SEM_PE, c_op))
    ve.op(n.tensor_tensor, L["Po"], L["xT"], L["h1"], KT * M, n.ALU_ADD, ext=(n.SEM_ACT, a_Po))
    ve.op(n.tensor_tensor, L["h1"], L["h1"], L["sq2"], KT * M, n.ALU_MUL)
    d_sq2 = ve.n

    # ---------------- rms2
    c_hs = P.pe_group([(L["ones"] + 0x1FC, tile(L["sq2"], kt)) for kt in range(KT)],
                      (n.SEM_DVE, d_sq2), 128, 128, M, L["p_hs"], M, 3, False)
    a_ms2 = P.act_op(L["p_hs"], L["ms2"], M, n.F_COPY, wait=(n.SEM_PE, c_hs), scale=1.0 / H, bias=eps)
    p_r2 = P.pool_rsqrt(L["ms2"], L["r2"], M, wait=(n.SEM_ACT, a_ms2))
    for kt in range(KT):
        ve.op(n.tensor_tensor, tile(L["h1"], kt), L["r2"], tile(L["hn"], kt), M, n.ALU_MUL,
              ext=(n.SEM_POOL, p_r2) if kt == 0 else None)
    d_hn = ve.n

    # ---------------- MLP
    P.pe_wait(SD["wg"], 16)
    P.pe_wait(SD["wu"], 16)
    for w, dst in (("wg", "p_g"), ("wu", "p_u")):
        for f in range(FT):
            c_gu = P.pe_group([(L[w] + kt * 4 * I + f * 512 + 0x1FC, tile(L["hn"], kt)) for kt in range(KT)],
                              (n.SEM_DVE, d_hn) if (w == "wg" and f == 0) else None, 128, 128, M,
                              tile(L[dst], f), M, 3, False, signal=f == FT - 1)
    P.act_op(L["p_g"], L["th"], FT * M, n.F_TANH, wait=(n.SEM_PE, c_gu), scale=0.5)
    P.act_op(L["p_g"], L["g"], FT * M, n.F_COPY)
    a_u = P.act_op(L["p_u"], L["u"], FT * M, n.F_COPY)
    ve.op(n.ts, L["th"], L["s"], FT * M, n.ALU_ADD, 1.0, n.ALU_MUL, 0.5, ext=(n.SEM_ACT, a_u))
    ve.op(n.tensor_tensor, L["s"], L["g"], L["sg"], FT * M, n.ALU_MUL)
    ve.op(n.tensor_tensor, L["sg"], L["u"], L["a"], FT * M, n.ALU_MUL)
    d_a = ve.n
    P.pe_wait(SD["wd"], 16)
    for t in range(KT):
        c_dn = P.pe_group([(L["wd"] + f * 4 * H + t * 512 + 0x1FC, tile(L["a"], f)) for f in range(FT)],
                          (n.SEM_DVE, d_a) if t == 0 else None, 128, 128, M, tile(L["p_dn"], t), M, 3,
                          False, signal=t == KT - 1)
    a_dn = P.act_op(L["p_dn"], L["dn"], KT * M, n.F_COPY, wait=(n.SEM_PE, c_dn))
    ve.op(n.tensor_tensor, L["dn"], L["h1"], L["y"], KT * M, n.ALU_ADD, ext=(n.SEM_ACT, a_dn))
    d_y = ve.n

    # ---------------- back to row layout: y [M, H], kv [M, 256]
    for t in range(KT):
        P.pe_group([(tile(L["y"], t) + 4 * M - 4, ID)], (n.SEM_DVE, d_y) if t == 0 else None,
                   128, M, 128, L["p_y"] + 512 * t, 128, 2, True, signal=t == KT - 1)
    srcs = [tile(L["rq"], NQ), tile(L["PT"], RT)]              # k (roped), v
    for j, src in enumerate(srcs):
        c_end = P.pe_group([(src + 4 * M - 4, ID)], None, 128, M, 128, L["p_kv"] + 512 * j, 128, 2,
                           True, signal=j == 1)
    P.act_op(L["p_y"], L["yo"], H, n.F_COPY, nch=M, wait=(n.SEM_PE, c_end))
    a_end = P.act_op(L["p_kv"], L["kvo"], 256, n.F_COPY, nch=M)

    # ---------------- DMAs (Pool): inputs first, then the Pool compute, then outputs
    pool_in = bytearray()

    def din(name, idx, rows, rowbytes, dst, part_rows=True):
        nonlocal pool_in
        if part_rows:          # rows -> partitions (rows <= 128)
            pool_in += n.dma(SD[name], n.hbm(idx), (rowbytes, 1, rows, 1), n.sbuf(dst),
                             (n.PART_STRIDE, 1, rows, 1), rowbytes)
        else:                  # [rows, cols] weight -> 128 partitions x rows/128 k-tiles
            pool_in += n.dma(SD[name], n.hbm(idx), (128 * rowbytes, rowbytes, rows // 128, 128),
                             n.sbuf(dst), (rowbytes, n.PART_STRIDE, rows // 128, 128), rowbytes)

    # issue order = order of first use (the PE waits on them in this order; a
    # late small DMA, e.g. the ones matrix, would otherwise stall everything
    # behind the whole 10 MB of weights)
    din("x", 0, M, 4 * H, L["x"])
    din("kc", 3, S, 4 * D, L["kc"])
    din("ones", 9, 128, 512, L["ones"])
    din("cs", 2, 128, 8 * TP, L["cs"])
    din("rot", 11, 128, 512, L["rot"])
    din("wcat", 1, H, 4 * NC, L["wcat"], False)
    din("vc", 4, S, 4 * D, L["vc"])
    din("sel", 10, 128, 512, L["sel"])
    din("wo", 5, NQ * D, 4 * H, L["wo"], False)
    din("wg", 6, H, 4 * I, L["wg"], False)
    din("wu", 7, H, 4 * I, L["wu"], False)
    din("wd", 8, I, 4 * H, L["wd"], False)
    compute = P.pool
    P.pool = bytearray(n.PROLOGUE) + pool_in + compute[len(n.PROLOGUE):]
    P.pool += n.dma(SD["y"], n.sbuf(L["yo"]), (n.PART_STRIDE, 1, M, 1), n.hbm(12), (4 * H, 1, M, 1),
                    4 * H, wait=(n.SEM_ACT, a_end))
    P.pool += n.dma(SD["kv"], n.sbuf(L["kvo"]), (n.PART_STRIDE, 1, M, 1), n.hbm(13), (1024, 1, M, 1),
                    1024, wait=(n.SEM_ACT, a_end))
    P.pool += n.slot(164, wait=(SD["y"], 16))[:32] + bytes(32)
    P.pool += n.slot(164, wait=(SD["kv"], 16))[:32] + bytes(32)
    sp_dma = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": n.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}],
        "id": 0, "queue": "qSPSpillReload0", "semaphore": n.SEM_IDENT}
    streams = {"PE0.bin": bytes(P.pe), "Activation0.bin": bytes(P.act), "DVE0.bin": bytes(ve.buf),
               "Pool0.bin": bytes(P.pool), "SP0.bin": bytes(P.sp)}
    return streams, sp_dma, g


def emit(outdir, H, NQ, I, POS, eps=1e-6, name="block"):
    streams, sp_dma, g = build(H, NQ, I, POS, eps)
    NC = g["NC"]
    ins = [(M, H), (H, NC), (128, 2 * g["TP"]), (S, D), (S, D), (NQ * D, H), (H, I), (H, I), (I, H),
           (128, 128), (128, 128), (128, 128)]
    return qr.container(outdir, streams, sp_dma, ins, [(M, H), (M, 256)], name, act_set="exp")


def pack_inputs(m, POS, theta):
    """Host-side packing (constant per model / per position): folds g1 into
    Wcat rows, 1/sqrt(D) into the q columns, g2 into Wg/Wu rows."""
    NQ = m["Wq"].shape[1] // D
    Wq = m["Wq"] * m["g1"][:, None] / np.sqrt(D)
    Wk = m["Wk"] * m["g1"][:, None]
    Wv = m["Wv"] * m["g1"][:, None]
    Wcat = np.concatenate([Wq, Wk, Wv], 1)
    RT = NQ + 1
    CS = qr.pack_tables([POS], theta, M, RT)
    R = rope_synth.fold_rot_weights(np.eye(D))     # x^T-tile -> rot(x)^T-tile
    x = np.zeros((M, m["x0"].shape[0]), np.float32)
    x[0] = m["x0"]
    Kc = np.zeros((S, D), np.float32); Kc[:POS] = m["Kc"]
    Vc = np.zeros((S, D), np.float32); Vc[:POS] = m["Vc"]
    sel = np.zeros((128, 128), np.float32); sel[POS] = 1.0
    f32 = lambda a: np.ascontiguousarray(a, np.float32)
    return [f32(x), f32(Wcat), f32(CS), Kc, Vc, f32(m["Wo"]),
            f32(m["Wg"] * m["g2"][:, None]), f32(m["Wu"] * m["g2"][:, None]), f32(m["Wd"]),
            np.ones((128, 128), np.float32), sel, f32(R)]


def dve_streams_for_check():
    return [("block_synth H512 NQ4 I1024", build(512, 4, 1024, 127, 1e-6)[0]["DVE0.bin"])]


if __name__ == "__main__":
    print(emit(sys.argv[1], 512, 4, 1024, 127))
