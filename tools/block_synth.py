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


class Cfg:
    """Block geometry. G = NQ // NKV q heads share each kv head; S = cache
    length (multiple of 128); the token sits at POS (< S)."""

    def __init__(self, H, NQ, NKV, S, I, POS, eps=1e-6, theta=1e6):
        assert H % 128 == 0 and I % 128 == 0 and S % 128 == 0 and NQ % NKV == 0 and POS < S
        self.H, self.NQ, self.NKV, self.S, self.I, self.POS = H, NQ, NKV, S, I, POS
        self.eps, self.theta = eps, theta
        self.G, self.KT, self.FT, self.ST = NQ // NKV, H // 128, I // 128, S // 128
        self.RT, self.VT = NQ + NKV, NKV
        self.NC = (self.RT + self.VT) * 128
        self.TP = qr.tpad(M, self.RT)
        self.QC = NQ * M

    def key(self):
        return f"{self.H}_{self.NQ}_{self.NKV}_{self.S}_{self.I}_{self.POS}"


def layout(c: Cfg):
    KT, FT, RT, VT, NC, TP, QC = c.KT, c.FT, c.RT, c.VT, c.NC, c.TP, c.QC
    KVB = c.NKV * c.ST                      # [128 s, D] cache blocks per partition
    # SB: operands top-down under the identity. Region A holds Wcat, then Wu
    # (re-loaded once the qkv projection is done); region B holds Wg, then Wd
    # (once the gate projection is done). Scratch grows up from SCRATCH0.
    top = n.IDENT
    lay = {}
    for name, per_part in (("x", 4 * c.H), ("A", max(KT * 4 * NC, KT * 4 * c.I)),
                           ("B", max(KT * 4 * c.I, FT * 4 * c.H)), ("wo", c.NQ * 4 * c.H),
                           ("kc", KVB * 512), ("vc", KVB * 512), ("ones", 512), ("sel", 512),
                           ("rot", 512), ("mask", 4 * c.ST)):
        top -= _align(per_part)
        lay[name] = top
    lay.update(wcat=lay["A"], wu=lay["A"], wg=lay["B"], wd=lay["B"])
    s = n.SCRATCH0 + 64
    for name, size in (("sc", 1), ("xT", KT * M), ("sq", KT * M), ("ms", M), ("r1", M),
                       ("xn", KT * M), ("cs", 2 * TP), ("PT", (RT + VT) * M), ("PTr", RT * M),
                       ("t1", RT * M), ("t2", RT * M), ("rq", RT * M), ("KT", c.NKV * c.S),
                       ("e", QC * c.ST), ("rs", QC), ("p", QC * c.ST), ("oc", QC),
                       ("tmp", QC), ("o", QC), ("Po", KT * M), ("h1", KT * M),
                       ("sq2", KT * M), ("ms2", M), ("r2", M), ("hn", KT * M),
                       ("th", FT * M), ("g", FT * M), ("u", FT * M), ("s", FT * M),
                       ("sg", FT * M), ("a", FT * M), ("dn", KT * M), ("y", KT * M),
                       ("yo", c.H), ("kvo", 2 * c.NKV * 128)):
        lay[name] = s
        s += _align(4 * size)
    if s > top:
        raise ValueError(f"SB overflow: scratch to {s:#x}, operands from {top:#x}")
    B = [n.PSUM + n.BANK * i for i in range(n.NBANKS)]
    lay.update(p_xT=B[0], p_xs=B[0] + 1024, p_hs=B[0] + 1536, p_qkv=B[1], p_rot=B[1] + 1024,
               p_KT=B[2], p_sc=B[3], p_es=B[3] + 1024, p_pv=B[3] + 1536,
               p_pp=B[4], p_op=B[4] + 1024, p_g=B[5], p_u=B[5] + 1024, p_dn=B[6], p_kv=B[7],
               p_y=B)                      # y transposes reuse banks 0.. at the very end
    assert 4 * M * KT <= 1024 and 4 * M * (RT + VT) <= 1024 and 4 * M * RT <= 1024
    assert 4 * M * FT <= 1024 and KVB * 512 <= n.BANK, "K^T blocks must fit one bank"
    assert 4 * QC * c.ST <= 1024 and 4 * QC <= 512 and 4 * c.H <= 4 * n.BANK
    assert 2 * c.NKV <= 4, "k/v output transposes: one bank"
    return lay


def build(c: Cfg):
    L = layout(c)
    KT, FT, RT, VT, NC, TP, QC, G, ST = c.KT, c.FT, c.RT, c.VT, c.NC, c.TP, c.QC, c.G, c.ST
    H, I, S, POS, NQ, NKV = c.H, c.I, c.S, c.POS, c.NQ, c.NKV
    P = Prog(L["sc"])
    ve = P.ve
    SD = {nm: n.SEM_DMA0 + i for i, nm in enumerate(
        ("x", "kc", "ones", "cs", "rot", "mask", "wcat", "vc", "sel", "wo", "wg", "wu", "wd", "y", "kv"))}
    ID = n.IDENT
    tile = lambda base, t: base + 4 * M * t            # [128, M] tile t of a region
    blk = lambda base, j, st: base + 512 * (j * ST + st)   # [128, 128] cache block

    # ---------------- rms1 on x^T; K^T blocks
    P.pe_wait(n.SEM_IDENT, 16)
    for kt in range(KT):
        c_xT = P.pe_group([(L["x"] + 512 * kt + 0x1FC, ID)], (SD["x"], 16) if kt == 0 else None,
                          M, 128, M, tile(L["p_xT"], kt), M, 2, True, signal=kt == KT - 1)
    P.pe_wait(SD["kc"], 16)
    for b in range(NKV * ST):
        c_KT = P.pe_group([(L["kc"] + 512 * b + 0x1FC, ID)], None, 128, 128, 128,
                          L["p_KT"] + 512 * b, 128, 2, True, signal=b == NKV * ST - 1)
    a_xT = P.act_op(L["p_xT"], L["xT"], KT * M, n.F_COPY, wait=(n.SEM_PE, c_xT))
    a_KT = P.act_op(L["p_KT"], L["KT"], NKV * S, n.F_COPY, wait=(n.SEM_PE, c_KT))
    ve.op(n.tensor_tensor, L["xT"], L["xT"], L["sq"], KT * M, n.ALU_MUL, ext=(n.SEM_ACT, a_xT))
    d_sq = ve.n
    P.pe_wait(SD["ones"], 16)
    c_xs = P.pe_group([(L["ones"] + 0x1FC, tile(L["sq"], kt)) for kt in range(KT)],
                      (n.SEM_DVE, d_sq), 128, 128, M, L["p_xs"], M, 3, False)
    a_ms = P.act_op(L["p_xs"], L["ms"], M, n.F_COPY, wait=(n.SEM_PE, c_xs), scale=1.0 / H, bias=c.eps)
    p_r1 = P.pool_rsqrt(L["ms"], L["r1"], M, wait=(n.SEM_ACT, a_ms))
    for kt in range(KT):
        ve.op(n.tensor_tensor, tile(L["xT"], kt), L["r1"], tile(L["xn"], kt), M, n.ALU_MUL,
              ext=(n.SEM_POOL, p_r1) if kt == 0 else None)
    d_xn = ve.n

    # ---------------- qkv projection + rope
    P.pe_wait(SD["wcat"], 16)
    P.pe_wait(SD["cs"], 16)
    NTq = RT + VT
    for t in range(NTq):
        c_qkv = P.pe_group([(L["wcat"] + kt * 4 * NC + t * 512 + 0x1FC, tile(L["xn"], kt))
                            for kt in range(KT)], (n.SEM_DVE, d_xn) if t == 0 else None,
                           128, 128, M, tile(L["p_qkv"], t), M, 3, False, signal=t == NTq - 1)
    a_PT = P.act_op(L["p_qkv"], L["PT"], NTq * M, n.F_COPY, wait=(n.SEM_PE, c_qkv))
    # rot(q/k)^T = R-tile (LW) x q^T-tile: one 128x128 LW+MM per roped tile
    P.pe_wait(SD["rot"], 16)
    for t in range(RT):
        c_rot = P.pe_group([(L["rot"] + 0x1FC, tile(L["PT"], t))], (n.SEM_ACT, a_PT) if t == 0 else None,
                           128, 128, M, tile(L["p_rot"], t), M, 3, False, signal=t == RT - 1)
    a_rot = P.act_op(L["p_rot"], L["PTr"], RT * M, n.F_COPY, wait=(n.SEM_PE, c_rot))
    CT, STb = L["cs"], L["cs"] + 4 * TP
    ve.op(n.tensor_tensor, L["PT"], CT, L["t1"], RT * M, n.ALU_MUL, ext=(n.SEM_ACT, a_rot))
    ve.op(n.tensor_tensor, L["PTr"], STb, L["t2"], RT * M, n.ALU_MUL)
    ve.op(n.tensor_tensor, L["t1"], L["t2"], L["rq"], RT * M, n.ALU_ADD)
    d_rope = ve.n
    for j in range(NKV):          # new k column of kv head j -> K^T column POS
        a_kins = P.act_op(tile(L["rq"], NQ + j), L["KT"] + 4 * (j * S + POS), 1, n.F_COPY,
                          wait=(n.SEM_DVE, d_rope) if j == 0 else None)
    assert a_kins > a_KT

    # ---------------- attention, per kv head j (its G q heads = q columns j*G*M ..)
    GC = G * M
    P.pe_wait(SD["mask"], 16)     # the exp below reads the mask; it waits on these scores
    sc = lambda j, st: 4 * GC * (st * NKV + j)         # score/p tile (j, st): s-tile major
    for j in range(NKV):
        for st in range(ST):
            c_sc = P.pe_group([(L["KT"] + 4 * (j * S + st * 128) + 0x1FC, tile(L["rq"], j * G))],
                              (n.SEM_ACT, a_kins) if (j == 0 and st == 0) else None, 128, 128, GC,
                              L["p_sc"] + sc(j, st), GC, 3, False,
                              signal=(j == NKV - 1 and st == ST - 1))
    # exp(score + mask[s]): the cache slots after POS are empty -> bias -3e4
    # (per-partition bias pointer, one ACT op per s-tile)
    for st in range(ST):
        a_e = P.act_op(L["p_sc"] + sc(0, st), L["e"] + sc(0, st), QC, n.F_EXP,
                       wait=(n.SEM_PE, c_sc) if st == 0 else None, bias_ptr=L["mask"] + 4 * st)
    for j in range(NKV):
        c_es = P.pe_group([(L["ones"] + 0x1FC, L["e"] + sc(j, st)) for st in range(ST)],
                          (n.SEM_ACT, a_e) if j == 0 else None, 128, 128, GC,
                          L["p_es"] + 4 * GC * j, GC, 3, False, signal=j == NKV - 1)
    ve.op(n.reciprocal, L["p_es"], L["rs"], QC, ext=(n.SEM_PE, c_es))
    for j in range(NKV):
        for st in range(ST):
            ve.op(n.tensor_tensor, L["e"] + sc(j, st), L["rs"] + 4 * GC * j, L["p"] + sc(j, st), GC,
                  n.ALU_MUL)
    d_p = ve.n
    P.pe_wait(SD["vc"], 16)
    P.pe_wait(SD["sel"], 16)
    for j in range(NKV):
        c_pv = P.pe_group([(blk(L["vc"], j, st) + 0x1FC, L["p"] + sc(j, st)) for st in range(ST)],
                          (n.SEM_DVE, d_p) if j == 0 else None, 128, 128, GC,
                          L["p_pv"] + 4 * GC * j, GC, 3, False, signal=j == NKV - 1)
    for j in range(NKV):          # p[:, POS] broadcast over d (selector rows = POS % 128)
        c_pp = P.pe_group([(L["sel"] + 0x1FC, L["p"] + sc(j, POS // 128))], None, 128, 128, GC,
                          L["p_pp"] + 4 * GC * j, GC, 3, False, signal=j == NKV - 1)
    a_oc = P.act_op(L["p_pv"], L["oc"], QC, n.F_COPY, wait=(n.SEM_PE, c_pv))
    for j in range(NKV):          # * v^T[d] of kv head j (per-partition scale pointer)
        a_tmp = P.act_op(L["p_pp"] + 4 * GC * j, L["tmp"] + 4 * GC * j, GC, n.F_COPY,
                         wait=(n.SEM_PE, c_pp) if j == 0 else None,
                         scale_ptr=tile(L["PT"], RT + j))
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
    a_ms2 = P.act_op(L["p_hs"], L["ms2"], M, n.F_COPY, wait=(n.SEM_PE, c_hs), scale=1.0 / H, bias=c.eps)
    p_r2 = P.pool_rsqrt(L["ms2"], L["r2"], M, wait=(n.SEM_ACT, a_ms2))
    for kt in range(KT):
        ve.op(n.tensor_tensor, tile(L["h1"], kt), L["r2"], tile(L["hn"], kt), M, n.ALU_MUL,
              ext=(n.SEM_POOL, p_r2) if kt == 0 else None)
    d_hn = ve.n

    # ---------------- MLP (gate, then up, then down)
    P.pe_wait(SD["wg"], 16)
    for f in range(FT):
        c_gate = P.pe_group([(L["wg"] + kt * 4 * I + f * 512 + 0x1FC, tile(L["hn"], kt)) for kt in range(KT)],
                            (n.SEM_DVE, d_hn) if f == 0 else None, 128, 128, M, tile(L["p_g"], f), M, 3,
                            False, signal=f == FT - 1)
    P.pe_wait(SD["wu"], 16)
    for f in range(FT):
        c_gu = P.pe_group([(L["wu"] + kt * 4 * I + f * 512 + 0x1FC, tile(L["hn"], kt)) for kt in range(KT)],
                          None, 128, 128, M, tile(L["p_u"], f), M, 3, False, signal=f == FT - 1)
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

    # ---------------- back to row layout: y [M, H], kv [M, 2*NKV*128]
    for t in range(KT):
        P.pe_group([(tile(L["y"], t) + 4 * M - 4, ID)], (n.SEM_DVE, d_y) if t == 0 else None,
                   128, M, 128, L["p_y"][t // 4] + 512 * (t % 4), 128, 2, True, signal=t == KT - 1)
    srcs = [tile(L["rq"], NQ + j) for j in range(NKV)] + [tile(L["PT"], RT + j) for j in range(NKV)]
    for i, src in enumerate(srcs):
        c_end = P.pe_group([(src + 4 * M - 4, ID)], None, 128, M, 128, L["p_kv"] + 512 * i, 128, 2,
                           True, signal=i == len(srcs) - 1)
    for b in range((KT + 3) // 4):
        P.act_op(L["p_y"][b], L["yo"] + 2048 * b, 128 * min(4, KT - 4 * b), n.F_COPY, nch=M,
                 wait=(n.SEM_PE, c_end) if b == 0 else None)
    a_end = P.act_op(L["p_kv"], L["kvo"], 2 * NKV * 128, n.F_COPY, nch=M)

    # ---------------- Pool: input DMAs in order of first use, the rsqrts, the
    # region-reuse DMAs (each after the Pool op that precedes its consumer, so
    # the in-order Pool queue never blocks on a later dependency), outputs.
    def din(name, idx, rows, rowbytes, dst, part_rows=True, wait=None):
        if part_rows:          # rows -> partitions (rows <= 128)
            return n.dma(SD[name], n.hbm(idx), (rowbytes, 1, rows, 1), n.sbuf(dst),
                         (n.PART_STRIDE, 1, rows, 1), rowbytes, wait=wait)
        # [rows, cols] -> 128 partitions x rows/128 blocks (row r -> part r%128, block r//128)
        return n.dma(SD[name], n.hbm(idx), (128 * rowbytes, rowbytes, rows // 128, 128),
                     n.sbuf(dst), (rowbytes, n.PART_STRIDE, rows // 128, 128), rowbytes, wait=wait)

    compute = P.pool[len(n.PROLOGUE):]
    r1, r2 = compute[:64], compute[64:128]
    pool = bytearray(n.PROLOGUE)
    pool += din("x", 0, M, 4 * H, L["x"])
    pool += din("kc", 3, NKV * S, 512, L["kc"], False)
    pool += din("ones", 9, 128, 512, L["ones"])
    pool += din("cs", 2, 128, 8 * TP, L["cs"])
    pool += din("rot", 11, 128, 512, L["rot"])
    pool += din("mask", 12, 128, 4 * ST, L["mask"])
    pool += din("wcat", 1, H, 4 * NC, L["wcat"], False)
    pool += din("vc", 4, NKV * S, 512, L["vc"], False)
    pool += din("sel", 10, 128, 512, L["sel"])
    pool += din("wo", 5, NQ * 128, 4 * H, L["wo"], False)
    pool += din("wg", 6, H, 4 * I, L["wg"], False)
    pool += r1
    pool += din("wu", 7, H, 4 * I, L["wu"], False, wait=(n.SEM_PE, c_qkv))     # region A: after qkv
    pool += r2
    pool += din("wd", 8, I, 4 * H, L["wd"], False, wait=(n.SEM_PE, c_gate))    # region B: after gate
    pool += n.dma(SD["y"], n.sbuf(L["yo"]), (n.PART_STRIDE, 1, M, 1), n.hbm(13), (4 * H, 1, M, 1),
                  4 * H, wait=(n.SEM_ACT, a_end))
    pool += n.dma(SD["kv"], n.sbuf(L["kvo"]), (n.PART_STRIDE, 1, M, 1), n.hbm(14),
                  (4 * 256 * NKV, 1, M, 1), 4 * 256 * NKV, wait=(n.SEM_ACT, a_end))
    pool += n.slot(164, wait=(SD["y"], 16))[:32] + bytes(32)
    pool += n.slot(164, wait=(SD["kv"], 16))[:32] + bytes(32)
    P.pool = pool
    sp_dma = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": n.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}],
        "id": 0, "queue": "qSPSpillReload0", "semaphore": n.SEM_IDENT}
    streams = {"PE0.bin": bytes(P.pe), "Activation0.bin": bytes(P.act), "DVE0.bin": bytes(ve.buf),
               "Pool0.bin": bytes(P.pool), "SP0.bin": bytes(P.sp)}
    return streams, sp_dma


def in_shapes(c: Cfg):
    return [(M, c.H), (c.H, c.NC), (128, 2 * c.TP), (c.NKV * c.S, D), (c.NKV * c.S, D),
            (c.NQ * D, c.H), (c.H, c.I), (c.H, c.I), (c.I, c.H), (128, 128), (128, 128), (128, 128),
            (128, c.ST)]


def emit(outdir, c: Cfg, name="block"):
    streams, sp_dma = build(c)
    return qr.container(outdir, streams, sp_dma, in_shapes(c),
                        [(M, c.H), (M, 2 * c.NKV * 128)], name, act_set="exp")


def make_model(c: Cfg, seed=7):
    """Synthetic weights (fp8 E4M3 per-column codes dequantized to f32 host-side)
    + a KV cache of POS earlier tokens."""
    from hip_frontend import decode_e4m3, encode_e4m3
    rng = np.random.default_rng(seed)

    def w8(shape, std):
        w = rng.standard_normal(shape) * std
        s = np.abs(w).max(axis=0) / 448.0
        return (decode_e4m3(encode_e4m3((w / s).astype(np.float32))).astype(np.float64) * s
                ).astype(np.float32)
    H, I, NQ, NKV = c.H, c.I, c.NQ, c.NKV
    m = {"g1": (1 + 0.1 * rng.standard_normal(H)).astype(np.float32),
         "g2": (1 + 0.1 * rng.standard_normal(H)).astype(np.float32),
         "Wq": w8((H, NQ * D), H ** -0.5), "Wk": w8((H, NKV * D), H ** -0.5),
         "Wv": w8((H, NKV * D), H ** -0.5), "Wo": w8((NQ * D, H), (NQ * D) ** -0.5),
         "Wg": w8((H, I), H ** -0.5), "Wu": w8((H, I), H ** -0.5), "Wd": w8((I, H), I ** -0.5)}
    xs = rng.standard_normal((c.POS + 1, H))
    m["x0"] = xs[c.POS].astype(np.float32)
    xn = rms_ref(xs[:c.POS], c.eps) * m["g1"]
    Kc = rope_synth.rope_ref(xn @ m["Wk"], np.arange(c.POS), c.theta)        # [POS, NKV*D]
    Vc = xn @ m["Wv"]
    m["Kc"] = Kc.reshape(c.POS, NKV, D).transpose(1, 0, 2).astype(np.float32)  # [NKV, POS, D]
    m["Vc"] = Vc.reshape(c.POS, NKV, D).transpose(1, 0, 2).astype(np.float32)
    return m


def rms_ref(x, eps):
    x = np.asarray(x, np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def reference(c: Cfg, m):
    f = {k: np.asarray(v, np.float64) for k, v in m.items()}
    x = f["x0"][None]
    xn = rms_ref(x, c.eps) * f["g1"]
    q = rope_synth.rope_ref(xn @ f["Wq"], [c.POS], c.theta).reshape(c.NQ, D)
    k = rope_synth.rope_ref(xn @ f["Wk"], [c.POS], c.theta).reshape(c.NKV, D)
    v = (xn @ f["Wv"]).reshape(c.NKV, D)
    a = np.zeros((c.NQ, D))
    for h in range(c.NQ):
        j = h // c.G
        K = np.concatenate([f["Kc"][j], k[j:j + 1]], 0)
        V = np.concatenate([f["Vc"][j], v[j:j + 1]], 0)
        sc = K @ q[h] / np.sqrt(D)
        p = np.exp(sc - sc.max())
        a[h] = (p / p.sum()) @ V
    h1 = x + a.reshape(1, -1) @ f["Wo"]
    hn = rms_ref(h1, c.eps) * f["g2"]
    g, u = hn @ f["Wg"], hn @ f["Wu"]
    y = h1 + (g / (1 + np.exp(-g)) * u) @ f["Wd"]
    return {"y": y[0], "k": k, "v": v}


def pack_inputs(c: Cfg, m):
    """Host-side packing: g1 folded into Wcat rows, 1/sqrt(D) into the q
    columns, g2 into Wg/Wu rows; caches hold zeros at row POS (empty slot)."""
    Wq = m["Wq"] * m["g1"][:, None] / np.sqrt(D)
    Wk = m["Wk"] * m["g1"][:, None]
    Wv = m["Wv"] * m["g1"][:, None]
    Wcat = np.concatenate([Wq, Wk, Wv], 1)
    CS = qr.pack_tables([c.POS], c.theta, M, c.RT)
    R = rope_synth.fold_rot_weights(np.eye(D))
    x = np.zeros((M, c.H), np.float32)
    x[0] = m["x0"]
    Kc = np.zeros((c.NKV, c.S, D), np.float32); Kc[:, :c.POS] = m["Kc"]
    Vc = np.zeros((c.NKV, c.S, D), np.float32); Vc[:, :c.POS] = m["Vc"]
    sel = np.zeros((128, 128), np.float32); sel[c.POS % 128] = 1.0
    srow = np.arange(c.S).reshape(c.ST, 128).T                     # [128 part, ST] -> s
    mask = np.where(srow <= c.POS, 0.0, -30000.0)
    f32 = lambda a: np.ascontiguousarray(a, np.float32)
    return [f32(x), f32(Wcat), f32(CS), Kc.reshape(-1, D), Vc.reshape(-1, D), f32(m["Wo"]),
            f32(m["Wg"] * m["g2"][:, None]), f32(m["Wu"] * m["g2"][:, None]), f32(m["Wd"]),
            np.ones((128, 128), np.float32), sel, f32(R), f32(mask)]


SMALL = dict(H=512, NQ=4, NKV=1, S=128, I=1024, POS=127)
LARGE = dict(H=1024, NQ=8, NKV=2, S=256, I=1536, POS=200)


def dve_streams_for_check():
    return [(f"block_synth {k}", build(Cfg(**v))[0]["DVE0.bin"])
            for k, v in (("small", SMALL), ("large", LARGE))]


if __name__ == "__main__":
    print(emit(sys.argv[1], Cfg(**SMALL)))
