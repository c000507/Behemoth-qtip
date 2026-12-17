#!/usr/bin/env python3
"""Batched decode graph: B independent sequences (rows) per launch, fp8,
tensor parallel with in-graph all-reduces, K layers per graph.

Same math as block_stream.build(fp8=True, gdev=True, tp_cc=True, layers=K),
generalized from M = 2 (one token row + a zero pad row) to M = B rows:

- Every projection runs weights-moving (block_stream.proj_rows): the
  activation tile [128 k, M] is the stationary operand, so the PE work per
  projection does not depend on M. Results land in PSUM row-major [M, 512]
  per bank and are transposed back to [128, M] tiles in waves through a
  staging bank (no PSUM region scales with M).
- fp8 activation scales are per row: max |A| per row (M strided reduces, a
  transpose, a free-axis max), s_m = max_m / 232; A[:, t*M + m] * (1 / s_m)
  by one DVE op with a zero-stride broadcast operand; the dequant multiplies
  by s_m on the PSUM -> SB copy in row layout (partition = row). So no row's
  numbers depend on another row (batch invariant by construction).
- Attention per row b: row b's q columns are gathered (strided DVE copy),
  scored against row b's own KV cache (double-buffered SB slot, DMAd per
  row), and the output columns scattered back. All rows share one position
  POS (identical-length sequences).
- Per-column weight scales and rms weights are [128, NT] tiles broadcast
  over the M columns (zero-stride pattern), not replicated.

Inputs per layer (20; the graph takes x, then layers x 19): x [M, H], Wcat,
CS, Kc [M*NKV*S, D], Vc, Wo, Wg, Wu, Wd, ones, sel, R, mask, wsq [128, NTq],
wso [128, KT], wsg [128, FT], wsu, wsd [128, KT], gw1 [128, KT], gw2.
Outputs: y [M, H] (last layer), kv [M, 2*NKV*128] per layer.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import block_stream as bst  # noqa: E402
import block_synth as bs  # noqa: E402
import cc_synth as cc  # noqa: E402
import glm_synth as gs  # noqa: E402
import nisa as n  # noqa: E402
import qkv_rope_synth as qr  # noqa: E402
from block_synth import D, _align  # noqa: E402

FP8 = bst.FP8
NIN = 20
CC_OUT, CC_IN = 22, 23


def pat(b, off, addr, steps, nums):
    struct.pack_into("<IhHHHHH", b, off, addr, steps[0], steps[1], steps[2], nums[0], nums[1], nums[2])


def flat(k):
    return ((1, 1, 1), (k, 1, 1))


def rep_t(M, NT):          # [128, NT] tile, repeated along the M columns of each tile
    return ((0, 1, 1), (M, NT, 1))


def rep_m(M, NT):          # [128, M], repeated for each of NT tiles
    return ((1, 0, 1), (M, NT, 1))


def tt3(src0, p0, src1, p1, dst, pd, alu, wait=None, upd=None):
    b = bytearray(64)
    gs._head(b, 65, wait, upd)
    b[12], b[13], b[14], b[15] = 0xAA, gs.FP32, alu, 128
    pat(b, 16, src0, *p0)
    pat(b, 32, src1, *p1)
    pat(b, 48, dst, *pd)
    return bytes(b)


def ts3(src, ps, dst, pd, op0, imm0, op1=n.ALU_BYPASS, imm1=0.0, wait=None, upd=None):
    b = bytearray(64)
    gs._head(b, 67, wait, upd)
    pat(b, 16, src, *ps)
    b[32], b[33], b[34] = gs.FP32, gs.FP32, 128
    b[36], b[37] = op0, op1
    struct.pack_into("<ff", b, 40, imm0, imm1)
    pat(b, 48, dst, *pd)
    return bytes(b)


class Cfg(bs.Cfg):
    def __init__(self, M, **kw):
        super().__init__(**kw)
        self.M = M
        self.TP = qr.tpad(M, self.RT)


def layout(c: Cfg, slot_bytes, nslots):
    M, KT, FT, RT, VT, NQ, NKV, ST = c.M, c.KT, c.FT, c.RT, c.VT, c.NQ, c.NKV, c.ST
    NTq = RT + VT
    KVB = NKV * ST
    top = n.IDENT
    lay = {}
    for name, per_part in (("x", 4 * c.H), ("ring", slot_bytes * nslots), ("kc0", KVB * 512), ("kc1", KVB * 512),
                           ("vc0", KVB * 512), ("vc1", KVB * 512), ("ones", 512), ("sel", 512), ("rot", 512),
                           ("mask", 4 * ST)):
        top -= _align(per_part)
        lay[name] = top
    NTX = max(FT, KT, NQ, NTq)
    s = n.SCRATCH0 + 64
    for name, size in (("sc", 1), ("xT", KT * M), ("sq", KT * M), ("xs", M), ("ms", M), ("r1", M),
                       ("xn", KT * M), ("hn", KT * M), ("cs", 2 * c.TP), ("PT", NTq * M), ("PTr", RT * M), ("t1", RT * M),
                       ("t2", RT * M), ("rq", RT * M), ("KT", NKV * c.S), ("qb", NQ), ("e", NQ * ST), ("rs", NQ),
                       ("p", NQ * ST), ("oc", NQ), ("tmp", NQ), ("ob", NQ), ("o", NQ * M), ("Po", KT * M),
                       ("arA", KT * M), ("h1", KT * M), ("g", FT * M), ("u", FT * M), ("th", FT * M),
                       ("dn", KT * M), ("arB", KT * M), ("y", KT * M), ("yo", c.H), ("kvo", 2 * NKV * 128),
                       ("absn", NTX * M), ("cm", M), ("cmT", 128), ("gmax", 1), ("qi", 1),
                       ("dq", M), ("bcs", M), ("qs0", 1), ("qs1", 1), ("qs2", 1), ("qs3", 1),
                       ("xq8", KT * M // 4 + 1), ("o8", NQ * M // 4 + 1), ("hn8", KT * M // 4 + 1),
                       ("a8", FT * M // 4 + 1), ("wsq", NTq), ("wso", KT), ("wsg", FT), ("wsu", FT), ("wsd", KT),
                       ("gw1", KT), ("gw2", KT), ("rowbuf", 512 * 6)):
        lay[name] = s
        s += _align(4 * size)
    if s > top:
        raise ValueError(f"SB overflow: scratch to {s:#x}, operands from {top:#x} (M={M}, ring {slot_bytes}x{nslots})")
    lay["sb_free"] = top - s
    lay["banks"] = [n.PSUM + n.BANK * i for i in range(n.NBANKS)]
    return lay


class Banks:
    """PSUM bank reuse: PE must not write a bank while another engine reads it
    (status 1004 otherwise); claim() makes the PE wait for the last readers."""

    def __init__(self, P):
        self.P, self.readers = P, {}

    def claim(self, i):
        for sem, cnt in sorted(self.readers.pop(i, {}).items()):
            self.P.pe_wait(sem, cnt)

    def read(self, i, sem, cnt):
        r = self.readers.setdefault(i, {})
        r[sem] = max(r.get(sem, 0), cnt)


def build(c: Cfg, layers=1, slot_bytes=None, nslots=None, dbg=()):
    """dbg: [(SB region name, floats per partition)] -> an extra output
    [128, total] written at the end (debug; layers == 1)."""
    M, KT, FT, RT, VT, NQ, NKV, ST, S, POS, G, H, I = (c.M, c.KT, c.FT, c.RT, c.VT, c.NQ, c.NKV, c.ST, c.S, c.POS,
                                                       c.G, c.H, c.I)
    NTq, NC = RT + VT, c.NC
    assert 2 <= M <= 32 and NKV * ST * 512 <= n.BANK and 4 * M * RT <= n.BANK
    if slot_bytes is None:
        for slot_bytes, nslots in bst.RING_CHOICES:
            try:
                layout(c, slot_bytes, nslots)
                break
            except ValueError:
                continue
    L = layout(c, slot_bytes, nslots)
    B = L["banks"]
    SD = {nm: n.SEM_DMA0 + i for i, nm in enumerate(("x", "kc", "const", "vc", "y", "kv"))}
    consts = ["ones", "cs", "rot", "mask", "sel", "wsq", "wso", "wsg", "wsu", "wsd", "gw1", "gw2"]
    for nm in consts:
        SD[nm] = SD["const"]
    CW = 16 * len(consts)
    ring_sems = [n.SEM_DMA0 + 6 + i for i in range(nslots)]
    # one semaphore per KV slot: a DMA's completion arrives as 16 separate +1s,
    # so a wait for ">= 16k" is only safe if no other DMA on that semaphore is in
    # flight (two rows' cache DMAs on one semaphore let row 0 read a half-loaded
    # cache)
    SKV = {("kc", 0): SD["kc"], ("vc", 0): SD["vc"], ("kc", 1): n.SEM_DMA0 + 6 + nslots,
           ("vc", 1): n.SEM_DMA0 + 7 + nslots}
    assert SKV[("vc", 1)] < CC_OUT
    NINT = 1 + layers * (NIN - 1)
    VV0 = NINT + 1 + layers + (1 if dbg else 0) + 1     # after inputs and outputs (y, kv x layers, dbg)
    hx = lambda l_, i: i if i == 0 else 1 + l_ * (NIN - 1) + (i - 1)
    wn = lambda w_, l_: f"{w_}#{l_}"
    GCOLS = 512 * 6
    ring = bst.Ring(L["ring"], slot_bytes, nslots, ring_sems, 32, es=1)
    for l in range(layers):
        for w, idx, K_, N_ in (("wcat", 1, H, NC), ("wo", 5, NQ * D, H), ("wg", 6, H, I), ("wu", 7, H, I),
                               ("wd", 8, I, H)):
            ring.plan_rows(wn(w, l), hx(l, idx), K_, N_, GCOLS)
    P = bst.Prog(L["sc"], ring)
    ve = P.ve
    bk = Banks(P)
    ID = n.IDENT
    tile = lambda base, t: base + 4 * M * t
    blk = lambda base, j, st: base + 512 * (j * ST + st)

    def to_tiles(src_row, nt, dst, bank, first_wait=None):
        """row-layout [M, 128 * nt] (SB, 512 B per 128 columns) -> [128, nt*M]
        tiles at dst, transposing in waves through PSUM bank `bank`."""
        per = n.BANK // (4 * M)
        a = None
        for w0 in range(0, nt, per):
            w1 = min(nt, w0 + per)
            bk.claim(bank)
            for tt in range(w0, w1):
                cpe = P.pe_group([(src_row + 512 * tt + 0x1FC, ID)], first_wait if tt == 0 else None,
                                 M, 128, M, B[bank] + 4 * M * (tt - w0), M, 2, True, signal=tt == w1 - 1)
            a = P.act_op(B[bank], tile(dst, w0), (w1 - w0) * M, n.F_COPY, wait=(n.SEM_PE, cpe))
            bk.read(bank, n.SEM_ACT, a)
        return a

    def proj(w, KTp, N, stat, banks6, dst, stage, first_wait, qs):
        """weights-moving fp8 projection: dst [128, (N/128)*M] tiles = (A W) with
        the per-row act scale applied (ws column scales applied by the caller)."""
        R = ring
        a = None
        for g0 in range(0, N, GCOLS):
            ncols = min(GCOLS, N - g0)
            runs = [(c0, min(512, ncols - c0)) for c0 in range(0, ncols, 512)]
            for j in range(len(runs)):
                bk.claim(banks6[j])
            for k in range(KTp):
                ch = R.by_block[(w, k, g0)]
                if ch["i"] not in P.waited:
                    P.pe_wait(R.sems[ch["slot"]], 16 * (ch["gen"] + 1))
                    P.waited.add(ch["i"])
                ins = bytearray(n.ldweights(stat(k) + M - 1, M, 128, M, 0,
                                            wait=first_wait if (g0 == 0 and k == 0) else None))
                ins[32], ins[33] = FP8, 0
                P.pe += ins
                last_k_of_chunk = k == ch["k0"] + ch["kc"] - 1
                for j, (c0, nc) in enumerate(runs):
                    acc = (1 if k == 0 else 0) | (2 if k == KTp - 1 else 0)
                    sig = j == len(runs) - 1 and (last_k_of_chunk or k == KTp - 1)
                    ins = bytearray(n.matmul(R.addr_rows(ch, k, g0 + c0), nc, 128, M, 0, acc, B[banks6[j]], nc,
                                             upd=n.SEM_PE if sig else None))
                    ins[32], ins[33] = FP8, 0
                    P.pe += ins
                    if sig:
                        P.c["pe"] += 1
                if last_k_of_chunk:
                    jn = ch["i"] + R.R
                    if jn < len(R.chunks):
                        P.pool_items += R.dma(R.chunks[jn], wait=(n.SEM_PE, P.c["pe"]))
            # row layout -> SB with the per-row dequant scale (partition = row)
            ar = P.act_op(B[banks6[0]], L["rowbuf"], ncols, n.F_COPY, nch=M, wait=(n.SEM_PE, P.c["pe"]),
                          scale_ptr=qs)
            for j in range(len(runs)):
                bk.read(banks6[j], n.SEM_ACT, ar)
            a = to_tiles(L["rowbuf"], ncols // 128, tile(dst, g0 // 128), stage, first_wait=(n.SEM_ACT, ar))
        return a

    qcount = [0]

    def quantize(A, NT, dst8, ext, bank):
        """per-row fp8 quantization of A [128, NT*M] -> dst8 (bytes); returns
        (ACT count of the cast, SB address of the per-row scales s_m on
        partitions 0..M-1)."""
        qs = L[f"qs{qcount[0] % 4}"]
        qcount[0] += 1
        k = NT * M
        ve.op(n.ts, A, L["absn"], k, n.ALU_MUL, -1.0, n.ALU_BYPASS, 0.0, ext=ext)
        ve.op(n.tensor_tensor, A, L["absn"], L["absn"], k, n.ALU_MAX)        # |A|, in place
        # per-row max over the NT tiles: pairwise max tree over contiguous tile
        # blocks (a strided TENSOR_REDUCE ignored its step on device)
        nt = NT
        while nt > 1:
            h = nt // 2
            ve.op(n.tensor_tensor, L["absn"], L["absn"] + 4 * M * (nt - h), L["absn"], h * M, n.ALU_MAX)
            nt -= h
        ve.op(n.ts, L["absn"], L["cm"], M, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0)
        bk.claim(bank)
        c1 = P.pe_group([(L["cm"] + 4 * M - 4, ID)], (n.SEM_DVE, ve.n), 128, M, 128, B[bank], 128, 2, True)
        a1 = P.act_op(B[bank], L["cmT"], 128, n.F_COPY, nch=M, wait=(n.SEM_PE, c1))
        ve.op(n.reduce, L["cmT"], L["gmax"], 128, n.ALU_MAX, ext=(n.SEM_ACT, a1))
        ve.op(n.ts, L["gmax"], qs, 1, n.ALU_MUL, 1.0 / bst.ACT_DIV, n.ALU_MAX, 2.0 ** -126)
        ve.op(n.reciprocal, qs, L["qi"], 1)
        a2 = P.act_op(ID, L["dq"], M, n.F_COPY, nch=M, wait=(n.SEM_DVE, ve.n), scale_ptr=L["qi"])
        c2 = P.pe_group([(L["ones"] + 0x1FC, L["dq"])], (n.SEM_ACT, a2), M, 128, M, B[bank] + 512, M, 3, False)
        a3 = P.act_op(B[bank] + 512, L["bcs"], M, n.F_COPY, wait=(n.SEM_PE, c2))
        bk.read(bank, n.SEM_ACT, a3)
        ve.op(lambda wait=None, upd=None: tt3(A, flat(k), L["bcs"], rep_m(M, NT), L["absn"], flat(k), n.ALU_MUL,
                                              wait, upd), ext=(n.SEM_ACT, a3))
        cast = bytearray(n.act(L["absn"], dst8, k, n.F_COPY, upd=n.SEM_ACT, wait=(n.SEM_DVE, ve.n)))
        cast[33] = FP8
        P.act += cast
        P.c["act"] += 1
        return P.c["act"], qs

    def colscale(dst, ws, NT, ext):
        ve.op(lambda wait=None, upd=None: tt3(dst, flat(NT * M), ws, rep_t(M, NT), dst, flat(NT * M), n.ALU_MUL,
                                              wait, upd), ext=ext)

    def rms(src, dst, gw, NT, bank, ext):
        ve.op(n.tensor_tensor, src, src, L["sq"], NT * M, n.ALU_MUL, ext=ext)
        bk.claim(bank)
        cx = P.pe_group([(L["ones"] + 0x1FC, tile(L["sq"], kt)) for kt in range(NT)], (n.SEM_DVE, ve.n),
                        128, 128, M, B[bank], M, 3, False)
        am = P.act_op(B[bank], L["ms"], M, n.F_COPY, wait=(n.SEM_PE, cx), scale=1.0 / H, bias=c.eps)
        bk.read(bank, n.SEM_ACT, am)
        pr = P.pool_rsqrt(L["ms"], L["r1"], M, wait=(n.SEM_ACT, am))
        ve.op(lambda wait=None, upd=None: tt3(src, flat(NT * M), L["r1"], rep_m(M, NT), dst, flat(NT * M), n.ALU_MUL,
                                              wait, upd), ext=(n.SEM_POOL, pr))
        ve.op(lambda wait=None, upd=None: tt3(dst, flat(NT * M), gw, rep_t(M, NT), dst, flat(NT * M), n.ALU_MUL,
                                              wait, upd))
        return ve.n

    def tp_allreduce(src, dst, k, wait):
        rb = 4 * KT * M
        b_ = n.dma(CC_OUT, n.sbuf(src), (n.PART_STRIDE, 1, 128, 1), cc.vaddr(VV0 + 2 * k), (rb, 1, 128, 1), rb,
                   wait=wait)
        b_ += cc.allreduce(cc.vaddr(VV0 + 2 * k), cc.vaddr(VV0 + 2 * k + 1), 128 * KT * M, upd=cc.CC_SEM + k,
                           wait=(CC_OUT, 16 * (k + 1)))
        b_ += n.dma(CC_IN, cc.vaddr(VV0 + 2 * k + 1), (rb, 1, 128, 1), n.sbuf(dst), (n.PART_STRIDE, 1, 128, 1), rb,
                    wait=(cc.CC_SEM + k, 1))
        return b_

    kv_dmas = {k_: 0 for k_ in SKV}
    slot_pe = {}                         # (kind, slot) -> PE count after its last consumer

    def kv_load(kind, l, b):
        sl = b % 2
        wait = (n.SEM_PE, slot_pe[(kind, sl)]) if (kind, sl) in slot_pe else None
        rb = 512
        off = b * NKV * S * rb
        sem = SKV[(kind, sl)]
        P.pool_items += n.dma(sem, n.hbm(hx(l, 3 if kind == "kc" else 4), off), (128 * rb, rb, NKV * S // 128, 128),
                              n.sbuf(L[f"{kind}{sl}"]), (rb, n.PART_STRIDE, NKV * S // 128, 128), rb, wait=wait)
        kv_dmas[(kind, sl)] += 1
        return L[f"{kind}{sl}"], (sem, 16 * kv_dmas[(kind, sl)])

    segs, dys, aends = [0], [], []
    a_end = None
    for l in range(layers):
        # ---------------- x^T, rms1
        if l == 0:
            P.pe_wait(n.SEM_IDENT, 16)
            a_xT = to_tiles(L["x"], KT, L["xT"], 0, first_wait=(SD["x"], 16))
            ext_x = (n.SEM_ACT, a_xT)
        else:
            P.pe_wait(n.SEM_ACT, a_end)
            ve.op(n.ts, L["y"], L["xT"], KT * M, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0)
            ext_x = None
        P.pe_wait(SD["ones"], CW * (l + 1))
        d_xn = rms(L["xT"], L["xn"], L["gw1"], KT, 1, ext_x)
        # ---------------- qkv (rows) + rope
        a_q, s_q = quantize(L["xn"], KT, L["xq8"], (n.SEM_DVE, d_xn), 1)
        a_P = proj(wn("wcat", l), KT, NC, lambda k: L["xq8"] + M * k, [2, 3, 4, 5, 6, 7], L["PT"], 0,
                   (n.SEM_ACT, a_q), s_q)
        colscale(L["PT"], L["wsq"], NTq, (n.SEM_ACT, a_P))
        d_pt = ve.n
        bk.claim(1)
        for t in range(RT):
            c_rot = P.pe_group([(L["rot"] + 0x1FC, tile(L["PT"], t))], (n.SEM_DVE, d_pt) if t == 0 else None,
                               128, 128, M, tile(B[1], t), M, 3, False, signal=t == RT - 1)
        a_rot = P.act_op(B[1], L["PTr"], RT * M, n.F_COPY, wait=(n.SEM_PE, c_rot))
        bk.read(1, n.SEM_ACT, a_rot)
        CT, STb = L["cs"], L["cs"] + 4 * c.TP
        ve.op(n.tensor_tensor, L["PT"], CT, L["t1"], RT * M, n.ALU_MUL, ext=(n.SEM_ACT, a_rot))
        ve.op(n.tensor_tensor, L["PTr"], STb, L["t2"], RT * M, n.ALU_MUL)
        ve.op(n.tensor_tensor, L["t1"], L["t2"], L["rq"], RT * M, n.ALU_ADD)
        d_rope = ve.n
        # ---------------- attention, one row (sequence) at a time against its own cache
        P.pe_wait(SD["mask"], CW * (l + 1))
        sc = lambda j, st: 4 * G * (st * NKV + j)
        for b in range(M):
            kb_, ab_ = (2, 4) if b % 2 == 0 else (3, 5)
            kc_sl, kc_w = kv_load("kc", l, b)
            P.pe_wait(*kc_w)
            bk.claim(kb_)
            if b == 0:
                P.pe_wait(n.SEM_DVE, d_rope)      # so that the k inserts below only need to wait on ACT
            for q_ in range(NKV * ST):
                c_KT = P.pe_group([(kc_sl + 512 * q_ + 0x1FC, ID)], None, 128, 128, 128, B[kb_] + 512 * q_,
                                  128, 2, True, signal=q_ == NKV * ST - 1)
            slot_pe[("kc", b % 2)] = c_KT
            a_KT = P.act_op(B[kb_], L["KT"], NKV * S, n.F_COPY, wait=(n.SEM_PE, c_KT))
            bk.read(kb_, n.SEM_ACT, a_KT)
            for j in range(NKV):
                # wait for the K^T copy to complete: ACT has no write-after-write
                # interlock, and the copy also writes column POS (row 0 intermittently
                # lost its new key without this)
                a_kins = P.act_op(tile(L["rq"], NQ + j) + 4 * b, L["KT"] + 4 * (j * S + POS), 1, n.F_COPY,
                                  wait=(n.SEM_ACT, a_KT) if j == 0 else None)
            ve.op(lambda wait=None, upd=None, b=b: ts3(L["rq"] + 4 * b, ((M, 1, 1), (NQ, 1, 1)), L["qb"], flat(NQ),
                                                       n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, wait, upd))
            P.pe_wait(n.SEM_DVE, ve.n)
            bk.claim(ab_)
            for j in range(NKV):
                for st in range(ST):
                    c_sc = P.pe_group([(L["KT"] + 4 * (j * S + st * 128) + 0x1FC, L["qb"] + 4 * G * j)],
                                      (n.SEM_ACT, a_kins) if (j == 0 and st == 0) else None, 128, 128, G,
                                      B[ab_] + sc(j, st), G, 3, False, signal=(j == NKV - 1 and st == ST - 1))
            for st in range(ST):
                a_e = P.act_op(B[ab_] + sc(0, st), L["e"] + sc(0, st), NQ, n.F_EXP,
                               wait=(n.SEM_PE, c_sc) if st == 0 else None, bias_ptr=L["mask"] + 4 * st)
            # p_pp in the K^T bank (its ACT copy is done): the PE must not write the
            # bank the ACT reads p_pv from (PSUM collision 1004)
            p_es, p_pv, p_pp = B[ab_] + 512, B[ab_] + 1024, B[kb_]
            for j in range(NKV):
                c_es = P.pe_group([(L["ones"] + 0x1FC, L["e"] + sc(j, st)) for st in range(ST)],
                                  (n.SEM_ACT, a_e) if j == 0 else None, 128, 128, G, p_es + 4 * G * j, G, 3, False,
                                  signal=j == NKV - 1)
            ve.op(n.reciprocal, p_es, L["rs"], NQ, ext=(n.SEM_PE, c_es))
            bk.read(ab_, n.SEM_DVE, ve.n)
            for j in range(NKV):
                for st in range(ST):
                    ve.op(n.tensor_tensor, L["e"] + sc(j, st), L["rs"] + 4 * G * j, L["p"] + sc(j, st), G,
                          n.ALU_MUL)
            d_p = ve.n
            vc_sl, vc_w = kv_load("vc", l, b)
            P.pe_wait(*vc_w)
            P.pe_wait(SD["sel"], CW * (l + 1))
            for j in range(NKV):
                c_pv = P.pe_group([(blk(vc_sl, j, st) + 0x1FC, L["p"] + sc(j, st)) for st in range(ST)],
                                  (n.SEM_DVE, d_p) if j == 0 else None, 128, 128, G, p_pv + 4 * G * j, G, 3, False,
                                  signal=j == NKV - 1)
            slot_pe[("vc", b % 2)] = c_pv
            for j in range(NKV):
                c_pp = P.pe_group([(L["sel"] + 0x1FC, L["p"] + sc(j, POS // 128))], None, 128, 128, G,
                                  p_pp + 4 * G * j, G, 3, False, signal=j == NKV - 1)
            a_oc = P.act_op(p_pv, L["oc"], NQ, n.F_COPY, wait=(n.SEM_PE, c_pv))
            for j in range(NKV):
                a_tmp = P.act_op(p_pp + 4 * G * j, L["tmp"] + 4 * G * j, G, n.F_COPY,
                                 wait=(n.SEM_PE, c_pp) if j == 0 else None,
                                 scale_ptr=tile(L["PT"], RT + j) + 4 * b)
            bk.read(ab_, n.SEM_ACT, a_oc)
            bk.read(kb_, n.SEM_ACT, a_tmp)
            ve.op(n.tensor_tensor, L["oc"], L["tmp"], L["ob"], NQ, n.ALU_ADD, ext=(n.SEM_ACT, a_tmp))
            ve.op(lambda wait=None, upd=None, b=b: ts3(L["ob"], flat(NQ), L["o"] + 4 * b, ((M, 1, 1), (NQ, 1, 1)),
                                                       n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, wait, upd))
        d_o = ve.n
        # ---------------- o-proj + all-reduce + residual, rms2
        a_q, s_o = quantize(L["o"], NQ, L["o8"], (n.SEM_DVE, d_o), 1)
        a_P = proj(wn("wo", l), NQ, H, lambda h: L["o8"] + M * h, [2, 3, 4, 5, 6, 7], L["Po"], 0,
                   (n.SEM_ACT, a_q), s_o)
        colscale(L["Po"], L["wso"], KT, (n.SEM_ACT, a_P))
        P.pool_items += tp_allreduce(L["Po"], L["arA"], 2 * l, (n.SEM_DVE, ve.n))
        ve.op(n.tensor_tensor, L["arA"], L["xT"], L["h1"], KT * M, n.ALU_ADD, ext=(CC_IN, 16 * (2 * l + 1)))
        d_hn = rms(L["h1"], L["hn"], L["gw2"], KT, 1, None)
        # ---------------- MLP
        a_q, s_h = quantize(L["hn"], KT, L["hn8"], (n.SEM_DVE, d_hn), 7)
        proj(wn("wg", l), KT, I, lambda k: L["hn8"] + M * k, [0, 1, 2, 3, 4, 5], L["g"], 6, (n.SEM_ACT, a_q), s_h)
        a_u = proj(wn("wu", l), KT, I, lambda k: L["hn8"] + M * k, [0, 1, 2, 3, 4, 5], L["u"], 7, None, s_h)
        colscale(L["g"], L["wsg"], FT, (n.SEM_ACT, a_u))
        colscale(L["u"], L["wsu"], FT, None)
        a_th = P.act_op(L["g"], L["th"], FT * M, n.F_TANH, wait=(n.SEM_DVE, ve.n), scale=0.5)
        ve.op(n.ts, L["th"], L["th"], FT * M, n.ALU_ADD, 1.0, n.ALU_MUL, 0.5, ext=(n.SEM_ACT, a_th))
        ve.op(n.tensor_tensor, L["th"], L["g"], L["th"], FT * M, n.ALU_MUL)
        ve.op(n.tensor_tensor, L["th"], L["u"], L["th"], FT * M, n.ALU_MUL)
        a_q, s_a = quantize(L["th"], FT, L["a8"], (n.SEM_DVE, ve.n), 7)
        a_d = proj(wn("wd", l), FT, H, lambda f: L["a8"] + M * f, [0, 1, 2, 3, 4, 5], L["dn"], 6, (n.SEM_ACT, a_q),
                   s_a)
        colscale(L["dn"], L["wsd"], KT, (n.SEM_ACT, a_d))
        P.pool_items += tp_allreduce(L["dn"], L["arB"], 2 * l + 1, (n.SEM_DVE, ve.n))
        ve.op(n.tensor_tensor, L["arB"], L["h1"], L["y"], KT * M, n.ALU_ADD, ext=(CC_IN, 16 * (2 * l + 2)))
        d_y = ve.n
        # ---------------- output rows (y: last layer; kv: every layer), waves of 4 tiles per bank
        outs = [(tile(L["y"], t), L["yo"] + 512 * t) for t in range(KT)] if l == layers - 1 else []
        nY = len(outs)
        outs += [(tile(L["rq"], NQ + j), L["kvo"] + 512 * j) for j in range(NKV)]
        outs += [(tile(L["PT"], RT + j), L["kvo"] + 512 * (NKV + j)) for j in range(NKV)]
        waves = [g_[i:i + 4] for g_ in (outs[:nY], outs[nY:]) if g_ for i in range(0, len(g_), 4)]
        if l > 0:
            P.pe_wait(SD["kv"], 16 * l)
        for w, wave in enumerate(waves):
            bi = w % len(B)
            bk.claim(bi)
            for i, (src, _) in enumerate(wave):
                cw = P.pe_group([(src + 4 * M - 4, ID)], (n.SEM_DVE, d_y) if (w == 0 and i == 0) else None,
                                128, M, 128, B[bi] + 512 * i, 128, 2, True, signal=i == len(wave) - 1)
            a_end = P.act_op(B[bi], wave[0][1], 128 * len(wave), n.F_COPY, nch=M, wait=(n.SEM_PE, cw))
            bk.read(bi, n.SEM_ACT, a_end)
        segs.append(len(P.pool_items))
        dys.append(d_y)
        aends.append(a_end)

    # ---------------- Pool stream
    def din(name, idx, rows, rowbytes, dst, wait=None):
        return n.dma(SD[name], n.hbm(idx), (rowbytes, 1, rows, 1), n.sbuf(dst), (n.PART_STRIDE, 1, rows, 1), rowbytes,
                     wait=wait)
    pool = bytearray(n.PROLOGUE)
    pool += din("x", 0, M, 4 * H, L["x"])
    kvdma = lambda l_: n.dma(SD["kv"], n.sbuf(L["kvo"]), (n.PART_STRIDE, 1, M, 1), n.hbm(NINT + 1 + l_),
                             (4 * 256 * NKV, 1, M, 1), 4 * 256 * NKV, wait=(n.SEM_ACT, aends[l_]))
    for l in range(layers):
        gate = [(n.SEM_DVE, dys[l - 1]) if l else None]

        def dl(name, i, rows, rowbytes, dst):
            w_, gate[0] = gate[0], None
            return din(name, hx(l, i), rows, rowbytes, dst, wait=w_)
        pool += dl("ones", 9, 128, 512, L["ones"])
        pool += dl("cs", 2, 128, 8 * c.TP, L["cs"])
        pool += dl("rot", 11, 128, 512, L["rot"])
        pool += dl("mask", 12, 128, 4 * ST, L["mask"])
        pool += dl("sel", 10, 128, 512, L["sel"])
        for i, (nm, nt) in enumerate((("wsq", NTq), ("wso", KT), ("wsg", FT), ("wsu", FT), ("wsd", KT),
                                      ("gw1", KT), ("gw2", KT))):
            pool += dl(nm, 13 + i, 128, 4 * nt, L[nm])
        if l == 0:
            for ch in ring.chunks[:ring.R]:
                pool += ring.dma(ch)
        pool += P.pool_items[segs[l]:segs[l + 1]]
        if l < layers - 1:
            pool += kvdma(l)
    pool += n.dma(SD["y"], n.sbuf(L["yo"]), (n.PART_STRIDE, 1, M, 1), n.hbm(NINT), (4 * H, 1, M, 1), 4 * H,
                  wait=(n.SEM_ACT, a_end))
    pool += kvdma(layers - 1)
    off, total = 0, sum(nf for _, nf in dbg)
    for name, nf in dbg:
        pool += n.dma(SD["kv"], n.sbuf(L[name]), (n.PART_STRIDE, 1, 128, 1), n.hbm(NINT + 1 + layers, 4 * off),
                      (4 * total, 1, 128, 1), 4 * nf, wait=(n.SEM_ACT, a_end))
        off += nf
    pool += n.slot(164, wait=(SD["y"], 16))[:32] + bytes(32)
    pool += n.slot(164, wait=(SD["kv"], 16 * (layers + len(dbg))))[:32] + bytes(32)
    sp_dma = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": n.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}],
        "id": 0, "queue": "qSPSpillReload0", "semaphore": n.SEM_IDENT}
    streams = {"PE0.bin": bytes(P.pe), "Activation0.bin": bytes(P.act), "DVE0.bin": bytes(ve.buf),
               "Pool0.bin": bytes(pool), "SP0.bin": bytes(P.sp)}
    return streams, sp_dma, dict(L=L, ring=(slot_bytes, nslots))


def in_shapes(c: Cfg, layers=1):
    M, KT, FT, NTq, NKV, S = c.M, c.KT, c.FT, c.RT + c.VT, c.NKV, c.S
    sh = [(M, c.H), (c.H, c.NC // 4), (128, 2 * c.TP), (M * NKV * S, D), (M * NKV * S, D),
          (c.NQ * D, c.H // 4), (c.H, c.I // 4), (c.H, c.I // 4), (c.I, c.H // 4),
          (128, 128), (128, 128), (128, 128), (128, c.ST),
          (128, NTq), (128, KT), (128, FT), (128, FT), (128, KT), (128, KT), (128, KT)]
    assert len(sh) == NIN
    return sh[:1] + sh[1:] * layers


def dbg_regions(c: Cfg):
    M, KT, FT, NQ, NTq = c.M, c.KT, c.FT, c.NQ, c.RT + c.VT
    return [("xT", KT * M), ("xn", KT * M), ("PT", NTq * M), ("rq", c.RT * M), ("o", NQ * M), ("Po", KT * M),
            ("h1", KT * M), ("hn", KT * M), ("g", FT * M), ("u", FT * M), ("th", FT * M), ("dn", KT * M),
            ("y", KT * M), ("qs0", 1), ("qs1", 1), ("qs2", 1), ("qs3", 1), ("bcs", M)]


def emit(outdir, c: Cfg, name="batch", layers=1, dbg=()):
    streams, sp_dma, info = build(c, layers=layers, dbg=dbg)
    assert max(len(v) for v in streams.values()) // 64 <= 65536, "engine stream > 65536 instructions"
    outs = [(c.M, c.H)] + [(c.M, 2 * c.NKV * 128)] * layers + ([(128, sum(nf for _, nf in dbg))] if dbg else [])
    nb = 4 * 128 * c.KT * c.M
    ccd = {"vvars": [(f"{name}_cc{i}", (i % 4) * ((nb + 4095) // 4096 * 4096), nb) for i in range(4 * layers)],
           "groups": [[0, 1]]}
    return qr.container(outdir, streams, sp_dma, in_shapes(c, layers), outs, name, act_set="exp", cc=ccd)


def tiles(v, NT):
    """per-index vector [NT*128] -> [128, NT] (column t = indices t*128 .. t*128+127)."""
    return np.ascontiguousarray(np.asarray(v, np.float32).reshape(NT, 128).T)


def assemble(c: Cfg, xs, Kcs, Vcs, W, g1, g2):
    """Inputs of one layer for M rows. xs [M, H]; Kcs/Vcs: per row [NKV, POS, D];
    W as block_stream.assemble fp8 ({name: (codes uint8 [K, N], ws f32 [N])})."""
    import rope_synth
    M = c.M
    f32 = lambda a: np.ascontiguousarray(a, np.float32)
    inv = 1.0 / np.sqrt(D)
    KC = np.zeros((M, c.NKV, c.S, D), np.float32)
    VC = np.zeros((M, c.NKV, c.S, D), np.float32)
    for b in range(M):
        KC[b, :, :c.POS] = Kcs[b]
        VC[b, :, :c.POS] = Vcs[b]
    sel = np.zeros((128, 128), np.float32); sel[c.POS % 128] = 1.0
    srow = np.arange(c.S).reshape(c.ST, 128).T
    mask = np.where(srow <= c.POS, 0.0, -30000.0)
    CS = qr.pack_tables([c.POS] * M, c.theta, M, c.RT)
    R = rope_synth.fold_rot_weights(np.eye(D))
    cat = lambda *ks: np.concatenate([W[k][0] for k in ks], 1)
    wsq = np.concatenate([W["q"][1] * inv, W["k"][1], W["v"][1]]).astype(np.float32)
    b8 = lambda a: np.frombuffer(np.ascontiguousarray(a, np.uint8).tobytes(), np.float32).reshape(a.shape[0], -1)
    for k in W:
        assert int(np.max(W[k][0] & 0x7F)) < 0x78, f"{k}: E4M3 codes >= 0x78"
    NTq = c.RT + c.VT
    return [f32(xs), b8(cat("q", "k", "v")), f32(CS), KC.reshape(-1, D), VC.reshape(-1, D), b8(W["o"][0]),
            b8(W["g"][0]), b8(W["u"][0]), b8(W["d"][0]), np.ones((128, 128), np.float32), sel, f32(R), f32(mask),
            tiles(wsq, NTq), tiles(W["o"][1], c.KT), tiles(W["g"][1], c.FT), tiles(W["u"][1], c.FT),
            tiles(W["d"][1], c.KT), tiles(g1, c.KT), tiles(g2, c.KT)]


if __name__ == "__main__":
    for M in (2, 4, 8, 16, 32):
        cfg = Cfg(M, H=5120, NQ=16, NKV=4, S=128, I=16384, POS=127, eps=1e-5, theta=1e9)
        for K in (1, 4, 5):
            try:
                s, _, info = build(cfg, layers=K)
                print(f"M={M} K={K}", {k: len(v) // 64 for k, v in s.items()}, "ring", info["ring"],
                      "SB free", info["L"]["sb_free"])
            except Exception as e:  # noqa: BLE001
                print(f"M={M} K={K} FAIL {e}")
