#!/usr/bin/env python3
"""Prefill on the direct path: one 128-row block of a chunk per graph, TP=2
with in-graph all-reduces, fp8 weights + per-row fp8 activations. Two graphs
per layer (both collective NEFFs, loaded in lockstep):

  attention half  x rows [128, H] -> x^T, rms1, quant, qkv (weights-moving),
                  rope (C/S tables [128 d, 128 rows] broadcast over tiles),
                  causal attention per q head over the key tiles
                  [KV cache (T0 keys) | this block], o-proj, all-reduce,
                  h1 = x + o  -> h1 rows; new K^T / V rows of the block (cache append)
  MLP half        h1 rows -> rms2, quant; per column group of I (3072):
                  gate, up (weights-moving), silu*up, per-(row, group) fp8
                  quant, down partial (weights-moving, two 2560-column halves)
                  accumulated in SB; all-reduce; y = h1 + down -> y rows

Attention per head h (kv head j = h // G): for every key tile, scores^T
[128 keys, 128 queries] = LW(K^T tile [128 d, 128 keys]) x (q^T tile
[128 d, 128 queries]); the diagonal tile gets the additive causal mask;
e = exp (no max subtraction, as in decode); sums (ones-matmul) and
PV (LW(V tile [128 keys, 128 d]) x e) accumulate over the key tiles in PSUM;
o^T = PV / sums is exactly the o-proj stationary layout. Difference from
decode numerics: the MLP activation quant scale is per (row, 3072-column
group) instead of per row (gate/up for all of I do not fit SB at 128 rows).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_stream as bt  # noqa: E402
import block_stream as bst  # noqa: E402
import cc_synth as cc  # noqa: E402
import nisa as n  # noqa: E402
import qkv_rope_synth as qr  # noqa: E402
from batch_stream import Banks, flat, rep_m, rep_t, tt3  # noqa: E402
from block_synth import D, _align  # noqa: E402

FP8 = bst.FP8
M = 128
CC_OUT, CC_IN = 22, 23
BF = 6                          # bf16 dtype code
# Defaults of the kv8 prefill kernel switches (docs/neuron-loop.md section 19; validated 2026-12-21: logits rel-L2 vs the
# f32 reference 0.130 -> 0.034 with the bf16-input decode graph, prefill of 1,952 tokens 1,090 -> 952 ms).
# The previous path stays byte-identical behind PF_G16=none PF_CSA=0 PF_ARSPLIT=0 PF_RMSA=0.
# PF_AR16 stays opt-in: -3.7 % prefill time, but the only switch whose accuracy cost is not zero within the sample
# (rel-L2 0.0341 -> 0.0360, KL 0.0016 -> 0.0020 on 512 steps).
PF_AR16_DEFAULT = "0"
PF_CSA_DEFAULT, PF_ARSPLIT_DEFAULT, PF_RMSA_DEFAULT = "2", "1", "1"
PF_G16_DEFAULT = "q,o,h,d"      # default bf16 GEMM input sites of the kv8 prefill (Cfg.gin16)
GC = 3072                       # MLP column group (6 PSUM banks of [128, 512])
DH = 2560                       # down-projection column half (5 banks)


class Cfg:
    def __init__(self, H=5120, NQ=16, NKV=4, I=16384, T0=0, eps=1e-5, theta=1e9, chain=False, kv8=False, S=None,
                 MR=1, NSLK=2, dq=None, gin16=None, ar16=None, csa=None, arsplit=None, rmsa=None):
        """chain: the KV cache arrives as the earlier blocks' own outputs (one new-K^T
        [128 d, (j, s)] and one new-V [128 s, (j, d)] tensor per earlier block) instead
        of one K^T [j*d, T0] / V [j*T0, d] pair."""
        self.H, self.NQ, self.NKV, self.I, self.T0, self.eps, self.theta = H, NQ, NKV, I, T0, eps, theta
        self.chain = chain
        self.kv8, self.MR, self.NSLK = kv8, MR, NSLK
        import os
        self.dq = bool(kv8 and (os.environ.get('PF_DQ', '1') == '1' if dq is None else dq))
        # gin16 (kv8, build_layers): GEMM inputs that go to the PE as bf16 tiles instead of per-row fp8 codes (the weights
        # stay fp8, moving), as batch_stream's Cfg.gin16: 'q' (xn -> q/k/v), 'o' (attention output -> o-proj), 'h' (hn ->
        # gate / up), 'd' (silu(g) u -> down-proj; no per-(row, group) scale any more). No quantise chain for the site.
        # PF_G16=q,o,h,d | none
        g16 = os.environ.get('PF_G16', PF_G16_DEFAULT) if gin16 is None else gin16
        self.gin16 = set(x for x in (g16.split(',') if isinstance(g16, str) else g16) if x and x != 'none') if kv8 else set()
        assert self.gin16 <= {'q', 'o', 'h', 'd'} and (('h' in self.gin16) == ('d' in self.gin16)), self.gin16
        # ar16 (kv8, build_layers): the two all-reduces carry bf16 (the column-scale multiply writes the bf16 payload, the
        # residual add widens it): half the collective bytes. PF_AR16=1
        env = lambda k, dflt, v: (os.environ.get(k, dflt) if v is None else str(int(v)))
        self.ar16 = bool(kv8 and env('PF_AR16', PF_AR16_DEFAULT, ar16) == '1')
        # csa (kv8, build_layers): per-column weight scales applied by the ACT copy that evacuates the transposed tiles
        # (one ACT instruction per tile, scale_ptr = the tile's column of the [128, NT] scale tile) instead of a DVE
        # multiply over all tiles afterwards: 1 = o-proj / down-proj (the all-reduce payloads) and q/k/v, 2 = also gate / up
        self.csa = int(env('PF_CSA', PF_CSA_DEFAULT, csa)) if kv8 else 0
        # arsplit (needs csa): the SB -> send-buffer DMA of each all-reduce is issued per column part as soon as the
        # part's tiles are final (o-proj: per 3072-column group; down-proj: per pass of the last group), overlapping
        # the remaining matmuls
        self.arsplit = bool(self.csa and env('PF_ARSPLIT', PF_ARSPLIT_DEFAULT, arsplit) == '1')
        # rmsa (needs the bf16 GEMM input of the site): the norm-weight multiply on the ACT (per tile), in parallel with
        # the DVE square / the PE row sums; one DVE multiply (by the per-row 1/rms) writes the bf16 tiles
        self.rmsa = bool(kv8 and {'q', 'h'} <= self.gin16 and env('PF_RMSA', PF_RMSA_DEFAULT, rmsa) == '1')
        self.S = S or max(512, -(-(T0 + 128) // 512) * 512)     # kv8: cache capacity (keys), multiple of CHL = 512 (or < 512)
        assert not kv8 or (T0 + 128 <= self.S and (self.S % 512 == 0 or self.S < 512))
        assert T0 % 128 == 0
        self.KT, self.FT, self.G = H // 128, I // 128, NQ // NKV
        self.RT, self.VT = NQ + NKV, NKV
        self.NC = (self.RT + self.VT) * 128
        self.CT = T0 // 128                       # cache key tiles

    def tag(self):
        """NEFF-name suffix of the kernel switches (two builds with different switches must not share a NEFF name)."""
        return ("g" + "".join(sorted(self.gin16)) if self.gin16 else "") + ("a" if self.ar16 else "") + \
            (f"c{self.csa}" if self.csa else "") + ("s" if self.arsplit else "") + ("r" if self.rmsa else "")


def plan_sub(ring, w, idx, N, ks, col0, ncols):
    """weights-moving chunks for rows ks (k tiles) x columns [col0, col0+ncols) of W [K, N]."""
    es = ring.es
    kc = max(1, min(ring.slot_bytes // (ncols * es), bst.KC_MAX))
    for a in range(0, len(ks), kc):
        k0 = ks[a]
        ch = dict(w=w, idx=idx, N=N, t0=col0 // 128, c=ncols // 128, k0=k0, kc=min(kc, len(ks) - a),
                  i=len(ring.chunks), rows=True, col0=col0, ncols=ncols)
        ch["slot"] = ch["i"] % ring.R
        ch["gen"] = ch["i"] // ring.R
        ring.chunks.append(ch)
        for k in range(k0, k0 + ch["kc"]):
            ring.by_block[(w, k, col0)] = ch


class Ctx:
    """shared emitter state + helpers (to_tiles, quantize, rms, proj, allreduce)."""

    def __init__(self, c, lay, slot_bytes, nslots, nin, nout):
        self.c, self.L = c, lay
        self.SD = {nm: n.SEM_DMA0 + i for i, nm in enumerate(("x", "const", "kv", "y", "k2", "v2"))}
        self.ring = bst.Ring(lay["ring"], slot_bytes, nslots, [n.SEM_DMA0 + 6 + i for i in range(nslots)], 32, es=1)
        assert self.ring.sems[-1] < CC_OUT - 2
        self.P = bst.Prog(lay["sc"], self.ring)
        self.ve, self.bk = self.P.ve, Banks(self.P)
        self.B = [n.PSUM + n.BANK * i for i in range(n.NBANKS)]
        self.VV0 = nin + nout + 1
        self.qn = 0
        self.cc_out = 0                # DMAs issued on the CC_OUT queue

    def actx(self, src, dst, k_, func, nch=128, in_b=0xAA, out_dt=n.FP32, wait=None, **kw):
        b_ = bytearray(n.act(src, dst, k_, func, nch=nch, wait=wait, upd=n.SEM_ACT, **kw))
        b_[32], b_[33] = in_b, out_dt
        self.P.act += b_
        self.P.c["act"] += 1
        return self.P.c["act"]

    def ve_wait(self, ext):
        """DVE carrier: everything emitted after it on the DVE is behind `ext` (and all earlier DVE ops)."""
        self.ve._emit(n.ts(n.IDENT, self.ve.scratch, 1, n.ALU_BYPASS, 0.0, n.ALU_BYPASS, 0.0, wait=ext, upd=n.SEM_DVE))
        return self.ve.n

    def tile(self, base, t):
        return base + 4 * M * t

    def to_tiles(self, src_row, nt, dst, bank, first_wait=None, row_stride=512, ws=None, odt=None):
        """ws: [128, nt] f32 scale tile - tile t is multiplied by its column on the ACT copy (one ACT instruction per
        tile); odt = BF: the tiles are written as bf16 (2 * M bytes each)."""
        P, B, bk = self.P, self.B, self.bk
        per = n.BANK // (4 * M)
        es = 2 if odt == BF else 4
        a = None
        for w0 in range(0, nt, per):
            w1 = min(nt, w0 + per)
            bk.claim(bank)
            for tt in range(w0, w1):
                cpe = P.pe_group([(src_row + row_stride * tt + 0x1FC, n.IDENT)], first_wait if tt == 0 else None,
                                 M, 128, M, B[bank] + 4 * M * (tt - w0), M, 2, True, signal=tt == w1 - 1)
            if ws is not None:
                for tt in range(w0, w1):
                    a = self.actx(B[bank] + 4 * M * (tt - w0), dst + es * M * tt, M, n.F_COPY, out_dt=odt or n.FP32,
                                  wait=(n.SEM_PE, cpe) if tt == w0 else None, scale_ptr=ws + 4 * tt)
            elif odt is not None:
                a = self.actx(B[bank], dst + es * M * w0, (w1 - w0) * M, n.F_COPY, out_dt=odt, wait=(n.SEM_PE, cpe))
            else:
                a = P.act_op(B[bank], self.tile(dst, w0), (w1 - w0) * M, n.F_COPY, wait=(n.SEM_PE, cpe))
            bk.read(bank, n.SEM_ACT, a)
        return a

    def tiles_to_rows(self, src_tiles, nt, dst_row, bank, first_wait=None):
        """[128, nt*128] tiles -> row layout [128 rows, nt*128] (512 B per tile per partition)."""
        P, B, bk = self.P, self.B, self.bk
        a = None
        for w0 in range(0, nt, 4):
            w1 = min(nt, w0 + 4)
            bk.claim(bank)
            for i, tt in enumerate(range(w0, w1)):
                cw = P.pe_group([(self.tile(src_tiles, tt) + 4 * M - 4, n.IDENT)], first_wait if tt == 0 else None,
                                128, M, 128, B[bank] + 512 * i, 128, 2, True, signal=tt == w1 - 1)
            a = P.act_op(B[bank], dst_row + 512 * w0, 128 * (w1 - w0), n.F_COPY, nch=M, wait=(n.SEM_PE, cw))
            bk.read(bank, n.SEM_ACT, a)
        return a

    def quantize(self, A, NT, dst8, ext, bank, reg=None):
        """reg: the qs register (one f32 per row) - it must stay live until every
        projection that dequantizes with it has copied out its PSUM result."""
        P, ve, L, B, bk = self.P, self.ve, self.L, self.B, self.bk
        qs = L[reg or f"qs{self.qn % 4}"]
        self.qn += 1
        k = NT * M
        ve.op(n.ts, A, L["absn"], k, n.ALU_MUL, -1.0, n.ALU_BYPASS, 0.0, ext=ext)
        ve.op(n.tensor_tensor, A, L["absn"], L["absn"], k, n.ALU_MAX)
        nt = NT
        while nt > 1:
            h = nt // 2
            ve.op(n.tensor_tensor, L["absn"], L["absn"] + 4 * M * (nt - h), L["absn"], h * M, n.ALU_MAX)
            nt -= h
        bk.claim(bank)
        c1 = P.pe_group([(L["absn"] + 4 * M - 4, n.IDENT)], (n.SEM_DVE, ve.n), 128, M, 128, B[bank], 128, 2, True)
        a1 = P.act_op(B[bank], L["cmT"], 128, n.F_COPY, nch=M, wait=(n.SEM_PE, c1))
        ve.op(n.reduce, L["cmT"], L["gmax"], 128, n.ALU_MAX, ext=(n.SEM_ACT, a1))
        ve.op(n.ts, L["gmax"], qs, 1, n.ALU_MUL, 1.0 / bst.ACT_DIV, n.ALU_MAX, 2.0 ** -126)
        ve.op(n.reciprocal, qs, L["qi"], 1)
        a2 = P.act_op(n.IDENT, L["dq"], M, n.F_COPY, nch=M, wait=(n.SEM_DVE, ve.n), scale_ptr=L["qi"])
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

    def colscale(self, dst, ws, NT, ext=None, dst16=None):
        """dst16: the scaled tiles go there as bf16 (the all-reduce payload) instead of in place."""
        def op(wait=None, upd=None):
            b_ = bytearray(tt3(dst, flat(NT * M), ws, rep_t(M, NT), dst if dst16 is None else dst16, flat(NT * M),
                               n.ALU_MUL, wait, upd))
            if dst16 is not None:
                b_[13] = BF
            return bytes(b_)
        self.ve.op(op, ext=ext)

    def resadd(self, src, dst, NT, ext, s16=False):
        """dst += src (src bf16 when s16)."""
        def op(wait=None, upd=None):
            b_ = bytearray(tt3(src, flat(NT * M), dst, flat(NT * M), dst, flat(NT * M), n.ALU_ADD, wait, upd))
            if s16:
                b_[12] = 0xA6
            return bytes(b_)
        self.ve.op(op, ext=ext)

    def rms(self, src, dst, gw, NT, bank, ext, dst16=None):
        """dst16: the normed tiles as bf16 at dst16 (dst = f32 scratch of the first multiply)."""
        P, ve, L, B, bk, c = self.P, self.ve, self.L, self.B, self.bk, self.c
        ve.op(n.tensor_tensor, src, src, L["sq"], NT * M, n.ALU_MUL, ext=ext)
        bk.claim(bank)
        cx = P.pe_group([(L["ones"] + 0x1FC, self.tile(L["sq"], kt)) for kt in range(NT)], (n.SEM_DVE, ve.n),
                        128, 128, M, B[bank], M, 3, False)
        am = P.act_op(B[bank], L["ms"], M, n.F_COPY, wait=(n.SEM_PE, cx), scale=1.0 / c.H, bias=c.eps)
        bk.read(bank, n.SEM_ACT, am)
        pr = P.pool_rsqrt(L["ms"], L["r1"], M, wait=(n.SEM_ACT, am))
        ve.op(lambda wait=None, upd=None: tt3(src, flat(NT * M), L["r1"], rep_m(M, NT), dst, flat(NT * M), n.ALU_MUL,
                                              wait, upd), ext=(n.SEM_POOL, pr))
        if dst16 is not None:
            def op2(wait=None, upd=None):
                b_ = bytearray(tt3(dst, flat(NT * M), gw, rep_t(M, NT), dst16, flat(NT * M), n.ALU_MUL, wait, upd))
                b_[13] = BF
                return bytes(b_)
            ve.op(op2)
            return ve.n
        ve.op(lambda wait=None, upd=None: tt3(dst, flat(NT * M), gw, rep_t(M, NT), dst, flat(NT * M), n.ALU_MUL,
                                              wait, upd))
        return ve.n

    def rms_b_pre(self, src, gw, NT, ext, dst16):
        """rms norm, split (Cfg.rmsa). Here: the bf16 GEMM input tiles dst16 = src * gw on the ACT (one instruction per
        tile, scale_ptr = the tile's norm-weight column) - UNNORMALISED: matmuls are linear in the row, so the per-row
        1 / rms is applied by the projections' PSUM -> SB copies (rms_b_scale gives the scale register). The DVE only
        squares src meanwhile. Returns (ACT count per tile, DVE count of the square)."""
        ve = self.ve
        for e_ in ext:             # everything the ACT tile ops need (residual ready, gw loaded, arena free)
            if e_ is not None:
                self.ve_wait(e_)
        w0 = (n.SEM_DVE, ve.n) if ve.n else None
        acts = [self.actx(self.tile(src, kt), dst16 + 2 * M * kt, M, n.F_COPY, out_dt=BF, wait=w0 if kt == 0 else None,
                          scale_ptr=gw + 4 * kt) for kt in range(NT)]
        ve.op(n.tensor_tensor, src, src, self.L["sq"], NT * M, n.ALU_MUL)
        return acts, ve.n

    def rms_b_scale(self, NT, bank, reg, d_sq):
        """row sums of the squares straight in row layout (stationary = the square tiles, moving = one ones column:
        PSUM [M rows, 1]), mean + eps on the ACT copy, rsqrt on the Pool -> L[reg] = 1 / rms per row (partition = row),
        the scale_ptr of the projections' row-layout copies. Ends with an ACT carrier behind the Pool op."""
        P, L, B, bk, c = self.P, self.L, self.B, self.bk, self.c
        bk.claim(bank)
        cx = P.pe_group([(self.tile(L["sq"], kt) + 4 * M - 4, L["ones"]) for kt in range(NT)], (n.SEM_DVE, d_sq),
                        128, M, 1, B[bank], 1, 3, False)
        am = P.act_op(B[bank], L["ms"], 1, n.F_COPY, nch=M, wait=(n.SEM_PE, cx), scale=1.0 / c.H, bias=c.eps)
        bk.read(bank, n.SEM_ACT, am)
        pr = P.pool_rsqrt(L["ms"], L[reg], 1, wait=(n.SEM_ACT, am))
        P.act_op(L["gmax"], L["gmax"], 1, n.F_COPY, nch=1, wait=(n.SEM_POOL, pr))
        return L[reg]

    def proj_rows(self, w, ks, col0, ncols, stat, banks, first_wait, qs, dst_row, sdt=FP8, kwait=None, post=None):
        """row-layout result [128 rows, ncols] at dst_row = (act W)[:, col0:col0+ncols] with the
        per-row dequant scale; weights-moving, accumulation over ks. Returns the ACT count."""
        P, R, B, bk = self.P, self.ring, self.B, self.bk
        runs = [(c0, min(512, ncols - c0)) for c0 in range(0, ncols, 512)]
        assert len(runs) <= len(banks)
        for j in range(len(runs)):
            bk.claim(banks[j])
        for ki, k in enumerate(ks):
            ch = R.by_block[(w, k, col0)]
            if ch["i"] not in P.waited:
                P.pe_wait(R.sems[ch["slot"]], 16 * (ch["gen"] + 1))
                P.waited.add(ch["i"])
            ins = bytearray(n.ldweights(stat(k) + (2 if sdt == BF else 1) * (M - 1), M, 128, M, 0,
                                        wait=kwait[ki] if kwait else (first_wait if ki == 0 else None)))
            ins[32], ins[33] = sdt, 0
            P.pe += ins
            last_k_of_chunk = k == ch["k0"] + ch["kc"] - 1
            for j, (c0, nc) in enumerate(runs):
                acc = (1 if ki == 0 else 0) | (2 if ki == len(ks) - 1 else 0)
                sig = j == len(runs) - 1 and (last_k_of_chunk or ki == len(ks) - 1)
                ins = bytearray(n.matmul(R.addr_rows(ch, k, col0 + c0), nc, 128, M, 0, acc, B[banks[j]], nc,
                                         upd=n.SEM_PE if sig else None))
                ins[32], ins[33] = FP8, 0
                P.pe += ins
                if sig:
                    P.c["pe"] += 1
            if last_k_of_chunk:
                jn = ch["i"] + R.R
                if jn < len(R.chunks):
                    P.pool_items += R.dma(R.chunks[jn], wait=(n.SEM_PE, P.c["pe"]))
        w_evac = (n.SEM_PE, P.c["pe"])
        if post is not None:          # e.g. the row-scale chain of rms_b_scale: PE / ACT / Pool work queued behind the matmuls
            post()
        a = P.act_op(B[banks[0]], dst_row, ncols, n.F_COPY, nch=M, wait=w_evac,
                     **({} if qs is None else {"scale_ptr": qs}))
        for j in range(len(runs)):
            bk.read(banks[j], n.SEM_ACT, a)
        return a

    def ar_out(self, src, k, wait, t0, ntp, nt, b16=False):
        """tiles t0 .. t0+ntp-1 of all-reduce k's payload ([128, nt * M] at src): SB -> the collective's send buffer."""
        es = 2 if b16 else 4
        self.P.pool_items += n.dma(CC_OUT, n.sbuf(src + es * M * t0), (n.PART_STRIDE, 1, 128, 1),
                                   cc.vaddr(self.VV0 + 2 * k, es * M * t0), (es * nt * M, 1, 128, 1), es * ntp * M,
                                   wait=wait)
        self.cc_out += 1

    def ar_run(self, dst, k, nt, b16=False):
        """the collective (behind every send-buffer DMA issued so far) and the receive-buffer -> SB DMA."""
        rb = (2 if b16 else 4) * nt * M
        b_ = cc.allreduce(cc.vaddr(self.VV0 + 2 * k), cc.vaddr(self.VV0 + 2 * k + 1), 128 * nt * M,
                          upd=cc.CC_SEM + k, wait=(CC_OUT, 16 * self.cc_out),
                          dtype=cc.DT_BF16 if b16 else cc.DT_F32)
        b_ += n.dma(CC_IN, cc.vaddr(self.VV0 + 2 * k + 1), (rb, 1, 128, 1), n.sbuf(dst), (n.PART_STRIDE, 1, 128, 1),
                    rb, wait=(cc.CC_SEM + k, 1))
        self.P.pool_items += b_

    def allreduce(self, src, dst, k, wait, nt, b16=False):
        rb = (2 if b16 else 4) * nt * M
        self.cc_out += 1
        b_ = n.dma(CC_OUT, n.sbuf(src), (n.PART_STRIDE, 1, 128, 1), cc.vaddr(self.VV0 + 2 * k), (rb, 1, 128, 1), rb,
                   wait=wait)
        b_ += cc.allreduce(cc.vaddr(self.VV0 + 2 * k), cc.vaddr(self.VV0 + 2 * k + 1), 128 * nt * M,
                           upd=cc.CC_SEM + k, wait=(CC_OUT, 16 * (k + 1)), dtype=cc.DT_BF16 if b16 else cc.DT_F32)
        b_ += n.dma(CC_IN, cc.vaddr(self.VV0 + 2 * k + 1), (rb, 1, 128, 1), n.sbuf(dst), (n.PART_STRIDE, 1, 128, 1),
                    rb, wait=(cc.CC_SEM + k, 1))
        self.P.pool_items += b_


def ring_ok(X, sem_max):
    return all(sm < sem_max for sm in X.ring.sems)


def _layout(regions, top_regions, slot_bytes, nslots):
    top = n.IDENT
    lay = {}
    for name, nb in top_regions + [("ring", slot_bytes * nslots)]:
        top -= _align(nb)
        lay[name] = top
    s = n.SCRATCH0 + 64
    for name, nb in regions:
        if isinstance(nb, str):            # alias: (name, "base+offset")
            base, off = nb.split("+")
            lay[name] = lay[base] + int(off)
            continue
        lay[name] = s
        s += _align(nb)
    if s > top:
        raise ValueError(f"SB overflow {s:#x} > {top:#x} (ring {slot_bytes}x{nslots})")
    lay["sb_free"] = top - s
    return lay


def _fit(make):
    import os
    if os.environ.get("PREFILL_RING"):        # e.g. 8192x6: force a ring (experiments)
        sb, ns = (int(v) for v in os.environ["PREFILL_RING"].split("x"))
        return make(sb, ns), sb, ns
    for sb, ns in ((32768, 4), (24576, 4), (16384, 4), (12288, 4), (8192, 4)):
        try:
            return make(sb, ns), sb, ns
        except ValueError:
            continue
    raise ValueError("no ring size fits SB")


QREGS = [("cmT", 512), ("gmax", 4), ("qi", 4), ("dq", 512), ("bcs", 512), ("qs0", 4), ("qs1", 4), ("qs2", 4),
         ("qs3", 4), ("ms", 512), ("r1", 512), ("sc", 4)]


# ----------------------------------------------------------------------------------- attention half
def attn_inputs(c: Cfg):
    sh = [(M, c.H), (c.H, c.NC // 4), (128, 2 * M), (c.NQ * D, c.H // 4), (128, 128), (128, 128), (128, 128),
          (128, c.RT + c.VT), (128, c.KT), (128, c.KT)]
    names = ["x", "wcat", "cs", "wo", "ones", "rot", "mask", "wsq", "wso", "gw1"]
    if c.kv8:
        sh += [(128, c.NKV * 128), (c.MR * c.NKV * D, c.S // 4), (c.MR * c.S, c.NKV * D // 4), (c.MR * c.NKV, c.S),
               (c.MR * c.S, c.NKV)]
        names += ["sel8", "kc8", "vc8", "sk8", "sv8"]
    elif c.CT and c.chain:
        for b in range(c.CT):
            sh += [(128, c.NKV * M), (M, c.NKV * D)]
            names += [f"kn{b}", f"vn{b}"]
    elif c.CT:
        sh += [(c.NKV * 128, c.T0), (c.NKV * c.T0, D)]       # K^T cache [j, d, s], V cache [j, s, d]
        names += ["kcT", "vc"]
    return names, sh


def attn_outputs(c: Cfg):
    return [(M, c.H), (128, c.NKV * M), (M, c.NKV * D)]      # h1 rows, new K^T [d, (j, s)], new V rows [s, (j, d)]


def build_attn(c: Cfg, dbg=()):
    KT, RT, VT, NQ, NKV, G, H, CT = c.KT, c.RT, c.VT, c.NQ, c.NKV, c.G, c.H, c.CT
    NTq = RT + VT
    names, sh = attn_inputs(c)
    idx = {nm: i for i, nm in enumerate(names)}
    regions = [("xT", 4 * KT * M), ("xn", 4 * KT * M), ("absn", 4 * KT * M), ("sq", "xn+0"),
               ("xq8", KT * M), ("o8", NQ * M), ("rowbuf", 4 * NTq * 128), ("PTr", "rowbuf+0"),
               ("PT", 4 * NTq * M), ("t1", "xn+0"), ("t2", f"xn+{4 * RT * M}"),
               ("vnew", 4 * NKV * D), ("o", f"xn+{4 * (KT - NQ) * M}"), ("e", "xn+0"), ("etmp", 512),
               ("rsum", 512), ("kv", "absn+0"), ("Po", "absn+0"),
               ("wsq", 4 * NTq), ("wso", 4 * KT), ("gw1", 4 * KT), ("cs", 4 * 2 * M)] + QREGS
    top = [("x", 4 * H), ("ones", 512), ("rot", 512), ("mask", 512)]
    (L, sb, ns) = _fit(lambda sb_, ns_: _layout(regions, top, sb_, ns_))
    assert (CT + 1) * 512 <= 4 * (KT - NQ) * M and 2 * CT * 512 <= 4 * KT * M, "cache does not fit SB"
    nout = 3 + (1 if dbg else 0)
    X = Ctx(c, L, sb, ns, len(names), nout)
    P, ve, B, bk, R, SD = X.P, X.ve, X.B, X.bk, X.ring, X.SD
    tile = X.tile
    R.plan_rows("wcat", idx["wcat"], H, c.NC, GC)
    R.plan_rows("wo", idx["wo"], NQ * D, H, GC)
    consts = ["ones", "rot", "mask", "wsq", "wso", "gw1", "cs"]
    CW = 16 * len(consts)
    # ---- x^T, rms1, quant, qkv
    P.pe_wait(n.SEM_IDENT, 16)
    a_x = X.to_tiles(L["x"], KT, L["xT"], 0, first_wait=(SD["x"], 16))
    P.pe_wait(SD["const"], CW)
    d_xn = X.rms(L["xT"], L["xn"], L["gw1"], KT, 1, (n.SEM_ACT, a_x))
    a_q, s_q = X.quantize(L["xn"], KT, L["xq8"], (n.SEM_DVE, d_xn), 1)
    a_r = X.proj_rows("wcat", list(range(KT)), 0, c.NC, lambda k: L["xq8"] + M * k, [2, 3, 4, 5, 6, 7],
                      (n.SEM_ACT, a_q), s_q, L["rowbuf"])
    a_P = X.to_tiles(L["rowbuf"], NTq, L["PT"], 0, first_wait=(n.SEM_ACT, a_r), row_stride=512)
    X.colscale(L["PT"], L["wsq"], NTq, (n.SEM_ACT, a_P))
    d_pt = ve.n
    # ---- rope: rot matmul per tile (waves of 4 tiles per bank), C/S [128 d, 128 rows] broadcast over tiles
    a_rot = None
    for w0 in range(0, RT, 4):
        bi = 1 if (w0 // 4) % 2 == 0 else 0
        bk.claim(bi)
        for t in range(w0, min(RT, w0 + 4)):
            c_rot = P.pe_group([(L["rot"] + 0x1FC, tile(L["PT"], t))], (n.SEM_DVE, d_pt) if t == 0 else None,
                               128, 128, M, B[bi] + 4 * M * (t - w0), M, 3, False, signal=t == min(RT, w0 + 4) - 1)
        a_rot = P.act_op(B[bi], tile(L["PTr"], w0), (min(RT, w0 + 4) - w0) * M, n.F_COPY, wait=(n.SEM_PE, c_rot))
        bk.read(bi, n.SEM_ACT, a_rot)
    CS, SS = L["cs"], L["cs"] + 4 * M
    ve.op(lambda wait=None, upd=None: tt3(L["PT"], flat(RT * M), CS, rep_m(M, RT), L["t1"], flat(RT * M), n.ALU_MUL,
                                          wait, upd), ext=(n.SEM_ACT, a_rot))
    ve.op(lambda wait=None, upd=None: tt3(L["PTr"], flat(RT * M), SS, rep_m(M, RT), L["t2"], flat(RT * M), n.ALU_MUL,
                                          wait, upd))
    ve.op(n.tensor_tensor, L["t1"], L["t2"], L["PT"], RT * M, n.ALU_ADD)     # rq in place: PT tiles 0..RT-1
    d_rope = ve.n
    # new V rows [128 s, (j, d)] from the v^T tiles (PT tiles RT..RT+VT-1)
    a_v = X.tiles_to_rows(tile(L["PT"], RT), VT, L["vnew"], 2, first_wait=(n.SEM_DVE, d_rope))
    # ---- causal attention, per q head
    kv_n = [0]
    KTB, VB = L["kv"], L["kv"] + 4 * CT * 128          # cache K^T tiles of kv head j, then V tiles
    e_of = lambda t: L["e"] + 512 * t
    last_pv = None
    a_last = None
    for j in range(NKV):
        if CT:
            # cache of kv head j: K^T [128 d, T0] and V [T0 rows, 128 d] (tiles of 128 keys)
            w_ = (n.SEM_PE, last_pv) if last_pv else None
            P.pool_items += n.dma(SD["kv"], n.hbm(idx["kcT"], 4 * j * 128 * c.T0), (4 * c.T0, 1, 128, 1),
                                  n.sbuf(KTB), (n.PART_STRIDE, 1, 128, 1), 4 * c.T0, wait=w_)
            P.pool_items += n.dma(SD["kv"], n.hbm(idx["vc"], 4 * j * c.T0 * D), (128 * 512, 512, CT, 128),
                                  n.sbuf(VB), (512, n.PART_STRIDE, CT, 128), 512)
            kv_n[0] += 2
            P.pe_wait(SD["kv"], 16 * kv_n[0])
        for h in range(j * G, (j + 1) * G):
            ob_ = 5 + h % 2                                  # sums + PV bank
            keys = [(KTB + 4 * 128 * t, VB + 512 * t, False) for t in range(CT)] + \
                [(tile(L["PT"], NQ + j), L["vnew"] + 512 * j, True)]
            a_e = None
            for t, (kT, _, diag) in enumerate(keys):
                # one bank per score tile (rotating): the PE must not write a bank the
                # ACT is still exponentiating another tile from (1004 at 17 key tiles)
                sb_, slot = (3, 4, 7)[(h * len(keys) + t) % 3], 0
                bk.claim(sb_)
                c_sc = P.pe_group([(kT + 0x1FC, tile(L["PT"], h))],
                                  (n.SEM_DVE, d_rope) if (h == 0 and t == 0) else None, 128, 128, M,
                                  B[sb_] + 512 * slot, M, 3, False)
                if diag:
                    ve.op(n.tensor_tensor, B[sb_] + 512 * slot, L["mask"], L["etmp"], M, n.ALU_ADD,
                          ext=(n.SEM_PE, c_sc))
                    bk.read(sb_, n.SEM_DVE, ve.n)
                    a_e = P.act_op(L["etmp"], e_of(t), M, n.F_EXP, wait=(n.SEM_DVE, ve.n))
                else:
                    a_e = P.act_op(B[sb_] + 512 * slot, e_of(t), M, n.F_EXP, wait=(n.SEM_PE, c_sc))
                    bk.read(sb_, n.SEM_ACT, a_e)
            bk.claim(ob_)
            c_s = P.pe_group([(L["ones"] + 0x1FC, e_of(t)) for t in range(len(keys))], (n.SEM_ACT, a_e),
                             128, 128, M, B[ob_], M, 3, False)
            if h == 0:
                P.pe_wait(n.SEM_ACT, a_v)
            last_pv = P.pe_group([(vt + 0x1FC, e_of(t)) for t, (_, vt, _) in enumerate(keys)], None,
                                 128, 128, M, B[ob_] + 512, M, 3, False)
            ve.op(n.reciprocal, B[ob_], L["rsum"], M, ext=(n.SEM_PE, last_pv))
            ve.op(n.tensor_tensor, B[ob_] + 512, L["rsum"], tile(L["o"], h), M, n.ALU_MUL)
            bk.read(ob_, n.SEM_DVE, ve.n)
    d_o = ve.n
    # ---- o-proj, all-reduce, h1 = x + o
    a_q, s_o = X.quantize(L["o"], NQ, L["o8"], (n.SEM_DVE, d_o), 1)
    a_last = None
    for g0 in range(0, H, GC):
        nc_ = min(GC, H - g0)
        a_r = X.proj_rows("wo", list(range(NQ)), g0, nc_, lambda h_: L["o8"] + M * h_, [2, 3, 4, 5, 6, 7],
                          (n.SEM_ACT, a_q) if g0 == 0 else None, s_o, L["rowbuf"])
        a_last = X.to_tiles(L["rowbuf"], nc_ // 128, tile(L["Po"], g0 // 128), 0, first_wait=(n.SEM_ACT, a_r))
    X.colscale(L["Po"], L["wso"], KT, (n.SEM_ACT, a_last))
    X.allreduce(L["Po"], L["Po"], 0, (n.SEM_DVE, ve.n), KT)
    ve.op(n.tensor_tensor, L["Po"], L["xT"], L["xT"], KT * M, n.ALU_ADD, ext=(CC_IN, 16))       # h1 in xT
    d_h1 = ve.n
    a_end = X.tiles_to_rows(L["xT"], KT, L["x"], 0, first_wait=(n.SEM_DVE, d_h1))           # h1 rows in x
    return _finish_pool(X, c, names, sh, idx, consts, attn_outputs(c), [
        (L["x"], (n.PART_STRIDE, 1, M, 1), 4 * H, M),
        (tile(L["PT"], NQ), (n.PART_STRIDE, 1, 128, 1), 4 * NKV * M, 128),
        (L["vnew"], (n.PART_STRIDE, 1, M, 1), 4 * NKV * D, M)], a_end, dbg,
        load_x=True)


# ----------------------------------------------------------------------------------- MLP half
def mlp_inputs(c: Cfg):
    names = ["x", "wg", "wu", "wd", "ones", "wsg", "wsu", "wsd", "gw2"]
    sh = [(M, c.H), (c.H, c.I // 4), (c.H, c.I // 4), (c.I, c.H // 4), (128, 128), (128, c.FT), (128, c.FT),
          (128, c.KT), (128, c.KT)]
    return names, sh


def build_mlp(c: Cfg, dbg=()):
    KT, FT, H, I = c.KT, c.FT, c.H, c.I
    NG = GC // 128
    names, sh = mlp_inputs(c)
    idx = {nm: i for i, nm in enumerate(names)}
    regions = [("xT", 4 * KT * M), ("hn", 4 * KT * M), ("absn", 4 * KT * M), ("sq", "hn+0"), ("g", "hn+0"),
               ("u", 4 * NG * M), ("hn8", KT * M), ("a8", NG * M), ("rowbuf", 4 * GC), ("dnr", 4 * H),
               ("dn", "hn+0"), ("wsg", 4 * FT), ("wsu", 4 * FT), ("wsd", 4 * KT), ("gw2", 4 * KT)] + QREGS
    top = [("x", 4 * H), ("ones", 512)]
    (L, sb, ns) = _fit(lambda sb_, ns_: _layout(regions, top, sb_, ns_))
    nout = 1 + (1 if dbg else 0)
    X = Ctx(c, L, sb, ns, len(names), nout)
    P, ve, B, bk, R, SD = X.P, X.ve, X.B, X.bk, X.ring, X.SD
    tile = X.tile
    groups = [(g0, min(GC, I - g0)) for g0 in range(0, I, GC)]
    for g0, ng in groups:
        plan_sub(R, "wg", idx["wg"], I, list(range(KT)), g0, ng)
        plan_sub(R, "wu", idx["wu"], I, list(range(KT)), g0, ng)
        for h0 in range(0, H, DH):
            plan_sub(R, "wd", idx["wd"], H, list(range(g0 // 128, (g0 + ng) // 128)), h0, DH)
    consts = ["ones", "wsg", "wsu", "wsd", "gw2"]
    CW = 16 * len(consts)
    P.pe_wait(n.SEM_IDENT, 16)
    a_x = X.to_tiles(L["x"], KT, L["xT"], 0, first_wait=(SD["x"], 16))
    P.pe_wait(SD["const"], CW)
    d_hn = X.rms(L["xT"], L["hn"], L["gw2"], KT, 1, (n.SEM_ACT, a_x))
    a_q, s_h = X.quantize(L["hn"], KT, L["hn8"], (n.SEM_DVE, d_hn), 1, reg="qs0")      # live for all groups
    first = True
    for gi, (g0, ng) in enumerate(groups):
        nt = ng // 128
        a_g = X.proj_rows("wg", list(range(KT)), g0, ng, lambda k: L["hn8"] + M * k, [0, 1, 2, 3, 4, 5],
                          (n.SEM_ACT, a_q) if gi == 0 else None, s_h, L["rowbuf"])
        a_g = X.to_tiles(L["rowbuf"], nt, L["g"], 6, first_wait=(n.SEM_ACT, a_g))
        a_u = X.proj_rows("wu", list(range(KT)), g0, ng, lambda k: L["hn8"] + M * k, [0, 1, 2, 3, 4, 5],
                          None, s_h, L["rowbuf"])
        a_u = X.to_tiles(L["rowbuf"], nt, L["u"], 7, first_wait=(n.SEM_ACT, a_u))
        X.colscale(L["g"], L["wsg"] + 4 * (g0 // 128), nt, (n.SEM_ACT, a_g))
        X.colscale(L["u"], L["wsu"] + 4 * (g0 // 128), nt, (n.SEM_ACT, a_u))
        # silu(g) * u = (tanh(g/2) + 1)/2 * g * u, in place in u (g region keeps tanh)
        a_th = P.act_op(L["g"], L["absn"], nt * M, n.F_TANH, wait=(n.SEM_DVE, ve.n), scale=0.5)
        ve.op(n.ts, L["absn"], L["absn"], nt * M, n.ALU_ADD, 1.0, n.ALU_MUL, 0.5, ext=(n.SEM_ACT, a_th))
        ve.op(n.tensor_tensor, L["absn"], L["g"], L["absn"], nt * M, n.ALU_MUL)
        ve.op(n.tensor_tensor, L["absn"], L["u"], L["u"], nt * M, n.ALU_MUL)
        a_qa, s_a = X.quantize(L["u"], nt, L["a8"], (n.SEM_DVE, ve.n), 7, reg=f"qs{1 + gi % 2}")
        k0 = g0 // 128
        for hh, h0 in enumerate(range(0, H, DH)):
            a_d = X.proj_rows("wd", list(range(k0, k0 + nt)), h0, DH, lambda k: L["a8"] + M * (k - k0),
                              [0, 1, 2, 3, 4], (n.SEM_ACT, a_qa) if hh == 0 else None, s_a, L["rowbuf"])
            if first:
                ve.op(n.ts, L["rowbuf"], L["dnr"] + 4 * h0, DH, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0,
                      ext=(n.SEM_ACT, a_d))
            else:
                ve.op(n.tensor_tensor, L["rowbuf"], L["dnr"] + 4 * h0, L["dnr"] + 4 * h0, DH, n.ALU_ADD,
                      ext=(n.SEM_ACT, a_d))
            # rowbuf is overwritten by the next ACT copy: the PE of the next projection waits on this DVE op
            P.pe_wait(n.SEM_DVE, ve.n)
        first = False
    a_dn = X.to_tiles(L["dnr"], KT, L["dn"], 0, first_wait=(n.SEM_DVE, ve.n))
    X.colscale(L["dn"], L["wsd"], KT, (n.SEM_ACT, a_dn))
    X.allreduce(L["dn"], L["dn"], 0, (n.SEM_DVE, ve.n), KT)
    ve.op(n.tensor_tensor, L["dn"], L["xT"], L["xT"], KT * M, n.ALU_ADD, ext=(CC_IN, 16))       # y in xT
    a_end = X.tiles_to_rows(L["xT"], KT, L["x"], 0, first_wait=(n.SEM_DVE, ve.n))
    return _finish_pool(X, c, names, sh, idx, consts, [(M, H)], [(L["x"], (n.PART_STRIDE, 1, M, 1), 4 * H, M)],
                        a_end, dbg, load_x=True)


def _finish_pool(X, c, names, sh, idx, consts, outs, out_dmas, a_end, dbg, load_x):
    P, L, SD = X.P, X.L, X.SD
    pool = bytearray(n.PROLOGUE)
    pool += n.dma(SD["x"], n.hbm(0), (4 * c.H, 1, M, 1), n.sbuf(L["x"]), (n.PART_STRIDE, 1, M, 1), 4 * c.H)
    for nm in consts:
        i = idx[nm]
        rb = 4 * int(np.prod(sh[i][1:]))
        pool += n.dma(SD["const"], n.hbm(i), (rb, 1, 128, 1), n.sbuf(L[nm]), (n.PART_STRIDE, 1, 128, 1), rb)
    for ch in X.ring.chunks[:X.ring.R]:
        pool += X.ring.dma(ch)
    pool += P.pool_items
    nin = len(names)
    for j, (src, sdims, rb, rows) in enumerate(out_dmas):
        pool += n.dma(SD["y"], n.sbuf(src), sdims, n.hbm(nin + j), (rb, 1, rows, 1), rb, wait=(n.SEM_ACT, a_end))
    off, total = 0, sum(nf for _, nf in dbg)
    for name, nf in dbg:
        pool += n.dma(SD["y"], n.sbuf(L[name]), (n.PART_STRIDE, 1, 128, 1), n.hbm(nin + len(out_dmas), 4 * off),
                      (4 * total, 1, 128, 1), 4 * nf, wait=(n.SEM_ACT, a_end))
        off += nf
    pool += n.slot(164, wait=(SD["y"], 16 * (len(out_dmas) + len(dbg))))[:32] + bytes(32)
    sp_dma = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": n.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}],
        "id": 0, "queue": "qSPSpillReload0", "semaphore": n.SEM_IDENT}
    streams = {"PE0.bin": bytes(P.pe), "Activation0.bin": bytes(P.act), "DVE0.bin": bytes(X.ve.buf),
               "Pool0.bin": bytes(pool), "SP0.bin": bytes(P.sp)}
    return streams, sp_dma, dict(L=L, sh=sh, names=names, outs=outs, ring=(X.ring.slot_bytes, X.ring.R))


def emit(outdir, c: Cfg, kind, name, dbg=()):
    streams, sp_dma, info = (build_attn if kind == "attn" else build_mlp)(c, dbg)
    import stream_check
    stream_check.assert_caps(streams, "prefill_stream")
    outs = info["outs"] + ([(128, sum(nf for _, nf in dbg))] if dbg else [])
    nb = 4 * 128 * c.KT * M
    ccd = {"vvars": [(f"{name}_cc{i}", i * ((nb + 4095) // 4096 * 4096), nb) for i in range(2)], "groups": [[0, 1]]}
    return qr.container(outdir, streams, sp_dma, info["sh"], outs, name, act_set="exp", cc=ccd)


# ----------------------------------------------------------------------------------- host-side inputs
def tiles(v, NT):
    return np.ascontiguousarray(np.asarray(v, np.float32).reshape(NT, 128).T)


def rope_cs(c: Cfg):
    """[128 d, 2*128 rows]: cols 0..127 = C^T (row = position T0 + r), 128..255 = S^T."""
    import rope_synth
    C, S = rope_synth.rope_tables(list(range(c.T0, c.T0 + M)), c.theta, heads=1, rows=M)    # [M, 128]
    return np.ascontiguousarray(np.concatenate([C.T, S.T], 1), np.float32)


def causal_mask():
    s = np.arange(128)[:, None]
    q = np.arange(128)[None, :]
    return np.where(s <= q, 0.0, -30000.0).astype(np.float32)


def assemble_attn(c: Cfg, x, W, g1, Kc=None, Vc=None):
    """x [128, H] rows; W fp8 {q,k,v,o: (codes, ws)}; Kc / Vc [NKV, T0, D] (this rank's kv heads)."""
    import rope_synth
    inv = 1.0 / np.sqrt(D)
    b8 = lambda a: np.frombuffer(np.ascontiguousarray(a, np.uint8).tobytes(), np.float32).reshape(a.shape[0], -1)
    wsq = np.concatenate([W["q"][1] * inv, W["k"][1], W["v"][1]]).astype(np.float32)
    ins = [np.ascontiguousarray(x, np.float32), b8(np.concatenate([W[k][0] for k in "qkv"], 1)), rope_cs(c),
           b8(W["o"][0]), np.ones((128, 128), np.float32), np.asarray(rope_synth.fold_rot_weights(np.eye(D)), np.float32),
           causal_mask(), tiles(wsq, c.RT + c.VT), tiles(W["o"][1], c.KT), tiles(g1, c.KT)]
    if c.CT:
        ins += [np.ascontiguousarray(np.asarray(Kc, np.float32).transpose(0, 2, 1).reshape(c.NKV * 128, c.T0)),
                np.ascontiguousarray(np.asarray(Vc, np.float32).reshape(c.NKV * c.T0, D))]
    return ins


def assemble_mlp(c: Cfg, h1, W, g2):
    b8 = lambda a: np.frombuffer(np.ascontiguousarray(a, np.uint8).tobytes(), np.float32).reshape(a.shape[0], -1)
    return [np.ascontiguousarray(h1, np.float32), b8(W["g"][0]), b8(W["u"][0]), b8(W["d"][0]),
            np.ones((128, 128), np.float32), tiles(W["g"][1], c.FT), tiles(W["u"][1], c.FT), tiles(W["d"][1], c.KT),
            tiles(g2, c.KT)]


if __name__ == "__main__":
    for T0 in (0, 2048):
        c = Cfg(T0=T0)
        for kind, f in (("attn", build_attn), ("mlp", build_mlp)):
            if kind == "mlp" and T0:
                continue
            s, _, info = f(c)
            print(f"T0={T0} {kind}", {k: len(v) // 64 for k, v in s.items()}, "ring", info["ring"],
                  "SB free", info["L"]["sb_free"])


# ----------------------------------------------------------------------------------- merged: K layers per graph
def layers_inputs(c: Cfg, K: int):
    na, sa = attn_inputs(c)
    nm, sm = mlp_inputs(c)
    names, sh = ["x"], [(M, c.H)]
    for l in range(K):
        names += [f"{x}#{l}" for x in na[1:]] + [f"{x}#{l}" for x in nm[1:] if x != "ones"]
        sh += sa[1:] + [s_ for x, s_ in zip(nm[1:], sm[1:]) if x != "ones"]
    return names, sh


def layers_outputs(c: Cfg, K: int):
    if c.kv8:
        return [(M, c.H)]
    return [(M, c.H)] + [(128, c.NKV * M), (M, c.NKV * D)] * K


import os as _os
GCP = int(_os.environ.get('PF_GCP', 1536))      # pipelined MLP column group (double-buffered g / u / a8)


def DH2_ok():
    return int(_os.environ.get("PF_DH2", "1024")) > 0


def build_layers(c: Cfg, K: int, dbg=(), pipe=True, mlp=True):
    """K consecutive layers (attention half + MLP half each) in one graph; layer l+1
    reads layer l's y^T in place, h1 never leaves SB. Outputs: y rows of the last layer,
    new K^T / V rows of every layer."""
    KT, RT, VT, NQ, NKV, G, H, CT, I = c.KT, c.RT, c.VT, c.NQ, c.NKV, c.G, c.H, c.CT, c.I
    NTq, NG, NGP = RT + VT, GC // 128, GCP // 128
    names, sh = layers_inputs(c, K)
    idx = {nm: i for i, nm in enumerate(names)}
    regions = [("xT", 4 * KT * M), ("xn", 4 * KT * M), ("absn", 4 * KT * M), ("sq", "xn+0"), ("hn", "xn+0"),
               ("g", "xn+0"), ("dn", "xn+0"), ("xq8", KT * M), ("hn8", "xq8+0"), ("o8", NQ * M), ("a8", NG * M),
               ("rowbuf", 4 * NTq * 128), ("PTr", "rowbuf+0"), ("PT", 4 * NTq * M), ("u", "PT+0"),
               ("t1", "xn+0"), ("t2", f"xn+{4 * RT * M}"), ("vnew", 4 * NKV * D), ("o", f"xn+{4 * (KT - NQ) * M}"),
               ("e", "xn+0"), ("etmp", 512), ("rsum", 512), ("kv", "absn+0"), ("Po", "absn+0"), ("dnr", "x+0"),
               ("wsq", 4 * NTq), ("wso", 4 * KT), ("gw1", 4 * KT), ("wsg", 4 * c.FT), ("wsu", 4 * c.FT),
               ("wsd", 4 * KT), ("gw2", 4 * KT), ("cs", 4 * 2 * M)] + QREGS
    assert 4 * NG * M <= 4 * NTq * M
    G16 = c.gin16
    if not (c.kv8 and pipe and mlp and DH2_ok()):      # test builds (attention only, unpipelined MLP): the plain path
        c.gin16, c.ar16, c.csa, c.arsplit, c.rmsa = set(), False, 0, False, False
        G16 = c.gin16
    assert not c.rmsa or {"q", "h"} <= G16
    # bf16 GEMM input tiles: xn16 / hn16 in the quantise scratch (absn: no quantise chain any more), the down-proj
    # input (double-buffered, 2 x NGP tiles) over xq8 | o8 | a8 (contiguous; dead codes regions)
    regions += [("xn16", "absn+0"), ("hn16", f"absn+{2 * KT * M}"), ("a16", "xq8+0")]
    # bf16 all-reduce payloads: the o-proj result next to the cache-append sources in the xn arena (below the o tiles),
    # the down-proj result in the quantise scratch
    regions += [("Po16", "xn+2048"), ("dn16", "absn+0")]
    assert 2048 + 2 * KT * M <= 4 * (KT - NQ) * M
    assert 2 * 2 * NGP * M <= KT * M + NQ * M + NG * M and 4 * NGP * M <= 2 * KT * M
    top = [("x", 4 * H), ("ones", 512), ("rot", 512), ("mask", 512)]
    if c.kv8:
        import prefill_kv8 as k8m
        top += [("ib", 256), ("sel8", 4 * NKV * 128)]
        regions += k8m.place(k8m.kv8_items(c, c.NSLK), [("xn", 0, 4 * (KT - NQ) * M), ("absn", 0, 4 * KT * M),
                                                        ("rowbuf", 0, 4 * NTq * 128)]
                             + ([("xq8", 0, KT * M)] if c.dq else []))
    else:
        assert (CT + 1) * 512 <= 4 * (KT - NQ) * M and 2 * CT * 512 <= 4 * KT * M, "cache does not fit SB"
    (L, sb, ns) = _fit(lambda sb_, ns_: _layout(regions, top, sb_, ns_))
    outs = layers_outputs(c, K)
    X = Ctx(c, L, sb, ns, len(names), len(outs) + (1 if dbg else 0))
    P, ve, B, bk, R, SD = X.P, X.ve, X.B, X.bk, X.ring, X.SD
    SD["kvo"] = SD["k2"]
    tile = X.tile
    import os
    DH2 = int(os.environ.get("PF_DH2", "1024"))          # down-projection pass width (0: DH = 2560, one bank set)
    dpass = [(h0, min(DH2, H - h0)) for h0 in range(0, H, DH2)] if DH2 else [(h0, DH) for h0 in range(0, H, DH)]
    DNS = int(os.environ.get("PF_DNS", "2"))          # alternating bank sets / row buffers of the down passes
    dacc = [0] * DNS
    nbk = -(-DH2 // 512) if DH2 else 0
    dbanks = [list(range(nbk * i, nbk * (i + 1))) for i in range(DNS)]
    assert not DH2 or (nbk * DNS <= 8 and 4 * DH2 * DNS <= 4 * GC)
    gcs = GCP if pipe else GC
    groups = [(g0, min(gcs, I - g0)) for g0 in range(0, I, gcs)]
    for l in range(K):
        R.plan_rows(f"wcat#{l}", idx[f"wcat#{l}"], H, c.NC, GC)
        R.plan_rows(f"wo#{l}", idx[f"wo#{l}"], NQ * D, H, GC)
        if not mlp:
            continue
        gu = lambda g0, ng: (plan_sub(R, f"wg#{l}", idx[f"wg#{l}"], I, list(range(KT)), g0, ng),
                             plan_sub(R, f"wu#{l}", idx[f"wu#{l}"], I, list(range(KT)), g0, ng))
        dd = lambda g0, ng: [plan_sub(R, f"wd#{l}", idx[f"wd#{l}"], H, list(range(g0 // 128, (g0 + ng) // 128)),
                                      h0, nc_) for h0, nc_ in dpass]
        if pipe:        # PE order: G0 U0 | G1 U1 D0 | G2 U2 D1 | ... | D_last
            gu(*groups[0])
            for gi in range(len(groups)):
                if gi + 1 < len(groups):
                    gu(*groups[gi + 1])
                dd(*groups[gi])
        else:
            for g0, ng in groups:
                gu(g0, ng)
                dd(g0, ng)
    shared = ["ones", "rot", "mask", "cs"] + (["sel8"] if c.kv8 else [])
    per_layer = ["wsq", "wso", "gw1", "wsg", "wsu", "wsd", "gw2"]
    if c.kv8:
        k8e = k8m.K8(X, c, L, idx, c.NSLK, [SD["kv"], SD["v2"], 20][:c.NSLK])
        assert ring_ok(X, 20)
        k8st = {"cnt": {}, "nw": 4 * c.MR}
    CW0, CWl = 16 * len(shared), 16 * len(per_layer)
    kv_n, last_pv, d_y = [0], None, None
    segs, dys = [0], []
    for l in range(K):
        nmx = lambda x: idx[f"{x}#{l}"]
        # ---------------- attention half
        if l == 0:
            P.pe_wait(n.SEM_IDENT, 16)
            a_x = X.to_tiles(L["x"], KT, L["xT"], 0, first_wait=(SD["x"], 16))
            ext_x = (n.SEM_ACT, a_x)
        else:
            ext_x = None
        P.pe_wait(SD["const"], CW0 + CWl * (l + 1))
        if "q" in G16 and c.rmsa:
            acts, d_sq = X.rms_b_pre(L["xT"], L["gw1"], KT, (ext_x, (SD["const"], CW0 + CWl * (l + 1))), L["xn16"])
            a_r = X.proj_rows(f"wcat#{l}", list(range(KT)), 0, c.NC, lambda k: L["xn16"] + 2 * M * k,
                              [2, 3, 4, 5, 6, 7], None, L["qs3"], L["rowbuf"], sdt=BF,
                              kwait=[(n.SEM_ACT, a) for a in acts],
                              post=lambda d_sq=d_sq: X.rms_b_scale(KT, 1, "qs3", d_sq))
        elif "q" in G16:
            d_xn = X.rms(L["xT"], L["xn"], L["gw1"], KT, 1, ext_x, dst16=L["xn16"])
            a_r = X.proj_rows(f"wcat#{l}", list(range(KT)), 0, c.NC, lambda k: L["xn16"] + 2 * M * k,
                              [2, 3, 4, 5, 6, 7], (n.SEM_DVE, d_xn), None, L["rowbuf"], sdt=BF)
        else:
            d_xn = X.rms(L["xT"], L["xn"], L["gw1"], KT, 1, ext_x)
            a_q, s_q = X.quantize(L["xn"], KT, L["xq8"], (n.SEM_DVE, d_xn), 1, reg="qs3")
            if l > 0 and not c.kv8:
                P.pe_wait(SD["kvo"], 32 * l)          # the previous layer's K/V rows have left PT / vnew
            a_r = X.proj_rows(f"wcat#{l}", list(range(KT)), 0, c.NC, lambda k: L["xq8"] + M * k, [2, 3, 4, 5, 6, 7],
                              (n.SEM_ACT, a_q), s_q, L["rowbuf"])
        if c.csa:           # the q/k/v column scales on the ACT copy of the transposed tiles
            a_P = X.to_tiles(L["rowbuf"], NTq, L["PT"], 0, first_wait=(n.SEM_ACT, a_r), ws=L["wsq"])
            w_pt = (n.SEM_ACT, a_P)
        else:
            a_P = X.to_tiles(L["rowbuf"], NTq, L["PT"], 0, first_wait=(n.SEM_ACT, a_r))
            X.colscale(L["PT"], L["wsq"], NTq, (n.SEM_ACT, a_P))
            w_pt = (n.SEM_DVE, ve.n)
        a_rot = None
        for w0 in range(0, RT, 4):
            bi = 1 if (w0 // 4) % 2 == 0 else 0
            bk.claim(bi)
            for t in range(w0, min(RT, w0 + 4)):
                c_rot = P.pe_group([(L["rot"] + 0x1FC, tile(L["PT"], t))], w_pt if t == 0 else None,
                                   128, 128, M, B[bi] + 4 * M * (t - w0), M, 3, False,
                                   signal=t == min(RT, w0 + 4) - 1)
            a_rot = P.act_op(B[bi], tile(L["PTr"], w0), (min(RT, w0 + 4) - w0) * M, n.F_COPY,
                             wait=(n.SEM_PE, c_rot))
            bk.read(bi, n.SEM_ACT, a_rot)
        CS, SS = L["cs"], L["cs"] + 4 * M
        ve.op(lambda wait=None, upd=None: tt3(L["PT"], flat(RT * M), CS, rep_m(M, RT), L["t1"], flat(RT * M),
                                              n.ALU_MUL, wait, upd), ext=(n.SEM_ACT, a_rot))
        ve.op(lambda wait=None, upd=None: tt3(L["PTr"], flat(RT * M), SS, rep_m(M, RT), L["t2"], flat(RT * M),
                                              n.ALU_MUL, wait, upd))
        ve.op(n.tensor_tensor, L["t1"], L["t2"], L["PT"], RT * M, n.ALU_ADD)
        d_rope = ve.n
        a_v = X.tiles_to_rows(tile(L["PT"], RT), VT, L["vnew"], 2, first_wait=(n.SEM_DVE, d_rope))
        if not c.kv8:
            P.pool_items += n.dma(SD["kvo"], n.sbuf(tile(L["PT"], NQ)), (n.PART_STRIDE, 1, 128, 1),
                                  n.hbm(len(names) + 1 + 2 * l), (4 * NKV * M, 1, 128, 1), 4 * NKV * M,
                                  wait=(n.SEM_DVE, d_rope))
            P.pool_items += n.dma(SD["kvo"], n.sbuf(L["vnew"]), (n.PART_STRIDE, 1, M, 1),
                                  n.hbm(len(names) + 2 + 2 * l), (4 * NKV * D, 1, M, 1), 4 * NKV * D,
                                  wait=(n.SEM_ACT, a_v))
        KTB, VB = L["kv"], L["kv"] + 4 * CT * 128
        e_of = lambda t: L["e"] + 512 * t
        if c.kv8:
            k8e.run(l, d_rope, a_v, k8st, dys)
        for j in range(0 if not c.kv8 else NKV, NKV):
            if CT and c.chain:
                w_ = [(n.SEM_PE, last_pv) if last_pv else None]
                rbk = 4 * NKV * M
                for b in range(CT):        # earlier blocks' own new-K^T / new-V tiles of kv head j
                    for nm_, dst in ((f"kn{b}", KTB), (f"vn{b}", VB)):
                        ww, w_[0] = w_[0], None
                        P.pool_items += n.dma(SD["kv"], n.hbm(nmx(nm_), 4 * j * 128), (rbk, 1, 128, 1),
                                              n.sbuf(dst + 512 * b), (n.PART_STRIDE, 1, 128, 1), 512, wait=ww)
                        kv_n[0] += 1
                P.pe_wait(SD["kv"], 16 * kv_n[0])
            elif CT:
                w_ = (n.SEM_PE, last_pv) if last_pv else None
                P.pool_items += n.dma(SD["kv"], n.hbm(nmx("kcT"), 4 * j * 128 * c.T0), (4 * c.T0, 1, 128, 1),
                                      n.sbuf(KTB), (n.PART_STRIDE, 1, 128, 1), 4 * c.T0, wait=w_)
                P.pool_items += n.dma(SD["kv"], n.hbm(nmx("vc"), 4 * j * c.T0 * D), (128 * 512, 512, CT, 128),
                                      n.sbuf(VB), (512, n.PART_STRIDE, CT, 128), 512)
                kv_n[0] += 2
                P.pe_wait(SD["kv"], 16 * kv_n[0])
            for h in range(j * G, (j + 1) * G):
                ob_ = 5 + h % 2
                keys = [(KTB + 512 * t, VB + 512 * t, False) for t in range(CT)] + \
                    [(tile(L["PT"], NQ + j), L["vnew"] + 512 * j, True)]
                a_e = None
                for t, (kT, _, diag) in enumerate(keys):
                    sb_ = (3, 4, 7)[(h * len(keys) + t) % 3]
                    bk.claim(sb_)
                    c_sc = P.pe_group([(kT + 0x1FC, tile(L["PT"], h))],
                                      (n.SEM_DVE, d_rope) if (h == 0 and t == 0) else None, 128, 128, M,
                                      B[sb_], M, 3, False)
                    if diag:
                        ve.op(n.tensor_tensor, B[sb_], L["mask"], L["etmp"], M, n.ALU_ADD, ext=(n.SEM_PE, c_sc))
                        bk.read(sb_, n.SEM_DVE, ve.n)
                        a_e = P.act_op(L["etmp"], e_of(t), M, n.F_EXP, wait=(n.SEM_DVE, ve.n))
                    else:
                        a_e = P.act_op(B[sb_], e_of(t), M, n.F_EXP, wait=(n.SEM_PE, c_sc))
                        bk.read(sb_, n.SEM_ACT, a_e)
                bk.claim(ob_)
                P.pe_group([(L["ones"] + 0x1FC, e_of(t)) for t in range(len(keys))], (n.SEM_ACT, a_e),
                           128, 128, M, B[ob_], M, 3, False)
                if h == 0:
                    P.pe_wait(n.SEM_ACT, a_v)
                last_pv = P.pe_group([(vt + 0x1FC, e_of(t)) for t, (_, vt, _) in enumerate(keys)], None,
                                     128, 128, M, B[ob_] + 512, M, 3, False)
                ve.op(n.reciprocal, B[ob_], L["rsum"], M, ext=(n.SEM_PE, last_pv))
                ve.op(n.tensor_tensor, B[ob_] + 512, L["rsum"], tile(L["o"], h), M, n.ALU_MUL)
                bk.read(ob_, n.SEM_DVE, ve.n)
        d_o = ve.n
        if "o" in G16:        # the o tiles are bf16 (written by the attention's last ACT copy per head)
            a_q, s_o, ost, osd = k8st["o_act"], None, (lambda h_: L["o"] + 2 * M * h_), BF
        else:
            a_q, s_o = X.quantize(L["o"], NQ, L["o8"], (n.SEM_ACT, k8st["o_act"]) if c.kv8 else (n.SEM_DVE, d_o), 1,
                                  reg="qs2")
            ost, osd = (lambda h_: L["o8"] + M * h_), FP8
        a_last = None
        for g0 in range(0, H, GC):
            nc_ = min(GC, H - g0)
            a_r = X.proj_rows(f"wo#{l}", list(range(NQ)), g0, nc_, ost, [2, 3, 4, 5, 6, 7],
                              (n.SEM_ACT, a_q) if g0 == 0 else None, s_o, L["rowbuf"], sdt=osd)
            if c.csa:       # column scale (and the bf16 cast of the all-reduce payload) on the ACT copy
                pay = L["Po16"] if c.ar16 else L["Po"]
                a_last = X.to_tiles(L["rowbuf"], nc_ // 128, pay + (2 if c.ar16 else 4) * M * (g0 // 128), 0,
                                    first_wait=(n.SEM_ACT, a_r), ws=L["wso"] + 4 * (g0 // 128),
                                    odt=BF if c.ar16 else None)
                if c.arsplit:
                    X.ar_out(pay, 2 * l, (n.SEM_ACT, a_last), g0 // 128, nc_ // 128, KT, c.ar16)
            else:
                a_last = X.to_tiles(L["rowbuf"], nc_ // 128, tile(L["Po"], g0 // 128), 0, first_wait=(n.SEM_ACT, a_r))
        if c.csa:
            if not c.arsplit:
                X.ar_out(pay, 2 * l, (n.SEM_ACT, a_last), 0, KT, KT, c.ar16)
            X.ar_run(pay, 2 * l, KT, c.ar16)
            X.resadd(pay, L["xT"], KT, (CC_IN, 16 * (2 * l + 1)), s16=c.ar16)
        elif c.ar16:
            X.colscale(L["Po"], L["wso"], KT, (n.SEM_ACT, a_last), dst16=L["Po16"])
            X.allreduce(L["Po16"], L["Po16"], 2 * l, (n.SEM_DVE, ve.n), KT, b16=True)
            X.resadd(L["Po16"], L["xT"], KT, (CC_IN, 16 * (2 * l + 1)), s16=True)
        else:
            X.colscale(L["Po"], L["wso"], KT, (n.SEM_ACT, a_last))
            X.allreduce(L["Po"], L["Po"], 2 * l, (n.SEM_DVE, ve.n), KT)
            ve.op(n.tensor_tensor, L["Po"], L["xT"], L["xT"], KT * M, n.ALU_ADD, ext=(CC_IN, 16 * (2 * l + 1)))
        # ---------------- MLP half (input h1^T in xT)
        if not mlp:
            d_y = ve.n
            segs.append(len(P.pool_items))
            dys.append(d_y)
            continue
        # kv8: the cache-write DMAs read xn-arena buffers that hn overwrites
        HD16 = "h" in G16
        ext_h = (SD["kvo"], 16 * k8st["nw"] * (l + 1)) if c.kv8 else None
        g0_kw = {}
        if HD16 and c.rmsa:
            acts, d_sq = X.rms_b_pre(L["xT"], L["gw2"], KT, (ext_h,), L["hn16"])
            w_h, s_h, hst, hsd = None, L["qs0"], (lambda k: L["hn16"] + 2 * M * k), BF
            g0_kw = dict(kwait=[(n.SEM_ACT, a) for a in acts], post=lambda d_sq=d_sq: X.rms_b_scale(KT, 6, "qs0", d_sq))
        elif HD16:
            d_hn = X.rms(L["xT"], L["hn"], L["gw2"], KT, 1, ext_h, dst16=L["hn16"])
            w_h, s_h, hst, hsd = (n.SEM_DVE, d_hn), None, (lambda k: L["hn16"] + 2 * M * k), BF
        else:
            d_hn = X.rms(L["xT"], L["hn"], L["gw2"], KT, 1, ext_h)
            a_q, s_h = X.quantize(L["hn"], KT, L["hn8"], (n.SEM_DVE, d_hn), 1, reg="qs0")
            w_h, hst, hsd = (n.SEM_ACT, a_q), (lambda k: L["hn8"] + M * k), FP8
        gbuf = lambda gi: L["g"] + (4 * NGP * M if pipe else 0) * (gi % 2)
        ubuf = lambda gi: L["u"] + (4 * NGP * M if pipe else 0) * (gi % 2)
        abuf = (lambda gi: L["a16"] + 2 * NGP * M * (gi % 2)) if HD16 else \
            (lambda gi: L["a8"] + (NGP * M if pipe else 0) * (gi % 2))
        aes, asd = (2, BF) if HD16 else (1, FP8)

        def stage_g(gi, first_wait):
            g0, ng = groups[gi]
            nt = ng // 128
            ag = X.proj_rows(f"wg#{l}", list(range(KT)), g0, ng, hst, [0, 1, 2, 3, 4, 5],
                             first_wait, s_h, L["rowbuf"], sdt=hsd, **(g0_kw if gi == 0 else {}))
            return X.to_tiles(L["rowbuf"], nt, gbuf(gi), 6, first_wait=(n.SEM_ACT, ag),
                              ws=L["wsg"] + 4 * (g0 // 128) if c.csa >= 2 else None)

        def stage_u(gi):
            g0, ng = groups[gi]
            nt = ng // 128
            au = X.proj_rows(f"wu#{l}", list(range(KT)), g0, ng, hst, [0, 1, 2, 3, 4, 5],
                             None, s_h, L["rowbuf"], sdt=hsd)
            return X.to_tiles(L["rowbuf"], nt, ubuf(gi), 7, first_wait=(n.SEM_ACT, au),
                              ws=L["wsu"] + 4 * (g0 // 128) if c.csa >= 2 else None)

        def stage_a(gi, first_wait):
            ag = stage_g(gi, first_wait)
            return ag, stage_u(gi)

        a_gu = stage_a(0, w_h)
        first = True
        dn_pay = L["dn16"] if c.ar16 else L["dn"]
        dn_es = 2 if c.ar16 else 4
        dn_pend = []

        def dn_part(h0, nc_, d_acc):
            a = X.to_tiles(L["dnr"] + 4 * h0, nc_ // 128, dn_pay + dn_es * M * (h0 // 128), 6,
                           first_wait=(n.SEM_DVE, d_acc), ws=L["wsd"] + 4 * (h0 // 128), odt=BF if c.ar16 else None)
            X.ar_out(dn_pay, 2 * l + 1, (n.SEM_ACT, a), h0 // 128, nc_ // 128, KT, c.ar16)
        for gi, (g0, ng) in enumerate(groups):
            nt = ng // 128
            # B(g), part 1: column scales and tanh (ACT) ahead of A(g+1) in the ACT queue
            if c.csa >= 2:      # g / u are scaled by their ACT copies (in order before the tanh in the ACT queue);
                w_th = (n.SEM_DVE, ve.n) if ve.n else None      # the tanh keeps the later ACT copies behind the DVE so far
            else:
                X.colscale(gbuf(gi), L["wsg"] + 4 * (g0 // 128), nt, (n.SEM_ACT, a_gu[0]))
                X.colscale(ubuf(gi), L["wsu"] + 4 * (g0 // 128), nt, (n.SEM_ACT, a_gu[1]))
                w_th = (n.SEM_DVE, ve.n)
            # tanh temp after the quant scratch (absn[0 : nt*M]): ACT has no interlock between
            # g's fp8 cast (reads the scratch) and g+1's tanh
            th = L["absn"] + (0 if HD16 else 4 * NGP * M)
            a_th = P.act_op(gbuf(gi), th, nt * M, n.F_TANH, wait=w_th, scale=0.5)
            if pipe and gi + 1 < len(groups):
                ng_ = stage_g(gi + 1, None)          # A(g+1): PE matmuls overlap the DVE chain of g
            # B(g), part 2: silu * up, per-(row, group) quant
            ve.op(n.ts, th, th, nt * M, n.ALU_ADD, 1.0, n.ALU_MUL, 0.5, ext=(n.SEM_ACT, a_th))
            ve.op(n.tensor_tensor, th, gbuf(gi), th, nt * M, n.ALU_MUL)
            if HD16:          # silu(g) u straight into the bf16 down-proj input tiles
                def op_a(wait=None, upd=None, gi=gi, nt=nt):
                    b_ = bytearray(tt3(th, flat(nt * M), ubuf(gi), flat(nt * M), abuf(gi), flat(nt * M), n.ALU_MUL,
                                       wait, upd))
                    b_[13] = BF
                    return bytes(b_)
                ve.op(op_a)
                w_a, s_a = (n.SEM_DVE, ve.n), None
            else:
                ve.op(n.tensor_tensor, th, ubuf(gi), ubuf(gi), nt * M, n.ALU_MUL)
                a_qa, s_a = X.quantize(ubuf(gi), nt, abuf(gi), (n.SEM_DVE, ve.n), 7 if not pipe else 5,
                                       reg=f"qs{1 + gi % 2}")
                w_a = (n.SEM_ACT, a_qa)
            if pipe and gi + 1 < len(groups):
                nxt = (ng_, stage_u(gi + 1))         # the up projection after the quantisation chain in the PE / ACT queues
            # C(g): down partial
            k0 = g0 // 128
            if DH2:
                # down projection in passes of DH2 columns: two PSUM bank sets and two row buffers alternate, so the
                # PE of pass p + 1 does not wait for the DVE accumulate of pass p
                for hh, (h0, nc_) in enumerate(dpass):
                    rbh = L["rowbuf"] + 4 * DH2 * (hh % DNS)
                    if dacc[hh % DNS]:
                        P.pe_wait(n.SEM_DVE, dacc[hh % DNS])
                    a_d = X.proj_rows(f"wd#{l}", list(range(k0, k0 + nt)), h0, nc_,
                                      lambda k: abuf(gi) + aes * M * (k - k0),
                                      dbanks[hh % DNS], w_a if hh == 0 else None, s_a,
                                      rbh, sdt=asd)
                    if first:
                        ve.op(n.ts, rbh, L["dnr"] + 4 * h0, nc_, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0,
                              ext=(n.SEM_ACT, a_d))
                    else:
                        ve.op(n.tensor_tensor, rbh, L["dnr"] + 4 * h0, L["dnr"] + 4 * h0, nc_, n.ALU_ADD,
                              ext=(n.SEM_ACT, a_d))
                    dacc[hh % DNS] = ve.n
                    if c.arsplit and gi == len(groups) - 1:
                        # last group: the columns of this pass are final after the accumulate -> transpose + column
                        # scale (ACT) + send-buffer DMA of the part, queued on the PE behind the NEXT pass's matmuls
                        dn_pend.append((h0, nc_, ve.n))
                        if len(dn_pend) > 1:
                            dn_part(*dn_pend.pop(0))
                while c.arsplit and gi == len(groups) - 1 and dn_pend:
                    dn_part(*dn_pend.pop(0))
                first = False
                if not pipe and gi + 1 < len(groups):
                    nxt = stage_a(gi + 1, None)
                if gi + 1 < len(groups):
                    a_gu = nxt
                continue
            for hh, h0 in enumerate(range(0, H, DH)):
                a_d = X.proj_rows(f"wd#{l}", list(range(k0, k0 + nt)), h0, DH,
                                  lambda k: abuf(gi) + aes * M * (k - k0),
                                  [0, 1, 2, 3, 4], w_a if hh == 0 else None, s_a, L["rowbuf"], sdt=asd)
                if first:
                    ve.op(n.ts, L["rowbuf"], L["dnr"] + 4 * h0, DH, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0,
                          ext=(n.SEM_ACT, a_d))
                else:
                    ve.op(n.tensor_tensor, L["rowbuf"], L["dnr"] + 4 * h0, L["dnr"] + 4 * h0, DH, n.ALU_ADD,
                          ext=(n.SEM_ACT, a_d))
                P.pe_wait(n.SEM_DVE, ve.n)
            first = False
            if not pipe and gi + 1 < len(groups):
                nxt = stage_a(gi + 1, None)
            if gi + 1 < len(groups):
                a_gu = nxt
        if c.csa:
            if not c.arsplit:
                a_dn = X.to_tiles(L["dnr"], KT, dn_pay, 0, first_wait=(n.SEM_DVE, ve.n), ws=L["wsd"],
                                  odt=BF if c.ar16 else None)
                X.ar_out(dn_pay, 2 * l + 1, (n.SEM_ACT, a_dn), 0, KT, KT, c.ar16)
            X.ar_run(dn_pay, 2 * l + 1, KT, c.ar16)
            X.resadd(dn_pay, L["xT"], KT, (CC_IN, 16 * (2 * l + 2)), s16=c.ar16)
            d_y = ve.n
            segs.append(len(P.pool_items))
            dys.append(d_y)
            continue
        a_dn = X.to_tiles(L["dnr"], KT, L["dn"], 0, first_wait=(n.SEM_DVE, ve.n))
        if c.ar16:
            X.colscale(L["dn"], L["wsd"], KT, (n.SEM_ACT, a_dn), dst16=L["dn16"])
            X.allreduce(L["dn16"], L["dn16"], 2 * l + 1, (n.SEM_DVE, ve.n), KT, b16=True)
            X.resadd(L["dn16"], L["xT"], KT, (CC_IN, 16 * (2 * l + 2)), s16=True)
        else:
            X.colscale(L["dn"], L["wsd"], KT, (n.SEM_ACT, a_dn))
            X.allreduce(L["dn"], L["dn"], 2 * l + 1, (n.SEM_DVE, ve.n), KT)
            ve.op(n.tensor_tensor, L["dn"], L["xT"], L["xT"], KT * M, n.ALU_ADD, ext=(CC_IN, 16 * (2 * l + 2)))
        d_y = ve.n
        segs.append(len(P.pool_items))
        dys.append(d_y)
    a_end = X.tiles_to_rows(L["xT"], KT, L["x"], 0, first_wait=(n.SEM_DVE, d_y))
    # ---------------- Pool stream
    pool = bytearray(n.PROLOGUE)
    pool += n.dma(SD["x"], n.hbm(0), (4 * H, 1, M, 1), n.sbuf(L["x"]), (n.PART_STRIDE, 1, M, 1), 4 * H)
    rbo = lambda i: 4 * int(np.prod(sh[i][1:]))
    for nm in shared:
        i = idx[f"{nm}#0"]
        pool += n.dma(SD["const"], n.hbm(i), (rbo(i), 1, 128, 1), n.sbuf(L[nm]), (n.PART_STRIDE, 1, 128, 1), rbo(i))
    for l in range(K):
        gate = [(n.SEM_DVE, dys[l - 1]) if l else None]
        for nm in per_layer:
            i = idx[f"{nm}#{l}"]
            w_, gate[0] = gate[0], None
            pool += n.dma(SD["const"], n.hbm(i), (rbo(i), 1, 128, 1), n.sbuf(L[nm]), (n.PART_STRIDE, 1, 128, 1),
                          rbo(i), wait=w_)
        if l == 0:
            for ch in R.chunks[:R.R]:
                pool += R.dma(ch)
        pool += P.pool_items[segs[l]:segs[l + 1]]
    pool += n.dma(SD["y"], n.sbuf(L["x"]), (n.PART_STRIDE, 1, M, 1), n.hbm(len(names)), (4 * H, 1, M, 1), 4 * H,
                  wait=(n.SEM_ACT, a_end))
    off, total = 0, sum(nf for _, nf in dbg)
    for name, nf in dbg:
        pool += n.dma(SD["y"], n.sbuf(L[name]), (n.PART_STRIDE, 1, 128, 1), n.hbm(len(names) + len(outs), 4 * off),
                      (4 * total, 1, 128, 1), 4 * nf, wait=(n.SEM_ACT, a_end))
        off += nf
    pool += n.slot(164, wait=(SD["y"], 16 * (1 + len(dbg))))[:32] + bytes(32)
    pool += n.slot(164, wait=(SD["kvo"], (16 * 4 * c.MR if c.kv8 else 32) * K))[:32] + bytes(32)
    sp_dma = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": n.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}],
        "id": 0, "queue": "qSPSpillReload0", "semaphore": n.SEM_IDENT}
    streams = {"PE0.bin": bytes(P.pe), "Activation0.bin": bytes(P.act), "DVE0.bin": bytes(ve.buf),
               "Pool0.bin": bytes(pool), "SP0.bin": bytes(P.sp)}
    return streams, sp_dma, dict(L=L, sh=sh, names=names, outs=outs, ring=(R.slot_bytes, R.R))


def emit_layers(outdir, c: Cfg, K, name, dbg=(), mlp=True):
    streams, sp_dma, info = build_layers(c, K, dbg, mlp=mlp)
    import stream_check
    stream_check.assert_caps(streams, "prefill_stream")
    outs = info["outs"] + ([(128, sum(nf for _, nf in dbg))] if dbg else [])
    nb = 4 * 128 * c.KT * M
    ccd = {"vvars": [(f"{name}_cc{i}", (i % 4) * ((nb + 4095) // 4096 * 4096), nb) for i in range(4 * K)],
           "groups": [[0, 1]]}
    return qr.container(outdir, streams, sp_dma, info["sh"], outs, name, act_set="exp", cc=ccd)
