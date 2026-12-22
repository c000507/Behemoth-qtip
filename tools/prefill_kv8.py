#!/usr/bin/env python3
"""fp8-KV streamed attention for the prefill graphs (tools/prefill_stream.py, Cfg(kv8=True)).

One 128-row block (queries on partitions) against its own fp8 cache, written in the decode layout
(tools/batch_stream.py kv8, one cache row, CHL = min(512, S) keys per HBM block):
  K^T codes [S/CHL][128 d][NKV][CHL] u8, V codes [S/CHL][128 p][CHL/128][NKV*128] u8,
  SK [NKV][S] f32 (stored NEGATED), SV [S/CHL][128 p][CHL/128][NKV] f32.
The new block's k / v are quantised on device (per-(token, head) absmax / 224) and appended at T0; this
block's own keys are attended from SB (same fp8 codes), the earlier keys are streamed from HBM in chunks of
<= CHL keys through SB slots. Online softmax over the chunks (running max kept as min of the negated
scores, as in decode): per (q head, chunk)
  PE   S [128 q, n] = LW bf16 q^T [128 d, 128 q] x MM fp8 K^T [128 d, n]
  DVE  y = S * SKb   (SKb = -sk broadcast over the 128 queries by a one-hot matmul from the SK row)
  DVE  nb = min(y) (running), ACT alpha = exp(nb_new - nb_old), p = exp(nb - y) -> bf16
  PE   p^T per key tile (bf16 identity), DVE pm = p^T * SV (bf16)
  PE   o_ps [128 q, 128 d] = sum_kt LW bf16 pm [128 keys, 128 q] x MM fp8 V [128 keys, 128 d]
  DVE  l = l*alpha + sum p; o = o*alpha + o_ps
last chunk: o / l, PE transpose to [128 d, 128 q] = the o-proj stationary tiles.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import block_stream as bst  # noqa: E402
import glm_synth as gs  # noqa: E402
import nisa as n  # noqa: E402
from batch_stream import flat, pat as gs_pat, rep_t, tt3  # noqa: E402
from block_synth import D, _align  # noqa: E402

FP8, BF16 = bst.FP8, 6
M = 128
CH = 512
PSd = n.PART_STRIDE


def chl(c):
    return min(CH, c.S)


def sel8_const(nkv):
    """[128, NKV*128]: row j is one in head j's 128 columns (one-hot stationary, contraction over the first NKV rows)."""
    s = np.zeros((128, nkv * 128), np.float32)
    for j in range(nkv):
        s[j, j * 128:(j + 1) * 128] = 1.0
    return s


def causal_mask_q():
    """[128 q, 128 s]: +30000 where s > q (added to y = -scores)."""
    s = np.arange(128)[None, :]
    q = np.arange(128)[:, None]
    return np.where(s > q, 30000.0, 0.0).astype(np.float32)


LOAD_AFTER_VQ = True        # False: the pre-2026-12-21 streams (next chunk load not ordered behind the V dequant)

# ------------------------------------------------------------------------------------------ regions
SRC_ITEMS = ("kcur8", "vcur8", "ksc", "skrow")       # cache-write DMA sources: must outlive the attention phase


def kv8_items(c, nslk):
    """(name, bytes per partition) of the attention scratch."""
    NKV, NQ = c.NKV, c.NQ
    CHLx = chl(c)
    NTL = CHLx // 128
    it = [("qb", 2 * NQ * M), ("krow", 4 * NKV * D), ("absk", 4 * NKV * D),
          ("kcur8", NKV * M), ("vcur8", NKV * D), ("amx", 4 * 2 * NKV), ("ksc", 4 * 2 * NKV), ("kiv", 4 * 2 * NKV),
          ("nskc", 4 * NKV), ("skrow", 4 * M), ("kivrow", 4 * M),
          ("skb0", 4 * CHLx), ("skb1", 4 * CHLx), ("yb0", 4 * CHLx), ("yb1", 4 * CHLx), ("pb0", 2 * CHLx),
          ("pb1", 2 * CHLx), ("pm0", 2 * CHLx), ("pm1", 2 * CHLx), ("ost", 4 * D * NQ), ("mst", 4 * 2 * NQ),
          ("lst", 4 * NQ), ("tmpv", 64), ("on", 4 * D)]
    if getattr(c, "dq", False):
        it = [(nm, nb) for nm, nb in it if nm not in ("lst", "ost", "yb0", "yb1", "krow", "absk", "tmpv")]
        it += [("lst", 4 * NQ), ("ost", 4 * (D + 1) * NQ), ("tmpv", 64 + 4 * NQ)]
        it += [(f"yb{k}", 4 * 128) for k in range(3)]
        if os.environ.get("PF_KF32", "1") == "1":       # K scores in f32 (2-pass PE): no bf16 rounding of K x sk
            it = [(nm, nb) for nm, nb in it if nm != "qb"]
            it += [(f"kdq{k}", 4 * CHLx) for k in range(2)]
        else:
            it += [(f"kdq{k}", 2 * CHLx) for k in range(3)]
        it += [(f"vq{k}", 2 * 136 * NTL) for k in range(3)]
    for s_ in range(nslk):
        it += [(f"ks{s_}", NKV * CHLx), (f"vs{s_}", 512 * NTL), (f"svs{s_}", 16 * NTL), (f"skr{s_}", 4 * CHLx)]
    return it


def place(items, arenas):
    """arenas [(base_name, offset, size)] (first = the one that outlives attention); SRC_ITEMS go first into
    arena 0, the rest first-fit-decreasing -> [(name, 'base+off')]"""
    free = [[b, o, s] for b, o, s in arenas]
    out = {}
    order = [t for t in items if t[0] in SRC_ITEMS] + sorted([t for t in items if t[0] not in SRC_ITEMS],
                                                             key=lambda t: -t[1])
    for name, nb in order:
        nb = _align(nb)
        for ai, a in enumerate(free):
            if name in SRC_ITEMS and ai != 0:
                continue
            if a[2] >= nb:
                out[name] = f"{a[0]}+{a[1]}"
                a[1] += nb
                a[2] -= nb
                break
        else:
            raise ValueError(f"kv8 scratch does not fit: {name} {nb}")
    if "skb0" in out and "krow" not in out:         # dq path: krow / absk are dead before the first skb is written
        out["krow"], out["absk"] = out["skb0"], out["skb1"]
    return list(out.items())


# ------------------------------------------------------------------------------------------ emitter
class K8:
    def __init__(self, X, c, L, idx, nslk, sems):
        self.X, self.c, self.L, self.idx, self.nslk, self.sems = X, c, L, idx, nslk, sems
        self.P, self.ve, self.bk, self.B = X.P, X.ve, X.bk, X.B
        self.dq = getattr(c, "dq", False)
        import os
        self.skb16 = os.environ.get("PF_SKB16", "0") == "1"
        self.kf32 = self.dq and os.environ.get("PF_KF32", "1") == "1"
        self.vqact = os.environ.get("PF_VQACT", "1") == "1"

    # ---- instruction helpers (same encodings as batch_stream.build's closures)
    def lwx(self, start, ncols, rows, dt, elem, wait=None):
        b_ = bytearray(n.ldweights(start + elem * (ncols - 1), ncols, rows, ncols, 0, wait=wait))
        b_[32], b_[33] = dt, 0
        self.P.pe += b_

    def mmx(self, src, nmov, rows, cols, acc, dst, dt, sig=False):
        b_ = bytearray(n.matmul(src, nmov, rows, cols, 0, acc, dst, nmov, upd=n.SEM_PE if sig else None))
        b_[32], b_[33] = dt, 0
        self.P.pe += b_
        if sig:
            self.P.c["pe"] += 1
        return self.P.c["pe"]

    def actx(self, src, dst, k_, func, nch=128, in_b=0xAA, out_dt=gs.FP32, wait=None, **kw):
        b_ = bytearray(n.act(src, dst, k_, func, nch=nch, wait=wait, upd=n.SEM_ACT, **kw))
        b_[32], b_[33] = in_b, out_dt
        self.P.act += b_
        self.P.c["act"] += 1
        return self.P.c["act"]

    @staticmethod
    def ttx(src0, p0, src1, p1, dst, pd, alu, nch=128, in_dt=0xAA, out_dt=gs.FP32):
        def f(wait=None, upd=None):
            b_ = bytearray(tt3(src0, p0, src1, p1, dst, pd, alu, wait, upd))
            b_[12], b_[13], b_[15] = in_dt, out_dt, nch
            return bytes(b_)
        return f

    @staticmethod
    def redx(src, dst, k_, alu, nch=128, in_dt=gs.FP32):
        def f(wait=None, upd=None):
            b_ = bytearray(n.reduce(src, dst, k_, alu, nch=nch, wait=wait, upd=upd))
            b_[32] = in_dt
            return bytes(b_)
        return f

    def vdir(self, builder, wait):
        """DVE op waiting on another engine directly (no carrier, no SEM_DVE wait): only for ops that read nothing
        a not-yet-completed DVE op writes."""
        self.ve._emit(builder(wait=wait, upd=n.SEM_DVE))
        return self.ve.n

    def o_write(self, src, h, wait):
        """head h's normalised output [128 d, 128 q] -> the o tiles (bf16 when the o-proj takes bf16 GEMM inputs)."""
        if "o" in getattr(self.c, "gin16", ()):
            return self.actx(src, self.L["o"] + 2 * M * h, M, n.F_COPY, out_dt=BF16, wait=wait)
        return self.P.act_op(src, self.X.tile(self.L["o"], h), M, n.F_COPY, wait=wait)

    # ---- one layer's attention
    def run(self, l, d_rope, a_v, st, dys):
        """Emits the attention of layer l (everything between the rope and the o quantisation); sets
        st['o_act'] = ACT count of the last o-tile write."""
        X, c, L, P, ve, bk, B, idx = self.X, self.c, self.L, self.P, self.ve, self.bk, self.B, self.idx
        NKV, NQ, G = c.NKV, c.NQ, c.G
        S, T0, MR = c.S, c.T0, c.MR
        CHLx = chl(c)
        NTL = CHLx // 128
        ID = n.IDENT
        tile = X.tile
        Kix, Vix, SKix, SVix = (idx[f"{w}#{l}"] for w in ("kc8", "vc8", "sk8", "sv8"))
        SD = X.SD
        BK_SC, BK_X, BK_PV, BK_SKB, BK_TR, BK_KB = (3, 4), (5, 6), (0, 1), 2, 0, 1

        # ---- q -> bf16, k rows for the quantisation
        if l == 0:
            st["ib"] = self.actx(ID, L["ib"], 128, n.F_COPY, nch=128, out_dt=BF16, wait=(n.SEM_IDENT, 16))
        a_qb = None if self.kf32 else self.actx(tile(L["PT"], 0), L["qb"], NQ * M, n.F_COPY, out_dt=BF16,
                                                wait=(n.SEM_DVE, d_rope))
        a_k = X.tiles_to_rows(tile(L["PT"], NQ), NKV, L["krow"], 0, first_wait=(n.SEM_DVE, d_rope))
        # ---- new block: absmax -> scales -> codes
        ve.op(n.ts, L["krow"], L["absk"], NKV * D, n.ALU_MUL, -1.0, n.ALU_BYPASS, 0.0, ext=(n.SEM_ACT, a_k))
        ve.op(n.tensor_tensor, L["krow"], L["absk"], L["absk"], NKV * D, n.ALU_MAX)
        for j in range(NKV):
            ve.op(n.reduce, L["absk"] + 4 * D * j, L["amx"] + 4 * j, D, n.ALU_MAX)
        ve.op(n.ts, L["vnew"], L["absk"], NKV * D, n.ALU_MUL, -1.0, n.ALU_BYPASS, 0.0, ext=(n.SEM_ACT, a_v))
        ve.op(n.tensor_tensor, L["vnew"], L["absk"], L["absk"], NKV * D, n.ALU_MAX)
        for j in range(NKV):
            ve.op(n.reduce, L["absk"] + 4 * D * j, L["amx"] + 4 * (NKV + j), D, n.ALU_MAX)
        # the previous layer's cache-write DMAs read ksc / vcur8 / kcur8 / skrow
        ve.op(n.ts, L["amx"], L["ksc"], 2 * NKV, n.ALU_MUL, 1.0 / 224.0, n.ALU_MAX, 2.0 ** -126,
              ext=(SD["kvo"], 16 * st["nw"] * l) if l else None)
        ve.op(n.reciprocal, L["ksc"], L["kiv"], 2 * NKV)
        ve.op(n.ts, L["ksc"], L["nskc"], NKV, n.ALU_MUL, -1.0, n.ALU_BYPASS, 0.0)
        ve.op(self.ttx(L["vnew"], flat(NKV * D), L["kiv"] + 4 * NKV, rep_t(D, NKV), L["vcur8"], flat(NKV * D),
                       n.ALU_MUL, out_dt=FP8))
        d_v8 = ve.n
        # SK / 1/SK rows on partitions 0..NKV-1 (PE transposes of [128 s, NKV])
        bk.claim(BK_TR)
        P.pe_group([(L["nskc"] + 4 * NKV - 4, ID)], (n.SEM_DVE, d_v8), 128, NKV, 128, B[BK_TR], 128, 2, True,
                   signal=False)
        c_t = P.pe_group([(L["kiv"] + 4 * NKV - 4, ID)], None, 128, NKV, 128, B[BK_TR] + 512, 128, 2, True)
        a_sk = P.act_op(B[BK_TR], L["skrow"], M, n.F_COPY, nch=NKV, wait=(n.SEM_PE, c_t))
        a_kr = P.act_op(B[BK_TR] + 512, L["kivrow"], M, n.F_COPY, nch=NKV)
        bk.read(BK_TR, n.SEM_ACT, a_kr)
        # K^T codes: k^T tiles * (1/sk) broadcast over d
        bk.claim(BK_KB)
        for j in range(NKV):
            c_b = P.pe_group([(L["sel8"] + 512 * j + 0x1FC, L["kivrow"])], (n.SEM_ACT, a_kr) if j == 0 else None,
                             NKV, M, M, B[BK_KB] + 512 * j, M, 3, False, signal=j == NKV - 1)
        ve.op(self.ttx(tile(L["PT"], NQ), flat(NKV * M), B[BK_KB], flat(NKV * M), L["kcur8"], flat(NKV * M),
                       n.ALU_MUL, out_dt=FP8), ext=(n.SEM_PE, c_b))
        bk.read(BK_KB, n.SEM_DVE, ve.n)
        d_k8 = ve.n
        # ---- cache appends (MR copies of the cache row for tests)
        blk0, tt0 = T0 // CHLx, T0 % CHLx
        kt0 = tt0 // 128
        rowK, rowV, rowSK, rowSV = S * NKV * 128, S * NKV * 128, NKV * S * 4, S * NKV * 4
        for r in range(MR):
            P.pool_items += n.dma(SD["kvo"], n.sbuf(L["vcur8"]), (PSd, 1, 128, 1),
                                  n.hbm(Vix, r * rowV + (blk0 * 128 * NTL + kt0) * 512), (NTL * 512, 1, 128, 1), 512,
                                  wait=(n.SEM_DVE, d_v8))
            P.pool_items += n.dma(SD["kvo"], n.sbuf(L["ksc"] + 4 * NKV), (PSd, 1, 128, 1),
                                  n.hbm(SVix, r * rowSV + (blk0 * 128 * NTL + kt0) * NKV * 4),
                                  (NTL * NKV * 4, 1, 128, 1), 4 * NKV)
            P.pool_items += n.dma(SD["kvo"], n.sbuf(L["skrow"]), (PSd, 1, NKV, 1),
                                  n.hbm(SKix, r * rowSK + T0 * 4), (S * 4, 1, NKV, 1), 4 * M, wait=(n.SEM_ACT, a_sk))
            P.pool_items += n.dma(SD["kvo"], n.sbuf(L["kcur8"]), (128, PSd, NKV, 128),
                                  n.hbm(Kix, r * rowK + blk0 * 128 * NKV * CHLx + tt0),
                                  (CHLx, NKV * CHLx, NKV, 128), 128, wait=(n.SEM_DVE, d_k8))

        # ---- chunk plan: the new block first (SB, masked), then the HBM chunks
        chunks = [dict(kind="cur", n=128, ntc=1, jst=128, ks=L["kcur8"], vs=L["vcur8"], svs=L["ksc"] + 4 * NKV,
                       skr=L["skrow"], mask=True)]
        tb = T0 - T0 % CHLx
        for t0 in range(0, tb, CHLx):
            chunks.append(dict(kind="hbm", n=CHLx, ntc=NTL, t0=t0, blk=t0 // CHLx))
        if tt0:
            chunks.append(dict(kind="hbm", n=tt0, ntc=tt0 // 128, t0=tb, blk=T0 // CHLx))
        for i, ci in enumerate(chunks):
            ci["first"], ci["last"], ci["i"] = i == 0, i == len(chunks) - 1, i
        nsl = self.nslk
        hb = [ci for ci in chunks if ci["kind"] == "hbm"]
        for g, ci in enumerate(hb):
            ci["g"], ci["s"] = g, g % nsl
        cnt = st["cnt"]                       # per-slot-semaphore DMA completion counts (cumulative over layers)

        def load(ci, wait):
            s_ = ci["s"]
            sem = self.sems[s_]
            nk_, ntc = ci["n"], ci["ntc"]
            ks, vs, svs, skr = (L[f"{w}{s_}"] for w in ("ks", "vs", "svs", "skr"))
            b = ci["blk"]
            if nk_ == CHLx:
                P.pool_items += n.dma(sem, n.hbm(Kix, b * 128 * NKV * CHLx), (NKV * CHLx, 0, 128, 1), n.sbuf(ks),
                                      (PSd, 0, 128, 1), NKV * CHLx, wait=wait)
            else:
                P.pool_items += n.dma(sem, n.hbm(Kix, b * 128 * NKV * CHLx), (CHLx, NKV * CHLx, NKV, 128), n.sbuf(ks),
                                      (CHLx, PSd, NKV, 128), nk_, wait=wait)
            P.pool_items += n.dma(sem, n.hbm(Vix, b * 128 * NTL * 512), (NTL * 512, 0, 128, 1), n.sbuf(vs),
                                  (PSd, 0, 128, 1), ntc * 512)
            P.pool_items += n.dma(sem, n.hbm(SVix, b * 128 * NTL * NKV * 4), (NTL * NKV * 4, 0, 128, 1), n.sbuf(svs),
                                  (PSd, 0, 128, 1), ntc * NKV * 4)
            P.pool_items += n.dma(sem, n.hbm(SKix, ci["t0"] * 4), (S * 4, 1, NKV, 1), n.sbuf(skr), (PSd, 1, NKV, 1),
                                  4 * nk_)
            cnt[sem] = cnt.get(sem, 0) + 64
            ci["ld"] = (sem, cnt[sem])
            ci.update(ks=ks, vs=vs, svs=svs, skr=skr, jst=CHLx, mask=False)

        # the first slot loads wait for the previous layer's MLP to be done with the arenas
        gate = [(n.SEM_DVE, dys[l - 1]) if l else None]
        for ci in hb[:nsl]:
            w_, gate[0] = gate[0], None
            load(ci, w_)

        units = [(ci, h) for ci in chunks for h in range(NQ)]
        skb_ready, skb_use, unit_e = {}, {}, {}
        pend = {"g": 0}

        def prep_skb(ci, j):
            """SK broadcast of kv head j over the 128 queries (PE one-hot matmul) -> skb SB (ACT copy)."""
            par = pend["g"] % 2
            pend["g"] += 1
            if par in skb_use:
                P.pe_wait(n.SEM_DVE, skb_use[par])
            bk.claim(BK_SKB)
            if ci["kind"] == "hbm":
                if not ci.get("waited"):
                    P.pe_wait(*ci["ld"])
                    ci["waited"] = True
            else:
                P.pe_wait(n.SEM_ACT, a_sk)
            cb = P.pe_group([(L["sel8"] + 512 * j + 0x1FC, ci["skr"])], None, NKV, M, ci["n"], B[BK_SKB], ci["n"], 3,
                            False)
            if self.dq and self.skb16:
                a = self.actx(B[BK_SKB], L[f"skb{par}"], ci["n"], n.F_COPY, out_dt=BF16, wait=(n.SEM_PE, cb))
            else:
                a = P.act_op(B[BK_SKB], L[f"skb{par}"], ci["n"], n.F_COPY, wait=(n.SEM_PE, cb))
            bk.read(BK_SKB, n.SEM_ACT, a)
            skb_ready[(ci["i"], j)] = (L[f"skb{par}"], a, par)

        def S_A(i):
            ci, h = units[i]
            j = h // G
            n_, p_ = ci["n"], i % 2
            sb = BK_SC[p_]
            if (ci["i"], j) not in skb_ready:
                prep_skb(ci, j)
            skb, a_skb, par = skb_ready[(ci["i"], j)]
            bk.claim(sb)
            if i == 0:
                P.pe_wait(n.SEM_ACT, a_qb)
                P.pe_wait(n.SEM_DVE, d_k8)        # the first chunk's K codes (kcur8) are written by the DVE (stream_check)
            if h == j * G:
                P.pe_wait(n.SEM_ACT, a_skb)
            self.lwx(L["qb"] + 2 * M * h, M, 128, BF16, 2)
            cS = self.mmx(ci["ks"] + ci["jst"] * j, n_, 128, M, 3, B[sb], FP8, sig=True)
            y = L[f"yb{p_}"]
            self.vdir(self.ttx(B[sb], flat(n_), skb, flat(n_), y, flat(n_), n.ALU_MUL), (n.SEM_PE, cS))
            bk.read(sb, n.SEM_DVE, ve.n)
            skb_use[par] = ve.n
            if ci["mask"]:
                ve.op(self.ttx(y, flat(n_), L["mask"], flat(n_), y, flat(n_), n.ALU_ADD))
            nb, nbp = L["mst"] + 4 * (2 * h + ci["i"] % 2), L["mst"] + 4 * (2 * h + (ci["i"] - 1) % 2)
            if ci["first"]:
                ve.op(n.reduce, y, nb, n_, n.ALU_MIN)
            else:
                ve.op(n.reduce, y, L["tmpv"] + 4 * p_, n_, n.ALU_MIN)
                ve.op(self.ttx(L["tmpv"] + 4 * p_, flat(1), nbp, flat(1), nb, flat(1), n.ALU_MIN))
            d_ = ve.n
            if not ci["first"]:
                self.actx(nbp, L["tmpv"] + 8 + 4 * p_, 1, n.F_EXP, wait=(n.SEM_DVE, d_), scale=-1.0, bias_ptr=nb)
            unit_e[i] = self.actx(y, L[f"pb{p_}"], n_, n.F_EXP, out_dt=BF16,
                                  wait=(n.SEM_DVE, d_) if ci["first"] else None, scale=-1.0, bias_ptr=nb)

        def rest(i):
            ci, h = units[i]
            j = h // G
            n_, ntc, p_ = ci["n"], ci["ntc"], i % 2
            X_ = BK_X[p_]
            pb, pm = L[f"pb{p_}"], L[f"pm{p_}"]
            lr, o_ = L["lst"] + 4 * h, L["ost"] + 4 * D * h
            al, lcp, rl = L["tmpv"] + 8 + 4 * p_, L["tmpv"] + 16 + 4 * p_, L["tmpv"] + 24
            single = ci["first"] and ci["last"]
            bk.claim(X_)
            for kt in range(ntc):
                self.lwx(pb + 2 * M * kt, M, 128, BF16, 2, wait=(n.SEM_ACT, unit_e[i]) if kt == 0 else None)
                cT = self.mmx(L["ib"], M, 128, M, 3, B[X_] + 512 * kt, BF16, sig=kt == ntc - 1)
            shp = ((0, NKV, 1), (M, ntc, 1))
            self.vdir(self.ttx(B[X_], flat(M * ntc), ci["svs"] + 4 * j, shp, pm, flat(M * ntc), n.ALU_MUL, out_dt=BF16),
                      (n.SEM_PE, cT))
            bk.read(X_, n.SEM_DVE, ve.n)
            d_pm = ve.n
            # l and the o rescale run while the PE does PV
            if ci["first"]:
                self.vdir(self.redx(pb, lr, n_, n.ALU_ADD, in_dt=BF16), (n.SEM_ACT, unit_e[i]))
            else:
                self.vdir(self.redx(pb, lcp, n_, n.ALU_ADD, in_dt=BF16), (n.SEM_ACT, unit_e[i]))
                ve.op(self.ttx(lr, flat(1), al, flat(1), lr, flat(1), n.ALU_MUL))
                ve.op(self.ttx(lr, flat(1), lcp, flat(1), lr, flat(1), n.ALU_ADD))
                ve.op(self.ttx(o_, flat(D), al, ((0, 1, 1), (D, 1, 1)), o_, flat(D), n.ALU_MUL))
            pvb = BK_PV[p_]
            bk.claim(pvb)
            for kt in range(ntc):
                self.lwx(pm + 2 * M * kt, M, 128, BF16, 2, wait=(n.SEM_DVE, d_pm) if kt == 0 else None)
                cPV = self.mmx(ci["vs"] + 512 * kt + 128 * j, D, 128, M,
                               (1 if kt == 0 else 0) | (2 if kt == ntc - 1 else 0), B[pvb], FP8, sig=kt == ntc - 1)
            if ci["kind"] == "hbm" and h == NQ - 1:
                nxt = ci["g"] + nsl
                if nxt < len(hb):
                    load(hb[nxt], (n.SEM_PE, cPV))
            if not single:
                if ci["first"]:
                    self.vdir(lambda wait=None, upd=None: n.ts(B[pvb], o_, D, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0,
                                                               wait=wait, upd=upd), (n.SEM_PE, cPV))
                else:
                    # chain op (not vdir): it reads o_, which the rescale op above writes
                    ve.op(self.ttx(o_, flat(D), B[pvb], flat(D), o_, flat(D), n.ALU_ADD), ext=(n.SEM_PE, cPV))
                bk.read(pvb, n.SEM_DVE, ve.n)
            if ci["last"]:
                ve.op(n.reciprocal, lr, rl, 1, ext=(n.SEM_PE, cPV) if single else None)
                a_on = self.actx(B[pvb] if single else o_, L["on"], D, n.F_COPY, wait=(n.SEM_DVE, ve.n), scale_ptr=rl)
                if single:
                    bk.read(pvb, n.SEM_ACT, a_on)
                bk.claim(X_)
                cE = P.pe_group([(L["on"] + 4 * D - 4, ID)], (n.SEM_ACT, a_on), 128, M, 128, B[X_], 128, 2, True)
                st["o_act"] = self.o_write(B[X_], h, (n.SEM_PE, cE))
                bk.read(X_, n.SEM_ACT, st["o_act"])

        if not self.dq:
            for i in range(len(units) + 1):
                if i < len(units):
                    S_A(i)
                if i >= 1:
                    rest(i - 1)
            return

        # ================= dequantised path (Cfg.dq): K^T / V dequantised to bf16 once per (chunk, kv head)
        # PE  S = LW bf16 q^T x MM bf16 kdq  (= -scores: kdq = K codes x (-sk))      [128 q, n]  PSUM
        # DVE min-reduce S (PSUM) / ACT alpha, p = exp(nb - S) bf16 / PE p^T / ACT p^T -> SB bf16
        # PE  o_ps [128 q, 129] = sum_kt LW bf16 p^T x MM bf16 vq (V codes x sv | 1): column 128 = sum p
        # ACT o *= alpha / DVE o += o_ps
        # three software-pipeline stages per unit (q head, chunk): A (scores, max, alpha, p) at iteration u,
        # T (p^T, copy) at u + 1, V (rescale, PV, o update) at u + 2
        ALN = 136
        BK_SCd = (3, 4, 7)
        d_prep, kvpar, a_vq = {}, {}, {}
        dadd = {}                                    # head -> DVE count of its last o update
        ngrp = len(chunks) * NKV
        for q_ in range(3):                # the ones column (128) of every vq tile, rewritten every layer
            dst = L[f"vq{q_}"] + 2 * D
            b_ = bytearray(n.act(L["ones"], dst, NTL, n.F_COPY, nch=128, wait=(n.SEM_DVE, d_rope) if q_ == 0 else None,
                                 upd=n.SEM_ACT))
            gs._pattern(b_, 48, dst, NTL, step=ALN)
            b_[33] = BF16
            P.act += b_
            P.c["act"] += 1

        def prep_dq(g):
            ci, j = chunks[g // NKV], g % NKV
            n_, ntc = ci["n"], ci["ntc"]
            prep_skb(ci, j)
            skb, a_skb, par = skb_ready[(ci["i"], j)]
            gp = g % 3
            kp = g % 2 if self.kf32 else gp
            kvpar[g] = gp
            kvpar[(g, "k")] = kp
            kd, vq = L[f"kdq{kp}"], L[f"vq{gp}"]
            kop = self.ttx(ci["ks"] + ci["jst"] * j, flat(n_), skb, flat(n_), kd, flat(n_), n.ALU_MUL,
                           in_dt=0x6E if self.skb16 else 0xAE,
                           out_dt=gs.FP32 if self.kf32 else BF16)

            def vop(wait=None, upd=None):
                b_ = bytearray(tt3(0, flat(1), 0, flat(1), 0, flat(1), n.ALU_MUL, wait, upd))
                gs_pat(b_, 16, ci["vs"] + 128 * j, (1, 512, 1), (128, ntc, 1))
                gs_pat(b_, 32, ci["svs"] + 4 * j, (0, NKV, 1), (128, ntc, 1))
                gs_pat(b_, 48, vq, (1, ALN, 1), (128, ntc, 1))
                b_[12], b_[13], b_[15] = 0xAE, BF16, 128
                return bytes(b_)
            if ci["kind"] == "cur":
                ve.op(kop, ext=(n.SEM_ACT, a_skb))
                if not self.vqact:
                    ve.op(vop)
            else:
                self.vdir(kop, (n.SEM_ACT, a_skb))
                if not self.vqact:
                    self.vdir(vop, (n.SEM_ACT, a_skb))
            if self.vqact:
                # V codes x sv on the ACT (sv is a per-partition scalar there), behind the skb copy in the ACT queue
                for kt in range(ntc):
                    a_vq[g] = self.actx(ci["vs"] + 512 * kt + 128 * j, vq + 2 * ALN * kt, D, n.F_COPY, in_b=0xAE,
                                        out_dt=BF16, scale_ptr=ci["svs"] + 4 * (kt * NKV + j),
                                        wait=(n.SEM_DVE, d_v8) if ci["kind"] == "cur" and kt == 0 else None)
            skb_use[par] = ve.n
            d_prep[g] = ve.n
            if ci["kind"] == "hbm" and j == NKV - 1:
                nxt = ci["g"] + nsl
                if nxt < len(hb):
                    if self.vqact and LOAD_AFTER_VQ:
                        # the V dequant ACT ops above still read this slot's vs / svs: the next load (which overwrites
                        # them) must also be behind them, not only behind the K dequant on the DVE (a Pool wait slot;
                        # found by tools/stream_check.py, the old order was only safe by timing)
                        P.pool_items += n.slot(164, wait=(n.SEM_ACT, a_vq[g]))
                    load(hb[nxt], (n.SEM_DVE, ve.n))

        def S_Ad(i):
            ci, h = units[i]
            j = h // G
            g = (i // NQ) * NKV + j
            n_, p_ = ci["n"], i % 2
            sb = BK_SCd[i % 3]
            while len(d_prep) <= min((i + (4 if self.kf32 else 5)) // G, ngrp - 1):
                prep_dq(len(d_prep))
            bk.claim(sb)
            if i == 0:
                P.pe_wait(n.SEM_ACT, a_qb) if a_qb else P.pe_wait(n.SEM_DVE, d_rope)
            if h == j * G:
                P.pe_wait(n.SEM_DVE, d_prep[g])
            if self.kf32:
                cS = P.pe_group([(tile(L["PT"], h) + 0x1FC, L[f"kdq{kvpar[(g, 'k')]}"])], None, 128, 128, n_, B[sb],
                                n_, 3, False)
            else:
                self.lwx(L["qb"] + 2 * M * h, M, 128, BF16, 2)
                cS = self.mmx(L[f"kdq{kvpar[(g, 'k')]}"], n_, 128, M, 3, B[sb], BF16, sig=True)
            nb, nbp = L["mst"] + 4 * (2 * h + ci["i"] % 2), L["mst"] + 4 * (2 * h + (ci["i"] - 1) % 2)
            tm = L["lst"] + 4 * h
            al = L["tmpv"] + 8 + 4 * (i % 2)
            if ci["mask"]:
                y = L[f"yb{i % 3}"]
                self.vdir(self.ttx(B[sb], flat(n_), L["mask"], flat(n_), y, flat(n_), n.ALU_ADD), (n.SEM_PE, cS))
                bk.read(sb, n.SEM_DVE, ve.n)
                ve.op(n.reduce, y, nb, n_, n.ALU_MIN)
                d_ = ve.n
            else:
                y = B[sb]
                self.vdir(self.redx(y, tm, n_, n.ALU_MIN), (n.SEM_PE, cS))
                bk.read(sb, n.SEM_DVE, ve.n)
                ve.op(self.ttx(tm, flat(1), nbp, flat(1), nb, flat(1), n.ALU_MIN))
                d_ = ve.n
                self.actx(nbp, al, 1, n.F_EXP, wait=(n.SEM_DVE, d_), scale=-1.0, bias_ptr=nb)
            unit_e[i] = self.actx(y, L[f"pb{p_}"], n_, n.F_EXP, out_dt=BF16,
                                  wait=(n.SEM_DVE, d_) if ci["first"] else None, scale=-1.0, bias_ptr=nb)

        def rest(i):
            ci, h = units[i]
            j = h // G
            n_, ntc, p_ = ci["n"], ci["ntc"], i % 2
            X_ = BK_X[p_]
            pb, pm = L[f"pb{p_}"], L[f"pm{p_}"]
            lr, o_ = L["lst"] + 4 * h, L["ost"] + 4 * D * h
            al, lcp, rl = L["tmpv"] + 8 + 4 * p_, L["tmpv"] + 16 + 4 * p_, L["tmpv"] + 24
            single = ci["first"] and ci["last"]
            bk.claim(X_)
            for kt in range(ntc):
                self.lwx(pb + 2 * M * kt, M, 128, BF16, 2, wait=(n.SEM_ACT, unit_e[i]) if kt == 0 else None)
                cT = self.mmx(L["ib"], M, 128, M, 3, B[X_] + 512 * kt, BF16, sig=kt == ntc - 1)
            shp = ((0, NKV, 1), (M, ntc, 1))
            self.vdir(self.ttx(B[X_], flat(M * ntc), ci["svs"] + 4 * j, shp, pm, flat(M * ntc), n.ALU_MUL, out_dt=BF16),
                      (n.SEM_PE, cT))
            bk.read(X_, n.SEM_DVE, ve.n)
            d_pm = ve.n
            # l and the o rescale run while the PE does PV
            if ci["first"]:
                self.vdir(self.redx(pb, lr, n_, n.ALU_ADD, in_dt=BF16), (n.SEM_ACT, unit_e[i]))
            else:
                self.vdir(self.redx(pb, lcp, n_, n.ALU_ADD, in_dt=BF16), (n.SEM_ACT, unit_e[i]))
                ve.op(self.ttx(lr, flat(1), al, flat(1), lr, flat(1), n.ALU_MUL))
                ve.op(self.ttx(lr, flat(1), lcp, flat(1), lr, flat(1), n.ALU_ADD))
                ve.op(self.ttx(o_, flat(D), al, ((0, 1, 1), (D, 1, 1)), o_, flat(D), n.ALU_MUL))
            pvb = BK_PV[p_]
            bk.claim(pvb)
            for kt in range(ntc):
                self.lwx(pm + 2 * M * kt, M, 128, BF16, 2, wait=(n.SEM_DVE, d_pm) if kt == 0 else None)
                cPV = self.mmx(ci["vs"] + 512 * kt + 128 * j, D, 128, M,
                               (1 if kt == 0 else 0) | (2 if kt == ntc - 1 else 0), B[pvb], FP8, sig=kt == ntc - 1)
            if ci["kind"] == "hbm" and h == NQ - 1:
                nxt = ci["g"] + nsl
                if nxt < len(hb):
                    load(hb[nxt], (n.SEM_PE, cPV))
            if not single:
                if ci["first"]:
                    self.vdir(lambda wait=None, upd=None: n.ts(B[pvb], o_, D, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0,
                                                               wait=wait, upd=upd), (n.SEM_PE, cPV))
                else:
                    # chain op (not vdir): it reads o_, which the rescale op above writes
                    ve.op(self.ttx(o_, flat(D), B[pvb], flat(D), o_, flat(D), n.ALU_ADD), ext=(n.SEM_PE, cPV))
                bk.read(pvb, n.SEM_DVE, ve.n)
            if ci["last"]:
                ve.op(n.reciprocal, lr, rl, 1, ext=(n.SEM_PE, cPV) if single else None)
                a_on = self.actx(B[pvb] if single else o_, L["on"], D, n.F_COPY, wait=(n.SEM_DVE, ve.n), scale_ptr=rl)
                if single:
                    bk.read(pvb, n.SEM_ACT, a_on)
                bk.claim(X_)
                cE = P.pe_group([(L["on"] + 4 * D - 4, ID)], (n.SEM_ACT, a_on), 128, M, 128, B[X_], 128, 2, True)
                st["o_act"] = self.o_write(B[X_], h, (n.SEM_PE, cE))
                bk.read(X_, n.SEM_ACT, st["o_act"])

        if not self.dq:
            for i in range(len(units) + 1):
                if i < len(units):
                    S_A(i)
                if i >= 1:
                    rest(i - 1)
            return

        # ================= dequantised path (Cfg.dq): K^T / V dequantised to bf16 once per (chunk, kv head)
        # PE  S = LW bf16 q^T x MM bf16 kdq  (= -scores: kdq = K codes x (-sk))      [128 q, n]  PSUM
        # DVE min-reduce S (PSUM) / ACT alpha, p = exp(nb - S) bf16 / PE p^T / ACT p^T -> SB bf16
        # PE  o_ps [128 q, 129] = sum_kt LW bf16 p^T x MM bf16 vq (V codes x sv | 1): column 128 = sum p
        # ACT o *= alpha / DVE o += o_ps
        # three software-pipeline stages per unit (q head, chunk): A (scores, max, alpha, p) at iteration u,
        # T (p^T, copy) at u + 1, V (rescale, PV, o update) at u + 2
        ALN = 136
        BK_SCd = (3, 4, 7)
        d_prep, kvpar, a_vq = {}, {}, {}
        dadd = {}                                    # head -> DVE count of its last o update
        ngrp = len(chunks) * NKV
        for q_ in range(3):                # the ones column (128) of every vq tile, rewritten every layer
            dst = L[f"vq{q_}"] + 2 * D
            b_ = bytearray(n.act(L["ones"], dst, NTL, n.F_COPY, nch=128, wait=(n.SEM_DVE, d_rope) if q_ == 0 else None,
                                 upd=n.SEM_ACT))
            gs._pattern(b_, 48, dst, NTL, step=ALN)
            b_[33] = BF16
            P.act += b_
            P.c["act"] += 1

        def prep_dq(g):
            ci, j = chunks[g // NKV], g % NKV
            n_, ntc = ci["n"], ci["ntc"]
            prep_skb(ci, j)
            skb, a_skb, par = skb_ready[(ci["i"], j)]
            gp = g % 3
            kp = g % 2 if self.kf32 else gp
            kvpar[g] = gp
            kvpar[(g, "k")] = kp
            kd, vq = L[f"kdq{kp}"], L[f"vq{gp}"]
            kop = self.ttx(ci["ks"] + ci["jst"] * j, flat(n_), skb, flat(n_), kd, flat(n_), n.ALU_MUL,
                           in_dt=0x6E if self.skb16 else 0xAE,
                           out_dt=gs.FP32 if self.kf32 else BF16)

            def vop(wait=None, upd=None):
                b_ = bytearray(tt3(0, flat(1), 0, flat(1), 0, flat(1), n.ALU_MUL, wait, upd))
                gs_pat(b_, 16, ci["vs"] + 128 * j, (1, 512, 1), (128, ntc, 1))
                gs_pat(b_, 32, ci["svs"] + 4 * j, (0, NKV, 1), (128, ntc, 1))
                gs_pat(b_, 48, vq, (1, ALN, 1), (128, ntc, 1))
                b_[12], b_[13], b_[15] = 0xAE, BF16, 128
                return bytes(b_)
            if ci["kind"] == "cur":
                ve.op(kop, ext=(n.SEM_ACT, a_skb))
                if not self.vqact:
                    ve.op(vop)
            else:
                self.vdir(kop, (n.SEM_ACT, a_skb))
                if not self.vqact:
                    self.vdir(vop, (n.SEM_ACT, a_skb))
            if self.vqact:
                # V codes x sv on the ACT (sv is a per-partition scalar there), behind the skb copy in the ACT queue
                for kt in range(ntc):
                    a_vq[g] = self.actx(ci["vs"] + 512 * kt + 128 * j, vq + 2 * ALN * kt, D, n.F_COPY, in_b=0xAE,
                                        out_dt=BF16, scale_ptr=ci["svs"] + 4 * (kt * NKV + j),
                                        wait=(n.SEM_DVE, d_v8) if ci["kind"] == "cur" and kt == 0 else None)
            skb_use[par] = ve.n
            d_prep[g] = ve.n
            if ci["kind"] == "hbm" and j == NKV - 1:
                nxt = ci["g"] + nsl
                if nxt < len(hb):
                    if self.vqact and LOAD_AFTER_VQ:
                        # the V dequant ACT ops above still read this slot's vs / svs: the next load (which overwrites
                        # them) must also be behind them, not only behind the K dequant on the DVE (a Pool wait slot;
                        # found by tools/stream_check.py, the old order was only safe by timing)
                        P.pool_items += n.slot(164, wait=(n.SEM_ACT, a_vq[g]))
                    load(hb[nxt], (n.SEM_DVE, ve.n))

        def S_Ad(i):
            ci, h = units[i]
            j = h // G
            g = (i // NQ) * NKV + j
            n_, p_ = ci["n"], i % 2
            sb = BK_SCd[i % 3]
            while len(d_prep) <= min((i + (4 if self.kf32 else 5)) // G, ngrp - 1):
                prep_dq(len(d_prep))
            bk.claim(sb)
            if i == 0:
                P.pe_wait(n.SEM_ACT, a_qb) if a_qb else P.pe_wait(n.SEM_DVE, d_rope)
            if h == j * G:
                P.pe_wait(n.SEM_DVE, d_prep[g])
            if self.kf32:
                cS = P.pe_group([(tile(L["PT"], h) + 0x1FC, L[f"kdq{kvpar[(g, 'k')]}"])], None, 128, 128, n_, B[sb],
                                n_, 3, False)
            else:
                self.lwx(L["qb"] + 2 * M * h, M, 128, BF16, 2)
                cS = self.mmx(L[f"kdq{kvpar[(g, 'k')]}"], n_, 128, M, 3, B[sb], BF16, sig=True)
            nb, nbp = L["mst"] + 4 * (2 * h + ci["i"] % 2), L["mst"] + 4 * (2 * h + (ci["i"] - 1) % 2)
            tm = L["lst"] + 4 * h
            al = L["tmpv"] + 8 + 4 * (i % 2)
            if ci["mask"]:
                y = L[f"yb{i % 3}"]
                self.vdir(self.ttx(B[sb], flat(n_), L["mask"], flat(n_), y, flat(n_), n.ALU_ADD), (n.SEM_PE, cS))
                bk.read(sb, n.SEM_DVE, ve.n)
                ve.op(n.reduce, y, nb, n_, n.ALU_MIN)
                d_ = ve.n
            else:
                y = B[sb]
                self.vdir(self.redx(y, tm, n_, n.ALU_MIN), (n.SEM_PE, cS))
                bk.read(sb, n.SEM_DVE, ve.n)
                ve.op(self.ttx(tm, flat(1), nbp, flat(1), nb, flat(1), n.ALU_MIN))
                d_ = ve.n
                self.actx(nbp, al, 1, n.F_EXP, wait=(n.SEM_DVE, d_), scale=-1.0, bias_ptr=nb)
            unit_e[i] = self.actx(y, L[f"pb{p_}"], n_, n.F_EXP, out_dt=BF16,
                                  wait=(n.SEM_DVE, d_) if ci["first"] else None, scale=-1.0, bias_ptr=nb)
            if not ci["mask"]:
                bk.read(sb, n.SEM_ACT, unit_e[i])
                if not ci["first"]:
                    # after p, not right behind alpha: the ACT has no interlock between alpha's write of `al` and a
                    # scale_ptr read of it by the next instruction (wrong results when back to back)
                    o_ = L["ost"] + 4 * (D + 1) * h
                    a_rs[i] = self.actx(o_, o_, D + 1, n.F_COPY, wait=(n.SEM_DVE, dadd[h]) if h in dadd else None,
                                        scale_ptr=al)

        a_pt, a_rs = {}, {}

        def T_d(i):
            ci, h = units[i]
            ntc, p_ = ci["ntc"], i % 2
            X_ = BK_X[p_]
            pb, pm = L[f"pb{p_}"], L[f"pm{p_}"]
            bk.claim(X_)
            for kt in range(ntc):
                self.lwx(pb + 2 * M * kt, M, 128, BF16, 2, wait=(n.SEM_ACT, unit_e[i]) if kt == 0 else None)
                cT = self.mmx(L["ib"], M, 128, M, 3, B[X_] + 512 * kt, BF16, sig=kt == ntc - 1)
            a_pt[i] = self.actx(B[X_], pm, M * ntc, n.F_COPY, out_dt=BF16, wait=(n.SEM_PE, cT))
            bk.read(X_, n.SEM_ACT, a_pt[i])

        def V_d(i):
            ci, h = units[i]
            j = h // G
            g = (i // NQ) * NKV + j
            ntc, p_ = ci["ntc"], i % 2
            pm = L[f"pm{p_}"]
            o_ = L["ost"] + 4 * (D + 1) * h
            rl = L["tmpv"] + 64 + 4 * h
            vq = L[f"vq{kvpar[g]}"]
            single = ci["first"] and ci["last"]
            if not ci["first"]:
                P.pe_wait(n.SEM_ACT, a_rs[i])
            if self.vqact and h == j * G:
                P.pe_wait(n.SEM_ACT, a_vq[g])
            pvb = BK_PV[p_]
            bk.claim(pvb)
            for kt in range(ntc):
                self.lwx(pm + 2 * M * kt, M, 128, BF16, 2, wait=(n.SEM_ACT, a_pt[i]) if kt == 0 else None)
                cPV = self.mmx(vq + 2 * ALN * kt, D + 1, 128, M,
                               (1 if kt == 0 else 0) | (2 if kt == ntc - 1 else 0), B[pvb], BF16, sig=kt == ntc - 1)
            if not single:
                if ci["first"]:
                    self.vdir(lambda wait=None, upd=None: n.ts(B[pvb], o_, D + 1, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0,
                                                               wait=wait, upd=upd), (n.SEM_PE, cPV))
                else:
                    # vdir: the rescale (ACT) is covered by the PE wait above, the previous o update by dadd
                    self.vdir(self.ttx(o_, flat(D + 1), B[pvb], flat(D + 1), o_, flat(D + 1), n.ALU_ADD),
                              (n.SEM_PE, cPV))
                dadd[h] = ve.n
                bk.read(pvb, n.SEM_DVE, ve.n)
            if ci["last"]:
                if single:
                    ve.op(n.reciprocal, B[pvb] + 4 * D, rl, 1, ext=(n.SEM_PE, cPV))
                else:
                    ve.op(n.reciprocal, o_ + 4 * D, rl, 1)
                a_on = self.actx(B[pvb] if single else o_, L["on"], D, n.F_COPY, wait=(n.SEM_DVE, ve.n), scale_ptr=rl)
                if single:
                    bk.read(pvb, n.SEM_ACT, a_on)
                X_ = BK_X[p_]
                bk.claim(X_)
                cE = P.pe_group([(L["on"] + 4 * D - 4, ID)], (n.SEM_ACT, a_on), 128, M, 128, B[X_], 128, 2, True)
                st["o_act"] = self.o_write(B[X_], h, (n.SEM_PE, cE))
                bk.read(X_, n.SEM_ACT, st["o_act"])

        NU = len(units)
        import os
        L1, L2 = int(os.environ.get('PF_L1', 2)), int(os.environ.get('PF_L2', 4))                       # T runs L1 units behind A, V L2 units behind (stage order per iteration V, T, A)
        for it in range(NU + L2):
            if it >= L2:
                V_d(it - L2)
            if L1 <= it < NU + L1:
                T_d(it - L1)
            if it < NU:
                S_Ad(it)
