#!/usr/bin/env python3
"""One-graph decode block with STREAMED weights (class A, no neuronx-cc).

Same math and transposed-orientation program as tools/block_synth.py, but
no weight matrix has to fit in SB: every projection weight is cut into
chunks (a run of 128x128 blocks: several whole-K column tiles, or one
column tile's k-range when K is long) that flow through a ring of R SB
slots in the exact order the PE consumes them:

  chunk i -> slot i % R; Pool DMA i (i >= R) waits on the PE semaphore
  value at which chunk i-R was fully consumed (its last MATMUL carries an
  update); the PE waits on the slot's DMA semaphore (16 per completion,
  cumulative) before the first LDWEIGHTS from a chunk.

The Pool stream is emitted in program-construction order (input DMAs, the
first R chunks, then each chunk DMA right after the PE instruction that
frees its slot, the two rsqrt ops where the program needs them), so no
in-order Pool wait can block an earlier dependency.

Other generalizations vs block_synth: K^T blocks may span several PSUM
banks (NKV * ST blocks of 512 B), gate/up take a full bank each (FT <= 256),
and the y / new-k / new-v row transposes run in waves of 4 tiles over the
8 PSUM banks (PE waits for the ACT copy that last read a bank).

Inputs (13): x [M,H], Wcat [H,(NQ+2NKV)*128], CS, Kc [NKV*S,D], Vc, Wo [NQ*D,H],
Wg [H,I], Wu [H,I], Wd [I,H], ones, sel, R, mask   (= block_synth.pack_inputs)
Outputs: y [M,H], kv [M, 2*NKV*128]
"""
from __future__ import annotations

import sys

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import block_synth as bs  # noqa: E402
import nisa as n  # noqa: E402
import qkv_rope_synth as qr  # noqa: E402
import cc_synth as cc  # noqa: E402
from block_synth import M, D, Cfg, _align  # noqa: E402,F401

BLK = 512                      # bytes of one f32 128x128 block row (per partition)
KC_MAX = 64                    # max k-blocks per ring DMA (elements per descriptor <= 8192)
FP8 = 14                       # FP8_EXP4: IEEE-style E4M3 on trn1 (max 240; 0x78.. = inf/NaN)
F_ABS = 33                     # abs_1p in exp_and_others


class Ring:
    """Weight chunks in PE consumption order through R SB slots."""

    def __init__(self, base, slot_bytes, nslots, sems, cmax=8, es=4):
        self.base, self.slot_bytes, self.R, self.sems = base, slot_bytes, nslots, sems
        self.cmax, self.es = cmax, es
        self.blk = 128 * es           # bytes of one 128x128 block row per partition
        self.chunks = []           # dicts: w, idx, N, t0, c, k0, kc
        self.by_block = {}

    def plan(self, w, idx, K, N):
        KT, NT = K // 128, N // 128
        BLKb = self.blk
        # a DIRECT2D descriptor moves count0*count1 = kc*128 elements; 16384 of them
        # died on device (sequencer BAD_OPCODE), 8192 work -> kc <= 64
        if KT * BLKb <= self.slot_bytes and KT <= KC_MAX:
            c = max(1, min(NT, self.slot_bytes // (KT * BLKb), self.cmax))
            for t0 in range(0, NT, c):
                self._add(w, idx, N, t0, min(c, NT - t0), 0, KT)
        else:
            kc = min(self.slot_bytes // BLKb, KC_MAX)
            for t in range(NT):
                for k0 in range(0, KT, kc):
                    self._add(w, idx, N, t, 1, k0, min(kc, KT - k0))

    def plan_rows(self, w, idx, K, N, gcols):
        """weights-moving orientation: consumption order = column group g (gcols
        wide), then k; chunk = k-range x the group's columns (fp8 bytes)."""
        KT = K // 128
        for g0 in range(0, N, gcols):
            ncols = min(gcols, N - g0)
            kc = max(1, min(self.slot_bytes // (ncols * self.es), KC_MAX))
            for k0 in range(0, KT, kc):
                ch = dict(w=w, idx=idx, N=N, t0=g0 // 128, c=ncols // 128, k0=k0, kc=min(kc, KT - k0),
                          i=len(self.chunks), rows=True, col0=g0, ncols=ncols)
                ch["slot"] = ch["i"] % self.R
                ch["gen"] = ch["i"] // self.R
                self.chunks.append(ch)
                for k in range(k0, k0 + ch["kc"]):
                    self.by_block[(w, k, g0)] = ch

    def addr_rows(self, ch, k, col):
        return (self.base + ch["slot"] * self.slot_bytes + (k - ch["k0"]) * ch["ncols"] * self.es
                + (col - ch["col0"]) * self.es)

    def _add(self, w, idx, N, t0, c, k0, kc):
        ch = dict(w=w, idx=idx, N=N, t0=t0, c=c, k0=k0, kc=kc, i=len(self.chunks))
        ch["slot"] = ch["i"] % self.R
        ch["gen"] = ch["i"] // self.R
        self.chunks.append(ch)
        for t in range(t0, t0 + c):
            for k in range(k0, k0 + kc):
                self.by_block[(w, k, t)] = ch

    def addr(self, ch, k, t):
        b = self.blk
        return self.base + ch["slot"] * self.slot_bytes + (k - ch["k0"]) * b * ch["c"] + (t - ch["t0"]) * b

    def last_block(self, ch):
        return (ch["k0"] + ch["kc"] - 1, ch["t0"] + ch["c"] - 1)

    def dma(self, ch, wait=None):
        if ch.get("rows"):
            N, es, nc = ch["N"], self.es, ch["ncols"]
            off = (ch["k0"] * 128 * N + ch["col0"]) * es
            d = bytearray(n.dma(self.sems[ch["slot"]], n.hbm(ch["idx"], off), (128 * es * N, es * N, ch["kc"], 128),
                                n.sbuf(self.base + ch["slot"] * self.slot_bytes), (nc * es, n.PART_STRIDE, ch["kc"], 128),
                                nc * es, wait=wait))
            if es == 1:
                d[62], d[63] = FP8, FP8
            return bytes(d)
        N, c, es, b = ch["N"], ch["c"], self.es, self.blk
        off = (ch["k0"] * 128 * N + ch["t0"] * 128) * es
        d = bytearray(n.dma(self.sems[ch["slot"]], n.hbm(ch["idx"], off), (128 * es * N, es * N, ch["kc"], 128),
                            n.sbuf(self.base + ch["slot"] * self.slot_bytes), (b * c, n.PART_STRIDE, ch["kc"], 128),
                            b * c, wait=wait))
        if es == 1:
            d[62], d[63] = FP8, FP8
        return bytes(d)


class Prog(bs.Prog):
    def __init__(self, scratch, ring):
        super().__init__(scratch)
        self.ring = ring
        self.pool_items = bytearray()     # construction-ordered Pool stream (after the input DMAs)
        self.waited = set()

    def pool_rsqrt(self, src, dst, cnt, wait):
        self.pool_items += n.pool_rsqrt(src, dst, cnt, wait=wait, upd=n.SEM_POOL)
        self.c["pool"] += 1
        return self.c["pool"]

    def proj(self, w, KT, NT, mov, dst, first_wait=None, mode=3, fp8=False, kseg=None, segstride=0):
        """dst(t) <- sum_k W[k-tile, t-tile]^T mov(k): one accumulation group per
        t, fp32 two-pass LW/MM, weight blocks from the ring. Returns the PE
        count after the last group. kseg: split each group's k range into
        segments of kseg k-tiles accumulating into dst(t) + seg*segstride (the
        caller sums them) - a single PSUM accumulation group of 128 fp8
        k-tiles failed on device (64 works)."""
        R = self.ring
        for t in range(NT):
            for k in range(KT):
                ch = R.by_block[(w, k, t)]
                if ch["i"] not in self.waited:
                    self.pe_wait(R.sems[ch["slot"]], 16 * (ch["gen"] + 1))
                    self.waited.add(ch["i"])
                lw = R.addr(ch, k, t) + (127 if fp8 else 0x1FC)
                for p in ((0,) if fp8 else (1, 2)):
                    first = k == 0 and p in (0, 1)
                    lastp = p in (0, 2)
                    seg = k // kseg if kseg else 0
                    seg_first = (k % kseg == 0 if kseg else k == 0) and p in (0, 1)
                    seg_last = (k % kseg == kseg - 1 or k == KT - 1) if kseg else k == KT - 1
                    ins = bytearray(n.ldweights(lw, 128, 128, 128, p,
                                                wait=first_wait if (t == 0 and first) else None))
                    if fp8:
                        ins[32], ins[33] = FP8, 0
                    self.pe += ins
                    acc = (1 if seg_first else 0) | (2 if (seg_last and lastp) else 0)
                    end_group = k == KT - 1 and lastp
                    end_chunk = lastp and (k, t) == R.last_block(ch)
                    sig = end_group or end_chunk
                    ins = bytearray(n.matmul(mov(k), M, 128, 128, 0 if fp8 else mode, acc,
                                             dst(t) + seg * segstride, M,
                                             upd=n.SEM_PE if sig else None))
                    if fp8:
                        ins[32], ins[33] = FP8, 0
                    self.pe += ins
                    if sig:
                        self.c["pe"] += 1
                    if end_chunk:           # slot free -> issue the chunk R ahead
                        j = ch["i"] + R.R
                        if j < len(R.chunks):
                            self.pool_items += R.dma(R.chunks[j], wait=(n.SEM_PE, self.c["pe"]))
        return self.c["pe"]


def _proj_rows(self, w, KT, N, gcols, stat, banks, out_tile, rowbuf, first_wait=None):
    """Weights-moving (activation-stationary) fp8 projection: per k-tile the
    activation tile [128 k, M] is loaded ONCE as LDWEIGHTS and each 512-column
    run of the weight rows streams through as the MATMUL moving operand into
    a [M, 512] PSUM bank; groups of len(banks) runs. The row-orientation
    group result is copied to SB (ACT) and PE-transposed back into [128, M]
    tiles out_tile(t) so the rest of the program is unchanged. Instructions per
    projection ~ KT*(1 + N/512) + transposes, instead of 2*KT*N/128."""
    R = self.ring
    for g0 in range(0, N, gcols):
        ncols = min(gcols, N - g0)
        runs = [(c0, min(512, ncols - c0)) for c0 in range(0, ncols, 512)]
        for k in range(KT):
            ch = R.by_block[(w, k, g0)]
            if ch["i"] not in self.waited:
                self.pe_wait(R.sems[ch["slot"]], 16 * (ch["gen"] + 1))
                self.waited.add(ch["i"])
            ins = bytearray(n.ldweights(stat(k) + M - 1, M, 128, M, 0,
                                        wait=first_wait if (g0 == 0 and k == 0) else None))
            ins[32], ins[33] = FP8, 0
            self.pe += ins
            last_k_of_chunk = k == ch["k0"] + ch["kc"] - 1
            for j, (c0, nc) in enumerate(runs):
                acc = (1 if k == 0 else 0) | (2 if k == KT - 1 else 0)
                last = j == len(runs) - 1
                sig = last and (last_k_of_chunk or k == KT - 1)
                ins = bytearray(n.matmul(R.addr_rows(ch, k, g0 + c0), nc, 128, M, 0, acc, banks[j], nc,
                                         upd=n.SEM_PE if sig else None))
                ins[32], ins[33] = FP8, 0
                self.pe += ins
                if sig:
                    self.c["pe"] += 1
            if last_k_of_chunk:
                jn = ch["i"] + R.R
                if jn < len(R.chunks):
                    self.pool_items += R.dma(R.chunks[jn], wait=(n.SEM_PE, self.c["pe"]))
        a = self.act_op(banks[0], rowbuf, ncols, n.F_COPY, nch=M, wait=(n.SEM_PE, self.c["pe"]))
        nt = ncols // 128
        for tt in range(nt):
            self.pe_group([(rowbuf + 512 * tt + 0x1FC, n.IDENT)], (n.SEM_ACT, a) if tt == 0 else None,
                          M, 128, M, out_tile(g0 // 128 + tt), M, 2, True, signal=tt == nt - 1)
    return self.c["pe"]


Prog.proj_rows = _proj_rows


def layout(c: Cfg, slot_bytes, nslots, fp8=False, gdev=False, rows=False, combine=False, tp_cc=False):
    KT, FT, RT, VT, TP, QC = c.KT, c.FT, c.RT, c.VT, c.TP, c.QC
    KVB = c.NKV * c.ST
    top = n.IDENT
    lay = {}
    for name, per_part in (("x", 4 * c.H), ("ring", slot_bytes * nslots), ("kc", KVB * 512),
                           ("vc", KVB * 512), ("ones", 512), ("sel", 512), ("rot", 512),
                           ("mask", 4 * c.ST)):
        top -= _align(per_part)
        lay[name] = top
    s = n.SCRATCH0 + 64
    for name, size in (("sc", 1), ("xT", KT * M), ("sq", KT * M), ("ms", M), ("r1", M),
                       ("xn", KT * M), ("cs", 2 * TP), ("PT", (RT + VT) * M), ("PTr", RT * M),
                       ("t1", RT * M), ("t2", RT * M), ("rq", RT * M), ("KT", c.NKV * c.S),
                       ("e", QC * c.ST), ("rs", QC), ("p", QC * c.ST), ("oc", QC),
                       ("tmp", QC), ("o", QC), ("Po", KT * M), ("h1", KT * M),
                       ("sq2", KT * M), ("ms2", M), ("r2", M), ("hn", KT * M),
                       ("th", FT * M), ("g", FT * M), ("u", FT * M), ("s", FT * M),
                       ("sg", FT * M), ("a", FT * M), ("dn", KT * M), ("y", KT * M),
                       ("yo", c.H), ("kvo", 2 * c.NKV * 128),
                       ("dseg", -(-c.FT // 64) * KT * M)) + ((
                       ("PTs", (RT + VT) * M), ("Pos", KT * M), ("gs", FT * M), ("us", FT * M),
                       ("dns", KT * M), ("absb", max(FT, KT, QC // M) * M), ("absn", max(FT, KT, QC // M) * M)) + tuple(
                       (f"{nm}{qi}", sz) for qi in range(4) for nm, sz in (
                           ("cmax", M), ("gmax", 1), ("cmT", 128), ("qs", 1), ("qi", 1), ("movi", M),
                           ("movs", M), ("bcs", 2 * M))) + (
                       ("xq8", KT * M // 4 + 1), ("o8", QC // 4 + 1), ("hn8", KT * M // 4 + 1),
                       ("a8", FT * M // 4 + 1), ("erow", M), ("cmask", max(FT, KT, c.NQ) * M),
                       ("wsq", (RT + VT) * M), ("wso", KT * M), ("wsg", FT * M), ("wsu", FT * M),
                       ("wsd", KT * M)) if fp8 else ()) + ((("gw1", KT * M), ("gw2", KT * M)) if gdev else ()) + (
                       (("rowbuf", 512 * 6),) if rows else ()) + ((("so", c.H), ("cmb", M)) if combine else ()) + (
                       (("arA", KT * M), ("arB", KT * M)) if tp_cc else ()):
        lay[name] = s
        s += _align(4 * size)
    if s > top:
        raise ValueError(f"SB overflow: scratch to {s:#x}, operands from {top:#x}")
    B = [n.PSUM + n.BANK * i for i in range(n.NBANKS)]
    nkt = -(-KVB * 512 // n.BANK)
    assert 4 * M * KT <= 512 and 4 * M * (RT + VT) <= 1024 and 4 * M * RT <= 1024
    assert 4 * M * FT <= n.BANK and nkt <= 2 and 4 * QC * c.ST <= 512 and 4 * QC <= 512
    lay.update(p_xT=B[0], p_xs=B[0] + 512, p_hs=B[0] + 768, p_op=B[0] + 1024,
               p_qkv=B[1], p_rot=B[1] + 1024, p_KT=B[2],
               p_sc=B[4], p_es=B[4] + 512, p_pv=B[4] + 1024,
               p_pp=B[5], p_dn=B[5] + 1024, p_g=B[6], p_u=B[7], banks=B,
               p_bc=B[0] + 1536, p_cmT=B[1] + 1536, p_dseg=B[6])
    assert 4 * M * KT * -(-c.FT // 64) <= 2 * n.BANK, "down-proj segments exceed banks 6-7"
    return lay


RING_CHOICES = ((32 * 1024, 4), (24 * 1024, 4), (20 * 1024, 4), (16 * 1024, 4), (12 * 1024, 4),
                (8 * 1024, 4))


# Measured crossover (trn1, fp8, 100 back-to-back, rows_sweep):
#   MLP blocks per projection  768 (H2048 I6144): transposed 312 us < rows 340 us
#                             2048 (H2048 I16384): rows 594 us < transposed 749 us
#                             5120 (H4096 I16384): rows 1088 us < transposed 2240 us
#   q/k/v + o in rows on top of MLP rows: +6..12 us at H1024..H4096 (qkv <= 1536 blocks)
ROWS_MIN_BLOCKS = 1536          # MLP projections (gate/up/down)
ROWS_MIN_BLOCKS_ATTN = 4096     # q/k/v and o projections (Devstral L0: rows on all = 2354 us vs MLP-only 2374 us)


def rows_select(c: Cfg, rows, min_blocks=None):
    names = {"wcat": (c.KT, (c.RT + c.VT)), "wo": (c.NQ, c.KT), "wg": (c.KT, c.FT), "wu": (c.KT, c.FT),
             "wd": (c.FT, c.KT)}
    if rows is True:
        return set(names)
    if not rows:
        return set()
    if isinstance(rows, (set, frozenset, list, tuple)):
        return set(rows)
    mb = ROWS_MIN_BLOCKS if min_blocks is None else min_blocks
    sel = {w for w, (kt, nt) in names.items()
           if kt * nt >= (ROWS_MIN_BLOCKS_ATTN if w in ("wcat", "wo") else mb)}
    if "wg" in sel or "wu" in sel:
        sel |= {"wg", "wu"}
    return sel


def build(c: Cfg, slot_bytes=None, nslots=None, cmax=None, fp8=False, dbg=(), gdev=False,
          attn=True, mlp=True, rows="auto", rows_min_blocks=None, combine=False, tp_cc=False, layers=1):
    """gdev: the rms weights g1/g2 are applied on device (inputs gw1/gw2 =
    [128, KT*M] tiles) instead of being folded into the weights - keeps real
    checkpoint fp8 codes untouched.
    attn/mlp: build only the attention half (output y = h1) or only the MLP
    half (input x = h1, output y = h1 + MLP) - for layers whose single program
    would exceed the per-engine instruction budget.
    rows (fp8 only): which projections use the weights-moving orientation
    (Prog.proj_rows): True = all, False = none, "auto" = those with at least
    rows_min_blocks 128x128 weight blocks (ROWS_MIN_BLOCKS, measured
    crossover), or a set of weight names ("wcat", "wo", "wg", "wu", "wd")."""
    ROWS = rows_select(c, rows if fp8 else False, rows_min_blocks)
    # combine: the graph's input row is x = -input0 + P0 + P1 (two extra row
    # inputs, typically host-placement tensors written by the other core's
    # graphs): a two-core all-reduce done by the consumer's own DMAs + PE. The
    # 3 x M rows land on partitions 0..5 of the x region; one transpose-like
    # LW(6 rows) x MM(moving C [6, M] = [-I; I; I]) per k-tile yields the
    # combined x^T directly. The combined row is also an output ("state") so
    # the next graph can subtract it again.
    # tp_cc: tensor parallel with the runtime collectives inside the graph
    # (docs/neuron-collectives.md): the o-proj partial Po^T and the down-proj
    # partial dn^T ([128, KT*M] f32 each) are DMAd SB -> virtual var, all-reduced
    # (sum over ranks {0, 1}, PSEUDO_TRIGGER_COLLECTIVE2), DMAd back, and the
    # residual adds use the sums: one graph = one whole TP layer per core.
    assert not tp_cc or (attn and mlp and fp8 and not combine), "tp_cc: fp8 full layer only"
    # layers = K > 1: K consecutive layers in one program (tp_cc only). Inputs:
    # x, then each layer's inputs 1..NIN-1 in order; outputs: y of the last
    # layer, then each layer's kv row. Layer l+1's x^T is layer l's y^T (SB,
    # no HBM round trip); its small inputs (KV cache, scales, tables) reuse
    # the same SB regions and are DMAd once layer l's y is final; the weight
    # ring runs straight through the layer boundary.
    assert layers == 1 or (tp_cc and not dbg), "layers > 1: tp_cc only"
    rows = bool(ROWS)
    """slot_bytes/nslots default: the first of RING_CHOICES that fits SB
    (h2048 sweep, trn1: 32K x 4 = 913 us vs 40K x 3 = 953 us vs cc 898 us)."""
    if slot_bytes is None:
        for slot_bytes, nslots in RING_CHOICES:
            try:
                layout(c, slot_bytes, nslots, fp8, gdev, rows, combine, tp_cc)
                break
            except ValueError:
                continue
    L = layout(c, slot_bytes, nslots, fp8, gdev, rows, combine, tp_cc)
    cmax = cmax or (32 if fp8 else 8)
    KT, FT, RT, VT, NC, TP, QC, G, ST = c.KT, c.FT, c.RT, c.VT, c.NC, c.TP, c.QC, c.G, c.ST
    H, I, S, POS, NQ, NKV = c.H, c.I, c.S, c.POS, c.NQ, c.NKV
    KSEG = 64 if (FT > 64 and "wd" not in ROWS) else None    # down-proj accumulation segments
    NSEG = -(-FT // 64) if KSEG else 1
    small = ("x", "kc", "const", "vc")
    SD = {nm: n.SEM_DMA0 + i for i, nm in enumerate(small + ("y", "kv"))}
    consts = ["ones", "cs", "rot", "mask", "sel"] + (["erow", "cmask", "wsq", "wso", "wsg", "wsu", "wsd"]
                                                      if fp8 else []) + (["gw1", "gw2"] if gdev else [])
    if combine:
        consts.append("cmb")
        SD["xp0"] = SD["xp1"] = SD["x"]
    for nm in consts:
        SD[nm] = SD["const"]
    CW = 16 * len(consts)                 # cumulative wait value: all constant inputs landed
    GCOLS = 512 * 6                         # rows path: 6 PSUM banks of [M, 512] per group
    ring_sems = [n.SEM_DMA0 + 6 + i for i in range(nslots)]      # after x, kc, const, vc, y, kv
    assert ring_sems[-1] < 24
    # tp_cc: SB -> virtual DMAs on queue CC_OUT, virtual -> SB on CC_IN (the
    # last two of the 16 qPoolDynamic queues), completion sems CC_SEM, +1
    CC_OUT, CC_IN = 22, 23
    assert not tp_cc or ring_sems[-1] < CC_OUT
    NIN_ = (20 if fp8 else 13) + (2 if gdev else 0) + (3 if combine else 0)
    NINT = NIN_ if layers == 1 else 1 + layers * (NIN_ - 1)      # graph inputs
    VV0 = NINT + 1 + layers + 1            # first virtual var id (after inputs and the 1 + layers outputs)
    hx = lambda l_, i: i if (layers == 1 or i == 0) else 1 + l_ * (NIN_ - 1) + (i - 1)   # input table index
    wn = lambda w_, l_: w_ if l_ == 0 else f"{w_}#{l_}"                                  # ring weight key

    def tp_allreduce(src, dst, k, wait):
        """Pool items: SB [128, KT*M] f32 at src -> all-reduce -> SB dst; the
        k-th collective of the graph (virtual vars VV0+2k, +1; sem CC_SEM+k)."""
        rb = 4 * KT * M
        b = n.dma(CC_OUT, n.sbuf(src), (n.PART_STRIDE, 1, 128, 1), cc.vaddr(VV0 + 2 * k), (rb, 1, 128, 1), rb,
                  wait=wait)
        b += cc.allreduce(cc.vaddr(VV0 + 2 * k), cc.vaddr(VV0 + 2 * k + 1), 128 * KT * M, upd=cc.CC_SEM + k,
                          wait=(CC_OUT, 16 * (k + 1)))
        b += n.dma(CC_IN, cc.vaddr(VV0 + 2 * k + 1), (rb, 1, 128, 1), n.sbuf(dst), (n.PART_STRIDE, 1, 128, 1), rb,
                   wait=(cc.CC_SEM + k, 1))
        return b
    ring = Ring(L["ring"], slot_bytes, nslots, ring_sems, cmax, es=1 if fp8 else 4)
    for l in range(layers):
        for w, idx, K, N in (("wcat", 1, H, NC), ("wo", 5, NQ * D, H), ("wg", 6, H, I), ("wu", 7, H, I),
                             ("wd", 8, I, H)):
            if (w in ("wcat", "wo") and attn) or (w in ("wg", "wu", "wd") and mlp):
                if w in ROWS:
                    ring.plan_rows(wn(w, l), hx(l, idx), K, N, GCOLS)
                else:
                    ring.plan(wn(w, l), hx(l, idx), K, N)
    P = Prog(L["sc"], ring)
    ve = P.ve
    ID = n.IDENT
    tile = lambda base, t: base + 4 * M * t
    blk = lambda base, j, st: base + 512 * (j * ST + st)

    qcount = [0]

    def quantize(A, ncols, dst8, ext):
        """fp8 activation quantization: s = max(|A|)/232 (one scale: the pad
        row is zero, so it is the token row's scale), dst8 = fp8(A / s).
        Cross-partition max = DVE free-axis max, PE transpose of the column of
        per-partition maxima, DVE max again. s and 1/s are broadcast to all
        partitions by a ones-matrix matmul. Returns (ACT count of the cast,
        SB address of s broadcast on every partition)."""
        qn = str(qcount[0] % 4)           # 4 quantizations per layer; regions reused per layer
        qcount[0] += 1
        # pad columns carry finite junk (e.g. the uniform attention of a zero
        # query): zero them first (column mask), so the scale is the token's and
        # nothing overflows to the E4M3 inf code
        ve.op(n.tensor_tensor, A, L["cmask"], A, ncols, n.ALU_MUL, ext=ext)
        # |A| = max(A, -A) on DVE (ACT abs_1p returned NaN on device)
        ve.op(n.ts, A, L["absn"], ncols, n.ALU_MUL, -1.0, n.ALU_BYPASS, 0.0)
        ve.op(n.tensor_tensor, A, L["absn"], L["absb"], ncols, n.ALU_MAX)
        ve.op(n.reduce, L["absb"], L["cmax" + qn], ncols, n.ALU_MAX)
        ve.op(n.ts, L["cmax" + qn], L["cmax" + qn] + 4, 1, n.ALU_MUL, 0.0, n.ALU_BYPASS, 0.0)
        c1 = P.pe_group([(L["cmax" + qn] + 4 * M - 4, ID)], (n.SEM_DVE, ve.n), 128, M, 128, L["p_cmT"], 128, 2, True)
        ac = P.act_op(L["p_cmT"], L["cmT" + qn], 128, n.F_COPY, nch=M, wait=(n.SEM_PE, c1))
        ve.op(n.reduce, L["cmT" + qn], L["gmax" + qn], 128, n.ALU_MAX, ext=(n.SEM_ACT, ac))
        ve.op(n.ts, L["gmax" + qn], L["qs" + qn], 1, n.ALU_MUL, 1.0 / 232.0, n.ALU_MAX, 2.0 ** -126)
        ve.op(n.reciprocal, L["qs" + qn], L["qi" + qn], 1)
        P.act_op(L["erow"], L["movi" + qn], M, n.F_COPY, nch=M, wait=(n.SEM_DVE, ve.n), scale_ptr=L["qi" + qn])
        am = P.act_op(L["erow"], L["movs" + qn], M, n.F_COPY, nch=M, scale_ptr=L["qs" + qn])
        P.pe_group([(L["ones"] + 0x1FC, L["movi" + qn])], (n.SEM_ACT, am), M, 128, M, L["p_bc"], M, 3, False,
                   signal=False)
        c2 = P.pe_group([(L["ones"] + 0x1FC, L["movs" + qn])], None, M, 128, M, L["p_bc"] + 4 * M, M, 3, False)
        ab = P.act_op(L["p_bc"], L["bcs" + qn], 2 * M, n.F_COPY, wait=(n.SEM_PE, c2))
        # scale (f32, per-partition scale pointer) then cast (out dtype FP8): the
        # single ACT op doing both wrote zeros on device
        # ACT has the same missing read-after-write interlock as DVE: an ACT op
        # reading (incl. via a scale pointer) what the previous ACT op wrote must
        # wait on SEM_ACT (device: the cast read the stale -A of the abs step)
        a_s = P.act_op(A, L["absn"], ncols, n.F_COPY, scale_ptr=L["bcs" + qn], wait=(n.SEM_ACT, ab))
        castins = bytearray(n.act(L["absn"], dst8, ncols, n.F_COPY, upd=n.SEM_ACT, wait=(n.SEM_ACT, a_s)))
        castins[33] = FP8
        P.act += castins
        P.c["act"] += 1
        return P.c["act"], L["bcs" + qn] + 4 * M

    segs, dys, aends = [0], [], []
    a_end = None
    for l in range(layers):
        # ---------------- rms1 on x^T; K^T blocks
        if l == 0:
            P.pe_wait(n.SEM_IDENT, 16)
        else:                               # previous layer's output copies read PSUM banks; its x^T = y^T
            P.pe_wait(n.SEM_ACT, a_end)
        if combine:
            P.pe_wait(SD["const"], CW)
            for kt in range(KT):
                c_xT = P.pe_group([(L["x"] + 512 * kt + 0x1FC, L["cmb"])], (SD["x"], 48) if kt == 0 else None,
                                  3 * M, 128, M, tile(L["p_xT"], kt), M, 2, True, signal=kt == KT - 1)
        elif l == 0:
            for kt in range(KT):
                c_xT = P.pe_group([(L["x"] + 512 * kt + 0x1FC, ID)], (SD["x"], 16) if kt == 0 else None,
                                  M, 128, M, tile(L["p_xT"], kt), M, 2, True, signal=kt == KT - 1)
        if l == 0:
            a_xT = P.act_op(L["p_xT"], L["xT"], KT * M, n.F_COPY, wait=(n.SEM_PE, c_xT))
        else:
            ve.op(n.ts, L["y"], L["xT"], KT * M, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0)
            a_xT = None
        if attn:
            P.pe_wait(SD["kc"], 16 * (l + 1))
            for b in range(NKV * ST):
                c_KT = P.pe_group([(L["kc"] + 512 * b + 0x1FC, ID)], None, 128, 128, 128,
                                  L["p_KT"] + 512 * b, 128, 2, True, signal=b == NKV * ST - 1)
            a_KT = P.act_op(L["p_KT"], L["KT"], NKV * S, n.F_COPY, wait=(n.SEM_PE, c_KT))
            ve.op(n.tensor_tensor, L["xT"], L["xT"], L["sq"], KT * M, n.ALU_MUL, ext=(n.SEM_ACT, a_xT) if a_xT else None)
            d_sq = ve.n
            P.pe_wait(SD["ones"], CW * (l + 1))
            c_xs = P.pe_group([(L["ones"] + 0x1FC, tile(L["sq"], kt)) for kt in range(KT)],
                              (n.SEM_DVE, d_sq), 128, 128, M, L["p_xs"], M, 3, False)
            a_ms = P.act_op(L["p_xs"], L["ms"], M, n.F_COPY, wait=(n.SEM_PE, c_xs), scale=1.0 / H, bias=c.eps)
            p_r1 = P.pool_rsqrt(L["ms"], L["r1"], M, wait=(n.SEM_ACT, a_ms))
            for kt in range(KT):
                ve.op(n.tensor_tensor, tile(L["xT"], kt), L["r1"], tile(L["xn"], kt), M, n.ALU_MUL,
                      ext=(n.SEM_POOL, p_r1) if kt == 0 else None)
            if gdev:
                ve.op(n.tensor_tensor, L["xn"], L["gw1"], L["xn"], KT * M, n.ALU_MUL)
            d_xn = ve.n

            # ---------------- qkv projection (streamed) + rope
            P.pe_wait(SD["cs"], CW * (l + 1))
            NTq = RT + VT
            if fp8:
                a_q, s_q = quantize(L["xn"], KT * M, L["xq8"], (n.SEM_DVE, d_xn))
                if "wcat" in ROWS:       # group banks B2..B7 (K^T already copied out by ACT)
                    c_qkv = P.proj_rows(wn("wcat", l), KT, NC, GCOLS, lambda k: L["xq8"] + M * k, L["banks"][2:8],
                                        lambda t: tile(L["p_qkv"], t), L["rowbuf"], first_wait=(n.SEM_ACT, a_q))
                else:
                    c_qkv = P.proj(wn("wcat", l), KT, NTq, lambda k: L["xq8"] + M * k, lambda t: tile(L["p_qkv"], t),
                                   first_wait=(n.SEM_ACT, a_q), fp8=True)
                a_PTs = P.act_op(L["p_qkv"], L["PTs"], NTq * M, n.F_COPY, wait=(n.SEM_PE, c_qkv), scale_ptr=s_q)
                ve.op(n.tensor_tensor, L["PTs"], L["wsq"], L["PT"], NTq * M, n.ALU_MUL, ext=(n.SEM_ACT, a_PTs))
                pt_ready = (n.SEM_DVE, ve.n)
            else:
                c_qkv = P.proj(wn("wcat", l), KT, NTq, lambda k: tile(L["xn"], k), lambda t: tile(L["p_qkv"], t),
                               first_wait=(n.SEM_DVE, d_xn))
                a_PT = P.act_op(L["p_qkv"], L["PT"], NTq * M, n.F_COPY, wait=(n.SEM_PE, c_qkv))
                pt_ready = (n.SEM_ACT, a_PT)
            P.pe_wait(SD["rot"], CW * (l + 1))
            for t in range(RT):
                c_rot = P.pe_group([(L["rot"] + 0x1FC, tile(L["PT"], t))], pt_ready if t == 0 else None,
                                   128, 128, M, tile(L["p_rot"], t), M, 3, False, signal=t == RT - 1)
            a_rot = P.act_op(L["p_rot"], L["PTr"], RT * M, n.F_COPY, wait=(n.SEM_PE, c_rot))
            CT, STb = L["cs"], L["cs"] + 4 * TP
            ve.op(n.tensor_tensor, L["PT"], CT, L["t1"], RT * M, n.ALU_MUL, ext=(n.SEM_ACT, a_rot))
            ve.op(n.tensor_tensor, L["PTr"], STb, L["t2"], RT * M, n.ALU_MUL)
            ve.op(n.tensor_tensor, L["t1"], L["t2"], L["rq"], RT * M, n.ALU_ADD)
            d_rope = ve.n
            for j in range(NKV):
                a_kins = P.act_op(tile(L["rq"], NQ + j), L["KT"] + 4 * (j * S + POS), 1, n.F_COPY,
                                  wait=(n.SEM_DVE, d_rope) if j == 0 else None)
            assert a_kins > a_KT

            # ---------------- attention
            GC = G * M
            sc = lambda j, st: 4 * GC * (st * NKV + j)
            P.pe_wait(SD["mask"], CW * (l + 1))
            for j in range(NKV):
                for st in range(ST):
                    c_sc = P.pe_group([(L["KT"] + 4 * (j * S + st * 128) + 0x1FC, tile(L["rq"], j * G))],
                                      (n.SEM_ACT, a_kins) if (j == 0 and st == 0) else None, 128, 128, GC,
                                      L["p_sc"] + sc(j, st), GC, 3, False, signal=(j == NKV - 1 and st == ST - 1))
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
            P.pe_wait(SD["vc"], 16 * (l + 1))
            P.pe_wait(SD["sel"], CW * (l + 1))
            for j in range(NKV):
                c_pv = P.pe_group([(blk(L["vc"], j, st) + 0x1FC, L["p"] + sc(j, st)) for st in range(ST)],
                                  (n.SEM_DVE, d_p) if j == 0 else None, 128, 128, GC,
                                  L["p_pv"] + 4 * GC * j, GC, 3, False, signal=j == NKV - 1)
            for j in range(NKV):
                c_pp = P.pe_group([(L["sel"] + 0x1FC, L["p"] + sc(j, POS // 128))], None, 128, 128, GC,
                                  L["p_pp"] + 4 * GC * j, GC, 3, False, signal=j == NKV - 1)
            P.act_op(L["p_pv"], L["oc"], QC, n.F_COPY, wait=(n.SEM_PE, c_pv))
            for j in range(NKV):
                a_tmp = P.act_op(L["p_pp"] + 4 * GC * j, L["tmp"] + 4 * GC * j, GC, n.F_COPY,
                                 wait=(n.SEM_PE, c_pp) if j == 0 else None, scale_ptr=tile(L["PT"], RT + j))
            ve.op(n.tensor_tensor, L["oc"], L["tmp"], L["o"], QC, n.ALU_ADD, ext=(n.SEM_ACT, a_tmp))
            d_o = ve.n

            # ---------------- o-proj (streamed) + residual, rms2
            if fp8:
                a_q, s_o = quantize(L["o"], QC, L["o8"], (n.SEM_DVE, d_o))
                if "wo" in ROWS:         # group banks B2..B7 (scores/PV/p_pp read out by now)
                    c_op = P.proj_rows(wn("wo", l), NQ, H, GCOLS, lambda h: L["o8"] + M * h, L["banks"][2:8],
                                       lambda t: tile(L["p_op"], t), L["rowbuf"], first_wait=(n.SEM_ACT, a_q))
                else:
                    c_op = P.proj(wn("wo", l), NQ, KT, lambda h: L["o8"] + M * h, lambda t: tile(L["p_op"], t),
                                  first_wait=(n.SEM_ACT, a_q), fp8=True)
                a_Pos = P.act_op(L["p_op"], L["Pos"], KT * M, n.F_COPY, wait=(n.SEM_PE, c_op), scale_ptr=s_o)
                ve.op(n.tensor_tensor, L["Pos"], L["wso"], L["Po"], KT * M, n.ALU_MUL, ext=(n.SEM_ACT, a_Pos))
                if tp_cc:
                    P.pool_items += tp_allreduce(L["Po"], L["arA"], 2 * l, (n.SEM_DVE, ve.n))
                    ve.op(n.tensor_tensor, L["arA"], L["xT"], L["h1"], KT * M, n.ALU_ADD, ext=(CC_IN, 16 * (2 * l + 1)))
                else:
                    ve.op(n.tensor_tensor, L["Po"], L["xT"], L["h1"], KT * M, n.ALU_ADD)
            else:
                c_op = P.proj(wn("wo", l), NQ, KT, lambda h: tile(L["o"], h), lambda t: tile(L["p_op"], t),
                              first_wait=(n.SEM_DVE, d_o))
                a_Po = P.act_op(L["p_op"], L["Po"], KT * M, n.F_COPY, wait=(n.SEM_PE, c_op))
                ve.op(n.tensor_tensor, L["Po"], L["xT"], L["h1"], KT * M, n.ALU_ADD, ext=(n.SEM_ACT, a_Po))
        else:                           # MLP-only graph: the input is h1
            ve.op(n.ts, L["xT"], L["h1"], KT * M, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, ext=(n.SEM_ACT, a_xT) if a_xT else None)
        ve.op(n.tensor_tensor, L["h1"], L["h1"], L["sq2"], KT * M, n.ALU_MUL)
        d_sq2 = ve.n
        c_hs = P.pe_group([(L["ones"] + 0x1FC, tile(L["sq2"], kt)) for kt in range(KT)],
                          (n.SEM_DVE, d_sq2), 128, 128, M, L["p_hs"], M, 3, False)
        a_ms2 = P.act_op(L["p_hs"], L["ms2"], M, n.F_COPY, wait=(n.SEM_PE, c_hs), scale=1.0 / H, bias=c.eps)
        p_r2 = P.pool_rsqrt(L["ms2"], L["r2"], M, wait=(n.SEM_ACT, a_ms2))
        for kt in range(KT):
            ve.op(n.tensor_tensor, tile(L["h1"], kt), L["r2"], tile(L["hn"], kt), M, n.ALU_MUL,
                  ext=(n.SEM_POOL, p_r2) if kt == 0 else None)
        if gdev:
            ve.op(n.tensor_tensor, L["hn"], L["gw2"], L["hn"], KT * M, n.ALU_MUL)
        d_hn = ve.n

        if mlp:
            # ---------------- MLP (streamed)
            if fp8:
                a_q, s_h = quantize(L["hn"], KT * M, L["hn8"], (n.SEM_DVE, d_hn))
                if "wg" in ROWS:
                    RB = L["banks"][:6]
                    P.proj_rows(wn("wg", l), KT, I, GCOLS, lambda k: L["hn8"] + M * k, RB, lambda f: tile(L["p_g"], f),
                                L["rowbuf"], first_wait=(n.SEM_ACT, a_q))
                    c_gu = P.proj_rows(wn("wu", l), KT, I, GCOLS, lambda k: L["hn8"] + M * k, RB,
                                       lambda f: tile(L["p_u"], f), L["rowbuf"])
                else:
                    P.proj(wn("wg", l), KT, FT, lambda k: L["hn8"] + M * k, lambda f: tile(L["p_g"], f),
                           first_wait=(n.SEM_ACT, a_q), fp8=True)
                    c_gu = P.proj(wn("wu", l), KT, FT, lambda k: L["hn8"] + M * k, lambda f: tile(L["p_u"], f), fp8=True)
                P.act_op(L["p_g"], L["gs"], FT * M, n.F_COPY, wait=(n.SEM_PE, c_gu), scale_ptr=s_h)
                a_us = P.act_op(L["p_u"], L["us"], FT * M, n.F_COPY, scale_ptr=s_h)
                ve.op(n.tensor_tensor, L["gs"], L["wsg"], L["g"], FT * M, n.ALU_MUL, ext=(n.SEM_ACT, a_us))
                ve.op(n.tensor_tensor, L["us"], L["wsu"], L["u"], FT * M, n.ALU_MUL)
                a_u = P.act_op(L["g"], L["th"], FT * M, n.F_TANH, wait=(n.SEM_DVE, ve.n), scale=0.5)
            else:
                P.proj(wn("wg", l), KT, FT, lambda k: tile(L["hn"], k), lambda f: tile(L["p_g"], f), first_wait=(n.SEM_DVE, d_hn))
                c_gu = P.proj(wn("wu", l), KT, FT, lambda k: tile(L["hn"], k), lambda f: tile(L["p_u"], f))
                P.act_op(L["p_g"], L["th"], FT * M, n.F_TANH, wait=(n.SEM_PE, c_gu), scale=0.5)
                P.act_op(L["p_g"], L["g"], FT * M, n.F_COPY)
                a_u = P.act_op(L["p_u"], L["u"], FT * M, n.F_COPY)
            ve.op(n.ts, L["th"], L["s"], FT * M, n.ALU_ADD, 1.0, n.ALU_MUL, 0.5, ext=(n.SEM_ACT, a_u))
            ve.op(n.tensor_tensor, L["s"], L["g"], L["sg"], FT * M, n.ALU_MUL)
            ve.op(n.tensor_tensor, L["sg"], L["u"], L["a"], FT * M, n.ALU_MUL)
            d_a = ve.n
            if fp8:
                a_q, s_a = quantize(L["a"], FT * M, L["a8"], (n.SEM_DVE, d_a))
                if "wd" in ROWS:
                    c_dn = P.proj_rows(wn("wd", l), FT, H, GCOLS, lambda f: L["a8"] + M * f, L["banks"][:6],
                                       lambda t: tile(L["p_dseg"], t), L["rowbuf"], first_wait=(n.SEM_ACT, a_q))
                else:
                    c_dn = P.proj(wn("wd", l), FT, KT, lambda f: L["a8"] + M * f, lambda t: tile(L["p_dseg"], t),
                                  first_wait=(n.SEM_ACT, a_q), fp8=True, kseg=KSEG, segstride=4 * M * KT)
                a_dns = P.act_op(L["p_dseg"], L["dseg"], NSEG * KT * M, n.F_COPY, wait=(n.SEM_PE, c_dn),
                                 scale_ptr=s_a)
                for sg_ in range(1, NSEG):
                    ve.op(n.tensor_tensor, L["dseg"], L["dseg"] + sg_ * 4 * M * KT, L["dseg"], KT * M,
                          n.ALU_ADD, ext=(n.SEM_ACT, a_dns) if sg_ == 1 else None)
                ve.op(n.tensor_tensor, L["dseg"], L["wsd"], L["dn"], KT * M, n.ALU_MUL,
                      ext=(n.SEM_ACT, a_dns) if NSEG == 1 else None)
                if tp_cc:
                    P.pool_items += tp_allreduce(L["dn"], L["arB"], 2 * l + 1, (n.SEM_DVE, ve.n))
                    ve.op(n.tensor_tensor, L["arB"], L["h1"], L["y"], KT * M, n.ALU_ADD, ext=(CC_IN, 16 * (2 * l + 2)))
                else:
                    ve.op(n.tensor_tensor, L["dn"], L["h1"], L["y"], KT * M, n.ALU_ADD)
            else:
                c_dn = P.proj(wn("wd", l), FT, KT, lambda f: tile(L["a"], f), lambda t: tile(L["p_dseg"], t),
                              first_wait=(n.SEM_DVE, d_a), kseg=KSEG, segstride=4 * M * KT)
                a_dn = P.act_op(L["p_dseg"], L["dseg"], NSEG * KT * M, n.F_COPY, wait=(n.SEM_PE, c_dn))
                for sg_ in range(1, NSEG):
                    ve.op(n.tensor_tensor, L["dseg"], L["dseg"] + sg_ * 4 * M * KT, L["dseg"], KT * M,
                          n.ALU_ADD, ext=(n.SEM_ACT, a_dn) if sg_ == 1 else None)
                ve.op(n.tensor_tensor, L["dseg"], L["h1"], L["y"], KT * M, n.ALU_ADD,
                      ext=(n.SEM_ACT, a_dn) if NSEG == 1 else None)
        else:                           # attention-only graph: the output is h1
            ve.op(n.ts, L["h1"], L["y"], KT * M, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0)
        d_y = ve.n

        # ---------------- output rows in waves of 4 transposes per PSUM bank
        outs = [(tile(L["y"], t), L["yo"] + 512 * t) for t in range(KT)] if l == layers - 1 else []
        nY = len(outs)
        if attn:
            outs += [(tile(L["rq"], NQ + j), L["kvo"] + 512 * j) for j in range(NKV)]
            outs += [(tile(L["PT"], RT + j), L["kvo"] + 512 * (NKV + j)) for j in range(NKV)]
        groups_ = [outs[:nY], outs[nY:]]
        if combine:
            groups_.append([(tile(L["xT"], t), L["so"] + 512 * t) for t in range(KT)])
        waves = [g_[i:i + 4] for g_ in groups_ if g_ for i in range(0, len(g_), 4)]
        B = L["banks"]
        if l > 0:                           # the previous layer's kv row DMA has left kvo
            P.pe_wait(SD["kv"], 16 * l)
        last_read = {}                      # bank -> ACT count of the copy that read it
        for w, wave in enumerate(waves):
            bank = B[w % len(B)]
            if bank in last_read:
                P.pe_wait(n.SEM_ACT, last_read[bank])
            for i, (src, _) in enumerate(wave):
                cw = P.pe_group([(src + 4 * M - 4, ID)], (n.SEM_DVE, d_y) if (w == 0 and i == 0) else None,
                                128, M, 128, bank + 512 * i, 128, 2, True, signal=i == len(wave) - 1)
            # the wave's destinations are contiguous [M, 128*len] slices of yo / kvo
            a_end = P.act_op(bank, wave[0][1], 128 * len(wave), n.F_COPY, nch=M, wait=(n.SEM_PE, cw))
            last_read[bank] = a_end
            assert all(wave[i][1] == wave[0][1] + 512 * i for i in range(len(wave))), "wave crosses yo/kvo"

        segs.append(len(P.pool_items))
        dys.append(d_y)
        aends.append(a_end)

    # ---------------- Pool stream
    def din(name, idx, rows, rowbytes, dst, part_rows=True, wait=None):
        if part_rows:
            return n.dma(SD[name], n.hbm(idx), (rowbytes, 1, rows, 1), n.sbuf(dst),
                         (n.PART_STRIDE, 1, rows, 1), rowbytes, wait=wait)
        return n.dma(SD[name], n.hbm(idx), (128 * rowbytes, rowbytes, rows // 128, 128),
                     n.sbuf(dst), (rowbytes, n.PART_STRIDE, rows // 128, 128), rowbytes, wait=wait)

    NIN = NIN_
    pool = bytearray(n.PROLOGUE)
    pool += din("x", 0, M, 4 * H, L["x"])
    if combine:
        pool += n.dma(SD["x"], n.hbm(NIN - 3), (4 * H, 1, M, 1), n.sbuf(L["x"] + M * n.PART_STRIDE),
                      (n.PART_STRIDE, 1, M, 1), 4 * H)
        pool += n.dma(SD["x"], n.hbm(NIN - 2), (4 * H, 1, M, 1), n.sbuf(L["x"] + 2 * M * n.PART_STRIDE),
                      (n.PART_STRIDE, 1, M, 1), 4 * H)
        pool += din("cmb", NIN - 1, 3 * M, 4 * M, L["cmb"])
    kvdma = lambda l_: n.dma(SD["kv"], n.sbuf(L["kvo"]), (n.PART_STRIDE, 1, M, 1), n.hbm(NINT + 1 + l_),
                             (4 * 256 * NKV, 1, M, 1), 4 * 256 * NKV, wait=(n.SEM_ACT, aends[l_]))
    for l in range(layers):
        # layer l's small inputs overwrite layer l-1's: wait until its y is final
        gate = [(n.SEM_DVE, dys[l - 1]) if l else None]

        def dl(name, i, rows, rowbytes, dst, part_rows=True):
            w_, gate[0] = gate[0], None
            return din(name, hx(l, i), rows, rowbytes, dst, part_rows, wait=w_)
        pool += dl("kc", 3, NKV * S, 512, L["kc"], False)
        pool += dl("ones", 9, 128, 512, L["ones"])
        pool += dl("cs", 2, 128, 8 * TP, L["cs"])
        pool += dl("rot", 11, 128, 512, L["rot"])
        pool += dl("mask", 12, 128, 4 * ST, L["mask"])
        pool += dl("sel", 10, 128, 512, L["sel"])
        if fp8:
            pool += dl("erow", 18, M, 4 * M, L["erow"])
            pool += dl("cmask", 19, 128, 4 * max(FT, KT, NQ) * M, L["cmask"])
            for i, (nm, nt) in enumerate((("wsq", RT + VT), ("wso", KT), ("wsg", FT), ("wsu", FT), ("wsd", KT))):
                pool += dl(nm, 13 + i, 128, 4 * nt * M, L[nm])
        if gdev:
            pool += dl("gw1", NIN - 2 - 3 * combine, 128, 4 * KT * M, L["gw1"])
            pool += dl("gw2", NIN - 1 - 3 * combine, 128, 4 * KT * M, L["gw2"])
        pool += dl("vc", 4, NKV * S, 512, L["vc"], False)
        if l == 0:
            for ch in ring.chunks[:ring.R]:
                pool += ring.dma(ch)
        pool += P.pool_items[segs[l]:segs[l + 1]]
        if l < layers - 1:
            pool += kvdma(l)
    pool += P.pool_items[segs[layers]:]
    pool += n.dma(SD["y"], n.sbuf(L["yo"]), (n.PART_STRIDE, 1, M, 1), n.hbm(NINT), (4 * H, 1, M, 1),
                  4 * H, wait=(n.SEM_ACT, a_end))
    pool += kvdma(layers - 1)
    if combine:
        pool += n.dma(SD["kv"], n.sbuf(L["so"]), (n.PART_STRIDE, 1, M, 1), n.hbm(NIN + 2), (4 * H, 1, M, 1),
                      4 * H, wait=(n.SEM_ACT, a_end))
    off = 0
    total = sum(nf for _, nf in dbg)
    for name, nf in dbg:            # debug: SB regions (all 128 partitions) -> output2 [128, total] f32
        pool += n.dma(SD["kv"], n.sbuf(L[name]), (n.PART_STRIDE, 1, 128, 1), n.hbm(NIN + 2 + combine, 4 * off),
                      (4 * total, 1, 128, 1), 4 * nf, wait=(n.SEM_ACT, a_end))
        off += nf
    pool += n.slot(164, wait=(SD["y"], 16))[:32] + bytes(32)
    pool += n.slot(164, wait=(SD["kv"], 16 * (layers + len(dbg) + combine)))[:32] + bytes(32)
    sp_dma = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": n.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}],
        "id": 0, "queue": "qSPSpillReload0", "semaphore": n.SEM_IDENT}
    streams = {"PE0.bin": bytes(P.pe), "Activation0.bin": bytes(P.act), "DVE0.bin": bytes(ve.buf),
               "Pool0.bin": bytes(pool), "SP0.bin": bytes(P.sp)}
    return streams, sp_dma, ring


def in_shapes(c: Cfg, fp8=False, gdev=False, combine=False, layers=1):
    if layers > 1:
        sh = in_shapes(c, fp8, gdev, combine)
        return sh[:1] + sh[1:] * layers
    sh = bs.in_shapes(c)
    g = ([(128, c.KT * M)] * 2 if gdev else []) + ([(M, c.H), (M, c.H), (3 * M, M)] if combine else [])
    if not fp8:
        return sh + g
    for i in (1, 5, 6, 7, 8):                  # fp8 weights: bytes, declared as f32 [K, N/4]
        K, N = sh[i]
        sh[i] = (K, N // 4)
    return sh + [(128, (c.RT + c.VT) * M), (128, c.KT * M), (128, c.FT * M), (128, c.FT * M),
                 (128, c.KT * M), (M, M), (128, max(c.FT, c.KT, c.NQ) * M)] + g


def emit(outdir, c: Cfg, name="blockstream", fp8=False, dbg=(), gdev=False, **kw):
    # kw may carry attn / mlp / rows / ring settings
    streams, sp_dma, _ = build(c, fp8=fp8, dbg=dbg, gdev=gdev, **kw)
    assert max(len(v) for v in streams.values()) // 64 <= 65536, "engine stream > 65536 instructions"
    combine = kw.get("combine", False)
    nl = kw.get("layers", 1)
    outs = [(M, c.H)] + [(M, 2 * c.NKV * 128)] * nl + ([(M, c.H)] if combine else []) + \
        ([(128, sum(nf for _, nf in dbg))] if dbg else [])
    ccd = None
    if kw.get("tp_cc"):
        assert not dbg
        nb = 4 * 128 * c.KT * M
        ccd = {"vvars": [(f"{name}_cc{i}", (i % 4) * ((nb + 4095) // 4096 * 4096), nb) for i in range(4 * nl)],
               "groups": [[0, 1]]}
    return qr.container(outdir, streams, sp_dma, in_shapes(c, fp8, gdev, combine, nl), outs, name, act_set="exp",
                        cc=ccd)


# ------------------------------------------------------------------ fp8 host side
FP8_MAX = 240.0         # trn1 PE E4M3 = IEEE-style: codes >= 0x78 are inf/NaN
ACT_DIV = 232.0         # activation scale = max|a| / 232


def quant_cols(W):
    """W [K, N] f32 -> (codes uint8 [K, N], ws f32 [N]) with |W/ws| <= 240."""
    from hip_frontend import encode_e4m3
    ws = (np.abs(W).max(axis=0) / FP8_MAX).astype(np.float32)
    ws[ws == 0] = 1.0
    return encode_e4m3((W / ws).astype(np.float32)).astype(np.uint8), ws


def ws_tiles(ws):
    """per-column scales -> [128, NT*M]: [p, t*M + m] = ws[t*128 + p]."""
    NT = ws.shape[0] // 128
    return np.ascontiguousarray(np.repeat(ws.reshape(NT, 128).T, M, axis=1), np.float32)


def pack_inputs_fp8(c: Cfg, m):
    """block_synth.pack_inputs, then every projection weight -> E4M3 codes +
    per-column scale. Returns (inputs list, dict of codes/scales for references)."""
    f = bs.pack_inputs(c, m)
    q = {}
    for key, i in (("wcat", 1), ("wo", 5), ("wg", 6), ("wu", 7), ("wd", 8)):
        codes, ws = quant_cols(f[i])
        q[key] = (codes, ws)
        f[i] = np.frombuffer(np.ascontiguousarray(codes).tobytes(), np.float32).reshape(codes.shape[0], -1)
    erow = np.zeros((M, M), np.float32); erow[0] = 1.0
    cm = np.zeros((128, max(c.FT, c.KT, c.NQ) * M), np.float32)
    cm[:, 0::M] = 1.0
    f += [ws_tiles(q["wcat"][1]), ws_tiles(q["wo"][1]), ws_tiles(q["wg"][1]), ws_tiles(q["wu"][1]),
          ws_tiles(q["wd"][1]), erow, cm]
    return f, q


def emulate_fp8(c: Cfg, m, q):
    """numpy model of exactly the device fp8 scheme (f32 activations, E4M3
    codes, one scale per activation, per-column weight scales)."""
    from hip_frontend import decode_e4m3, encode_e4m3
    import rope_synth
    f64 = np.float64

    def qmm(v, key):
        v32 = np.asarray(v, np.float32)
        sc = np.float32(max(np.abs(v32).max() / np.float32(ACT_DIV), np.float32(2.0 ** -126)))
        codes = encode_e4m3(v32 * (np.float32(1.0) / sc))
        W8, ws = q[key]
        return (decode_e4m3(codes).astype(f64) @ decode_e4m3(W8).astype(f64)) * f64(sc) * ws.astype(f64)
    x = np.asarray(m["x0"], f64)[None]
    xn = bs.rms_ref(x, c.eps)
    P = qmm(xn, "wcat")
    NQ, NKV, G = c.NQ, c.NKV, c.G
    qh = rope_synth.rope_ref(P[:, :NQ * D], [c.POS], c.theta).reshape(NQ, D)
    kh = rope_synth.rope_ref(P[:, NQ * D:(NQ + NKV) * D], [c.POS], c.theta).reshape(NKV, D)
    vh = P[:, (NQ + NKV) * D:].reshape(NKV, D)
    a = np.zeros((NQ, D))
    for h in range(NQ):
        j = h // G
        K = np.concatenate([m["Kc"][j], kh[j:j + 1]], 0)
        V = np.concatenate([m["Vc"][j], vh[j:j + 1]], 0)
        sc = K @ qh[h]                      # 1/sqrt(D) folded into Wq
        p = np.exp(sc - sc.max())
        a[h] = (p / p.sum()) @ V
    h1 = x + qmm(a.reshape(1, -1), "wo")
    hn = bs.rms_ref(h1, c.eps)
    g, u = qmm(hn, "wg"), qmm(hn, "wu")
    y = h1 + qmm(g / (1 + np.exp(-g)) * u, "wd")
    return {"y": y[0], "k": kh, "v": vh}


def dve_streams_for_check():
    return [("block_stream large", build(Cfg(**bs.LARGE))[0]["DVE0.bin"]),
            ("block_stream large fp8", build(Cfg(**bs.LARGE), fp8=True)[0]["DVE0.bin"])]


if __name__ == "__main__":
    for cfg in (bs.SMALL, bs.LARGE, dict(H=2048, NQ=16, NKV=8, S=128, I=6144, POS=127),
                dict(H=5120, NQ=32, NKV=8, S=128, I=32768, POS=127)):
        s, _, r = build(Cfg(**cfg))
        print(cfg, {k: len(v) for k, v in s.items()}, "chunks", len(r.chunks))


def assemble(c: Cfg, x0, Kc, Vc, W, g1, g2, fp8=False, gdev=True):
    """Input list for build(c, fp8, gdev=True) from explicit operands.
    W: {"q","k","v","o","g","u","d"} -> f32 [K, N] (f32 path) or (codes uint8
    [K, N] with |value| <= 240, ws f32 [N]) (fp8 path). Kc/Vc [NKV, POS, D].
    g1/g2 applied on device; 1/sqrt(D) goes into the q column scale (fp8) or
    the q columns (f32), both exact."""
    import rope_synth
    f32 = lambda a: np.ascontiguousarray(a, np.float32)
    inv = 1.0 / np.sqrt(D)
    x = np.zeros((M, c.H), np.float32); x[0] = x0
    KC = np.zeros((c.NKV, c.S, D), np.float32); KC[:, :c.POS] = Kc
    VC = np.zeros((c.NKV, c.S, D), np.float32); VC[:, :c.POS] = Vc
    sel = np.zeros((128, 128), np.float32); sel[c.POS % 128] = 1.0
    srow = np.arange(c.S).reshape(c.ST, 128).T
    mask = np.where(srow <= c.POS, 0.0, -30000.0)
    CS = qr.pack_tables([c.POS], c.theta, M, c.RT)
    R = rope_synth.fold_rot_weights(np.eye(D))
    if fp8:
        cat = lambda *ks: np.concatenate([W[k][0] for k in ks], 1)
        wsq = np.concatenate([W["q"][1] * inv, W["k"][1], W["v"][1]]).astype(np.float32)
        b8 = lambda a: np.frombuffer(np.ascontiguousarray(a, np.uint8).tobytes(), np.float32).reshape(a.shape[0], -1)
        for k in W:
            assert int(np.max(W[k][0] & 0x7F)) < 0x78, f"{k}: E4M3 codes >= 0x78 (inf/NaN on trn1)"
        wts = [b8(cat("q", "k", "v")), b8(W["o"][0]), b8(W["g"][0]), b8(W["u"][0]), b8(W["d"][0])]
    else:
        wts = [f32(np.concatenate([W["q"] * inv, W["k"], W["v"]], 1)), f32(W["o"]), f32(W["g"]),
               f32(W["u"]), f32(W["d"])]
    ins = [x, wts[0], f32(CS), KC.reshape(-1, D), VC.reshape(-1, D), wts[1], wts[2], wts[3], wts[4],
           np.ones((128, 128), np.float32), sel, f32(R), f32(mask)]
    if fp8:
        erow = np.zeros((M, M), np.float32); erow[0] = 1.0
        cm = np.zeros((128, max(c.FT, c.KT, c.NQ) * M), np.float32); cm[:, 0::M] = 1.0
        ins += [ws_tiles(wsq), ws_tiles(W["o"][1]), ws_tiles(W["g"][1]), ws_tiles(W["u"][1]),
                ws_tiles(W["d"][1]), erow, cm]
    if gdev:
        ins += [ws_tiles(np.asarray(g1, np.float32)), ws_tiles(np.asarray(g2, np.float32))]
    return ins
