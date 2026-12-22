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
KV8_WAIT_FIRST = True
KV8_QUEUES = 3             # DMA queues per chunk slot (K / V / scales); with 3 slots: 2 (K+SK / V+SV)
KV8_SLOTS = 3              # chunk slots (prefetch depth)      # every chunk load of a layer waits for that layer's cache appends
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


RG_DMA_DEFAULT = "p1"


class Cfg(bs.Cfg):
    """kv8: fp8 KV cache in HBM (K^T [M][NKV][D][S], V [M][S][NKV*D], per (token,
    head) scales SK [M][NKV][S], SV [M][S][NKV]), attention streamed in chunks of
    CH keys with an online softmax; the new token's k/v are quantised on device
    and written into the cache tensors at POS (in place)."""

    def __init__(self, M, kv8=False, CH=512, **kw):
        super().__init__(**kw)
        self.M = M
        self.TP = qr.tpad(M, self.RT)
        self.kv8, self.CH = kv8, CH
        # pmask (kv8 only): one more input per layer, a per-row key mask [M, S] f32 (0 = valid, +PMASK_BIG = masked) added to
        # the scaled scores of every chunk. With POS = S - 1 the new token is always appended at the last slot (always
        # valid); keys [n_past, S - 2] are masked, so a row's real length is data, not part of the NEFF.
        self.pmask = False
        # dapp (kv8 + pmask): the new token's k / v / scales are written at the row's REAL slot n_past on device
        # (DMA destination = table + a Pool register loaded from one more shared input, `aoff` [1, 4 * M] u32 byte
        # offsets K | V | SK | SV per row); the mask is then valid for keys 0..n_past (no slot S - 1 special case).
        self.dapp = False
        # dapp_guard: device-side protection of the append destination (the DMA itself has no bound check):
        #   None     the host is the only guard (tools/loop_box.py check_append_offsets)
        #   "clamp"  two Pool register ALU ops per DMA (max with the row's first byte, min with its last valid offset):
        #            a wrong offset can only hit the row's own cache, never another row or memory outside the tensor
        #   "check"  the runtime's DGE bound check (byte 39 = 0x80 | bound register, op218 extension = the end of the
        #            row's region): an offset beyond it fails the execution (out-of-bound notification) instead of writing
        self.dapp_guard = "clamp"         # default: measured cost <= 0.2 ms / step (inside the run-to-run noise), fuzzed on device
        # dapp_batch: at most this many rows' append DMAs (4 per row) are outstanding on the append queue; after every
        # dapp_batch rows the Pool waits for them (0 = never). M <= 8 graphs are unchanged. Device finding 2026-12-21:
        # B = 16 with all 64 register-addressed DMAs of a layer issued back to back never completes (watchdog)
        self.dapp_batch = 8
        # kvopt: streamed-attention schedule switches (same arithmetic, same operands; docs/neuron-loop.md section 19.5)
        #   'ord'  per chunk the PE runs scores(i+1), p^T(i), PV(i) and the DVE runs [l, o rescale, pm](i), then
        #          [y, mask, max](i+1), then o += (i): the DVE no longer idles behind the PV matmuls
        #   'mp'   the key mask is broadcast into PSUM by the PE (ones x mask row) and added from there (one SB operand)
        #   'ra'   the running-output rescale o *= alpha on the ACT (in place, scale_ptr) instead of the DVE
        self.kvopt = set()
        # attn (kv8): 'row' = one row at a time (16 head partitions per chunk); 'rowgroup' = up to 8 rows x 16 heads on the
        # 128 partitions per group-chunk (docs/neuron-loop.md section 20): triangular group scores, V-stationary PV into
        # o^T, one set of DVE / ACT ops per 8 rows. Same arithmetic per row as 'row' (kvopt does not apply).
        self.attn = "row"
        self.ring = None          # (slot bytes, slots) of the weight ring; None = the largest of block_stream.RING_CHOICES that fits
        # rg_dma: how the K^T / V blocks of a group-chunk are loaded: 'p1' (default) one DMA with the partition as the outer
        # loop (per partition: the rows' 2 KB blocks; 214 GB/s). Experiments of docs/neuron-loop.md 20.4: 'p2' two such DMAs
        # (partitions 0-63 / 64-127, two queues: no gain, and tools/stream_check.py reports it - no partition dimension),
        # 'r1' / 'r2' the row as the outer loop (one DMA / two row halves: 120 GB/s), 'pr' one DMA per row
        self.rg_dma = RG_DMA_DEFAULT
        # head (separate graph, M rows): final rms norm (gain in input 3) + fp8 lm_head shard [H, NV] weights-moving
        # + per-column scale + on-device argmax of the shard (value, 1-based index) per row; dbglog: also the logits
        self.head, self.NV, self.dbglog = False, 65536, False
        # hcand (head graph): one more output [M, 3 * NG] = per 3072-column group of the shard its max logit, the 1-based
        # shard index of that maximum and the group's SECOND largest logit. The host rescoring (tools/loop_head.py
        # HeadCand) takes the group winners within a margin of the best as candidates and decides with exact f32 logits
        # of those few lm_head rows; the second value tells it when a group may hide another candidate
        # (docs/neuron-loop.md section 20). 3 more DVE ops per group; output 0 is unchanged.
        self.hcand = False
        # hw16 (head graph, evaluation only): the lm_head shard as bf16 [H, NV] (2 B per weight: 671 MB per core through
        # the ring) with the bf16 normed state as the stationary operand (implies gin16 'lm'); the column-scale input is
        # all ones. Twice the weight stream of the fp8 head.
        self.hw16 = False
        self.NSLOT = KV8_SLOTS
        self.alias = False        # all-reduce results in place (arA = Po, arB = dn), h1 / y in the residual tile xT
        self.b16 = set()          # bf16 transients: 'gu' (MLP g/u/th tiles), 'rms' (xn/hn), 'o' (attention output tiles)
        self.ar16 = False         # bf16 all-reduce payload (cast after the column scale, widened in the residual add)
        # gin16: GEMM inputs that go to the PE as bf16 tiles instead of per-row fp8 codes (weights stay fp8, moving):
        # 'q' (xn -> q/k/v), 'o' (attention output -> o-proj), 'h' (hn -> gate/up), 'd' (silu(g)*u -> down-proj), and in
        # the head graph 'lm' (normed hidden state -> lm_head). No quantise chain (absmax, scale, cast) for that site and
        # no fp8 activation error (docs/neuron-loop.md 14.3: the largest error source). Implies the matching b16 tiles.
        self.gin16 = set()
        assert CH % 128 == 0


PMASK_BIG = 1.0e9
RG_ROWS = 8                  # rows per group of the row-group attention (RG_ROWS x NQ = 128 partitions)
DYN_REG0 = 60                # Pool registers 60..63 carry the K / V / SK / SV append offsets (loaded per DMA)


def reg_load(reg, sb_addr, wait=None):
    """Pool op206: Pool register <- the u32 at SB address sb_addr (partition 0). Copied from the neuronx-cc
    dynamic_update_slice oracle, device-verified by tools/dynappend_probe.py."""
    b = bytearray(64)
    gs._head(b, 206, wait)
    b[12], b[13], b[14], b[15] = 8, 0, 1, 1
    struct.pack_into("<I", b, 20, sb_addr)
    struct.pack_into("<II", b, 24, 1, 1)
    struct.pack_into("<I", b, 32, reg)
    return bytes(b)


def dyn_dma(sem, src, src_dims, tbl, reg, dst_dims, elem, wait=None, bound=None):
    """PSEUDO_DMA_DIRECT2D whose DESTINATION is table `tbl` + the byte offset in Pool register `reg` (marker 0x28):
    the append position is data. bound = (bound register, size): the runtime's bound check - byte 39 = 0x80 | a register
    that RECEIVES the largest valid offset (it must not be `reg`: the probe that named the offset register itself got
    every write at the last valid position), and a PSEUDO_EXTENSION (op218, 64 B) whose u32 @16 is the size the write
    must stay below; a larger offset fails the execution with an out-of-bound notification. The runtime refuses to
    load the NEFF if the write span alone exceeds the size (device probes 2026-12-21, tools/dynappend_probe.py)."""
    b = bytearray(gs.dma(sem, src, src_dims, gs.hbm(0), dst_dims, elem, wait=wait))
    struct.pack_into("<Q", b, 40, (0x28 << 56) | (tbl << 32) | reg)
    b[62], b[63] = 3, 3
    if bound is None:
        return bytes(b)
    breg, size = bound
    assert breg != reg
    b[39] = 0x80 | breg
    e = bytearray(64)
    e[0] = 218
    struct.pack_into("<I", e, 16, size)
    return bytes(b) + bytes(e)


def reg_alu(op, src, dst, imm, wait=None):
    """Pool op168: register dst = register src (op) imm. Device-verified ALU codes: 6 = mul (the neuronx-cc oracle),
    4 = add, 8 = max, 9 = min (tools/dynappend_probe.py REG_EXTRA probes, 2026-12-21)."""
    b = bytearray(64)
    gs._head(b, 168, wait)
    b[12], b[13], b[14], b[15] = op, 8, 1, 0
    struct.pack_into("<III", b, 16, src, dst, imm)
    return bytes(b)


def append_bounds(c):
    """per append array (K, V, SK, SV): (bytes of one row's region in the cache tensor, span of one append write)."""
    NKV, S, CHL = c.NKV, c.S, min(c.CH, c.S)
    return ((128 * NKV * S, (128 - 1) * NKV * CHL + (NKV - 1) * CHL + 1), (S * 512, NKV * 128),
            (NKV * S * 4, (NKV - 1) * S * 4 + 4), (S * NKV * 4, NKV * 4))


def nin(c):
    return NIN + (1 if c.kv8 else 0) + (1 if c.kv8 and c.pmask else 0) + (1 if c.kv8 and c.dapp else 0)


def layout(c: Cfg, slot_bytes, nslots):
    M, KT, FT, RT, VT, NQ, NKV, ST = c.M, c.KT, c.FT, c.RT, c.VT, c.NQ, c.NKV, c.ST
    NTq = RT + VT
    KVB = NKV * ST
    top = n.IDENT
    lay = {}
    if c.kv8:
        CH = min(c.CH, c.S)          # slots hold one HBM cache block (CHL in build)
        NTC = CH // 128
        ops = [("x", 4 * c.H), ("ring", slot_bytes * nslots)]
        if c.attn == "rowgroup":      # one group slot (K^T or V blocks of up to RG_ROWS rows; the other two alias the x /
            ops += [("kvg", min(M, RG_ROWS) * max(NKV * CH, 512 * NTC))]      # yo staging rows); SK / SV: two parity buffers
            for s_ in range(2):
                ops += [(f"sks{s_}", 4 * CH), (f"svs{s_}", 4 * NKV * NTC * RG_ROWS)]
        for s_ in range(0 if c.attn == "rowgroup" else c.NSLOT):
            ops += [(f"ks{s_}", NKV * CH), (f"vs{s_}", 512 * NTC), (f"sks{s_}", 4 * CH), (f"svs{s_}", 16 * NTC)]
        ops += [("ones", 512), ("sel", 512), ("rot", 512)]
    else:
        ops = [("x", 4 * c.H), ("ring", slot_bytes * nslots), ("kc0", KVB * 512), ("kc1", KVB * 512),
               ("vc0", KVB * 512), ("vc1", KVB * 512), ("ones", 512), ("sel", 512), ("rot", 512), ("mask", 4 * ST)]
    if c.head:
        ops = [o for o in ops if o[0] in ("x", "ring", "ones")]
    for name, per_part in ops:
        top -= _align(per_part)
        lay[name] = top
    NTX = max(FT, KT, NQ, NTq)
    s = n.SCRATCH0 + 64
    ex = []
    if c.kv8:
        NTC = c.CH // 128
        ex = [("pb0", c.CH // 2), ("pb1", c.CH // 2), ("pm0", NTC * 32), ("pm1", NTC * 32), ("svm0", NTC * 64), ("svm1", NTC * 64),
              ("o0", 128), ("o1", 128), ("on", 128), ("mc0", 1), ("mc1", 1), ("mc2", 1), ("nb0", 1), ("nb1", 1),
              ("al0", 1), ("al1", 1), ("lc0", 1), ("lc1", 1), ("l0", 1), ("l1", 1), ("rl", 1), ("qm", 32 * M), ("kvabs", 256), ("amax", 2), ("ksc", 2), ("kinv", 2), ("nsk", 1), ("k8r", 32),
              ("v8r", 32)]
        if c.attn == "rowgroup":
            # (abt0 behind pm1: tools/ve_raw_check.py sizes every DVE destination as f32, the bf16 pm tiles then seem to
            # reach 256 B further - into a tile no DVE op reads)
            ex = [("pb0", c.CH // 2), ("pb1", c.CH // 2), ("pm0", c.CH // 2), ("pm1", c.CH // 2), ("abt0", 128), ("abt1", 128),
                  ("rlb", 128), ("o0", 128), ("o1", 128), ("on", 128), ("mc0", 1), ("mc1", 1), ("mc2", 1), ("mc3", 1),
                  ("nb0", 1), ("nb1", 1), ("al0", 1), ("al1", 1), ("lc0", 1), ("lc1", 1), ("l0", 1), ("l1", 1), ("rl", 1),
                  ("qm", 32 * M), ("kvabs", 256), ("amax", 2), ("ksc", 2), ("kinv", 2), ("nsk", 1), ("k8r", 32), ("v8r", 32)]
        if c.pmask:
            ex += [(f"mk{s_}", c.CH) for s_ in range(2 if c.attn == "rowgroup" else c.NSLOT)]
    # fp8 quantise scratch: only for the GEMM input sites that still quantise (rowgroup layout; the per-row layout keeps
    # the full regions: its streams are pinned by the golden hashes). At M = 32 this is 42 KB with all four sites bf16.
    QS_ = {"q": KT, "o": NQ, "h": KT, "d": FT}
    if c.attn == "rowgroup" and not c.head:
        NTA = max([0] + [v for k, v in QS_.items() if k not in c.gin16])
        q8 = lambda site, nt: 0 if site in c.gin16 else nt * M // 4 + 1
    else:
        NTA = NTX
        q8 = lambda site, nt: nt * M // 4 + 1
    HEAD_KEEP = {"sc", "xT", "sq", "ms", "r1", "xn", "cm", "cmT", "gmax", "qi", "dq", "bcs", "qs0", "qs1", "qs2", "qs3",
                 "xq8", "gw1", "rowbuf", "absn"}
    HG_ = 512 * 6
    NG_ = -(-c.NV // HG_)
    HEAD_X = [("hws0", HG_), ("hws1", HG_), ("hio", HG_), ("hy", HG_), ("hd", HG_), ("hm", NG_), ("hi", NG_), ("hb", NG_),
              ("hc", NG_), ("hr", 4), ("hz", 1)] if c.head else []
    if c.head and c.hcand:
        HEAD_X += [("hd2", HG_), ("hm2", NG_)]
    slist = (("sc", 1), ("xT", KT * M), ("sq", 0 if c.alias else KT * M), ("xs", M), ("ms", M), ("r1", M),
                       ("xn", KT * M // (2 if "rms" in c.b16 else 1)), ("hn", KT * M // (2 if "rms" in c.b16 else 1)), ("cs", 2 * c.TP), ("PT", NTq * M), ("PTr", 0 if c.alias else RT * M), ("t1", 0 if c.alias else RT * M),
                       ("t2", 0 if c.alias else RT * M), ("rq", RT * M), ("KT", 1 if c.kv8 else NKV * c.S), ("qb", NQ),
                       ("e", 1 if c.kv8 else NQ * ST), ("rs", NQ), ("p", 1 if c.kv8 else NQ * ST), ("oc", NQ), ("tmp", NQ), ("ob", NQ), ("o", NQ * M // (2 if "o" in c.b16 else 1)), ("Po", KT * M),
                       ("arA", 0 if c.alias else KT * M), ("h1", 0 if c.alias else KT * M), ("g", FT * M // (2 if "gu" in c.b16 else 1)), ("u", FT * M // (2 if "gu" in c.b16 else 1)), ("th", FT * M // (2 if "gu" in c.b16 else 1)),
                       ("dn", KT * M), ("arB", 0 if c.alias else KT * M), ("y", 0 if c.alias else KT * M), ("yo", c.H), ("kvo", 1 if c.kv8 else 2 * NKV * 128),
                       ("absn", NTA * M), ("cm", M), ("cmT", 128), ("gmax", 1), ("qi", 1), ("aoff", 4 * M if c.dapp else 0),
                       ("dq", M), ("bcs", M), ("qs0", 1), ("qs1", 1), ("qs2", 1), ("qs3", 1),
                       ("xq8", q8("q", KT)), ("o8", q8("o", NQ)), ("hn8", q8("h", KT)),
                       ("a8", q8("d", FT)), ("wsq", NTq), ("wso", KT), ("wsg", FT), ("wsu", FT), ("wsd", KT),
                       ("gw1", KT), ("gw2", KT), ("rowbuf", max(512 * 6, sum(_align(4 * z) for _, z in ex) // 4)), ("ib", (64 if c.attn == "rowgroup" else 8) if c.kv8 else 0),
                       ("arS", KT * M // 2 if c.ar16 else 0))
    if c.head:
        slist = [(nm_, (KT * M if nm_ == "absn" else z_) if nm_ in HEAD_KEEP else 0) for nm_, z_ in slist] + HEAD_X
    for name, size in slist:
        lay[name] = s
        s += _align(4 * size)
    if c.alias:
        lay["arA"], lay["arB"], lay["h1"], lay["y"] = lay["Po"], lay["dn"], lay["xT"], lay["xT"]
        # rope temporaries: PTr / t2 in the projection row buffer (free between the qkv projection and the attention),
        # t1 = rq; the rms square scratch in the row buffer too
        lay["PTr"] = lay["t2"] = lay["sq"] = lay["rowbuf"]
        lay["t1"] = lay["rq"]
    # kv8 attention scratch aliases the projection row buffer (free between the qkv and o projections;
    # nothing in it lives across layers - the bf16 identity "ib" does, so it is outside)
    e_ = lay["rowbuf"]
    for name, size in ex:
        lay[name] = e_
        e_ += _align(4 * size)
    assert e_ <= lay["rowbuf"] + 4 * max(512 * 6, sum(_align(4 * z) for _, z in ex) // 4), "kv8 scratch does not fit the row buffer"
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
    assert 2 <= M <= 32
    assert set(c.gin16) <= {"q", "o", "h", "d", "lm"}, c.gin16
    if not c.head:
        c.b16 = set(c.b16) | ({"rms"} if c.gin16 & {"q", "h"} else set()) | ({"o"} if "o" in c.gin16 else set()) | (
            {"gu"} if "d" in c.gin16 else set())
    assert c.kv8 or NKV * ST * 512 <= n.BANK
    NIN_ = nin(c)
    if c.kv8 and slot_bytes is None:      # 3 chunk slots if they fit next to the smallest ring, else 2
        try:
            layout(c, *bst.RING_CHOICES[-1])
        except ValueError:
            c.NSLOT = 2
    if slot_bytes is None and c.ring:
        slot_bytes, nslots = c.ring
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
    consts = ["ones", "cs", "rot"] + ([] if c.kv8 else ["mask"]) + ["sel", "wsq", "wso", "wsg", "wsu", "wsd", "gw1",
                                                                     "gw2"] + (["aoff"] if c.dapp else [])
    for nm in consts:
        SD[nm] = SD["const"]
    if c.head:
        consts = ["ones", "gw1", "hio", "hb"]
    CW = 16 * len(consts)
    ring_sems = [n.SEM_DMA0 + 6 + i for i in range(nslots)]
    # one semaphore per KV slot: a DMA's completion arrives as 16 separate +1s,
    # so a wait for ">= 16k" is only safe if no other DMA on that semaphore is in
    # flight (two rows' cache DMAs on one semaphore let row 0 read a half-loaded
    # cache)
    SKV = {("kc", 0): SD["kc"], ("vc", 0): SD["vc"], ("kc", 1): n.SEM_DMA0 + 6 + nslots,
           ("vc", 1): n.SEM_DMA0 + 7 + nslots}
    assert SKV[("vc", 1)] < CC_OUT
    NINT = 1 + layers * (NIN_ - 1)
    NKVO = 0 if c.kv8 else layers                         # kv outputs (the kv8 graph appends in place)
    VV0 = NINT + 1 + NKVO + (1 if dbg else 0) + 1     # after inputs and outputs (y, kv x layers, dbg)
    hx = lambda l_, i: i if i == 0 else 1 + l_ * (NIN_ - 1) + (i - 1)
    wn = lambda w_, l_: f"{w_}#{l_}"
    GCOLS = 512 * 6
    ring = bst.Ring(L["ring"], slot_bytes, nslots, ring_sems, 32, es=2 if (c.head and c.hw16) else 1)
    for l in range(0 if c.head else layers):
        for w, idx, K_, N_ in (("wcat", 1, H, NC), ("wo", 5, NQ * D, H), ("wg", 6, H, I), ("wu", 7, H, I),
                               ("wd", 8, I, H)):
            ring.plan_rows(wn(w, l), hx(l, idx), K_, N_, GCOLS)
    if c.head:
        ring.plan_rows("lm", 1, H, c.NV, GCOLS)
    P = bst.Prog(L["sc"], ring)
    ve = P.ve
    bk = Banks(P)
    ID = n.IDENT
    tile = lambda base, t: base + 4 * M * t
    B16 = c.b16
    BF = 6

    def pdt(ins, i32=None, i33=None, i12=None, i13=None):
        b_ = bytearray(ins)
        if i32 is not None:
            b_[32] = i32
        if i33 is not None:
            b_[33] = i33
        if i12 is not None:
            b_[12] = i12
        if i13 is not None:
            b_[13] = i13
        return bytes(b_)
    blk = lambda base, j, st: base + 512 * (j * ST + st)

    def to_tiles(src_row, nt, dst, bank, first_wait=None, odt=gs.FP32):
        """row-layout [M, 128 * nt] (SB, 512 B per 128 columns) -> [128, nt*M]
        tiles at dst, transposing in waves through PSUM bank `bank`. odt = bf16: the tiles are bf16 (2 * M B each)."""
        Mp = M + (M & 1)       # odd M: the PE writes the transposed tiles at an even stride / count (device finding 2026-12-22,
        per = n.BANK // (4 * Mp)   # docs/neuron-loop.md 20.6): odd-count fp32 transposes at 4 mod 8 PSUM bytes lose columns
        es = 2 if odt == BF else 4
        a = None
        for w0 in range(0, nt, per):
            w1 = min(nt, w0 + per)
            bk.claim(bank)
            for tt in range(w0, w1):
                cpe = P.pe_group([(src_row + 512 * tt + 0x1FC, ID)], first_wait if tt == 0 else None,
                                 M, 128, Mp, B[bank] + 4 * Mp * (tt - w0), Mp, 2, True, signal=tt == w1 - 1)
            ins = bytearray(n.act(B[bank], dst + es * M * w0, (w1 - w0) * M, n.F_COPY, wait=(n.SEM_PE, cpe),
                                  upd=n.SEM_ACT))
            if Mp != M:        # compact [w1 - w0, Mp] -> [w1 - w0, M]
                pat(ins, 16, B[bank], (1, Mp, 1), (M, w1 - w0, 1))
                pat(ins, 48, dst + es * M * w0, (1, M, 1), (M, w1 - w0, 1))
            if odt == BF:
                ins[33] = BF
            P.act += ins
            P.c["act"] += 1
            a = P.c["act"]
            bk.read(bank, n.SEM_ACT, a)
        return a

    def proj(w, KTp, N, stat, banks6, dst, stage, first_wait, qs, odt=gs.FP32, row_cb=None, sdt=FP8, wdt=FP8):
        """weights-moving fp8 projection: dst [128, (N/128)*M] tiles = (A W) with
        the per-row act scale applied (ws column scales applied by the caller).
        sdt = bf16: the stationary activation tiles are bf16 (stat(k) = address of bf16 tile k), qs = None (no
        activation scale)."""
        ses = 2 if sdt == BF else 1
        R = ring
        a = None
        rb_prev = [None]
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
                ins = bytearray(n.ldweights(stat(k) + ses * (M - 1), M, 128, M, 0,
                                            wait=first_wait if (g0 == 0 and k == 0) else None))
                ins[32], ins[33] = sdt, 0
                P.pe += ins
                last_k_of_chunk = k == ch["k0"] + ch["kc"] - 1
                for j, (c0, nc) in enumerate(runs):
                    acc = (1 if k == 0 else 0) | (2 if k == KTp - 1 else 0)
                    sig = j == len(runs) - 1 and (last_k_of_chunk or k == KTp - 1)
                    ins = bytearray(n.matmul(R.addr_rows(ch, k, g0 + c0), nc, 128, M, 0, acc, B[banks6[j]], nc,
                                             upd=n.SEM_PE if sig else None))
                    ins[32], ins[33] = wdt, 0
                    P.pe += ins
                    if sig:
                        P.c["pe"] += 1
                if last_k_of_chunk:
                    jn = ch["i"] + R.R
                    if jn < len(R.chunks):
                        P.pool_items += R.dma(R.chunks[jn], wait=(n.SEM_PE, P.c["pe"]))
            # row layout -> SB with the per-row dequant scale (partition = row)
            if row_cb is not None and rb_prev[0] is not None:     # the previous group's consumers have read rowbuf
                P.act_op(L["hz"], L["hz"], 1, n.F_COPY, nch=1, wait=(n.SEM_DVE, rb_prev[0]))
            ar = P.act_op(B[banks6[0]], L["rowbuf"], ncols, n.F_COPY, nch=M, wait=(n.SEM_PE, P.c["pe"]),
                          **({} if qs is None else {"scale_ptr": qs}))
            for j in range(len(runs)):
                bk.read(banks6[j], n.SEM_ACT, ar)
            if row_cb is not None:
                rb_prev[0] = row_cb(g0, ncols, ar)
                continue
            a = to_tiles(L["rowbuf"], ncols // 128, dst + (2 if odt == BF else 4) * M * (g0 // 128), stage,
                         first_wait=(n.SEM_ACT, ar), odt=odt)
        return a

    qcount = [0]

    def quantize(A, NT, dst8, ext, bank, adt=gs.FP32):
        """per-row fp8 quantization of A [128, NT*M] -> dst8 (bytes); returns
        (ACT count of the cast, SB address of the per-row scales s_m on
        partitions 0..M-1)."""
        qs = L[f"qs{qcount[0] % 4}"]
        qcount[0] += 1
        k = NT * M
        bf_ = adt == BF
        if bf_:
            ve.op(lambda wait=None, upd=None: pdt(n.ts(A, L["absn"], k, n.ALU_MUL, -1.0, n.ALU_BYPASS, 0.0, wait=wait,
                                                       upd=upd), i32=BF), ext=ext)
            ve.op(lambda wait=None, upd=None: pdt(n.tensor_tensor(A, L["absn"], L["absn"], k, n.ALU_MAX, wait=wait,
                                                                  upd=upd), i12=0xA6))
        else:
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
        ve.op(lambda wait=None, upd=None: pdt(tt3(A, flat(k), L["bcs"], rep_m(M, NT), L["absn"], flat(k), n.ALU_MUL,
                                                  wait, upd), i12=0xA6 if bf_ else None), ext=(n.SEM_ACT, a3))
        cast = bytearray(n.act(L["absn"], dst8, k, n.F_COPY, upd=n.SEM_ACT, wait=(n.SEM_DVE, ve.n)))
        cast[33] = FP8
        P.act += cast
        P.c["act"] += 1
        return P.c["act"], qs

    def colscale(dst, ws, NT, ext, dt=gs.FP32):
        ve.op(lambda wait=None, upd=None: pdt(tt3(dst, flat(NT * M), ws, rep_t(M, NT), dst, flat(NT * M), n.ALU_MUL,
                                                  wait, upd), i12=0xA6 if dt == BF else None,
                                              i13=BF if dt == BF else None), ext=ext)

    def rms(src, dst, gw, NT, bank, ext, odt=gs.FP32):
        ve.op(n.tensor_tensor, src, src, L["sq"], NT * M, n.ALU_MUL, ext=ext)
        bk.claim(bank)
        cx = P.pe_group([(L["ones"] + 0x1FC, tile(L["sq"], kt)) for kt in range(NT)], (n.SEM_DVE, ve.n),
                        128, 128, M, B[bank], M, 3, False)
        am = P.act_op(B[bank], L["ms"], M, n.F_COPY, wait=(n.SEM_PE, cx), scale=1.0 / H, bias=c.eps)
        bk.read(bank, n.SEM_ACT, am)
        pr = P.pool_rsqrt(L["ms"], L["r1"], M, wait=(n.SEM_ACT, am))
        ve.op(lambda wait=None, upd=None: pdt(tt3(src, flat(NT * M), L["r1"], rep_m(M, NT), dst, flat(NT * M),
                                                  n.ALU_MUL, wait, upd), i13=BF if odt == BF else None),
              ext=(n.SEM_POOL, pr))
        ve.op(lambda wait=None, upd=None: pdt(tt3(dst, flat(NT * M), gw, rep_t(M, NT), dst, flat(NT * M), n.ALU_MUL,
                                                  wait, upd), i12=0xA6 if odt == BF else None,
                                              i13=BF if odt == BF else None))
        return ve.n

    def tp_allreduce(src, dst, k, wait):
        rb = (2 if c.ar16 else 4) * KT * M
        b_ = n.dma(CC_OUT, n.sbuf(src), (n.PART_STRIDE, 1, 128, 1), cc.vaddr(VV0 + 2 * k), (rb, 1, 128, 1), rb,
                   wait=wait)
        b_ += cc.allreduce(cc.vaddr(VV0 + 2 * k), cc.vaddr(VV0 + 2 * k + 1), 128 * KT * M, upd=cc.CC_SEM + k,
                           dtype=cc.DT_BF16 if c.ar16 else cc.DT_F32,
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

    # ================= fp8 KV attention (c.kv8) =================
    BF16 = 6
    NW8 = 4 * M if c.dapp else NKV + 3    # cache-write DMAs per layer (K x NKV, V, SK, SV; dapp: 4 per row), all on SD["kv"]
    CH, NTC = c.CH, c.CH // 128
    NG = NKV * NQ
    CHL = min(CH, S)                      # HBM cache block (keys): K^T [M][S/CHL][128 d][NKV][CHL],
    NTL = CHL // 128                      # V [M][S/CHL][128 p][NTL][NKV*128], SV [M][S/CHL][128 p][NTL][NKV]
    assert S % CHL == 0 and (POS + 1) % CHL == 0, "kv8 chunks must be whole cache blocks (POS = S - 1)"
    BLK = lambda b_, t_: b_ * (S // CHL) + t_ // CHL          # block index of key t_ of row b_
    # three DMA queues (semaphores) per chunk slot - K, V, SK+SV - since one queue moves ~17 GB/s of 512 B
    # descriptors; consumers always wait for each semaphore's full count
    NSL = c.NSLOT
    if NSL == 3:
        QS = [(SD["kc"], SD["vc"], SD["kc"]), (SKV[("kc", 1)], SKV[("vc", 1)], SKV[("kc", 1)]), (20, 21, 20)]
    elif KV8_QUEUES == 3:
        QS = [(SD["kc"], SD["vc"], 20), (SKV[("kc", 1)], SKV[("vc", 1)], 21)]
    else:
        QS = [(SD["kc"],) * 3, (SKV[("kc", 1)],) * 3]
    assert len(QS) == NSL
    assert 21 < CC_OUT
    k8 = {"cnt": {q: 0 for qq in QS for q in qq}, "pv": {}, "gi": 0}
    bc1 = lambda k_: ((0, 1, 1), (k_, 1, 1))      # one value per partition, broadcast along the free axis

    def lwx(start, ncols, rows, dt, elem, wait=None):
        b_ = bytearray(n.ldweights(start + elem * (ncols - 1), ncols, rows, ncols, 0, wait=wait))
        b_[32], b_[33] = dt, 0
        P.pe += b_

    def mmx(src, nmov, rows, cols, acc, dst, dt, sig=False):
        b_ = bytearray(n.matmul(src, nmov, rows, cols, 0, acc, dst, nmov, upd=n.SEM_PE if sig else None))
        b_[32], b_[33] = dt, 0
        P.pe += b_
        if sig:
            P.c["pe"] += 1
        return P.c["pe"]

    def actx(src, dst, k_, func, nch=128, in_b=0xAA, out_dt=gs.FP32, wait=None, **kw):
        b_ = bytearray(n.act(src, dst, k_, func, nch=nch, wait=wait, upd=n.SEM_ACT, **kw))
        b_[32], b_[33] = in_b, out_dt
        P.act += b_
        P.c["act"] += 1
        return P.c["act"]

    def ttx(src0, p0, src1, p1, dst, pd, alu, nch=128, in_dt=0xAA, out_dt=gs.FP32):
        def f(wait=None, upd=None):
            b_ = bytearray(tt3(src0, p0, src1, p1, dst, pd, alu, wait, upd))
            b_[12], b_[13], b_[15] = in_dt, out_dt, nch
            return bytes(b_)
        return f

    def redx(src, dst, k_, alu, nch, in_dt=gs.FP32):
        def f(wait=None, upd=None):
            b_ = bytearray(n.reduce(src, dst, k_, alu, nch=nch, wait=wait, upd=upd))
            b_[32] = in_dt
            return bytes(b_)
        return f

    def attn8_rg(l, Kix, Vix, SKix, SVix, Mix):
        """Row-group streamed attention (docs/neuron-loop.md section 20): groups of up to RG_ROWS rows, partition =
        bl * NQ + h (bl = row inside the group). Unit = group-chunk (gc): block t0 of every row of the group.
        PE order: scores(0); then per gc i: p^T(i) + alpha row(i), scores(i + 1), PV(i). The K^T (V) blocks of ALL rows of
        a gc are one unit = one DMA (Cfg.rg_dma) into one of 3 group slots (x / yo staging regions, idle during the
        attention, + kvg); SK / SV / mask of a gc are 3 DMAs into two parity buffers on the semaphore of the x input.
        Same arithmetic per row as the per-row path: hidden states bitwise equal on device (B = 8 / 16)."""
        PSd = n.PART_STRIDE
        GQ = [(SD["kc"], SD["vc"]), (SKV[("kc", 1)], SKV[("vc", 1)]), (20, 21)]      # 2 DMA queues per group slot
        SL = [L["x"], L["yo"], L["kvg"]]
        SMQ = SD["x"]
        k8.setdefault("smc", 16)
        nk, ntc = CHL, NTL
        RB = max(NKV * CHL, 512 * NTL)          # bytes of one row's K^T (or V) block per partition
        assert RG_ROWS * RB <= 4 * c.H
        T_ = POS + 1
        gcs = []
        for g0 in range(0, M, RG_ROWS):
            for t0 in range(0, T_, nk):
                gcs.append(dict(g0=g0, nb=min(RG_ROWS, M - g0), t0=t0, first=t0 == 0, last=t0 + nk >= T_,
                                gp=(g0 // RG_ROWS) % 2, p=len(gcs) % 2, m=len(gcs) % 4))
        NGC = len(gcs)
        units = [("K", 0)]                      # consumption order of the PE
        for i in range(NGC):
            units += ([("K", i + 1)] if i + 1 < NGC else []) + [("V", i)]
        uix = {u: x for x, u in enumerate(units)}
        udone, uld = {}, {}

        def vd(builder, wait):
            ve._emit(builder(wait=wait, upd=n.SEM_DVE))
            return ve.n

        def uload(x, wait=None):
            kind, i = units[x]
            gc = gcs[i]
            g0, nb, s_ = gc["g0"], gc["nb"], x % 3
            if x >= 3:
                wait = (n.SEM_PE, udone[x - 3])
            tbl, per = (Kix, 128 * NKV * CHL) if kind == "K" else (Vix, 128 * NTL * 512)
            eb = per // 128
            rst = (S // CHL) * per                  # HBM stride between two rows' blocks
            uld[x] = []
            if c.rg_dma in ("p1", "p2"):            # partition = the OUTER loop: each of the 16 parts of a DMA covers its own
                parts = ((0, 128),) if c.rg_dma == "p1" else ((0, 64), (64, 128))       # partitions (as the weight ring)
                dm = [n.dma(GQ[s_][hi], n.hbm(tbl, BLK(g0, gc["t0"]) * per + eb * p0), (rst, eb, nb, p1 - p0),
                            n.sbuf(SL[s_] + PSd * p0), (RB, PSd, nb, p1 - p0), eb) for hi, (p0, p1) in enumerate(parts)]
            elif c.rg_dma == "pr":                  # one DMA per row (2 KB per partition), alternating between the 2 queues
                dm = [n.dma(GQ[s_][r % 2], n.hbm(tbl, BLK(g0 + r, gc["t0"]) * per), (eb, 0, 128, 1),
                            n.sbuf(SL[s_] + RB * r), (PSd, 0, 128, 1), eb) for r in range(nb)]
            else:                                   # rows outer ('r1' one DMA, 'r2' two row halves)
                h0 = (nb + 1) // 2 if (c.rg_dma == "r2" and nb >= 2) else nb
                dm = [n.dma(GQ[s_][hi], n.hbm(tbl, BLK(g0 + r0, gc["t0"]) * per), (eb, rst, 128, r1 - r0),
                            n.sbuf(SL[s_] + RB * r0), (PSd, RB, 128, r1 - r0), eb)
                      for hi, (r0, r1) in enumerate(((0, h0), (h0, nb))) if r1 > r0]
            for hi, d_ in enumerate(dm):
                q = GQ[s_][hi % 2]
                if hi == 0 and wait is not None:
                    d_ = bytearray(d_)
                    gs._head(d_, 212, wait)
                    d_[13], d_[14] = q, 16
                    d_ = bytes(d_)
                P.pool_items += d_
                k8["cnt"][q] += 16
            uld[x] = [(q, k8["cnt"][q]) for q in GQ[s_][:min(2, len(dm))]]

        def smalls(i, wait=None):
            gc = gcs[i]
            g0, nb, t0, p_ = gc["g0"], gc["nb"], gc["t0"], gc["p"]
            rowsv = (S // CHL) * 128 * NTL * NKV * 4
            it = [n.dma(SMQ, n.hbm(SKix, (g0 * NKV * S + t0) * 4), (0, S * 4, G, NKV * nb), n.sbuf(L[f"sks{p_}"]),
                        (PSd, G * PSd, G, NKV * nb), 4 * nk, wait=wait),
                  n.dma(SMQ, n.hbm(SVix, BLK(g0, t0) * 128 * NTL * NKV * 4), (rowsv, NTL * NKV * 4, nb, 128),
                        n.sbuf(L[f"svs{p_}"]), (NTL * NKV * 4, PSd, nb, 128), NTL * NKV * 4)]
            if c.pmask:       # row b's key mask on row b's NQ partitions
                it.append(n.dma(SMQ, n.hbm(Mix, (g0 * S + t0) * 4), (0, S * 4, NQ, nb), n.sbuf(L[f"mk{p_}"]),
                                (PSd, NQ * PSd, NQ, nb), 4 * nk))
            for x_ in it:
                k8["smc"] += 16
                P.pool_items += x_
            gc["sm"] = (SMQ, k8["smc"])

        # q of every row masked per kv head (bf16), as the per-row path: qm[b][j][h]
        sh_qm = (NQ, NKV, M)
        ve.op(ttx(tile(L["rq"], 0), ((M, 0, 1), sh_qm), L["sel"], ((1, NQ, 0), sh_qm), L["qm"], ((1, NQ, NG), sh_qm),
                  n.ALU_MUL, out_dt=BF16), ext=(SD["sel"], CW * (l + 1)))
        d_qm = ve.n
        # first loads, all behind this layer's cache appends (KV8_WAIT_FIRST)
        uload(0, wait=(SD["kv"], 16 * NW8 * (l + 1)))
        for x in range(1, min(3, len(units))):
            uload(x)
        for i in range(min(2, NGC)):
            smalls(i)
        for i in range(min(2, NGC)):          # both are in flight together: their consumers wait for the common count
            gcs[i]["sm"] = (SMQ, k8["smc"])

        def S_(i):
            """group scores -> PSUM [NQ * nb, nk]: rows descending, triangular (the last NQ columns of row bl's stationary
            are qm[b][j], the first NQ * bl are other rows' q: their output is overwritten by those rows' start matmul)"""
            gc = gcs[i]
            sb, x = 2 + gc["p"], uix[("K", i)]
            bk.claim(sb)
            for w_ in uld[x]:
                P.pe_wait(*w_)
            if i == 0:
                P.pe_wait(*gc["sm"])
                P.pe_wait(n.SEM_DVE, d_qm)
            for bl in reversed(range(gc["nb"])):
                ncol, b = NQ * (bl + 1), gc["g0"] + bl
                for j in range(NKV):
                    lwx(L["qm"] + 2 * (NG * b + NQ * (j + 1)) - 2 * ncol, ncol, 128, BF16, 2)
                    cS = mmx(SL[x % 3] + RB * bl + CHL * j, nk, 128, ncol, 1 if j == 0 else (2 if j == NKV - 1 else 0),
                             B[sb], FP8, sig=bl == 0 and j == NKV - 1)
            udone[x] = gc["cS"] = cS
            if x + 3 < len(units):
                uload(x + 3)

        def PV(i):
            """V stationary, the G probability columns of (bl, j) moving -> o^T [128 d, columns (bl, h)]"""
            gc = gcs[i]
            Y, x, p_, nb = 6 + gc["p"], uix[("V", i)], gc["p"], gc["nb"]
            bk.claim(Y)
            P.pe_wait(n.SEM_DVE, gc["d_pm"])
            for w_ in uld[x]:
                P.pe_wait(*w_)
            for bl in range(nb):
                for j in range(NKV):
                    col = NQ * bl + G * j
                    for kt in range(ntc):
                        lwx(SL[x % 3] + RB * bl + 512 * kt + 128 * j, 128, 128, FP8, 1)
                        last = kt == ntc - 1
                        cPV = mmx(L[f"pm{p_}"] + 2 * (128 * kt + col), G, 128, 128, (1 if kt == 0 else 0) | (2 if last else 0),
                                  B[Y] + 4 * col, BF16, sig=last and j == NKV - 1 and bl == nb - 1)
            udone[x] = gc["cPV"] = cPV
            if x + 3 < len(units):
                uload(x + 3)

        def A(i):
            """y = -(scores x sk) (+ mask), running min, alpha, p (bf16), the alpha tile for the row broadcast"""
            gc = gcs[i]
            p_, NP, sb = gc["p"], NQ * gc["nb"], 2 + gc["p"]
            y = L[f"sks{p_}"]
            vd(ttx(B[sb], flat(nk), y, flat(nk), y, flat(nk), n.ALU_MUL, nch=NP), (n.SEM_PE, gc["cS"]))
            bk.read(sb, n.SEM_DVE, ve.n)
            if c.pmask:
                ve.op(ttx(y, flat(nk), L[f"mk{p_}"], flat(nk), y, flat(nk), n.ALU_ADD, nch=NP))
            nb_, nbp = L[f"mc{gc['m']}"], L[f"mc{(gc['m'] - 1) % 4}"]
            if gc["first"]:
                ve.op(n.reduce, y, nb_, nk, n.ALU_MIN, nch=NP)
            else:
                ve.op(n.reduce, y, L[f"nb{p_}"], nk, n.ALU_MIN, nch=NP)
                ve.op(ttx(L[f"nb{p_}"], flat(1), nbp, flat(1), nb_, flat(1), n.ALU_MIN, nch=NP))
            d_ = ve.n
            if not gc["first"]:
                actx(nbp, L[f"al{p_}"], 1, n.F_EXP, nch=NP, wait=(n.SEM_DVE, d_), scale=-1.0, bias_ptr=nb_)
            gc["e"] = actx(y, L[f"pb{p_}"], nk, n.F_EXP, nch=NP, out_dt=BF16,
                           wait=(n.SEM_DVE, d_) if gc["first"] else None, scale=-1.0, bias_ptr=nb_)
            if not gc["first"]:       # alpha per partition -> [NP, 128] tile (alpha was written two ACT instructions back)
                gc["a_abt"] = actx(L["ones"], L[f"abt{p_}"], 128, n.F_COPY, nch=NP, scale_ptr=L[f"al{p_}"])

        def TB(i):
            """p^T (+ the alpha row), l, o^T *= alpha, pm = p^T x sv; then the small operands of gc i + 2 may reuse this
            parity. The PE waits here for the small operands of gc i + 1 (issued one gc earlier)."""
            gc = gcs[i]
            p_, NP, nb = gc["p"], NQ * gc["nb"], gc["nb"]
            X, Y = 4 + p_, 6 + p_
            pb, lr, o_ = L[f"pb{p_}"], L[f"l{gc['gp']}"], L[f"o{gc['gp']}"]
            if i + 1 < NGC:
                P.pe_wait(*gcs[i + 1]["sm"])
            bk.claim(X)
            for kt in range(ntc):
                lwx(pb + 2 * 128 * kt, 128, NP, BF16, 2, wait=(n.SEM_ACT, gc["e"]) if kt == 0 else None)
                cT = mmx(L["ib"], NP, NP, 128, 3, B[X] + 512 * kt, BF16, sig=kt == ntc - 1)
            if not gc["first"]:
                bk.claim(Y)
                c_al = P.pe_group([(L[f"abt{p_}"] + 0x1FC, ID)], (n.SEM_ACT, gc["a_abt"]), NP, 128, NP, B[Y] + 512, NP, 2,
                                  True)
            if gc["first"]:
                vd(redx(pb, lr, nk, n.ALU_ADD, NP, BF16), (n.SEM_ACT, gc["e"]))
            else:
                vd(redx(pb, L[f"lc{p_}"], nk, n.ALU_ADD, NP, BF16), (n.SEM_ACT, gc["e"]))
                ve.op(ttx(lr, flat(1), L[f"al{p_}"], flat(1), lr, flat(1), n.ALU_MUL, nch=NP))
                ve.op(ttx(lr, flat(1), L[f"lc{p_}"], flat(1), lr, flat(1), n.ALU_ADD, nch=NP))
                ve.op(ttx(o_, flat(NP), B[Y] + 512, flat(NP), o_, flat(NP), n.ALU_MUL), ext=(n.SEM_PE, c_al))
                bk.read(Y, n.SEM_DVE, ve.n)
            sh = (G, NKV, nb)
            for kt in range(ntc):
                vd(ttx(B[X] + 512 * kt, ((1, G, NQ), sh), L[f"svs{p_}"] + 4 * NKV * kt, ((0, 1, NTL * NKV), sh),
                       L[f"pm{p_}"] + 2 * 128 * kt, ((1, G, NQ), sh), n.ALU_MUL, out_dt=BF16), (n.SEM_PE, cT))
            bk.read(X, n.SEM_DVE, ve.n)
            gc["d_pm"] = ve.n
            if i + 2 < NGC:
                smalls(i + 2, wait=(n.SEM_DVE, gc["d_pm"]))

        def C(i):
            gc = gcs[i]
            NP, Y, o_ = NQ * gc["nb"], 6 + gc["p"], L[f"o{gc['gp']}"]
            if gc["first"]:
                vd(lambda wait=None, upd=None: n.ts(B[Y], o_, NP, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, wait=wait, upd=upd),
                   (n.SEM_PE, gc["cPV"]))
            else:
                vd(ttx(o_, flat(NP), B[Y], flat(NP), o_, flat(NP), n.ALU_ADD), (n.SEM_PE, gc["cPV"]))
            bk.read(Y, n.SEM_DVE, ve.n)

        def FIN(i):
            """last chunk of a group: 1 / l per partition -> [NP, 128] tile -> PE row broadcast; on^T = o^T x that; row
            bl's NQ columns scattered into the o tiles (column h * M + b)"""
            gc = gcs[i]
            NP, Y, o_ = NQ * gc["nb"], 6 + gc["p"], L[f"o{gc['gp']}"]
            ve.op(n.reciprocal, L[f"l{gc['gp']}"], L["rl"], 1, nch=NP)
            a_rl = actx(L["ones"], L["rlb"], 128, n.F_COPY, nch=NP, wait=(n.SEM_DVE, ve.n), scale_ptr=L["rl"])
            bk.claim(Y)
            c_rl = P.pe_group([(L["rlb"] + 0x1FC, ID)], (n.SEM_ACT, a_rl), NP, 128, NP, B[Y] + 1024, NP, 2, True)
            ve.op(ttx(o_, flat(NP), B[Y] + 1024, flat(NP), L["on"], flat(NP), n.ALU_MUL), ext=(n.SEM_PE, c_rl))
            bk.read(Y, n.SEM_DVE, ve.n)
            ob16 = "o" in B16
            for bl in range(gc["nb"]):
                dst = L["o"] + (2 if ob16 else 4) * (gc["g0"] + bl)
                b_ = bytearray(n.act(L["on"] + 4 * NQ * bl, dst, NQ, n.F_COPY, wait=(n.SEM_DVE, ve.n) if bl == 0 else None,
                                     upd=n.SEM_ACT))
                gs._pattern(b_, 48, dst, NQ, step=M)
                if ob16:
                    b_[33] = BF16
                P.act += b_
                P.c["act"] += 1
            k8["o_act"] = P.c["act"]

        S_(0)
        A(0)
        for i in range(NGC):
            TB(i)
            if i + 1 < NGC:
                S_(i + 1)
                A(i + 1)
            PV(i)
            C(i)
            if gcs[i]["last"]:
                FIN(i)
        # the o tiles are written by ACT: make the DVE (o quantisation / o-proj wait) wait for the last scatter
        ve.op(n.ts, L["amax"], L["amax"], 1, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, ext=(n.SEM_ACT, k8["o_act"]))

    def attn8(l, d_rope):
        Kix, Vix, SKix, SVix = hx(l, 3), hx(l, 4), hx(l, 12), hx(l, 20)
        Mix = hx(l, 21) if c.pmask else None
        if l == 0:
            nib = 128 if c.attn == "rowgroup" else NQ
            k8["ib"] = actx(ID, L["ib"], nib, n.F_COPY, nch=nib, out_dt=BF16, wait=(n.SEM_IDENT, 16))
        # ---- the new token's k / v: transpose to rows (partition = (head j, row b)), per-row absmax/224, fp8
        C = NKV * M
        assert C <= 128
        kreg, vreg = tile(L["rq"], NQ), tile(L["PT"], RT)
        bq = 2
        bk.claim(bq)
        P.pe_wait(n.SEM_DVE, d_rope)
        P.pe_group([(kreg + 4 * C - 4, ID)], None, 128, C, 128, B[bq], 128, 2, True, signal=False)
        c_t = P.pe_group([(vreg + 4 * C - 4, ID)], None, 128, C, 128, B[bq] + 512, 128, 2, True)
        XT = B[bq]
        if l > 0:       # the previous layer's cache-write DMAs read k8r / v8r / ksc
            ve.op(n.ts, L["amax"], L["amax"], 1, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, ext=(SD["kv"], 16 * NW8 * l))
        ve.op(n.ts, XT, L["kvabs"], 256, n.ALU_MUL, -1.0, n.ALU_BYPASS, 0.0, nch=C, ext=(n.SEM_PE, c_t))
        ve.op(ttx(XT, flat(256), L["kvabs"], flat(256), L["kvabs"], flat(256), n.ALU_MAX, nch=C))
        ve.op(n.reduce, L["kvabs"], L["amax"], 128, n.ALU_MAX, nch=C)
        ve.op(n.reduce, L["kvabs"] + 512, L["amax"] + 4, 128, n.ALU_MAX, nch=C)
        ve.op(n.ts, L["amax"], L["ksc"], 2, n.ALU_MUL, 1.0 / 224.0, n.ALU_MAX, 2.0 ** -126, nch=C)
        ve.op(n.reciprocal, L["ksc"], L["kinv"], 2, nch=C)
        ve.op(n.ts, L["ksc"], L["nsk"], 1, n.ALU_MUL, -1.0, n.ALU_BYPASS, 0.0, nch=C)     # SK is stored negated
        ve.op(ttx(XT, flat(128), L["kinv"], bc1(128), L["k8r"], flat(128), n.ALU_MUL, nch=C, out_dt=FP8))
        ve.op(ttx(XT + 512, flat(128), L["kinv"] + 4, bc1(128), L["v8r"], flat(128), n.ALU_MUL, nch=C, out_dt=FP8))
        bk.read(bq, n.SEM_DVE, ve.n)
        w = (n.SEM_DVE, ve.n)
        PSd = n.PART_STRIDE
        tt = POS % CHL
        pp, kt_ = tt % 128, tt // 128
        if c.dapp:
            # per row b: 4 DMAs (K^T column, V row, SK, SV) whose destination offset is a Pool register loaded from
            # the `aoff` input (host: byte offsets of the row's slot n_past); one DMA per array covers all NKV heads
            for b in range(M):
                for kind, (tbl, srcb, sdims, ddims, elem) in enumerate((
                        (Kix, L["k8r"], (1, M * PSd, 128, NKV), (NKV * CHL, CHL, 128, NKV), 1),
                        (Vix, L["v8r"], (PSd, M * PSd, 1, NKV), (S * 512, 128, 1, NKV), 128),
                        (SKix, L["nsk"], (PSd, M * PSd, 1, NKV), (NKV * S * 4, S * 4, 1, NKV), 4),
                        (SVix, L["ksc"] + 4, (PSd, M * PSd, 1, NKV), (S * NKV * 4, 4, 1, NKV), 4))):
                    first = b == 0 and kind == 0
                    r_ = DYN_REG0 + kind
                    P.pool_items += reg_load(r_, L["aoff"] + 4 * (kind * M + b),
                                             (SD["const"], CW * (l + 1)) if first else None)
                    rowb, span = append_bounds(c)[kind]
                    bound = None
                    if c.dapp_guard == "clamp":
                        P.pool_items += reg_alu(n.ALU_MAX, r_, r_, b * rowb) + reg_alu(n.ALU_MIN, r_, r_, (b + 1) * rowb - span)
                    elif c.dapp_guard == "check":
                        bound = (DYN_REG0 - 4 + kind, (b + 1) * rowb)
                    else:
                        assert c.dapp_guard is None, c.dapp_guard
                    P.pool_items += dyn_dma(SD["kv"], n.sbuf(srcb + b * PSd), sdims, tbl, r_, ddims, elem,
                                            wait=w if first else None, bound=bound)
                if c.dapp_batch and (b + 1) % c.dapp_batch == 0 and b + 1 < M:
                    P.pool_items += n.slot(164, wait=(SD["kv"], 16 * (NW8 * l + 4 * (b + 1))))
        else:
            for j in range(NKV):          # K^T column POS: 1-byte elements
                P.pool_items += n.dma(SD["kv"], n.sbuf(j * M * PSd + L["k8r"]), (1, PSd, 128, M),
                                      n.hbm(Kix, BLK(0, POS) * 128 * NKV * CHL + j * CHL + tt),
                                      (NKV * CHL, S * 128 * NKV, 128, M), 1, wait=w if j == 0 else None)
            P.pool_items += n.dma(SD["kv"], n.sbuf(L["v8r"]), (PSd, M * PSd, M, NKV),
                                  n.hbm(Vix, (BLK(0, POS) * 128 * NTL + pp * NTL + kt_) * 512), (S * 512, 128, M, NKV), 128)
            P.pool_items += n.dma(SD["kv"], n.sbuf(L["nsk"]), (PSd, M * PSd, M, NKV), n.hbm(SKix, POS * 4),
                                  (NKV * S * 4, S * 4, M, NKV), 4)
            P.pool_items += n.dma(SD["kv"], n.sbuf(L["ksc"] + 4), (PSd, M * PSd, M, NKV),
                                  n.hbm(SVix, (BLK(0, POS) * 128 * NTL + pp * NTL + kt_) * NKV * 4),
                                  (S * NKV * 4, 4, M, NKV), 4)
        if c.attn == "rowgroup":
            attn8_rg(l, Kix, Vix, SKix, SVix, Mix)
            return
        # ---- chunks of keys 0..POS per row, flat over rows
        T_ = POS + 1
        ch = []
        for b in range(M):
            for t0 in range(0, T_, CH):
                ch.append(dict(b=b, t0=t0, n=min(CH, T_ - t0), first=t0 == 0, last=t0 + CH >= T_, g=k8["gi"]))
                k8["gi"] += 1
        for ci in ch:
            ci["s"], ci["p"] = ci["g"] % NSL, ci["g"] % 2

        def load(i):
            ci = ch[i]
            b, t0, nk_, s_ = ci["b"], ci["t0"], ci["n"], ci["s"]
            qa, qb, qc = QS[s_]
            waits = []
            if s_ in k8["pv"]:
                waits.append((n.SEM_PE, k8["pv"][s_]))
            if (i == 0 if KV8_WAIT_FIRST else t0 + nk_ - 1 == POS) and not k8.get("wl") == l:     # first chunk holding POS: wait for the appends
                k8["wl"] = l
                waits.append((SD["kv"], 16 * NW8 * (l + 1)))
            it = []
            for wt in waits[:-1]:     # an extra wait = a tiny dummy DMA (counted like the others)
                it.append((qa, n.dma(qa, n.sbuf(L["rl"]), (PSd, 1, 1, 1), n.sbuf(L["rl"] + 4), (PSd, 1, 1, 1), 4,
                                     wait=wt)))
            wt = waits[-1] if waits else None
            assert nk_ == CHL and t0 % CHL == 0
            bi = BLK(b, t0)
            it += [(qa, n.dma(qa, n.hbm(Kix, bi * 128 * NKV * CHL), (NKV * CHL, 0, 128, 1), n.sbuf(L[f"ks{s_}"]),
                              (PSd, 0, 128, 1), NKV * CHL, wait=wt)),
                   (qc, n.dma(qc, n.hbm(SKix, (b * NKV * S + t0) * 4), (0, S * 4, G, NKV), n.sbuf(L[f"sks{s_}"]),
                        (PSd, G * PSd, G, NKV), 4 * nk_))]
            it.append((qb, n.dma(qb, n.hbm(Vix, bi * 128 * NTL * 512), (NTL * 512, 0, 128, 1), n.sbuf(L[f"vs{s_}"]),
                                 (PSd, 0, 128, 1), NTL * 512)))
            it.append((qc, n.dma(qc, n.hbm(SVix, bi * 128 * NTL * NKV * 4), (NTL * NKV * 4, 0, 128, 1),
                                 n.sbuf(L[f"svs{s_}"]), (PSd, 0, 128, 1), NTL * NKV * 4)))
            if c.pmask:       # the row's key mask for this chunk, broadcast to the NQ head partitions
                it.append((qc, n.dma(qc, n.hbm(Mix, (b * S + t0) * 4), (0, 0, NQ, 1), n.sbuf(L[f"mk{s_}"]),
                                     (PSd, 0, NQ, 1), 4 * nk_)))
            for q_, x_ in it:
                k8["cnt"][q_] += 16
                P.pool_items += x_
            ci["ld"] = [(q_, k8["cnt"][q_]) for q_ in (qa, qb, qc)]

        for i in range(min(NSL, len(ch))):
            load(i)

        def vdir(builder, wait):
            """DVE op that waits on another engine directly (no carrier, no SEM_DVE wait): only for ops that
            read nothing a not-yet-completed DVE op writes (every use below is covered transitively)."""
            ve._emit(builder(wait=wait, upd=n.SEM_DVE))
            return ve.n

        # q of every row masked per kv head (bf16): qm[b][j][h] = q[b, h] * (h // G == j); one op per layer
        sh_qm = (NQ, NKV, M)
        ve.op(ttx(tile(L["rq"], 0), ((M, 0, 1), sh_qm), L["sel"], ((1, NQ, 0), sh_qm), L["qm"], ((1, NQ, NG), sh_qm),
                  n.ALU_MUL, out_dt=BF16), ext=(SD["sel"], CW * (l + 1)))
        d_qm = ve.n

        KVO = c.kvopt
        MPB = (6, 7)              # PSUM banks of the PE-broadcast key mask ('mp'; the MLP's staging banks, idle here)
        k8o = {}                  # row parity -> DVE count of the last o update ('ra')

        def S_A(i):
            S_pe(i)
            S_dve(i)

        def S_pe(i):
            ci = ch[i]
            b, nk_, s_, g_, p_ = ci["b"], ci["n"], ci["s"], ci["g"], ci["p"]
            sb = 2 + p_
            bk.claim(sb)
            for w_ in ci["ld"]:
                P.pe_wait(*w_)
            if i == 0:
                P.pe_wait(n.SEM_DVE, d_qm)
            qm = L["qm"] + 2 * NG * b
            for j in range(NKV):
                lwx(qm + 2 * NQ * j, NQ, 128, BF16, 2)
                cS = mmx(L[f"ks{s_}"] + CHL * j, nk_, 128, NQ, 1 if j == 0 else (2 if j == NKV - 1 else 0), B[sb], FP8,
                         sig=j == NKV - 1)
            ci["cS"] = cS
            if c.pmask and "mp" in KVO:
                # mask row (partition 0 of the slot) -> PSUM [NQ, nk] (f32 ones column x mask row: exact)
                bk.claim(MPB[p_])
                ci["cS"] = P.pe_group([(L["ones"] + 4 * NQ - 4, L[f"mk{s_}"])], None, 1, NQ, nk_, B[MPB[p_]], nk_, 3,
                                      False)      # the DVE's first op of the chunk waits for this count (scores + mask)

        def S_dve(i):
            ci = ch[i]
            b, nk_, s_, g_, p_ = ci["b"], ci["n"], ci["s"], ci["g"], ci["p"]
            ntc = -(-nk_ // 128)
            sb = 2 + p_
            cS = ci["cS"]
            # A: y = -(scores * sk) (SK is stored negated) in the SK slot; svm; nb = min(y) = -max
            y = L[f"sks{s_}"]
            vdir(ttx(B[sb], flat(nk_), y, flat(nk_), y, flat(nk_), n.ALU_MUL, nch=NQ), (n.SEM_PE, cS))
            bk.read(sb, n.SEM_DVE, ve.n)
            if c.pmask and "mp" in KVO:
                ve.op(ttx(y, flat(nk_), B[MPB[p_]], flat(nk_), y, flat(nk_), n.ALU_ADD, nch=NQ))
                bk.read(MPB[p_], n.SEM_DVE, ve.n)
            elif c.pmask:       # y = -(score) + BIG for masked keys (the PE waited for this chunk's loads above)
                mk = L[f"mk{s_}"]
                ve.op(ttx(y, flat(nk_), mk, flat(nk_), y, flat(nk_), n.ALU_ADD, nch=NQ))
            sh3 = (NQ, NKV, ntc)
            ve.op(ttx(L[f"svs{s_}"], ((0, 1, NKV), sh3), L["sel"], ((1, NQ, 0), sh3), L[f"svm{p_}"],
                      ((1, NQ, NG), sh3), n.ALU_MUL))
            nb, nbp = L[f"mc{g_ % 3}"], L[f"mc{(g_ - 1) % 3}"]
            if ci["first"]:
                ve.op(n.reduce, y, nb, nk_, n.ALU_MIN, nch=NQ)
            else:
                ve.op(n.reduce, y, L[f"nb{p_}"], nk_, n.ALU_MIN, nch=NQ)
                ve.op(ttx(L[f"nb{p_}"], flat(1), nbp, flat(1), nb, flat(1), n.ALU_MIN, nch=NQ))
            d_ = ve.n
            if not ci["first"]:       # alpha = exp(m_old - m) = exp(-nb_old + nb)
                actx(nbp, L[f"al{p_}"], 1, n.F_EXP, nch=NQ, wait=(n.SEM_DVE, d_), scale=-1.0, bias_ptr=nb)
            ci["e"] = actx(y, L[f"pb{p_}"], nk_, n.F_EXP, nch=NQ, out_dt=BF16,
                           wait=(n.SEM_DVE, d_) if ci["first"] else None, scale=-1.0, bias_ptr=nb)

        def rest(i):
            R_T(i)
            R_PV(i)
            R_C(i)

        def R_T(i):
            ci = ch[i]
            b, nk_, s_, p_ = ci["b"], ci["n"], ci["s"], ci["p"]
            X = 4 + p_
            pb, pm, al = L[f"pb{p_}"], L[f"pm{p_}"], L[f"al{p_}"]
            lr, o_ = L[f"l{b % 2}"], L[f"o{b % 2}"]
            ntc = -(-nk_ // 128)
            # T: p [NQ, nk] -> p^T [128 keys, NQ] per key tile (bf16 identity)
            bk.claim(X)
            for kt in range(ntc):
                nkt = min(128, nk_ - 128 * kt)
                lwx(pb + 2 * 128 * kt, nkt, NQ, BF16, 2, wait=(n.SEM_ACT, ci["e"]) if kt == 0 else None)
                cT = mmx(L["ib"], NQ, NQ, nkt, 3, B[X] + 4 * NQ * kt, BF16, sig=kt == ntc - 1)
            # B: l (+ rescale), pm = p^T * (sv x head mask) (bf16)
            if ci["first"]:
                vdir(redx(pb, lr, nk_, n.ALU_ADD, NQ, BF16), (n.SEM_ACT, ci["e"]))
            else:
                vdir(redx(pb, L[f"lc{p_}"], nk_, n.ALU_ADD, NQ, BF16), (n.SEM_ACT, ci["e"]))
                ve.op(ttx(lr, flat(1), al, flat(1), lr, flat(1), n.ALU_MUL, nch=NQ))
                ve.op(ttx(lr, flat(1), L[f"lc{p_}"], flat(1), lr, flat(1), n.ALU_ADD, nch=NQ))
                if "ra" in KVO:
                    # o *= alpha on the ACT, in place (behind the row's previous o update; alpha was written two ACT
                    # instructions earlier - never by the one right before, the ACT has no interlock there)
                    ci["a_rs"] = actx(o_, o_, 128, n.F_COPY, nch=NQ, scale_ptr=al,
                                      wait=(n.SEM_DVE, k8o[b % 2]) if b % 2 in k8o else None)
                else:
                    ve.op(ttx(o_, flat(128), al, bc1(128), o_, flat(128), n.ALU_MUL, nch=NQ))
            sh3 = (NQ, NKV, ntc)
            vdir(ttx(B[X], ((1, 0, NQ), sh3), L[f"svm{p_}"], ((1, NQ, NG), sh3), pm, ((1, NQ, NG), sh3), n.ALU_MUL,
                     out_dt=BF16), (n.SEM_PE, cT))
            bk.read(X, n.SEM_DVE, ve.n)
            ci["d_pm"] = ve.n

        def R_PV(i):
            ci = ch[i]
            b, nk_, s_, p_ = ci["b"], ci["n"], ci["s"], ci["p"]
            X = 4 + p_
            pm = L[f"pm{p_}"]
            ntc = -(-nk_ // 128)
            d_pm = ci["d_pm"]
            if "a_rs" in ci:
                P.pe_wait(n.SEM_ACT, ci["a_rs"])
            # PV: o_ps [NQ, 128 d] += pm_j^T V_j (bf16 stationary x fp8 moving)
            first_mm = True
            for kt in range(ntc):
                nkt = min(128, nk_ - 128 * kt)
                for j in range(NKV):
                    lwx(pm + 2 * (kt * NG + j * NQ), NQ, nkt, BF16, 2, wait=(n.SEM_DVE, d_pm) if first_mm else None)
                    last = kt == ntc - 1 and j == NKV - 1
                    cPV = mmx(L[f"vs{s_}"] + 512 * kt + 128 * j, 128, nkt, NQ, (1 if first_mm else 0) | (2 if last else 0),
                              B[X] + 1024, FP8, sig=last)
                    first_mm = False
            k8["pv"][s_] = cPV
            ci["cPV"] = cPV
            if i + NSL < len(ch):
                load(i + NSL)

        def R_C(i):
            ci = ch[i]
            b, nk_, s_, p_ = ci["b"], ci["n"], ci["s"], ci["p"]
            X = 4 + p_
            lr, o_ = L[f"l{b % 2}"], L[f"o{b % 2}"]
            single = ci["first"] and ci["last"]
            cPV = ci["cPV"]
            # C: o (+)= o_ps (not for a single-chunk row: normalised straight from PSUM)
            if not single:
                if ci["first"]:
                    vdir(lambda wait=None, upd=None, X=X, o_=o_: n.ts(B[X] + 1024, o_, 128, n.ALU_MUL, 1.0, n.ALU_BYPASS,
                                                                     0.0, nch=NQ, wait=wait, upd=upd), (n.SEM_PE, cPV))
                else:
                    vdir(ttx(o_, flat(128), B[X] + 1024, flat(128), o_, flat(128), n.ALU_ADD, nch=NQ), (n.SEM_PE, cPV))
                bk.read(X, n.SEM_DVE, ve.n)
                k8o[b % 2] = ve.n
            if ci["last"]:
                if single:
                    vdir(lambda wait=None, upd=None: n.reciprocal(lr, L["rl"], 1, nch=NQ, wait=wait, upd=upd),
                         (n.SEM_PE, cPV))
                else:
                    ve.op(n.reciprocal, lr, L["rl"], 1, nch=NQ)
                a_on = actx(B[X] + 1024 if single else o_, L["on"], 128, n.F_COPY, nch=NQ, wait=(n.SEM_DVE, ve.n),
                            scale_ptr=L["rl"])
                if single:
                    bk.read(X, n.SEM_ACT, a_on)
                bk.claim(X)
                cE = P.pe_group([(L["on"] + 0x1FC, ID)], (n.SEM_ACT, a_on), NQ, 128, NQ, B[X] + 1536, NQ, 2, True)
                # scatter [128 d, NQ] into the o tiles (column h * M + b) with a strided ACT write
                ob16 = "o" in B16
                b_ = bytearray(n.act(B[X] + 1536, L["o"] + (2 if ob16 else 4) * b, NQ, n.F_COPY, wait=(n.SEM_PE, cE),
                                     upd=n.SEM_ACT))
                gs._pattern(b_, 48, L["o"] + (2 if ob16 else 4) * b, NQ, step=M)
                if ob16:
                    b_[33] = BF16
                P.act += b_
                P.c["act"] += 1
                bk.read(X, n.SEM_ACT, P.c["act"])
                k8["o_act"] = P.c["act"]

        if "ord" in KVO and S > CH:
            for i in range(len(ch) + 1):
                if i < len(ch):
                    S_pe(i)
                if i >= 1:
                    R_T(i - 1)
                    R_PV(i - 1)
                if i < len(ch):
                    S_dve(i)
                if i >= 1:
                    R_C(i - 1)
        else:
            for i in range(len(ch) + 1):
                if i < len(ch):
                    S_A(i)
                if i >= 1:
                    rest(i - 1)
        # the o tiles are written by ACT: make the DVE (o quantisation) wait for the last scatter
        ve.op(n.ts, L["amax"], L["amax"], 1, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, ext=(n.SEM_ACT, k8["o_act"]))



    if c.head:
        return _head_streams(c, L, P, ve, bk, B, SD, CW, ring, ring_sems, quantize, rms, to_tiles, proj, tile, M, H, KT)

    segs, dys, aends = [0], [], []
    a_end = None
    for l in range(layers):
        # ---------------- x^T, rms1
        if l == 0:
            P.pe_wait(n.SEM_IDENT, 16)
            a_xT = to_tiles(L["x"], KT, L["xT"], 0, first_wait=(SD["x"], 16))
            ext_x = (n.SEM_ACT, a_xT)
        else:
            if a_end is not None:
                P.pe_wait(n.SEM_ACT, a_end)
            ve.op(n.ts, L["y"], L["xT"], KT * M, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0)
            ext_x = (SD["kv"], 16 * NW8 * l) if (c.alias and c.kv8) else None      # sq (row buffer) vs the append DMAs
        P.pe_wait(SD["ones"], CW * (l + 1))
        RB16 = BF if "rms" in B16 else gs.FP32
        d_xn = rms(L["xT"], L["xn"], L["gw1"], KT, 1, ext_x, RB16)
        # ---------------- qkv (rows) + rope
        G16 = c.gin16
        if "q" in G16:
            a_P = proj(wn("wcat", l), KT, NC, lambda k: L["xn"] + 2 * M * k, [2, 3, 4, 5, 6, 7], L["PT"], 0,
                       (n.SEM_DVE, d_xn), None, sdt=BF)
        else:
            a_q, s_q = quantize(L["xn"], KT, L["xq8"], (n.SEM_DVE, d_xn), 1, RB16)
            a_P = proj(wn("wcat", l), KT, NC, lambda k: L["xq8"] + M * k, [2, 3, 4, 5, 6, 7], L["PT"], 0,
                       (n.SEM_ACT, a_q), s_q)
        colscale(L["PT"], L["wsq"], NTq, (n.SEM_ACT, a_P))
        d_pt = ve.n
        per_rot = n.BANK // (4 * M)            # rope tiles per PSUM bank (waves through banks 1 / 0 beyond M = 25)
        for w0 in range(0, RT, per_rot):
            w1 = min(RT, w0 + per_rot)
            bi = 1 if (w0 // per_rot) % 2 == 0 else 0
            bk.claim(bi)
            for t in range(w0, w1):
                c_rot = P.pe_group([(L["rot"] + 0x1FC, tile(L["PT"], t))], (n.SEM_DVE, d_pt) if t == 0 else None,
                                   128, 128, M, tile(B[bi], t - w0), M, 3, False, signal=t == w1 - 1)
            a_rot = P.act_op(B[bi], tile(L["PTr"], w0), (w1 - w0) * M, n.F_COPY, wait=(n.SEM_PE, c_rot))
            bk.read(bi, n.SEM_ACT, a_rot)
        CT, STb = L["cs"], L["cs"] + 4 * c.TP
        ve.op(n.tensor_tensor, L["PT"], CT, L["t1"], RT * M, n.ALU_MUL, ext=(n.SEM_ACT, a_rot))
        ve.op(n.tensor_tensor, L["PTr"], STb, L["t2"], RT * M, n.ALU_MUL)
        ve.op(n.tensor_tensor, L["t1"], L["t2"], L["rq"], RT * M, n.ALU_ADD)
        d_rope = ve.n
        if c.kv8:
            attn8(l, d_rope)
        else:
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
        if "o" in G16:
            a_P = proj(wn("wo", l), NQ, H, lambda h: L["o"] + 2 * M * h, [2, 3, 4, 5, 6, 7], L["Po"], 0,
                       (n.SEM_DVE, d_o), None, sdt=BF)
        else:
            a_q, s_o = quantize(L["o"], NQ, L["o8"], (n.SEM_DVE, d_o), 1, BF if "o" in B16 else gs.FP32)
            a_P = proj(wn("wo", l), NQ, H, lambda h: L["o8"] + M * h, [2, 3, 4, 5, 6, 7], L["Po"], 0,
                       (n.SEM_ACT, a_q), s_o)
        colscale(L["Po"], L["wso"], KT, (n.SEM_ACT, a_P))
        if c.ar16:
            ve.op(ttx(L["Po"], flat(KT * M), L["Po"], flat(KT * M), L["arS"], flat(KT * M), n.ALU_MAX, out_dt=6))
        P.pool_items += tp_allreduce(L["arS"] if c.ar16 else L["Po"], L["arA"], 2 * l, (n.SEM_DVE, ve.n))
        ve.op(ttx(L["arA"], flat(KT * M), L["xT"], flat(KT * M), L["h1"], flat(KT * M), n.ALU_ADD,
                  in_dt=0xA6 if c.ar16 else 0xAA), ext=(CC_IN, 16 * (2 * l + 1)))
        d_hn = rms(L["h1"], L["hn"], L["gw2"], KT, 1, (SD["kv"], 16 * NW8 * (l + 1)) if (c.alias and c.kv8) else None,
                   RB16)
        # ---------------- MLP
        GU = BF if "gu" in B16 else gs.FP32
        if "h" in G16:
            hst = lambda k: L["hn"] + 2 * M * k
            proj(wn("wg", l), KT, I, hst, [0, 1, 2, 3, 4, 5], L["g"], 6, (n.SEM_DVE, d_hn), None, GU, sdt=BF)
            a_u = proj(wn("wu", l), KT, I, hst, [0, 1, 2, 3, 4, 5], L["u"], 7, None, None, GU, sdt=BF)
        else:
            a_q, s_h = quantize(L["hn"], KT, L["hn8"], (n.SEM_DVE, d_hn), 7, RB16)
            proj(wn("wg", l), KT, I, lambda k: L["hn8"] + M * k, [0, 1, 2, 3, 4, 5], L["g"], 6, (n.SEM_ACT, a_q), s_h, GU)
            a_u = proj(wn("wu", l), KT, I, lambda k: L["hn8"] + M * k, [0, 1, 2, 3, 4, 5], L["u"], 7, None, s_h, GU)
        colscale(L["g"], L["wsg"], FT, (n.SEM_ACT, a_u), GU)
        colscale(L["u"], L["wsu"], FT, None, GU)
        if GU == BF:
            P.act += pdt(n.act(L["g"], L["th"], FT * M, n.F_TANH, wait=(n.SEM_DVE, ve.n), upd=n.SEM_ACT, scale=0.5),
                         i32=0xA6, i33=BF)
            P.c["act"] += 1
            a_th = P.c["act"]
            ve.op(lambda wait=None, upd=None: pdt(n.ts(L["th"], L["th"], FT * M, n.ALU_ADD, 1.0, n.ALU_MUL, 0.5,
                                                       wait=wait, upd=upd), i32=BF, i33=BF), ext=(n.SEM_ACT, a_th))
            ve.op(lambda wait=None, upd=None: pdt(n.tensor_tensor(L["th"], L["g"], L["th"], FT * M, n.ALU_MUL,
                                                                  wait=wait, upd=upd), i12=0x66, i13=BF))
            ve.op(lambda wait=None, upd=None: pdt(n.tensor_tensor(L["th"], L["u"], L["th"], FT * M, n.ALU_MUL,
                                                                  wait=wait, upd=upd), i12=0x66, i13=BF))
        else:
            a_th = P.act_op(L["g"], L["th"], FT * M, n.F_TANH, wait=(n.SEM_DVE, ve.n), scale=0.5)
            ve.op(n.ts, L["th"], L["th"], FT * M, n.ALU_ADD, 1.0, n.ALU_MUL, 0.5, ext=(n.SEM_ACT, a_th))
            ve.op(n.tensor_tensor, L["th"], L["g"], L["th"], FT * M, n.ALU_MUL)
            ve.op(n.tensor_tensor, L["th"], L["u"], L["th"], FT * M, n.ALU_MUL)
        if "d" in G16:
            a_d = proj(wn("wd", l), FT, H, lambda f: L["th"] + 2 * M * f, [0, 1, 2, 3, 4, 5], L["dn"], 6,
                       (n.SEM_DVE, ve.n), None, sdt=BF)
        else:
            a_q, s_a = quantize(L["th"], FT, L["a8"], (n.SEM_DVE, ve.n), 7, GU)
            a_d = proj(wn("wd", l), FT, H, lambda f: L["a8"] + M * f, [0, 1, 2, 3, 4, 5], L["dn"], 6, (n.SEM_ACT, a_q),
                       s_a)
        colscale(L["dn"], L["wsd"], KT, (n.SEM_ACT, a_d))
        if c.ar16:
            ve.op(ttx(L["dn"], flat(KT * M), L["dn"], flat(KT * M), L["arS"], flat(KT * M), n.ALU_MAX, out_dt=6))
        P.pool_items += tp_allreduce(L["arS"] if c.ar16 else L["dn"], L["arB"], 2 * l + 1, (n.SEM_DVE, ve.n))
        ve.op(ttx(L["arB"], flat(KT * M), L["h1"], flat(KT * M), L["y"], flat(KT * M), n.ALU_ADD,
                  in_dt=0xA6 if c.ar16 else 0xAA), ext=(CC_IN, 16 * (2 * l + 2)))
        d_y = ve.n
        # ---------------- output rows (y: last layer; kv: every layer), waves of 4 tiles per bank
        outs = [(tile(L["y"], t), L["yo"] + 512 * t) for t in range(KT)] if l == layers - 1 else []
        nY = len(outs)
        if not c.kv8:
            outs += [(tile(L["rq"], NQ + j), L["kvo"] + 512 * j) for j in range(NKV)]
            outs += [(tile(L["PT"], RT + j), L["kvo"] + 512 * (NKV + j)) for j in range(NKV)]
        waves = [g_[i:i + 4] for g_ in (outs[:nY], outs[nY:]) if g_ for i in range(0, len(g_), 4)]
        if l > 0 and not c.kv8:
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
        if not c.kv8:
            pool += dl("mask", 12, 128, 4 * ST, L["mask"])
        pool += dl("sel", 10, 128, 512, L["sel"])
        if c.dapp:
            pool += dl("aoff", 22, 1, 16 * M, L["aoff"])
        for i, (nm, nt) in enumerate((("wsq", NTq), ("wso", KT), ("wsg", FT), ("wsu", FT), ("wsd", KT),
                                      ("gw1", KT), ("gw2", KT))):
            pool += dl(nm, 13 + i, 128, 4 * nt, L[nm])
        if l == 0:
            for ch in ring.chunks[:ring.R]:
                pool += ring.dma(ch)
        pool += P.pool_items[segs[l]:segs[l + 1]]
        if l < layers - 1 and not c.kv8:
            pool += kvdma(l)
    pool += n.dma(SD["y"], n.sbuf(L["yo"]), (n.PART_STRIDE, 1, M, 1), n.hbm(NINT), (4 * H, 1, M, 1), 4 * H,
                  wait=(n.SEM_ACT, a_end))
    if not c.kv8:
        pool += kvdma(layers - 1)
    off, total = 0, sum(nf for _, nf in dbg)
    for name, nf in dbg:
        pool += n.dma(SD["kv"], n.sbuf(L[name]), (n.PART_STRIDE, 1, 128, 1), n.hbm(NINT + 1 + NKVO, 4 * off),
                      (4 * total, 1, 128, 1), 4 * nf, wait=(n.SEM_ACT, a_end))
        off += nf
    pool += n.slot(164, wait=(SD["y"], 16))[:32] + bytes(32)
    pool += n.slot(164, wait=(SD["kv"], 16 * ((NW8 * layers if c.kv8 else layers) + len(dbg))))[:32] + bytes(32)
    sp_dma = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": n.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}],
        "id": 0, "queue": "qSPSpillReload0", "semaphore": n.SEM_IDENT}
    streams = {"PE0.bin": bytes(P.pe), "Activation0.bin": bytes(P.act), "DVE0.bin": bytes(ve.buf),
               "Pool0.bin": bytes(pool), "SP0.bin": bytes(P.sp)}
    return streams, sp_dma, dict(L=L, ring=(slot_bytes, nslots))


HEAD_BIG = 1.0e9              # hcand: y - HEAD_BIG at the group's maximum (y + (-0.0) = y everywhere else: exact)
HEAD_K = float(2 ** 30)       # indicator slope: max(1 + HEAD_K * (y - max), 0) is 1 at the maximum, 0 one f32 ulp below


def _head_streams(c, L, P, ve, bk, B, SD, CW, ring, ring_sems, quantize, rms, to_tiles, proj, tile, M, H, KT):
    """Engine streams of the HEAD graph: x [M, H] (last layer output) -> rms (gain gw1) -> fp8 quantise -> lm_head
    shard (weights-moving, ring) -> logits y = acc * act_scale * ws[col] per 3072-column group (rows on partitions,
    DVE) -> per group max and first-of-ties index via an exact indicator (all REAL ALU ops), combined at the end.
    Inputs: 0 x, 1 wlm [H, NV] fp8, 2 ones, 3 gw [128, KT], 4 ws [1, NV], 5 iota [1, HG] (1..HG), 6 gbase [1, NG].
    Outputs: 0 res [M, 2] = (max logit of the shard, 1-based shard index of it); 1 (dbglog) logits [M, NV]; last
    (hcand) cand [M, 3 * NG] = per group max | 1-based shard index of it | second max."""
    NV, HG = c.NV, 512 * 6
    NG = -(-NV // HG)
    PSd = n.PART_STRIDE
    wsem = (SD["kc"], SD["vc"])
    NINH = 7
    bc1 = lambda k_: ((0, 1, 1), (k_, 1, 1))

    def ttx(src0, p0, src1, p1, dst, pd, alu, nch=128):
        def f(wait=None, upd=None):
            b_ = bytearray(tt3(src0, p0, src1, p1, dst, pd, alu, wait, upd))
            b_[15] = nch
            return bytes(b_)
        return f

    pool = bytearray(n.PROLOGUE)
    bro = lambda sem, idx, off, dst, nbytes: n.dma(sem, n.hbm(idx, off), (0, 1, M, 1), n.sbuf(dst), (PSd, 1, M, 1), nbytes)

    def ws_dma(g, wait=None):
        nc_ = min(HG, NV - g * HG)
        return n.dma(wsem[g % 2], n.hbm(4, g * HG * 4), (0, 1, M, 1), n.sbuf(L[f"hws{g % 2}"]), (PSd, 1, M, 1),
                     4 * nc_, wait=wait)
    pool += n.dma(SD["x"], n.hbm(0), (4 * H, 1, M, 1), n.sbuf(L["x"]), (PSd, 1, M, 1), 4 * H)
    pool += n.dma(SD["const"], n.hbm(2), (512, 1, 128, 1), n.sbuf(L["ones"]), (PSd, 1, 128, 1), 512)
    pool += n.dma(SD["const"], n.hbm(3), (4 * KT, 1, 128, 1), n.sbuf(L["gw1"]), (PSd, 1, 128, 1), 4 * KT)
    pool += bro(SD["const"], 5, 0, L["hio"], 4 * HG)
    pool += bro(SD["const"], 6, 0, L["hb"], 4 * NG)
    pool += ws_dma(0)
    if NG > 1:
        pool += ws_dma(1)
    for ch in ring.chunks[:ring.R]:
        pool += ring.dma(ch)
    # ---------------- program
    P.pe_wait(n.SEM_IDENT, 16)
    a_xT = to_tiles(L["x"], KT, L["xT"], 0, first_wait=(SD["x"], 16))
    P.pe_wait(SD["ones"], CW)
    ve.op(n.ts, L["hz"], L["hz"], 1, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, ext=(SD["const"], CW))   # gw1 / iota / gbase landed
    LM16 = "lm" in c.gin16 or c.hw16
    d_xn = rms(L["xT"], L["xn"], L["gw1"], KT, 1, (n.SEM_ACT, a_xT), 6 if LM16 else gs.FP32)
    if not LM16:
        a_q, s_q = quantize(L["xn"], KT, L["xq8"], (n.SEM_DVE, d_xn), 1, gs.FP32)
    dbg_cnt = [0]

    def cb(g0, ncols, ar):
        g = g0 // HG
        ws = L[f"hws{g % 2}"]
        ve.op(n.ts, L["hz"], L["hz"], 1, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, ext=(wsem[g % 2], 16 * (g // 2 + 1)))
        if c.dbglog and dbg_cnt[0]:
            ve.op(n.ts, L["hz"], L["hz"], 1, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, ext=(SD["kv"], 16 * dbg_cnt[0]))
        ve.op(ttx(L["rowbuf"], flat(ncols), ws, flat(ncols), L["hy"], flat(ncols), n.ALU_MUL, nch=M), ext=(n.SEM_ACT, ar))
        d_y = ve.n
        if c.dbglog:
            P.pool_items += n.dma(SD["kv"], n.sbuf(L["hy"]), (PSd, 1, M, 1), n.hbm(NINH + 1, 4 * g0), (4 * NV, 1, M, 1),
                                  4 * ncols, wait=(n.SEM_DVE, d_y))
            dbg_cnt[0] += 1
        ve.op(n.reduce, L["hy"], L["hm"] + 4 * g, ncols, n.ALU_MAX, nch=M)
        ve.op(ttx(L["hy"], flat(ncols), L["hm"] + 4 * g, bc1(ncols), L["hd"], flat(ncols), n.ALU_SUB, nch=M))
        ve.op(n.ts, L["hd"], L["hd"], ncols, n.ALU_MUL, HEAD_K, n.ALU_ADD, 1.0, nch=M)
        ve.op(n.ts, L["hd"], L["hd"], ncols, n.ALU_MAX, 0.0, n.ALU_BYPASS, 0.0, nch=M)
        if c.hcand:      # second largest of the group: the maximum of y with the indicator positions pushed to -HEAD_BIG
            ve.op(n.ts, L["hd"], L["hd2"], ncols, n.ALU_MUL, -HEAD_BIG, n.ALU_BYPASS, 0.0, nch=M)
            ve.op(ttx(L["hd2"], flat(ncols), L["hy"], flat(ncols), L["hd2"], flat(ncols), n.ALU_ADD, nch=M))
            ve.op(n.reduce, L["hd2"], L["hm2"] + 4 * g, ncols, n.ALU_MAX, nch=M)
        ve.op(ttx(L["hd"], flat(ncols), L["hio"], flat(ncols), L["hd"], flat(ncols), n.ALU_MUL, nch=M))
        ve.op(n.reduce, L["hd"], L["hi"] + 4 * g, ncols, n.ALU_MAX, nch=M)
        if g + 2 < NG:
            P.pool_items += ws_dma(g + 2, wait=(n.SEM_DVE, d_y))
        return ve.n
    if LM16:
        proj("lm", KT, NV, lambda k: L["xn"] + 2 * M * k, [2, 3, 4, 5, 6, 7], None, 1, (n.SEM_DVE, d_xn), None, row_cb=cb,
             sdt=6, wdt=6 if c.hw16 else FP8)
    else:
        proj("lm", KT, NV, lambda k: L["xq8"] + M * k, [2, 3, 4, 5, 6, 7], None, 1, (n.SEM_ACT, a_q), s_q, row_cb=cb)
    # ---------------- combine the groups
    ve.op(n.reduce, L["hm"], L["hr"], NG, n.ALU_MAX, nch=M)
    ve.op(ttx(L["hm"], flat(NG), L["hr"], bc1(NG), L["hc"], flat(NG), n.ALU_SUB, nch=M))
    ve.op(n.ts, L["hc"], L["hc"], NG, n.ALU_MUL, HEAD_K, n.ALU_ADD, 1.0, nch=M)
    ve.op(n.ts, L["hc"], L["hc"], NG, n.ALU_MAX, 0.0, n.ALU_BYPASS, 0.0, nch=M)
    ve.op(ttx(L["hi"], flat(NG), L["hb"], flat(NG), L["hi"], flat(NG), n.ALU_ADD, nch=M))
    ve.op(ttx(L["hc"], flat(NG), L["hi"], flat(NG), L["hc"], flat(NG), n.ALU_MUL, nch=M))
    ve.op(n.reduce, L["hc"], L["hr"] + 4, NG, n.ALU_MAX, nch=M)
    # the fixed order [max, idx] sits in hr[0:2] on partitions 0..M-1: a reduce writes one word per partition
    pool += P.pool_items
    pool += n.dma(SD["y"], n.sbuf(L["hr"]), (PSd, 1, M, 1), n.hbm(NINH), (8, 1, M, 1), 8, wait=(n.SEM_DVE, ve.n))
    ny = 1
    if c.hcand:      # per group (max, 1-based shard index, second max): hm | hi (group base already added) | hm2
        oc = NINH + 1 + (1 if c.dbglog else 0)
        for k_, nm_ in enumerate(("hm", "hi", "hm2")):
            pool += n.dma(SD["y"], n.sbuf(L[nm_]), (PSd, 1, M, 1), n.hbm(oc, 4 * NG * k_), (12 * NG, 1, M, 1), 4 * NG,
                          wait=(n.SEM_DVE, ve.n))
            ny += 1
    pool += n.slot(164, wait=(SD["y"], 16 * ny))[:32] + bytes(32)
    if c.dbglog:
        pool += n.slot(164, wait=(SD["kv"], 16 * dbg_cnt[0]))[:32] + bytes(32)
    sp_dma = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": n.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}],
        "id": 0, "queue": "qSPSpillReload0", "semaphore": n.SEM_IDENT}
    streams = {"PE0.bin": bytes(P.pe), "Activation0.bin": bytes(P.act), "DVE0.bin": bytes(ve.buf),
               "Pool0.bin": bytes(pool), "SP0.bin": bytes(P.sp)}
    return streams, sp_dma, dict(L=L, ring=(ring.slot_bytes, ring.R))


def head_in_shapes(c: Cfg):
    NG = -(-c.NV // (512 * 6))
    return [(c.M, c.H), (c.H, c.NV // (2 if c.hw16 else 4)), (128, 128), (128, c.KT), (1, c.NV), (1, 512 * 6), (1, NG)]


def emit_head(outdir, c: Cfg, name="head"):
    streams, sp_dma, info = build(c, layers=1)
    outs = [(c.M, 2)] + ([(c.M, c.NV)] if c.dbglog else []) + ([(c.M, 3 * -(-c.NV // (512 * 6)))] if c.hcand else [])
    return qr.container(outdir, streams, sp_dma, head_in_shapes(c), outs, name, act_set="exp")


def in_shapes(c: Cfg, layers=1):
    M, KT, FT, NTq, NKV, S = c.M, c.KT, c.FT, c.RT + c.VT, c.NKV, c.S
    sh = [(M, c.H), (c.H, c.NC // 4), (128, 2 * c.TP), (M * NKV * S, D), (M * NKV * S, D),
          (c.NQ * D, c.H // 4), (c.H, c.I // 4), (c.H, c.I // 4), (c.I, c.H // 4),
          (128, 128), (128, 128), (128, 128), (128, c.ST),
          (128, NTq), (128, KT), (128, FT), (128, FT), (128, KT), (128, KT), (128, KT)]
    if c.kv8:
        sh[3], sh[4], sh[12] = (M * NKV * D, S // 4), (M * S, NKV * D // 4), (M * NKV, S)
        sh.append((M * S, NKV))
        if c.pmask:
            sh.append((M, S))
        if c.dapp:
            sh.append((1, 4 * M))
    assert len(sh) == nin(c)
    return sh[:1] + sh[1:] * layers


def dbg_regions(c: Cfg):
    M, KT, FT, NQ, NTq = c.M, c.KT, c.FT, c.NQ, c.RT + c.VT
    return [("xT", KT * M), ("xn", KT * M // (2 if "rms" in c.b16 else 1)), ("PT", NTq * M), ("rq", c.RT * M), ("o", NQ * M // (2 if "o" in c.b16 else 1)), ("Po", KT * M),
            ("h1", KT * M), ("hn", KT * M // (2 if "rms" in c.b16 else 1)), ("g", FT * M // (2 if "gu" in c.b16 else 1)), ("u", FT * M // (2 if "gu" in c.b16 else 1)), ("th", FT * M // (2 if "gu" in c.b16 else 1)), ("dn", KT * M),
            ("y", KT * M), ("qs0", 1), ("qs1", 1), ("qs2", 1), ("qs3", 1), ("bcs", M)]


def check_psum_transposes(streams, name=""):
    """Every PE transpose (fp32 mode 2 matmul) must write PSUM at an 8-byte aligned address and an even element count: the
    device loses columns of odd-count transposes at 4 mod 8 bytes (odd batch sizes, docs/neuron-loop.md 20.6). Returns the count."""
    pe, k = streams["PE0.bin"], 0
    for i in range(len(pe) // 64):
        b = pe[64 * i:64 * i + 64]
        if b[0] == 2 and b[33] == 2:
            dst, dn = struct.unpack_from("<I", b, 48)[0], struct.unpack_from("<H", b, 58)[0]
            if dst % 8 or dn % 2:
                raise ValueError(f"{name}: PE transpose #{i} writes {dn} elements at PSUM byte {dst:#x} (odd count / 4 mod 8: wrong "
                                 "results on the device)")
            k += 1
    return k


def emit(outdir, c: Cfg, name="batch", layers=1, dbg=()):
    streams, sp_dma, info = build(c, layers=layers, dbg=dbg)
    check_psum_transposes(streams, f"batch_stream {name}")
    import stream_check
    stream_check.assert_caps(streams, f"batch_stream {name}")
    outs = [(c.M, c.H)] + ([] if c.kv8 else [(c.M, 2 * c.NKV * 128)] * layers) + ([(128, sum(nf for _, nf in dbg))] if dbg else [])
    nb = 4 * 128 * c.KT * c.M
    ccd = {"vvars": [(f"{name}_cc{i}", (i % 4) * ((nb + 4095) // 4096 * 4096), nb) for i in range(4 * layers)],
           "groups": [[0, 1]]}
    return qr.container(outdir, streams, sp_dma, in_shapes(c, layers), outs, name, act_set="exp", cc=ccd)


def tiles(v, NT):
    """per-index vector [NT*128] -> [128, NT] (column t = indices t*128 .. t*128+127)."""
    return np.ascontiguousarray(np.asarray(v, np.float32).reshape(NT, 128).T)


KV_DIV = 224.0          # fp8 KV scale = max |x| over the head's D values / 224 (codes < 0x78 on trn1)


def kv8_quant(x):
    """x [..., D] -> (E4M3 codes uint8 [..., D], scales f32 [...]) per (token, head)."""
    from hip_frontend import encode_e4m3
    x = np.asarray(x, np.float32)
    s = np.maximum(np.abs(x).max(-1) * np.float32(1.0 / KV_DIV), np.float32(2.0 ** -126)).astype(np.float32)
    return encode_e4m3((x * (np.float32(1.0) / s)[..., None]).astype(np.float32)).astype(np.uint8), s


def kv8_cache(c: Cfg, Kcs, Vcs):
    """Per row b: Kcs[b] / Vcs[b] [NKV, P, D] (positions 0..P-1, P <= POS) -> K^T codes [M, NKV, D, S],
    V codes [M, S, NKV, D], SK [M, NKV, S] (NEGATED scales), SV [M, S, NKV], and the head mask MSK [128, 128]
    (MSK[:, j*NQ + h] = 1 iff q head h reads kv head j)."""
    M, NKV, S = c.M, c.NKV, c.S
    K8 = np.zeros((M, NKV, D, S), np.uint8)
    V8 = np.zeros((M, S, NKV, D), np.uint8)
    SK = np.zeros((M, NKV, S), np.float32)
    SV = np.zeros((M, S, NKV), np.float32)
    CHL = min(c.CH, S)
    for b in range(M):
        P_ = Kcs[b].shape[1]
        kc, ks = kv8_quant(Kcs[b])
        vc, vs = kv8_quant(Vcs[b])
        K8[b, :, :, :P_] = kc.transpose(0, 2, 1)
        SK[b, :, :P_] = -ks          # negated: the device's running "max" is a min of -scores
        V8[b, :P_] = vc.transpose(1, 0, 2)
        SV[b, :P_] = vs.T
    nb_, ntl = S // CHL, CHL // 128
    # blocked HBM layouts (see build: whole-block DMAs = one 2 KB descriptor per partition)
    K8 = np.ascontiguousarray(K8.reshape(M, NKV, D, nb_, CHL).transpose(0, 3, 2, 1, 4))
    V8 = np.ascontiguousarray(V8.reshape(M, nb_, ntl, 128, NKV, D).transpose(0, 1, 3, 2, 4, 5))
    SV = np.ascontiguousarray(SV.reshape(M, nb_, ntl, 128, NKV).transpose(0, 1, 3, 2, 4))
    MSK = np.zeros((128, 128), np.float32)
    for j in range(NKV):
        for h in range(c.NQ):
            MSK[:, j * c.NQ + h] = 1.0 if h // c.G == j else 0.0
    return K8, V8, SK, SV, MSK


def assemble(c: Cfg, xs, Kcs, Vcs, W, g1, g2):
    """Inputs of one layer for M rows. xs [M, H]; Kcs/Vcs: per row [NKV, POS, D];
    W as block_stream.assemble fp8 ({name: (codes uint8 [K, N], ws f32 [N])})."""
    import rope_synth
    M = c.M
    f32 = lambda a: np.ascontiguousarray(a, np.float32)
    inv = 1.0 / np.sqrt(D)
    KC = np.zeros((M, c.NKV, 0 if c.kv8 else c.S, D), np.float32)
    VC = np.zeros((M, c.NKV, 0 if c.kv8 else c.S, D), np.float32)
    for b in range(0 if c.kv8 else M):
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
    if c.kv8:
        K8, V8, SK, SV, MSK = kv8_cache(c, Kcs, Vcs)
        return [f32(xs), b8(cat("q", "k", "v")), f32(CS), b8(K8.reshape(M * c.NKV * D, c.S)),
                b8(V8.reshape(M * c.S, c.NKV * D)), b8(W["o"][0]), b8(W["g"][0]), b8(W["u"][0]), b8(W["d"][0]),
                np.ones((128, 128), np.float32), MSK, f32(R), f32(SK.reshape(M * c.NKV, c.S)),
                tiles(wsq, NTq), tiles(W["o"][1], c.KT), tiles(W["g"][1], c.FT), tiles(W["u"][1], c.FT),
                tiles(W["d"][1], c.KT), tiles(g1, c.KT), tiles(g2, c.KT), f32(SV.reshape(M * c.S, c.NKV))]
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
