#!/usr/bin/env python3
"""Static race / hazard regression check of every hand-scheduled engine stream (entry point; `tools/guards.py` runs it).

Part 1 (legacy, below): the DVE read-after-write rule on the class-A emitters and block builders.
Part 2 (`full_check`): tools/stream_check.py - a happens-before proof over PE / ACT / DVE / Pool / DMA queues for ~30
configs of batch_stream, prefill_stream / prefill_kv8, the head and the device-append graphs: cross-engine data races,
PSUM bank collisions (1004), DMA semaphore accounting, deadlocks, instruction / DMA caps; then a mutation test that
drops cross-engine waits one at a time (--mutate-all: every one; --no-mutate: skip).

--- Part 1: the DVE read-after-write rule.

Device finding (2026-12-16, qkv_rope_synth): the DVE engine does not
interlock read-after-write between its own instructions; an op can read an
SB range before an earlier DVE op has finished writing it. Rule: a DVE op
that reads bytes written by an earlier DVE op i must wait on SEM_DVE (6)
with a value >= the SEM_DVE count of some op k (i <= k < j) that bumps
SEM_DVE (completion is in order, so k done => i done).

This scans the DVE0.bin of every hand-built emitter (compiler-cloned
streams are out of scope: their semaphores come from neuronx-cc) and fails
on any unguarded RAW pair. Decoded operand layouts: op65 (src0 @16, src1
@32, dst @48), op67 (src @16, dst @48), op66/op72 (src @12, dst @44, DVE
pattern nums at +10), op73 memset (dst @44).

usage: python3 tools/ve_raw_check.py [--no-mutate | --mutate-all]       (exit 0 = clean)
"""
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SEM_DVE = 6


def _pat(b, off):
    addr = struct.unpack_from("<I", b, off)[0]
    nums = struct.unpack_from("<HHH", b, off + 10)
    return addr, 4 * nums[0] * nums[1] * nums[2]


def decode(stream: bytes):
    ops = []
    for o in range(0, len(stream), 64):
        b = stream[o:o + 64]
        op = b[0]
        wait = (b[5], struct.unpack_from("<I", b, 8)[0]) if b[4] == 5 else None
        upd = b[7] if b[6] == 19 else None
        reads, writes = [], []
        if op == 65:
            reads = [_pat(b, 16), _pat(b, 32)]
            writes = [_pat(b, 48)]
        elif op == 67:
            reads, writes = [_pat(b, 16)], [_pat(b, 48)]
        elif op in (66, 72):
            reads, writes = [_pat(b, 12)], [_pat(b, 44)]
        elif op == 73:
            writes = [(struct.unpack_from("<I", b, 44)[0], 4)]
        ops.append({"op": op, "wait": wait, "upd": upd, "reads": reads, "writes": writes,
                    "off": o})
    return ops


def overlap(a, b):
    return a[0] < b[0] + b[1] and b[0] < a[0] + a[1]


def check(stream: bytes):
    ops = decode(stream)
    cnt, c = [], 0
    for op in ops:
        c += op["upd"] == SEM_DVE
        cnt.append(c)
    bad = []
    for j, oj in enumerate(ops):
        for i in range(j):
            oi = ops[i]
            if not any(overlap(r, w) for r in oj["reads"] for w in oi["writes"]):
                continue
            ok = (oj["wait"] is not None and oj["wait"][0] == SEM_DVE and
                  any(ops[k]["upd"] == SEM_DVE and oj["wait"][1] >= cnt[k] for k in range(i, j)))
            if not ok:
                bad.append(f"op{oj['op']}@{oj['off']} reads what op{oi['op']}@{oi['off']} wrote "
                           f"(wait={oj['wait']})")
    return bad


SEM_ACT, SEM_PE, SEM_POOL = 4, 5, 3
OWNER = {SEM_PE: "PE0.bin", SEM_ACT: "Activation0.bin", SEM_DVE: "DVE0.bin", SEM_POOL: "Pool0.bin"}


def _heads(stream: bytes):
    """(wait, upd) of every 64-byte slot: wait = (sem, value) or None, upd = sem or None."""
    out = []
    for o in range(0, len(stream), 64):
        b = stream[o:o + 64]
        out.append(((b[5], struct.unpack_from("<I", b, 8)[0]) if b[4] == 5 else None, b[7] if b[6] == 19 else None))
    return out


def _guarantees(streams: dict, sem0: int):
    """guar[E][i] = largest count of semaphore `sem0` known to be complete once op i of engine E has issued (prefix
    maximum over the engine's own waits, followed through single-owner semaphores of the other engines)."""
    hd = {e: _heads(streams[e]) for e in OWNER.values() if e in streams}
    upd_ops = {e: {} for e in hd}                 # engine -> sem -> [op indices that bump it]
    for e, h in hd.items():
        for i, (_, u) in enumerate(h):
            if u is not None:
                upd_ops[e].setdefault(u, []).append(i)
    guar = {e: [0] * len(h) for e, h in hd.items()}
    changed = True
    while changed:
        changed = False
        for e, h in hd.items():
            run = 0
            for i, (w, _) in enumerate(h):
                if w is not None:
                    sem, val = w
                    if sem == sem0:
                        run = max(run, val)
                    elif sem in OWNER and OWNER[sem] in hd and 0 < val <= len(upd_ops[OWNER[sem]].get(sem, [])):
                        f = OWNER[sem]
                        run = max(run, guar[f][upd_ops[f][sem][val - 1]])
                if run != guar[e][i]:
                    guar[e][i] = run
                    changed = True
    return guar


def _raw_pairs(ops, guar_e, sem0, window=None):
    """window: only pairs at most `window` engine ops apart count (None = every earlier op)."""
    cnt, c = [], 0
    for op in ops:
        c += op["upd"] == sem0
        cnt.append(c)
    first_upd, nxt = {}, None
    for k in range(len(ops) - 1, -1, -1):
        if ops[k]["upd"] == sem0:
            nxt = k
        first_upd[k] = nxt
    bad = []
    for j, oj in enumerate(ops):
        if not oj["reads"]:
            continue
        for i in range(max(0, j - window) if window else 0, j):
            oi = ops[i]
            if not any(overlap(r, w) for r in oj["reads"] for w in oi["writes"]):
                continue
            k = first_upd[i]
            if k is None or k >= j or guar_e[j] < cnt[k]:
                bad.append(f"op{oj['op']}@{oj['off']} reads what op{oi['op']}@{oi['off']} wrote "
                           f"(wait={oj['wait']}, guaranteed >= {guar_e[j]}, need {cnt[k] if k is not None else '?'})")
    return bad


def check_hb(streams: dict):
    """Cross-engine version of `check` for the DVE: DVE op j may also be ordered after a DVE op i through ANOTHER
    engine (X waits SEM_DVE >= count(i), then j waits X's semaphore). Single-owner semaphores (PE / ACT / DVE / Pool,
    +1 per updating op) are followed; DMA queue semaphores are not (a wait on one guarantees nothing here)."""
    g = _guarantees(streams, SEM_DVE)
    return _raw_pairs(decode(streams["DVE0.bin"]), g["DVE0.bin"], SEM_DVE)


def decode_act(stream: bytes):
    """ACT ops (opcode 33): reads = source pattern (@16) + the per-partition scale / bias pointers (@36 / @40) when the
    op uses them; writes = destination pattern (@48)."""
    ops = []
    for o in range(0, len(stream), 64):
        b = stream[o:o + 64]
        wait = (b[5], struct.unpack_from("<I", b, 8)[0]) if b[4] == 5 else None
        upd = b[7] if b[6] == 19 else None
        reads, writes = [], []
        if b[0] == 33:
            reads = [_pat(b, 16)]
            if b[13] == 1:
                reads.append((struct.unpack_from("<I", b, 36)[0], 4))
            if not (b[12] == 1 and b[15] == 1):
                reads.append((struct.unpack_from("<I", b, 40)[0], 4))
            writes = [_pat(b, 48)]
        ops.append({"op": b[0], "wait": wait, "upd": upd, "reads": reads, "writes": writes, "off": o})
    return ops


ACT_WINDOW = 1


def check_act(streams: dict):
    """ACT has no read-after-write interlock either (device finding 2026-12-17: an ACT op reading, as scale_ptr, what the
    instruction right before it wrote: prefill_kv8.py comment 'not right behind alpha'). Only ADJACENT ACT instructions
    were seen to race (ops two apart do not: the block builders run correctly with such pairs), so the window is
    ACT_WINDOW = 1 instruction; widen it for a stricter check. Rule as for the DVE, over SEM_ACT."""
    g = _guarantees(streams, SEM_ACT)
    return _raw_pairs(decode_act(streams["Activation0.bin"]), g["Activation0.bin"], SEM_ACT, ACT_WINDOW)


def streams():
    """(name, DVE0.bin) of every hand-built DVE program."""
    import glm_synth
    import proj_res_synth
    import qkv_rope_synth
    import silu_synth
    out = []
    for n in (1024, 8192):
        out.append((f"silu_synth n={n}", silu_synth.synth_streams(n)["DVE0.bin"]))
    out.append(("qkv_rope_synth 2x512 RT5 VT1", qkv_rope_synth.build(2, 512, 5, 1)[0]["DVE0.bin"]))
    out.append(("proj_res_synth 2x512x512", proj_res_synth.build(2, 512, 512)[0]["DVE0.bin"]))
    out.append(("glm_synth 2x512x512", glm_synth.build(2, 512, 512, 3e38)[0]["DVE0.bin"]))
    try:
        import block_stream
        for name, st in block_stream.dve_streams_for_check():
            out.append((name, st))
    except ImportError:
        pass
    try:
        import block_synth
        for name, st in block_synth.dve_streams_for_check():
            out.append((name, st))
    except ImportError:
        pass
    with tempfile.TemporaryDirectory() as d:
        try:
            import nisa_probe  # noqa: F401
        except Exception:
            pass
    return out


def main():
    allowed = {
        # glm_synth (device-validated on glm-nocc, kept byte-identical): its
        # silu = gc*sig op reads gc written by the clamp ops; the order is
        # carried across engines (ACT sigmoid waits SEM_DVE after the clamps,
        # this op waits that ACT) - transitive, not visible to this check.
        "glm_synth 2x512x512",
    }
    fail = False
    for name, st in streams():
        bad = check(st)
        status = "OK" if not bad else ("ALLOWED (transitive)" if name in allowed else "FAIL")
        print(f"{name:32s} {status}")
        for x in bad:
            print("   ", x)
        fail |= bool(bad) and name not in allowed
    # serving builders (cross-engine ordering followed through the single-owner semaphores) + ACT adjacency rule
    import batch_stream as bt
    import prefill_stream as ps
    cases = []
    for name, c in (("batch_stream kv8 B2 S1024 K2", dict(M=2, kv8=True, S=1024, POS=1023)),
                    ("batch_stream kv8 B2 S1024 K2 pmask", dict(M=2, kv8=True, S=1024, POS=1023, pmask=True)),
                    ("batch_stream kv8 B2 S1024 K2 pmask dapp", dict(M=2, kv8=True, S=1024, POS=1023, pmask=True, dapp=True)),
                    ("batch_stream HEAD B2", dict(M=2, kv8=False, S=128, POS=127, head=True)),
                    ("batch_stream HEAD B8 dbglog", dict(M=8, kv8=False, S=128, POS=127, head=True, dbglog=True)),
                    ("batch_stream HEAD B8 cand", dict(M=8, kv8=False, S=128, POS=127, head=True, hcand=True)),
                    ("batch_stream HEAD B2 cand dbglog", dict(M=2, kv8=False, S=128, POS=127, head=True, hcand=True, dbglog=True)),
                    ("batch_stream f32 B2 S128 K2", dict(M=2, kv8=False, S=128, POS=127)),
                    ("batch_stream kv8 B16 S512 K1 alias", dict(M=16, kv8=True, S=512, POS=511, alias=True, b16={"gu", "rms", "o"}))):
        kw = dict(c)
        M = kw.pop("M")
        pm = kw.pop("pmask", False)
        extra = {k: kw.pop(k) for k in ("alias", "b16", "dapp", "head", "dbglog", "hcand") if k in kw}
        cfg = bt.Cfg(M, CH=512, H=5120, NQ=16, NKV=4, I=16384, eps=1e-5, theta=1e9, **kw)
        cfg.pmask = pm
        for k_, v_ in extra.items():
            setattr(cfg, k_, v_)
        cases.append((name, bt.build(cfg, layers=1 if "K1" in name else 2)[0]))
    for T0, S_ in ((0, 2048), (1920, 2048), (2048, 2560)):
        cases.append((f"prefill_stream kv8 T0={T0} K2", ps.build_layers(ps.Cfg(T0=T0, kv8=True, S=S_), 2)[0]))
    for name, st in cases:
        bd, ba = check_hb(st), check_act(st)
        print(f"{name:40s} DVE x-engine RAW {'OK' if not bd else 'FAIL'}   ACT adjacent RAW {'OK' if not ba else 'FAIL'}")
        for x in (bd + ba)[:6]:
            print("   ", x)
        fail |= bool(bd or ba)
    # the check must see what it claims to: an ACT instruction moved right behind the op whose output it reads as
    # scale_ptr is flagged (the 2026-12-17 device bug pattern)
    st = cases[-2][1]
    global ACT_WINDOW
    w0, ACT_WINDOW = ACT_WINDOW, 3
    far = check_act(st)
    ACT_WINDOW = w0
    import re
    if far:
        o_w, o_u = (int(x) for x in re.findall(r"@(\d+)", far[0])[::-1])
        act = bytearray(st["Activation0.bin"])
        use = act[o_u:o_u + 64]
        seg = act[o_w + 64:o_u]
        act[o_w + 64:o_u + 64] = use + seg
        mut = dict(st)
        mut["Activation0.bin"] = bytes(act)
        ok = len(check_act(mut)) > 0
        print(f"self-test: ACT use moved behind its producer is {'detected' if ok else 'NOT DETECTED'}")
        fail |= not ok
    fail |= full_check(sys.argv[1:])
    print("VE RAW CHECK FAIL" if fail else "VE RAW CHECK PASS")
    return 1 if fail else 0


def check_configs():
    """every config of the golden-hash set plus shapes that are only checked (long context, big batch, K = 8, the
    non-default PF_DQ=0 prefill): name -> stream builder."""
    import os
    import stream_hashes as sh
    import prefill_stream as ps
    cfgs = dict(sh.CONFIGS)
    cfgs.update({
        "batch kv8 B32 S128 K1 alias b16 ar16": sh.dec(32, 128, 1, alias=True, b16={"gu", "rms", "o"}, ar16=True),
        "batch kv8 B4 S8192 K1 pmask dapp": sh.dec(4, 8192, 1, pmask=True, dapp=True),
        "batch kv8 B2 S2048 K8 pmask dapp": sh.dec(2, 2048, 8, pmask=True, dapp=True),
        "batch kv8 B8 S2048 K5 pmask dapp": sh.dec(8, 2048, 5, pmask=True, dapp=True),
        "batch kv8 B4 S512 K2 dapp gin16 d": sh.dec(4, 512, 2, pmask=True, dapp=True, gin16={"d"}),
        "batch kv8 B16 S2048 K1 alias gin16": sh.dec(16, 2048, 1, pmask=True, dapp=True, alias=True, gin16={"q", "o", "h", "d"}),
        "batch kv8 B4 S2048 K2 dapp check": sh.dec(4, 2048, 2, pmask=True, dapp=True, dapp_guard="check"),
        "batch kv8 B16 S2048 K2 dapp alias gin16": sh.dec(16, 2048, 2, pmask=True, dapp=True, alias=True, gin16={"q", "o", "h", "d"}),
        "batch kv8 B2 S2048 K2 dapp gin16 kv ord": sh.dec(2, 2048, 2, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, kvopt={"ord"}),
        "batch kv8 B8 S1024 K1 dapp gin16 kv ord,mp,ra": sh.dec(8, 1024, 1, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, kvopt={"ord", "mp", "ra"}),
        "batch kv8 B4 S8192 K1 dapp kv ord,mp,ra": sh.dec(4, 8192, 1, pmask=True, dapp=True, kvopt={"ord", "mp", "ra"}),
        "batch kv8 B16 S2048 K1 dapp alias gin16 kv": sh.dec(16, 2048, 1, pmask=True, dapp=True, alias=True, gin16={"q", "o", "h", "d"}, kvopt={"ord", "mp", "ra"}),
        # row-group attention: partial groups (B = 2, 9, 12), two groups (16), long context, no mask / static append, one
        # chunk, the alias layout (B = 16 / 32), fp8 GEMM inputs, unsplit group DMAs
        "batch kv8 B9 S512 K2 dapp gin16 rowgroup": sh.dec(9, 512, 2, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
        "batch kv8 B4 S8192 K1 dapp gin16 rowgroup": sh.dec(4, 8192, 1, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
        "batch kv8 B16 S2048 K2 dapp gin16 rowgroup": sh.dec(16, 2048, 2, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
        "batch kv8 B16 S2048 K5 dapp gin16 rowgroup": sh.dec(16, 2048, 5, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
        "batch kv8 B16 S16384 K1 dapp gin16 rowgroup": sh.dec(16, 16384, 1, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
        "batch kv8 B16 S2048 K1 dapp alias gin16 rowgroup": sh.dec(16, 2048, 1, pmask=True, dapp=True, alias=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
        "batch kv8 B32 S2048 K2 dapp alias gin16 rowgroup": sh.dec(32, 2048, 2, pmask=True, dapp=True, alias=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
        "batch kv8 B2 S128 K2 rowgroup": sh.dec(2, 128, 2, attn="rowgroup"),
        "batch kv8 B4 S1024 K2 pmask rowgroup": sh.dec(4, 1024, 2, pmask=True, attn="rowgroup"),
        "batch kv8 B8 S1024 K1 dapp rowgroup fp8in nosplit": sh.dec(8, 1024, 1, pmask=True, dapp=True, attn="rowgroup", rg_dma="p1"),
        # odd batch sizes: odd M everywhere (PSUM transposes, rope tiles, rms / quantise columns), partial row groups
        "batch kv8 B3 S2048 K2 dapp gin16 kv": sh.dec(3, 2048, 2, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, kvopt={"ord", "mp", "ra"}),
        "batch kv8 B7 S2048 K5 dapp gin16 rowgroup": sh.dec(7, 2048, 5, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
        "batch kv8 B15 S2048 K2 dapp gin16 rowgroup": sh.dec(15, 2048, 2, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
        "batch kv8 B31 S2048 K2 dapp alias gin16 rowgroup": sh.dec(31, 2048, 2, pmask=True, dapp=True, alias=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
        "head B2 lm16": sh.head(2, gin16={"lm"}),
        "head B8 cand lm16": sh.head(8, hcand=True, gin16={"lm"}),
        "head B8 cand": sh.head(8, hcand=True),
        "head B16 cand lm16 dbglog": sh.head(16, hcand=True, gin16={"lm"}, dbglog=True),
        "head B8 w16": sh.head(8, hw16=True),
        "prefill kv8 T0=640 K5 S2048": sh.pf(640, 5, 2048),
        "prefill kv8 T0=8064 K2 S8192": sh.pf(8064, 2, 8192),
        "prefill kv8 T0=640 K5 S2048 fp8in": sh.pf(640, 5, 2048, **sh.FP8IN),
        "prefill kv8 T0=8064 K2 S8192 fp8in": sh.pf(8064, 2, 8192, **sh.FP8IN),
        # every kernel switch on (the default plus the opt-in bf16 all-reduce) and the partial sets of the lever table
        "prefill kv8 T0=640 K2 S2048 all switches": sh.pf(640, 2, 2048, gin16="q,o,h,d", ar16=1, csa=2, arsplit=1, rmsa=1),
        "prefill kv8 T0=16256 K1 S16384 all switches": sh.pf(16256, 1, 16384, gin16="q,o,h,d", ar16=1, csa=2, arsplit=1, rmsa=1),
        "prefill kv8 T0=16256 K1 S16384": sh.pf(16256, 1, 16384),
        "prefill kv8 T0=640 K2 S2048 g16": sh.pf(640, 2, 2048, gin16="q,o,h,d", ar16=0, csa=0, arsplit=0, rmsa=0),
        "prefill kv8 T0=640 K2 S2048 g16 q,o": sh.pf(640, 2, 2048, gin16="q,o", ar16=0, csa=0, arsplit=0, rmsa=0),
        "prefill kv8 T0=640 K2 S2048 g16 h,d ar16": sh.pf(640, 2, 2048, gin16="h,d", ar16=1, csa=0, arsplit=0, rmsa=0),
        "prefill kv8 T0=640 K2 S2048 g16 ar16 csa1": sh.pf(640, 2, 2048, gin16="q,o,h,d", ar16=1, csa=1, arsplit=0, rmsa=0),
        "prefill kv8 T0=640 K2 S2048 g16 csa2 split": sh.pf(640, 2, 2048, gin16="q,o,h,d", ar16=0, csa=2, arsplit=1, rmsa=0),
        "prefill kv8 T0=640 K2 S2048 g16 rmsa": sh.pf(640, 2, 2048, gin16="q,o,h,d", ar16=0, csa=0, arsplit=0, rmsa=1),
    })

    def pf_dq0(T0):
        def f():
            old = os.environ.get("PF_DQ")
            os.environ["PF_DQ"] = "0"
            try:
                return ps.build_layers(ps.Cfg(T0=T0, kv8=True, S=2048), 2)[0]
            finally:
                if old is None:
                    del os.environ["PF_DQ"]
                else:
                    os.environ["PF_DQ"] = old
        return f
    cfgs["prefill kv8 T0=0 K2 S2048 PF_DQ=0"] = pf_dq0(0)
    cfgs["prefill kv8 T0=1920 K2 S2048 PF_DQ=0"] = pf_dq0(1920)
    return cfgs


# drop-one-wait mutation: (config, sample size) of the default run; --mutate-all = every cross-engine wait of these
MUTATE = (("batch kv8 B2 S512 K2 pmask", 40), ("batch kv8 B8 S512 K2 pmask dapp", 40), ("head B2", 40), ("head B8 cand lm16", 40),
          ("batch kv8 B12 S1024 K2 pmask dapp gin16 rowgroup", 60), ("batch kv8 B4 S8192 K1 dapp gin16 rowgroup", 40),
          ("prefill kv8 T0=640 K1 S2048", 40), ("prefill kv8 T0=0 K1 S2048", 20))


def full_check(argv=()):
    """tools/stream_check.py over every serving builder: cross-engine data races (PE / ACT / DVE / Pool / DMA), PSUM bank
    collisions, DMA semaphore accounting, deadlocks, caps; then the mutation test (drop one cross-engine wait at a time:
    the checker must flag it unless the wait is redundant = every instruction's clock is unchanged without it)."""
    import time
    import stream_check as sc
    import stream_hashes as sh
    fail = False
    cfgs = check_configs()
    built = {}
    for name, f in cfgs.items():
        t0 = time.time()
        try:
            st = built[name] = f()
        except Exception as e:  # noqa: BLE001
            print(f"{name:42s} BUILD FAIL {e!r}"[:200])
            fail = True
            continue
        g = sc.Graph(st).clocks()
        errs = g.check()
        cnt = {k: len(v) // 64 for k, v in st.items()}
        print(f"{name:42s} happens-before {'OK' if not errs else 'FAIL'}  PE {cnt['PE0.bin']:6d} ACT {cnt['Activation0.bin']:5d} "
              f"DVE {cnt['DVE0.bin']:5d} Pool {cnt['Pool0.bin']:5d} instr, {g.ncarriers} carriers ({time.time() - t0:.1f} s)")
        for k, x in errs[:8]:
            print("   ", k, x)
        fail |= bool(errs)
    if "--no-mutate" in argv:
        return fail
    tot = det = red = 0
    for name, ns in MUTATE:
        st = built.get(name) or (sh.pf(int(name.split("T0=")[1].split()[0]), 1, 2048)() if name.startswith("prefill") else None)
        if st is None:
            continue
        t0 = time.time()
        r = sc.mutate(st, sample=None if "--mutate-all" in argv else ns)
        nr = r["total"] - r["redundant"]
        print(f"mutation {name:34s} {r['total']:5d} cross-engine waits dropped: {r['redundant']:4d} redundant, "
              f"{r['detected']:4d} / {nr} of the rest detected, {len(r['missed'])} slack ({time.time() - t0:.0f} s)")
        for s_ in r["missed"][:10 if "--mutate-all" not in argv else 1000]:
            print("    slack (no modelled data dependency needs it)", s_)
        tot, det, red = tot + r["total"], det + r["detected"], red + r["redundant"]
    # "slack" = the clocks change but no pair of instructions that share bytes becomes unordered: the wait orders more
    # than any data dependency needs (e.g. the head's "all consumers of the row buffer" wait where one consumer reads
    # it), or it guards something the model does not contain (KV8_WAIT_FIRST: status 1204 without it, cause unknown).
    # The run fails if the checker goes blind (detection below 90 % of the non-redundant waits).
    print(f"mutation total: {det} / {tot - red} non-redundant dropped waits detected ({red} redundant of {tot})")
    if tot - red and det < 0.9 * (tot - red):
        print("mutation detection below 90 %: the checker lost coverage")
        fail = True
    return fail


if __name__ == "__main__":
    sys.exit(main())
