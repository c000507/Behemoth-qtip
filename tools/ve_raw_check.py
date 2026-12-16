#!/usr/bin/env python3
"""Static regression check for the DVE read-after-write rule.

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

usage: python3 tools/ve_raw_check.py        (exit 0 = clean)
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
    print("VE RAW CHECK FAIL" if fail else "VE RAW CHECK PASS")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
