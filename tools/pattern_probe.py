#!/usr/bin/env python3
"""DVE access patterns with a zero stride (broadcast operands), trn1.

    python3 tools/pattern_probe.py WORKDIR [M NT]

A [128, NT*M] (column t*M + m), W [128, NT], Q [128, M]:
  out0 = A * W[:, t]   (in1 steps (0, 1) counts (M, NT): W repeated along m)
  out1 = A * Q[:, m]   (in1 steps (1, 0) counts (M, NT): Q repeated along t)
one TENSOR_TENSOR op each, both checked bit-exactly against numpy.
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glm_synth as g  # noqa: E402
import neffchain_run  # noqa: E402
import nisa as n  # noqa: E402
import qkv_rope_synth as qr  # noqa: E402


def pat(b, off, addr, steps, nums):
    struct.pack_into("<IhHHHHH", b, off, addr, steps[0], steps[1], steps[2], nums[0], nums[1], nums[2])


def tt3(src0, p0, src1, p1, dst, pd, alu, wait=None, upd=None):
    """TENSOR_TENSOR (op65) with explicit 3-D patterns p = (steps, nums)."""
    b = bytearray(64)
    g._head(b, 65, wait, upd)
    b[12], b[13], b[14], b[15] = 0xAA, g.FP32, alu, 128
    pat(b, 16, src0, *p0)
    pat(b, 32, src1, *p1)
    pat(b, 48, dst, *pd)
    return bytes(b)


def emit(out, M, NT):
    A, W, Q, O0, O1 = 0x4000 + 64, None, None, None, None
    W = A + 4 * NT * M
    Q = W + 4 * NT
    O0 = Q + 4 * M
    O1 = O0 + 4 * NT * M
    assert O1 + 4 * NT * M < g.IDENT
    rb = lambda nf: 4 * nf
    pool = bytearray(g.PROLOGUE)
    for i, (addr, nf) in enumerate(((A, NT * M), (W, NT), (Q, M))):
        pool += g.dma(8, g.hbm(i), (rb(nf), 1, 128, 1), g.sbuf(addr), (g.PART_STRIDE, 1, 128, 1), rb(nf))
    ve = n.VeChain(0x4000)
    flat = ((1, 1, 1), (NT * M, 1, 1))
    ve.op(lambda wait=None, upd=None: tt3(A, flat, W, ((0, 1, 1), (M, NT, 1)), O0, flat, n.ALU_MUL, wait, upd),
          ext=(8, 48))
    ve.op(lambda wait=None, upd=None: tt3(A, flat, Q, ((1, 0, 1), (M, NT, 1)), O1, flat, n.ALU_MUL, wait, upd))
    for j, addr in enumerate((O0, O1)):
        pool += g.dma(9, g.sbuf(addr), (g.PART_STRIDE, 1, 128, 1), g.hbm(3 + j), (rb(NT * M), 1, 128, 1),
                      rb(NT * M), wait=(n.SEM_DVE, ve.n))
    pool += g.slot(164, wait=(9, 32))
    blank = g.PROLOGUE
    streams = {"PE0.bin": blank, "Activation0.bin": blank, "DVE0.bin": bytes(ve.buf), "Pool0.bin": bytes(pool),
               "SP0.bin": blank}
    sp = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": g.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}], "id": 0, "queue": "qSPSpillReload0",
        "semaphore": 24}
    return qr.container(out, streams, sp, [(128, NT * M), (128, NT), (128, M)], [(128, NT * M), (128, NT * M)],
                        "patprobe", act_set="exp")


def main(work: Path, M=16, NT=40):
    plan = work / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    A = rng.standard_normal((128, NT * M)).astype(np.float32)
    W = rng.standard_normal((128, NT)).astype(np.float32)
    Q = rng.standard_normal((128, M)).astype(np.float32)
    for nm, a in (("A", A), ("W", W), ("Q", Q)):
        a.tofile(plan / f"{nm}.bin")
    (plan / "patprobe.neff").write_bytes(emit(work / "e", M, NT).read_bytes())
    (plan / "plan.txt").write_text(
        f"buf A {A.nbytes} A.bin\nbuf W {W.nbytes} W.bin\nbuf Q {Q.nbytes} Q.bin\nbuf O0 {A.nbytes}\nbuf O1 {A.nbytes}\n"
        "step patprobe.neff input0=A,input1=W,input2=Q output0=O0,output1=O1\nout O0\nout O1\niters 5\n")
    neffchain_run.run(plan, work / "out", timeout=300)
    o0 = np.fromfile(work / "out" / "O0", np.float32).reshape(128, NT * M)
    o1 = np.fromfile(work / "out" / "O1", np.float32).reshape(128, NT * M)
    e0 = (A.reshape(128, NT, M) * W[:, :, None]).reshape(128, -1)
    e1 = (A.reshape(128, NT, M) * Q[:, None, :]).reshape(128, -1)
    for nm, o, e in (("W repeated along m (steps 0,1)", o0, e0), ("Q repeated along t (steps 1,0)", o1, e1)):
        print(nm, "EXACT" if np.array_equal(o, e) else f"WRONG max|d| {np.abs(o - e).max():.3e}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(Path(a[0]), *(int(x) for x in a[1:3]))
