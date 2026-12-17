#!/usr/bin/env python3
"""Device probe: DVE TENSOR_TENSOR with mixed input dtypes (byte 12 nibbles).

    python3 tools/mixed_probe.py WORKDIR

A, B f32 [128, 256]; AB = ACT cast A -> bf16.
  o0 TT(AB, B) add, byte 12 = 0x6A        o1 TT(AB, B) add, byte 12 = 0xA6
  o2 TT(B, AB) add, byte 12 = 0x6A        o3 TT(B, AB) add, byte 12 = 0xA6
Expected bf16(A) + B for the right nibble order.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dtype_dev_probe as dp  # noqa: E402
import glm_synth as g  # noqa: E402
import neffchain_run  # noqa: E402
import nisa as n  # noqa: E402
import qkv_rope_synth as qr  # noqa: E402

N = 256


def emit(out):
    A = 0x4000 + 64
    Bv = A + 4 * N
    R = [Bv + 4 * N * (1 + i) for i in range(4)]
    AB = R[3] + 4 * N
    pool = bytearray(g.PROLOGUE)
    pool += g.dma(8, g.hbm(0), (4 * N, 1, 128, 1), g.sbuf(A), (g.PART_STRIDE, 1, 128, 1), 4 * N)
    pool += g.dma(9, g.hbm(1), (4 * N, 1, 128, 1), g.sbuf(Bv), (g.PART_STRIDE, 1, 128, 1), 4 * N)
    pa = bytearray(g.PROLOGUE) + g.slot(35)
    pa += dp.act(A, AB, N, 0xAA, dp.BF16, wait=(8, 16))
    ve = n.VeChain(0x4000)
    for i, (s0, s1, byte) in enumerate(((AB, Bv, 0x6A), (AB, Bv, 0xA6), (Bv, AB, 0x6A), (Bv, AB, 0xA6))):
        ve.op(lambda wait=None, upd=None, s0=s0, s1=s1, byte=byte, i=i: dp.tt(s0, s1, R[i], N, n.ALU_ADD, byte, g.FP32,
                                                                              wait, upd),
              ext=(n.SEM_ACT, 1) if i == 0 else ((9, 16) if i == 1 else None))
    pool += g.slot(160, wait=(n.SEM_DVE, ve.n))
    pool += g.dma(10, g.sbuf(R[0]), (g.PART_STRIDE, 1, 128, 1), g.hbm(2), (4 * 4 * N, 1, 128, 1), 4 * 4 * N)
    pool += g.slot(164, wait=(10, 16))
    blank = g.PROLOGUE
    streams = {"PE0.bin": blank, "Activation0.bin": bytes(pa), "DVE0.bin": bytes(ve.buf), "Pool0.bin": bytes(pool),
               "SP0.bin": blank}
    sp = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": g.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}], "id": 0, "queue": "qSPSpillReload0",
        "semaphore": 24}
    return qr.container(out, streams, sp, [(128, N), (128, N)], [(128, 4 * N)], "mixprobe", act_set="exp")


def main(work: Path):
    plan = work / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    A = (rng.standard_normal((128, N)) * 3).astype(np.float32)
    B = (rng.standard_normal((128, N)) * 3).astype(np.float32)
    A.tofile(plan / "A.bin")
    B.tofile(plan / "B.bin")
    (plan / "mixprobe.neff").write_bytes(emit(work / "e").read_bytes())
    (plan / "plan.txt").write_text(f"buf A {A.nbytes} A.bin\nbuf B {B.nbytes} B.bin\nbuf O {4 * A.nbytes}\n"
                                   "step mixprobe.neff input0=A,input1=B output0=O\nout O\niters 3\n")
    neffchain_run.run(plan, work / "out", timeout=300)
    O = np.fromfile(work / "out" / "O", np.float32).reshape(128, 4, N)
    exp = dp.bf16_rne(A) + B
    for i, nm in enumerate(("TT(bf16,f32) 0x6A", "TT(bf16,f32) 0xA6", "TT(f32,bf16) 0x6A", "TT(f32,bf16) 0xA6")):
        d = np.abs(O[:, i] - exp).max()
        print(f"o{i} {nm}: max|d| vs bf16(A)+B = {d:.3e}", "EXACT" if d == 0 else "")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
