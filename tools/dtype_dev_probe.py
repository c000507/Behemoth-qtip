#!/usr/bin/env python3
"""Device probe of the bf16 / fp8 tile paths on ACT and DVE (trn1).

    python3 tools/dtype_dev_probe.py WORKDIR

A [128, 256] f32 in. Ops (each result written as f32 unless noted):
  o0  ACT copy A -> bf16 (out_dtype 6) .......... then DVE bf16+bf16 -> f32 = 2*bf16(A)   [TT in 0x66]
  o1  ACT copy bf16 -> f32 with in byte 0xA6 ..... = bf16(A)  (in dtype = low nibble?)
  o2  ACT copy bf16 -> f32 with in byte 0x6A ..... = bf16(A)  (in dtype = high nibble?)
  o3  DVE tensor_scalar bf16 -> f32 (in 6) ....... = bf16(A)
  o4  ACT copy A -> fp8 (out 14), then DVE TT fp8+fp8 -> f32 (in 0xEE) = 2*fp8(A*16)
  o5  DVE TT f32 -> bf16 out (out 6), read back by DVE as bf16 -> f32 = bf16(A) via DVE rounding
Rounding of the casts (RNE vs truncation) is reported.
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
from batch_stream import flat, pat  # noqa: E402

N = 256
BF16, FP8 = 6, 14


def tt(src0, src1, dst, k, alu, in_dt, out_dt, wait=None, upd=None):
    b = bytearray(64)
    g._head(b, 65, wait, upd)
    b[12], b[13], b[14], b[15] = in_dt, out_dt, alu, 128
    pat(b, 16, src0, *flat(k))
    pat(b, 32, src1, *flat(k))
    pat(b, 48, dst, *flat(k))
    return bytes(b)


def ts(src, dst, k, in_dt, out_dt, wait=None, upd=None):
    b = bytearray(n.ts(src, dst, k, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, wait=wait, upd=upd))
    b[32], b[33] = in_dt, out_dt
    return bytes(b)


def act(src, dst, k, in_byte, out_dt, wait=None, scale=1.0):
    b = bytearray(n.act(src, dst, k, n.F_COPY, wait=wait, upd=n.SEM_ACT, scale=scale))
    b[32], b[33] = in_byte, out_dt
    return bytes(b)


def emit(out):
    A = 0x4000 + 64
    R = [A + 4 * N * (1 + i) for i in range(6)]            # f32 results o0..o5
    BB = A + 4 * N * 8                                       # bf16 scratch (2 B / elem)
    F8 = BB + 2 * N + 64                                     # fp8 scratch
    B2 = F8 + N + 64                                         # second bf16 scratch
    pool = bytearray(g.PROLOGUE)
    pool += g.dma(8, g.hbm(0), (4 * N, 1, 128, 1), g.sbuf(A), (g.PART_STRIDE, 1, 128, 1), 4 * N)
    P_act = bytearray(g.PROLOGUE) + g.slot(35)
    ve = n.VeChain(0x4000)
    nact = 0

    def a_(ins):
        nonlocal nact
        P_act.extend(ins)
        nact += 1
        return nact
    a1 = a_(act(A, BB, N, 0xAA, BF16, wait=(8, 16)))                     # f32 -> bf16
    a2 = a_(act(BB, R[1], N, 0xA6, g.FP32, wait=(n.SEM_ACT, a1)))        # bf16 -> f32, in = low nibble
    a3 = a_(act(BB, R[2], N, 0x6A, g.FP32, wait=(n.SEM_ACT, a2)))        # bf16 -> f32, in = high nibble
    a4 = a_(act(A, F8, N, 0xAA, FP8, wait=(n.SEM_ACT, a3), scale=16.0))  # f32 -> fp8 (x16)
    ve.op(lambda wait=None, upd=None: tt(BB, BB, R[0], N, n.ALU_ADD, 0x66, g.FP32, wait, upd), ext=(n.SEM_ACT, a4))
    ve.op(lambda wait=None, upd=None: ts(BB, R[3], N, BF16, g.FP32, wait, upd))
    ve.op(lambda wait=None, upd=None: tt(F8, F8, R[4], N, n.ALU_ADD, 0xEE, g.FP32, wait, upd))
    ve.op(lambda wait=None, upd=None: tt(A, A, B2, N, n.ALU_MAX, 0xAA, BF16, wait, upd))        # max(A,A)=A -> bf16
    ve.op(lambda wait=None, upd=None: ts(B2, R[5], N, BF16, g.FP32, wait, upd))
    pool += g.dma(9, g.sbuf(R[0]), (g.PART_STRIDE, 1, 128, 1), g.hbm(1), (4 * 6 * N, 1, 128, 1), 4 * 6 * N,
                  wait=(n.SEM_DVE, ve.n))
    pool += g.slot(164, wait=(9, 16))
    blank = g.PROLOGUE
    streams = {"PE0.bin": blank, "Activation0.bin": bytes(P_act), "DVE0.bin": bytes(ve.buf), "Pool0.bin": bytes(pool),
               "SP0.bin": blank}
    sp = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": g.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}], "id": 0, "queue": "qSPSpillReload0",
        "semaphore": 24}
    return qr.container(out, streams, sp, [(128, N)], [(128, 6 * N)], "dtprobe", act_set="exp")


def bf16_rne(a):
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return ((((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32)).view(np.float32)


def bf16_trunc(a):
    return (np.asarray(a, np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32)


def main(work: Path):
    from hip_frontend import decode_e4m3, encode_e4m3
    plan = work / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    A = (np.random.default_rng(5).standard_normal((128, N)) * 3).astype(np.float32)
    A.tofile(plan / "A.bin")
    (plan / "dtprobe.neff").write_bytes(emit(work / "e").read_bytes())
    (plan / "plan.txt").write_text(f"buf A {A.nbytes} A.bin\nbuf O {6 * A.nbytes}\n"
                                   "step dtprobe.neff input0=A output0=O\nout O\niters 3\n")
    neffchain_run.run(plan, work / "out", timeout=300)
    O = np.fromfile(work / "out" / "O", np.float32).reshape(128, 6, N)
    rne, tr = bf16_rne(A), bf16_trunc(A)

    def which(o, base):
        if np.array_equal(o, base(rne)):
            return "EXACT (bf16 cast = round to nearest even)"
        if np.array_equal(o, base(tr)):
            return "EXACT (bf16 cast = truncation)"
        return f"WRONG max|d| vs RNE {np.abs(o - base(rne)).max():.3e}"
    print("o0 ACT f32->bf16, DVE bf16+bf16 -> f32:", which(O[:, 0], lambda b: 2 * b))
    print("o1 ACT bf16->f32, in byte 0xA6:        ", which(O[:, 1], lambda b: b))
    print("o2 ACT bf16->f32, in byte 0x6A:        ", which(O[:, 2], lambda b: b))
    print("o3 DVE tensor_scalar bf16 -> f32:      ", which(O[:, 3], lambda b: b))
    f8 = decode_e4m3(encode_e4m3(A * 16)).astype(np.float32)
    print("o4 ACT f32->fp8, DVE fp8+fp8 -> f32:   ",
          "EXACT" if np.array_equal(O[:, 4], 2 * f8) else
          f"diff (vs host e4m3 RNE) max|d| {np.abs(O[:, 4] - 2 * f8).max():.3e}, "
          f"{int((O[:, 4] != 2 * f8).sum())} of {f8.size} differ")
    print("o5 DVE f32->bf16 out, DVE bf16 -> f32: ", which(O[:, 5], lambda b: b))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
