#!/usr/bin/env python3
"""Native fp8 (E4M3) PE matmul probe, glm-style program (one k-tile).

    y^T[n, m] = sum_k W[k, n] * x[m, k],  K = N = 128, M = 4
    W fp8 [128 k-partitions, 128 bytes], x^T fp8 [128 k-partitions, 4 bytes]
    -> PSUM f32 [128 n, 4] -> ACT copy -> SB -> DMA out f32 [128, 4]

fp8_synth.py (patched fp32 matmul) runs but returns zeros/NaN. This probe
rebuilds the fp8 matmul from the glm_synth builders and tries the open
encoding questions one variant per graph:
  * LW/MM in_dtype byte 32 = 14 (FP8_EXP4), byte 33 (fp32 pass / "b1") = 0
  * LW src_end = tile start + 127 bytes (the dec1 serving oracle's LW
    addresses end in ..7f), num = 128 elements
  * accumulate flags: one pass with start|end (3) vs the fp32 two-pass form
  * moving data fp8 vs fp32 (mixed)
usage: python3 tools/fp8_pe_probe.py WORKDIR
"""
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neffchain_run  # noqa: E402
import nisa as n  # noqa: E402
from direct_plan import ChainPlan, read_out  # noqa: E402
from hip_frontend import decode_e4m3, encode_e4m3  # noqa: E402
from qkv_rope_synth import container  # noqa: E402

FP8 = 14
M = 4
W_SB, X_SB, XF_SB, Y_SB = n.SCRATCH0 + 0x1000, n.SCRATCH0 + 0x2000, n.SCRATCH0 + 0x2100, n.SCRATCH0 + 0x2200
P_Y = n.PSUM + n.BANK


def lw(src_end, num, dtype, mode, step=-1):
    b = bytearray(n.ldweights(src_end, num, 128, 128, mode))
    b[32], b[33] = dtype, mode
    struct.pack_into("<h", b, 20, step)
    return bytes(b)


def mm(a, nmov, dtype, mode, acc, upd=None):
    b = bytearray(n.matmul(a, nmov, 128, 128, mode, acc, P_Y, M, upd=upd))
    b[32], b[33] = dtype, mode
    return bytes(b)


def dma_in(sem, idx, rowbytes, dst, tag):
    b = bytearray(n.dma(sem, n.hbm(idx), (rowbytes, 1, 128, 1), n.sbuf(dst),
                        (n.PART_STRIDE, 1, 128, 1), rowbytes))
    b[62], b[63] = tag, tag
    return bytes(b)


VARIANTS = {
    # name: (pe-builder) - returns list of instructions after the input waits
    "fp8_1pass_acc3": lambda: [lw(W_SB + 127, 128, FP8, 0), mm(X_SB, M, FP8, 0, 3, n.SEM_PE)],
    "fp8_1pass_acc3_mode3": lambda: [lw(W_SB + 127, 128, FP8, 0), mm(X_SB, M, FP8, 3, 3, n.SEM_PE)],
    "fp8_2pass_b1_0": lambda: [lw(W_SB + 127, 128, FP8, 0), mm(X_SB, M, FP8, 0, 1),
                               lw(W_SB + 127, 128, FP8, 0), mm(X_SB, M, FP8, 0, 2, n.SEM_PE)],
    "fp8_w_fp32_x_acc3": lambda: [lw(W_SB + 127, 128, FP8, 0), mm(XF_SB, M, n.FP32, 0, 3, n.SEM_PE)],
    "fp8_lw_words32": lambda: [lw(W_SB + 124, 32, FP8, 0), mm(X_SB, M, FP8, 0, 3, n.SEM_PE)],
}


def main(work: Path):
    rng = np.random.default_rng(3)
    Wf = rng.standard_normal((128, 128)).astype(np.float32)
    Xf = rng.standard_normal((M, 128)).astype(np.float32)
    Wq, Xq = encode_e4m3(Wf).astype(np.uint8), encode_e4m3(Xf).astype(np.uint8)
    if "--highcodes" in sys.argv:      # weight codes over the whole OCP range incl. 0x78..0x7e (>= 256)
        Wq = rng.integers(0, 0x7f, (128, 128)).astype(np.uint8) | (rng.integers(0, 2, (128, 128)) * 0x80).astype(np.uint8)
        Xq = encode_e4m3(Xf * 0.01).astype(np.uint8)
    W8, X8 = decode_e4m3(Wq).astype(np.float64), decode_e4m3(Xq).astype(np.float64)
    ref = (X8 @ W8).T                                        # [n, m]
    p = ChainPlan(work / "plan")
    p.buf("w", init=np.frombuffer(np.ascontiguousarray(Wq).tobytes(), np.float32))      # [128 k, 128 B]
    p.buf("x", init=np.frombuffer(np.ascontiguousarray(Xq.T).tobytes(), np.float32))    # [128 k, 4 B]
    p.buf("xf", init=np.ascontiguousarray(X8.T, np.float32))                             # [128 k, 4] f32
    for name, body in VARIANTS.items():
        pe = bytearray(n.PROLOGUE)
        pe += n.slot(160, wait=(n.SEM_DMA0, 16))
        pe += n.slot(160, wait=(n.SEM_DMA0 + 1, 16))
        pe += n.slot(160, wait=(n.SEM_DMA0 + 2, 16))
        for ins in body():
            pe += ins
        act = bytearray(n.PROLOGUE) + n.slot(35)
        act += n.act(P_Y, Y_SB, M, n.F_COPY, wait=(n.SEM_PE, 1), upd=n.SEM_ACT)
        pool = bytearray(n.PROLOGUE)
        pool += dma_in(n.SEM_DMA0, 0, 128, W_SB, FP8)
        pool += dma_in(n.SEM_DMA0 + 1, 1, 4, X_SB, FP8)
        pool += dma_in(n.SEM_DMA0 + 2, 2, 16, XF_SB, n.FP32)
        pool += n.dma(n.SEM_DMA0 + 3, n.sbuf(Y_SB), (n.PART_STRIDE, 1, 128, 1), n.hbm(3), (16, 1, 128, 1),
                      16, wait=(n.SEM_ACT, 1))
        pool += n.slot(164, wait=(n.SEM_DMA0 + 3, 16))[:32] + bytes(32)
        streams = {"PE0.bin": bytes(pe), "Activation0.bin": bytes(act),
                   "DVE0.bin": bytes(n.PROLOGUE), "Pool0.bin": bytes(pool),
                   "SP0.bin": bytes(n.PROLOGUE)}
        sp = {"#comment": "none", "desc": [], "id": 0, "queue": "qSPSpillReload0", "semaphore": n.SEM_IDENT}
        neff = container(p.root / f"_{name}", streams, sp, [(128, 32), (128, 1), (128, 4)], (128, 4),
                         name, act_set="exp")
        shutil.copy(neff, p.root / f"{name}.neff")
        shutil.rmtree(p.root / f"_{name}")
        p.buf(f"y_{name}", 128 * M * 4)
        p.step(p.root / f"{name}.neff", ["w", "x", "xf"], [f"y_{name}"])
        p.out(f"y_{name}")
    p.write(iters=1)
    neffchain_run.run(p.root, work / "out", timeout=600)
    for name in VARIANTS:
        try:
            y = read_out(work / "out", f"y_{name}", (128, M)).astype(np.float64)
        except FileNotFoundError:
            print(f"{name:24s} NO OUTPUT")
            continue
        fin = np.isfinite(y)
        d = np.abs(np.where(fin, y, 0) - ref).max() / np.abs(ref).max()
        cor = np.corrcoef(np.where(fin, y, 0).ravel(), ref.ravel())[0, 1]
        ratio = (y[fin] * ref[fin]).sum() / max((ref[fin] ** 2).sum(), 1e-30)
        print(f"{name:24s} rel {d:.2e} corr {cor:+.4f} scale {ratio:.4f} nonfinite {(~fin).sum()}")
        if "--highcodes" in sys.argv and name == "fp8_1pass_acc3":
            # which decode explains the result: OCP (max 448) vs IEEE-style (0x78.. = inf/nan)
            hi = (Wq & 0x7f) >= 0x78
            Wo = W8.copy(); Wo[hi] = 0.0
            print("   rows with no high code, rel:", end=" ")
            ok_cols = ~hi.any(axis=0)
            print(np.abs(y[ok_cols] - ref[ok_cols]).max() / np.abs(ref[ok_cols]).max() if ok_cols.any() else "n/a",
                  "| treat high codes as 0, rel:", np.abs(y - (X8 @ Wo).T).max() / np.abs(ref).max())


if __name__ == "__main__":
    main(Path([a for a in sys.argv[1:] if not a.startswith("--")][0]))
