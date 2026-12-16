#!/usr/bin/env python3
"""Fused projection + residual as ONE NEFF graph (class A, no neuronx-cc).

    out[M, N] = xres[M, N] + a[M, K] @ W[K, N]

Same building blocks as qkv_rope_synth (glm_synth instruction builders):
  Pool  DMA a -> SB (M partitions), W -> SB (128 partitions), xres -> SB (M
        partitions), out SB -> HBM
  PE    a^T (identity transposes, bank 0); xres^T (bank 1); per 128-col tile
        t: P^T = W_t^T a^T accumulated over k-tiles (bank 2 + 4*M*t); after
        DVE: transpose r tiles back into [M, 128] slots (banks 3..)
  ACT   a^T copy, xres^T copy, P^T copy, output bank copies
  DVE   r = P^T + xres^T (128 partitions x NT*M)
Used for the attention o-proj + residual (h1 = x + attn @ Wo).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glm_synth as g  # noqa: E402
from qkv_rope_synth import ALU_ADD, container  # noqa: E402


def layout(M, K, N):
    KT, NT = K // 128, N // 128
    if not (2 <= M <= 128) or K % 128 or N % 128:
        raise ValueError("M in 2..128, K/N multiples of 128")
    if 4 * M * max(KT, NT) > g.BANK or 4 * N > g.BANK * (g.NBANKS - 3):
        raise ValueError("PSUM overflow")
    a = g.IDENT - 4 * K
    xr = a - 4 * N
    w = xr - KT * 4 * N
    s = g.SCRATCH0 + 64
    lay = {"a": a, "xr": xr, "w": w}
    for name, size in (("aT", KT * M), ("xrT", NT * M), ("PT", NT * M), ("r", NT * M),
                       ("out", N)):
        lay[name] = s
        s += -(-4 * size // 64) * 64
    if s > w:
        raise ValueError("SB overflow")
    banks = [g.PSUM + g.BANK * i for i in range(g.NBANKS)]
    lay["p_aT"], lay["p_xrT"], lay["p_P"], lay["p_out"] = banks[0], banks[1], banks[2], banks[3:]
    return lay


def build(M, K, N):
    KT, NT = K // 128, N // 128
    lay = layout(M, K, N)
    pe, act, dve, pool = (bytearray(g.PROLOGUE) for _ in range(4))
    sp = bytearray(g.PROLOGUE) + g.dma_trigger("qSPSpillReload0")
    act += g.slot(35)
    st = {"pe": 0, "act": 0, "dve": 0}
    S_A, S_W, S_X, S_OUT = g.SEM_DMA0, g.SEM_DMA0 + 1, g.SEM_DMA0 + 2, g.SEM_DMA0 + 3

    def pe_group(pairs, wait_first, rows, cols, n, dst, dn, mm_mode, transpose, signal=True):
        nonlocal pe
        steps = [(lw, a, p) for lw, a in pairs for p in (1, 2)]
        for i, (lw, a, p) in enumerate(steps):
            pe += g.ldweights(lw, cols, rows, cols, p, wait=wait_first if i == 0 else None)
            if transpose:
                acc = 1 if p == 1 else 2
            else:
                acc = 1 if i == 0 else (2 if i == len(steps) - 1 else 0)
            last = signal and i == len(steps) - 1
            pe += g.matmul(a, n, rows, cols, mm_mode, acc, dst, dn, upd=g.SEM_PE if last else None)
        st["pe"] += 1 if signal else 0

    pe += g.slot(160, wait=(g.SEM_IDENT, 16))
    for kt in range(KT):          # a^T
        pe_group([(lay["a"] + 512 * kt + 0x1FC, g.IDENT)], (S_A, 16) if kt == 0 else None,
                 M, 128, M, lay["p_aT"] + 4 * M * kt, M, 2, True, signal=kt == KT - 1)
    act += g.activate(lay["p_aT"], lay["aT"], KT * M, g.ACT_COPY, wait=(g.SEM_PE, st["pe"]), upd=g.SEM_ACT)
    st["act"] += 1
    aT_ready = st["act"]
    for t in range(NT):           # xres^T
        pe_group([(lay["xr"] + 512 * t + 0x1FC, g.IDENT)], (S_X, 16) if t == 0 else None,
                 M, 128, M, lay["p_xrT"] + 4 * M * t, M, 2, True, signal=t == NT - 1)
    act += g.activate(lay["p_xrT"], lay["xrT"], NT * M, g.ACT_COPY, wait=(g.SEM_PE, st["pe"]),
                      upd=g.SEM_ACT)
    st["act"] += 1
    pe += g.slot(160, wait=(S_W, 16))
    for t in range(NT):           # P^T
        pairs = [(lay["w"] + kt * 4 * N + t * 512 + 0x1FC, lay["aT"] + 4 * M * kt) for kt in range(KT)]
        pe_group(pairs, (g.SEM_ACT, aT_ready) if t == 0 else None, 128, 128, M,
                 lay["p_P"] + 4 * M * t, M, 3, False, signal=t == NT - 1)
    act += g.activate(lay["p_P"], lay["PT"], NT * M, g.ACT_COPY, wait=(g.SEM_PE, st["pe"]), upd=g.SEM_ACT)
    st["act"] += 1
    dve += g.tensor_tensor(lay["PT"], lay["xrT"], lay["r"], NT * M, ALU_ADD,
                           wait=(g.SEM_ACT, st["act"]), upd=g.SEM_DVE)
    st["dve"] += 1
    for t in range(NT):           # back to [M, 128] slots
        pe_group([(lay["r"] + 4 * M * t + 4 * M - 4, g.IDENT)], (g.SEM_DVE, st["dve"]) if t == 0 else None,
                 128, M, 128, lay["p_out"][t // 4] + 512 * (t % 4), 128, 2, True, signal=t == NT - 1)
    for b in range((NT + 3) // 4):
        cols = 128 * min(4, NT - 4 * b)
        act += g.activate(lay["p_out"][b], lay["out"] + 4 * 512 * b, cols, g.ACT_COPY, nch=M,
                          wait=(g.SEM_PE, st["pe"]) if b == 0 else None, upd=g.SEM_ACT)
        st["act"] += 1

    ra, rn = 4 * K, 4 * N
    pool += g.dma(S_A, g.hbm(0), (ra, 1, M, 1), g.sbuf(lay["a"]), (g.PART_STRIDE, 1, M, 1), ra)
    pool += g.dma(S_W, g.hbm(1), (128 * rn, rn, K // 128, 128), g.sbuf(lay["w"]),
                  (rn, g.PART_STRIDE, K // 128, 128), rn)
    pool += g.dma(S_X, g.hbm(2), (rn, 1, M, 1), g.sbuf(lay["xr"]), (g.PART_STRIDE, 1, M, 1), rn)
    pool += g.dma(S_OUT, g.sbuf(lay["out"]), (g.PART_STRIDE, 1, M, 1), g.hbm(3), (rn, 1, M, 1), rn,
                  wait=(g.SEM_ACT, st["act"]))
    pool += g.slot(164, wait=(S_OUT, 16))[:32] + bytes(32)
    sp_dma = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": g.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}],
        "id": 0, "queue": "qSPSpillReload0", "semaphore": g.SEM_IDENT}
    return {"PE0.bin": bytes(pe), "Activation0.bin": bytes(act), "DVE0.bin": bytes(dve),
            "Pool0.bin": bytes(pool), "SP0.bin": bytes(sp)}, sp_dma


def emit(outdir, M, K, N, name="projres"):
    streams, sp_dma = build(M, K, N)
    return container(outdir, streams, sp_dma, [(M, K), (K, N), (M, N)], (M, N), name)


if __name__ == "__main__":
    print(emit(sys.argv[1], 2, 512, 512))
