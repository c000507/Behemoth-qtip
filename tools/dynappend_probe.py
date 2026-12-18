#!/usr/bin/env python3
"""Device probe: DMA with a register-supplied (data-dependent) HBM offset (Pool op206 reg load + op168 reg ALU +
op212 with marker 0x28 + op218), the mechanism neuronx-cc emits for dynamic_update_slice (oracle: dus_row / dus_col).

    python3 tools/dynappend_probe.py WORKDIR [tt] [tok]

case K: 1-byte column write  cache[d, j, tt] = new[d, j] (K^T layout [128][4][512] u8), tt from an input
case V: 512-byte row write at token tok (byte offset reg = tok * 512 through op168 MUL)
Checks the written locations and that everything else is untouched.
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glm_synth as g  # noqa: E402
import neffchain_run  # noqa: E402
import qkv_rope_synth as qr  # noqa: E402

IN_SHAPES = [(128, 512), (128, 16), (128, 64), (128, 64)]


def reg_load(reg, sb_addr, wait=None):
    """Pool op206: register <- the u32 at SB address sb_addr (copied from the neuronx-cc dus oracle)."""
    b = bytearray(64)
    g._head(b, 206, wait)
    b[12], b[13], b[14], b[15] = 8, 0, 1, 1
    struct.pack_into("<I", b, 20, sb_addr)
    struct.pack_into("<II", b, 24, 1, 1)
    struct.pack_into("<I", b, 32, reg)
    return bytes(b)


def reg_alu(op, src, dst, imm, wait=None):
    """Pool op168: dst = src (op) imm; op = ALU code (6 = mult in the oracle)."""
    b = bytearray(64)
    g._head(b, 168, wait)
    b[12], b[13], b[14], b[15] = op, 8, 1, 0
    struct.pack_into("<III", b, 16, src, dst, imm)
    return bytes(b)


def dyn_dma(sem, src, src_dims, tbl, reg, dst_dims, elem, ext, wait=None, flag=0xbc, tail=3):
    b = bytearray(g.dma(sem, src, src_dims, g.hbm(0), dst_dims, elem, wait=wait))
    struct.pack_into("<Q", b, 40, (0x28 << 56) | (tbl << 32) | reg)
    b[39] = flag
    b[62], b[63] = tail, tail
    e = bytearray(64)
    e[0], e[1] = 218, 0
    struct.pack_into("<I", e, 16, ext)
    return bytes(b) + bytes(e)


def emit(out, ext_on=True, flag=int(__import__("os").environ.get("FLAG", "0xbc"), 0)):
    s = 0x4000 + 64
    A = {}
    for nm, sz in (("POS", 64), ("NEW", 256)):
        A[nm] = s
        s += -(-sz // 64) * 64
    pool = bytearray(g.PROLOGUE)
    pool += g.dma(8, g.hbm(1), (64, 1, 128, 1), g.sbuf(A["POS"]), (g.PART_STRIDE, 1, 128, 1), 64)
    pool += g.dma(9, g.hbm(2), (256, 1, 128, 1), g.sbuf(A["NEW"]), (g.PART_STRIDE, 1, 128, 1), 256)
    pool += g.slot(160, wait=(8, 16))
    pool += reg_load(60, A["POS"])
    pool += reg_load(62, A["POS"] + 4)
    pool += reg_alu(6, 62, 63, 512)
    pool += g.slot(160, wait=(9, 16))
    # K column: src = SB NEW bytes 0..3 of every partition (4 x 1 B), dst = table 0 (in0) + reg60 + j * 512 + d * 2048
    import os
    parts = os.environ.get("PARTS", "KV")
    d = dyn_dma(10, g.sbuf(A["NEW"]), (1, g.PART_STRIDE, 4, 128), 0, 60, (512, 2048, 4, 128), 1, 1024, flag=flag)
    if "K" in parts:
        pool += d if ext_on else d[:64]
    else:
        pool += g.dma(10, g.sbuf(A["NEW"]), (1, 1, 1, 1), g.sbuf(A["NEW"] + 8), (1, 1, 1, 1), 1)
    # V row: src = SB NEW[p, 64:192] for p = 0..3 (4 x 128 B), dst = table 3 (in3) + reg63 (contiguous 512 B)
    d = dyn_dma(11, g.sbuf(A["NEW"] + 64), (g.PART_STRIDE, 128, 128, 4), 3, 63, (128, 512, 128, 4), 1, 512, flag=flag + (1 if flag else 0))
    # simpler: one 512-byte contiguous chunk from partition-major source is not possible; 4 descriptors of 128 B
    d = dyn_dma(11, g.sbuf(A["NEW"] + 64), (g.PART_STRIDE, 1, 4, 1), 3, 63, (128, 1, 4, 1), 128, 512, flag=flag + (1 if flag else 0))
    if "V" in parts:
        pool += d if ext_on else d[:64]
    else:
        pool += g.dma(11, g.sbuf(A["NEW"]), (1, 1, 1, 1), g.sbuf(A["NEW"] + 8), (1, 1, 1, 1), 1)
    pool += g.slot(164, wait=(10, 16))
    pool += g.slot(164, wait=(11, 16))
    sp = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": g.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}], "id": 0, "queue": "qSPSpillReload0",
        "semaphore": g.SEM_IDENT}
    streams = {"PE0.bin": bytes(g.PROLOGUE), "Activation0.bin": bytes(g.PROLOGUE) + g.slot(35),
               "DVE0.bin": bytes(g.PROLOGUE), "Pool0.bin": bytes(pool), "SP0.bin": g.PROLOGUE + g.dma_trigger("qSPSpillReload0")}
    return qr.container(out, streams, sp, IN_SHAPES, [(128, 4)], "dynprobe", act_set="exp")


def main(work: Path, tt=77, tok=9, ext_on=True):
    rng = np.random.default_rng(3)
    plan = work / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    K = rng.integers(0, 256, (128, 4, 512), dtype=np.uint8)
    V = rng.integers(0, 256, (64, 512), dtype=np.uint8)
    pos = np.zeros((128, 16), np.uint32)
    pos[:, 0], pos[:, 1] = tt, tok
    new = np.zeros((128, 256), np.uint8)
    new[:, :4] = rng.integers(0, 256, (128, 4), dtype=np.uint8)
    new[:4, 64:192] = rng.integers(0, 256, (4, 128), dtype=np.uint8)
    ins = [K.view(np.float32).reshape(128, 512), pos.view(np.float32), new.view(np.float32).reshape(128, 64),
           V.view(np.float32).reshape(128, 64)]
    lines = []
    for i, a in enumerate(ins):
        np.ascontiguousarray(a).tofile(plan / f"in{i}.bin")
        lines.append(f"buf in{i} {a.nbytes} in{i}.bin")
    (plan / "dynprobe.neff").write_bytes(emit(work / "e", ext_on).read_bytes())
    lines += ["buf O 2048", "step dynprobe.neff " + ",".join(f"input{i}=in{i}" for i in range(len(ins))) + " output0=O",
              "out in0", "out in3", "iters 1"]
    (plan / "plan.txt").write_text("\n".join(lines) + "\n")
    neffchain_run.run(plan, work / "out", timeout=300)
    K2 = np.fromfile(work / "out" / "in0", np.uint8).reshape(128, 4, 512)
    V2 = np.fromfile(work / "out" / "in3", np.uint8).reshape(64, 512)
    Ke = K.copy()
    Ke[:, :, tt] = new[:, :4]
    Ve = V.copy()
    Ve[tok] = new[:4, 64:192].reshape(-1)
    print("K col write exact:", np.array_equal(K2, Ke), "changed bytes", int((K2 != K).sum()),
          "V row write exact:", np.array_equal(V2, Ve), "changed bytes", int((V2 != V).sum()))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(Path(a[0]), int(a[1]) if len(a) > 1 else 77, int(a[2]) if len(a) > 2 else 9, ext_on="noext" not in a)
