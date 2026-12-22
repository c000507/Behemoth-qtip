#!/usr/bin/env python3
"""Device probe of the row-group decode attention building blocks (trn1; docs/neuron-loop.md section 20).

    python3 tools/rowgroup_probe.py WORKDIR

Group layout: 8 rows x 16 q heads on the 128 partitions, partition = b * 16 + h.

r0  reference scores, one row at a time (the per-row path): 4 x (LW bf16 qm_j(b) [128 d, 16], MM fp8 K^T_(b,j) [128 d, 128])
    accumulated -> PSUM [16, 128], 8 rows
r1  TRIANGULAR group scores into ONE PSUM tile [128, 128]: rows in DESCENDING order, row b's 4 matmuls with
    16 (b + 1) active stationary columns (the 16 b columns in front of qm_j(b) are whatever precedes it in the qm
    region: other rows' q), accumulate start on j = 0. Row b's matmuls put garbage into the partitions of rows < b, which
    their own "start" matmul overwrites afterwards. Row 3's K holds NaN codes: every other row must stay clean.
r2  reference PV, per-row form: 4 key tiles x (LW bf16 pm masked [128 keys, 16], MM fp8 V [128 keys, 128 d]) -> [16, 128 d]
r3  V-STATIONARY PV: 4 key tiles x (LW fp8 V [128 keys, 128 d], MM bf16 pm [128 keys, 4 heads]) -> PSUM [128 d, 4] at the
    column offset of (b, j): o^T without head masks
r4  per-partition value -> row broadcast on every partition: ACT ones x scale_ptr -> [128, 128], f32 transpose
r5  bf16 transpose of a full [128, 128] tile (bf16 identity moving)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glm_synth as g  # noqa: E402
import neffchain_run  # noqa: E402
import nisa as n  # noqa: E402
import qkv_rope_synth as qr  # noqa: E402

BF16, FP8, F32 = 6, 14, g.FP32
GR, NQ, NKV, G = 8, 16, 4, 4
PAIRS = ((2, 1), (5, 3))                 # (row, kv head) of the PV probes
R = dict(r0=0, r1=1024, r2=1152, r3=1408, r4=1536, r5=1664)
NO = 1792
IN_SHAPES = [(128, 1024), (128, 256), (128, 128), (128, 256), (128, 64), (128, 132), (128, 64)]
NAMES = ("K8", "QM", "V8", "PM", "PMM", "ON", "P")


def lw(start, ncols, rows, dt, elem, wait=None, cols=None):
    b = bytearray(n.ldweights(start + elem * (ncols - 1), ncols, rows, cols or ncols, 0, wait=wait))
    b[32], b[33] = dt, 0
    return bytes(b)


def mm(src, nmov, rows, cols, acc, dst, dt, upd=None):
    b = bytearray(n.matmul(src, nmov, rows, cols, 0, acc, dst, nmov, upd=upd))
    b[32], b[33] = dt, 0
    return bytes(b)


def act(src, dst, k, func, nch=128, in_b=0xAA, out_dt=F32, wait=None, **kw):
    b = bytearray(n.act(src, dst, k, func, nch=nch, wait=wait, upd=n.SEM_ACT, **kw))
    b[32], b[33] = in_b, out_dt
    return bytes(b)


def emit(out):
    s = 0x4000 + 64
    A = {}
    for nm, sz in (("K8", 4096), ("QM", 1024), ("V8", 512), ("PM", 1024), ("PMM", 256), ("ON", 528), ("P", 256),
                   ("OUT", 4 * NO), ("IB", 256), ("ABT", 512)):
        A[nm] = s
        s += -(-sz // 64) * 64
    O = lambda r: A["OUT"] + 4 * R[r]
    BK = lambda i: g.PSUM + g.BANK * i
    pool = bytearray(g.PROLOGUE)
    for i, nm in enumerate(NAMES):
        rb = 4 * IN_SHAPES[i][1]
        pool += g.dma(8 + i, g.hbm(i), (rb, 1, 128, 1), g.sbuf(A[nm]), (g.PART_STRIDE, 1, 128, 1), rb)
    pe = bytearray(g.PROLOGUE)
    pa = bytearray(g.PROLOGUE) + g.slot(35)
    c = {"act": 0, "pe": 0}

    def A_(ins):
        pa.extend(ins)
        c["act"] += 1
        return c["act"]

    def sig():
        c["pe"] += 1
        return c["pe"]
    a_i = A_(act(g.IDENT, A["IB"], 128, n.F_COPY, out_dt=BF16, wait=(g.SEM_IDENT, 16)))
    a_abt = A_(act(A["ON"], A["ABT"], 128, n.F_COPY, wait=(8 + 5, 16), scale_ptr=A["ON"] + 512))
    for i in range(7):
        pe += g.slot(160, wait=(8 + i, 16))
    # r0: per-row reference, banks 0 / 1 (4 rows each)
    for b in range(GR):
        for j in range(NKV):
            pe += lw(A["QM"] + 2 * (b * 64 + j * 16), 16, 128, BF16, 2)
            pe += mm(A["K8"] + 512 * b + 128 * j, 128, 128, 16, 1 if j == 0 else (2 if j == 3 else 0),
                     BK(b // 4) + 512 * (b % 4), FP8, upd=n.SEM_PE if (b == GR - 1 and j == 3) else None)
    p0 = sig()
    # r1: triangular group, bank 2
    for b in reversed(range(GR)):
        nc = 16 * (b + 1)
        for j in range(NKV):
            end = A["QM"] + 2 * (b * 64 + j * 16 + 16)        # one past qm_j(b)
            pe += lw(end - 2 * nc, nc, 128, BF16, 2)
            pe += mm(A["K8"] + 512 * b + 128 * j, 128, 128, nc, 1 if j == 0 else (2 if j == 3 else 0), BK(2), FP8,
                     upd=n.SEM_PE if (b == 0 and j == 3) else None)
    p1 = sig()
    # r2: per-row PV reference, bank 3
    for x, (b, j) in enumerate(PAIRS):
        for kt in range(4):
            pe += lw(A["PMM"] + 2 * (x * 64 + kt * 16), 16, 128, BF16, 2)
            pe += mm(A["V8"] + 128 * kt, 128, 128, 16, 1 if kt == 0 else (2 if kt == 3 else 0), BK(3) + 512 * x, FP8,
                     upd=n.SEM_PE if (x == 1 and kt == 3) else None)
    p2 = sig()
    # r3: V stationary, bank 4
    for x, (b, j) in enumerate(PAIRS):
        col = b * NQ + j * G
        for kt in range(4):
            pe += lw(A["V8"] + 128 * kt, 128, 128, FP8, 1)
            pe += mm(A["PM"] + 2 * (kt * 128 + col), G, 128, 128, 1 if kt == 0 else (2 if kt == 3 else 0),
                     BK(4) + 4 * col, BF16, upd=n.SEM_PE if (x == 1 and kt == 3) else None)
    p3 = sig()
    # r4: row broadcast, bank 5 (f32 two-pass transpose of [128, 128])
    pe += g.slot(160, wait=(n.SEM_ACT, a_abt))
    for p in (1, 2):
        pe += n.ldweights(A["ABT"] + 0x1FC, 128, 128, 128, p)
        pe += n.matmul(g.IDENT, 128, 128, 128, 2, 1 if p == 1 else 2, BK(5), 128, upd=n.SEM_PE if p == 2 else None)
    p4 = sig()
    # r5: bf16 transpose [128, 128], bank 6
    pe += g.slot(160, wait=(n.SEM_ACT, a_i))
    pe += lw(A["P"], 128, 128, BF16, 2)
    pe += mm(A["IB"], 128, 128, 128, 3, BK(6), BF16, upd=n.SEM_PE)
    p5 = sig()
    for b in range(GR):
        A_(act(BK(b // 4) + 512 * (b % 4), O("r0") + 512 * b, 128, n.F_COPY, nch=16,
               wait=(n.SEM_PE, p0) if b == 0 else None))
    A_(act(BK(2), O("r1"), 128, n.F_COPY, wait=(n.SEM_PE, p1)))
    A_(act(BK(3), O("r2"), 256, n.F_COPY, nch=16, wait=(n.SEM_PE, p2)))
    A_(act(BK(4), O("r3"), 128, n.F_COPY, wait=(n.SEM_PE, p3)))
    A_(act(BK(5), O("r4"), 128, n.F_COPY, wait=(n.SEM_PE, p4)))
    a_last = A_(act(BK(6), O("r5"), 128, n.F_COPY, wait=(n.SEM_PE, p5)))
    A_(act(g.IDENT, A["ABT"], 1, n.F_COPY))          # a trailing instruction behind the last copy (ACT overtake rule)
    ve = n.VeChain(0x4000)
    pool += g.slot(160, wait=(n.SEM_ACT, a_last + 1))
    pool += g.dma(18, g.sbuf(A["OUT"]), (g.PART_STRIDE, 1, 128, 1), g.hbm(len(IN_SHAPES)), (4 * NO, 1, 128, 1), 4 * NO)
    pool += g.slot(164, wait=(18, 16))
    sp = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": g.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}], "id": 0, "queue": "qSPSpillReload0",
        "semaphore": g.SEM_IDENT}
    streams = {"PE0.bin": bytes(pe), "Activation0.bin": bytes(pa), "DVE0.bin": bytes(ve.buf),
               "Pool0.bin": bytes(pool), "SP0.bin": g.PROLOGUE + g.dma_trigger("qSPSpillReload0")}
    return qr.container(out, streams, sp, IN_SHAPES, [(128, NO)], "rgprobe", act_set="exp")


def bf16(a):
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return ((((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32)).view(np.float32)


def bf16_bits(a):
    return (bf16(a).view(np.uint32) >> 16).astype(np.uint16)


def main(work: Path):
    from hip_frontend import decode_e4m3
    rng = np.random.default_rng(23)
    plan = work / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    codes = lambda shape: rng.integers(0, 0x78, shape).astype(np.uint8) | (rng.integers(0, 2, shape).astype(np.uint8) << 7)
    K8 = codes((128, GR, NKV, 128))
    K8[:, 3, :, 5::17] = 0x7F                     # NaN codes in row 3's cache
    q = rng.standard_normal((128, GR, NQ)).astype(np.float32)
    qm = np.zeros((128, GR, NKV, NQ), np.float32)
    for j in range(NKV):
        qm[:, :, j, G * j:G * j + G] = q[:, :, G * j:G * j + G]
    V8 = codes((128, 4, 128))
    PM = rng.standard_normal((128, 4, 128)).astype(np.float32)
    PMM = np.zeros((128, 2, 4, 16), np.float32)
    for x, (b, j) in enumerate(PAIRS):
        PMM[:, x, :, G * j:G * j + G] = PM[:, :, b * NQ + j * G:b * NQ + j * G + G]
    ON = np.ones((128, 132), np.float32)
    ON[:, 128] = rng.uniform(0.01, 1.0, 128)
    Pt = rng.standard_normal((128, 128)).astype(np.float32)
    ins = [K8.reshape(128, 4096).view(np.float32), bf16_bits(qm).reshape(128, 512).view(np.float32),
           V8.reshape(128, 512).view(np.float32), bf16_bits(PM).reshape(128, 512).view(np.float32),
           bf16_bits(PMM).reshape(128, 128).view(np.float32), ON, bf16_bits(Pt).reshape(128, 128).view(np.float32)]
    lines = []
    for i, a in enumerate(ins):
        assert a.shape == IN_SHAPES[i], (i, a.shape)
        np.ascontiguousarray(a).tofile(plan / f"in{i}.bin")
        lines.append(f"buf in{i} {a.nbytes} in{i}.bin")
    (plan / "rgprobe.neff").write_bytes(emit(work / "e").read_bytes())
    lines += [f"buf O {4 * 128 * NO}", "step rgprobe.neff " + ",".join(f"input{i}=in{i}" for i in range(len(ins)))
              + " output0=O", "out O", "iters 3"]
    (plan / "plan.txt").write_text("\n".join(lines) + "\n")
    neffchain_run.run(plan, work / "out", timeout=300)
    Ob = np.fromfile(work / "out" / "O", np.float32).reshape(128, NO)
    f64 = np.float64
    bits = lambda a: np.ascontiguousarray(a, np.float32).view(np.uint32)
    rel = lambda a, b: float(np.nanmax(np.abs(a - b)) / max(np.nanmax(np.abs(b)), 1e-30))
    dK = decode_e4m3(K8).astype(f64)
    qmb = bf16(qm).astype(f64)
    ref = np.stack([sum(qmb[:, b, j, :].T @ dK[:, b, j, :] for j in range(NKV)) for b in range(GR)])      # [8, 16, 128]
    r0 = np.stack([Ob[:16, R["r0"] + 128 * b:R["r0"] + 128 * b + 128] for b in range(GR)])
    r1 = Ob[:, R["r1"]:R["r1"] + 128].reshape(GR, 16, 128)
    ok = [b for b in range(GR) if b != 3]
    print("r0 per-row scores vs numpy (rows != 3) rel max err:", rel(r0[ok], ref[ok]),
          "| NaN count per row:", [int(np.isnan(r0[b]).sum()) for b in range(GR)])
    print("r1 triangular group == r0 bitwise per row:", [bool(np.array_equal(bits(r1[b]), bits(r0[b]))) for b in range(GR)],
          "| NaN count per row:", [int(np.isnan(r1[b]).sum()) for b in range(GR)],
          "| value-equal (nan == nan):", [bool(np.array_equal(r1[b], r0[b], equal_nan=True)) for b in range(GR)])
    dV = decode_e4m3(V8).astype(f64)
    for x, (b, j) in enumerate(PAIRS):
        col = b * NQ + j * G
        r2 = Ob[G * j:G * j + G, R["r2"] + 128 * x:R["r2"] + 128 * x + 128]                # [4 heads, 128 d]
        r3 = Ob[:, R["r3"] + col:R["r3"] + col + G].T                                    # [4 heads, 128 d]
        pv = sum(bf16(PM[:, kt, col:col + G]).astype(f64).T @ dV[:, kt, :] for kt in range(4))
        print(f"r2 per-row PV (b={b}, j={j}) vs numpy rel max err:", rel(r2, pv),
              "| r3 V-stationary vs numpy:", rel(r3, pv), "| r3 == r2 bitwise:", bool(np.array_equal(bits(r3), bits(r2))),
              "max |r3 - r2|:", float(np.abs(r3 - r2).max()))
    r4 = Ob[:, R["r4"]:R["r4"] + 128]
    print("r4 row broadcast: every partition == the per-partition values, bitwise:",
          bool(np.array_equal(bits(r4), bits(np.tile(ON[:, 128], (128, 1))))))
    r5 = Ob[:, R["r5"]:R["r5"] + 128]
    print("r5 bf16 [128, 128] transpose exact:", bool(np.array_equal(bits(r5), bits(bf16(Pt).T))))


# ---------------------------------------------------------------------------------------------------------------------
# probe B: PV with the PROBABILITIES stationary and shared between the 4 kv heads of a row
NRB = 3
IN_B = [(128, 1536), (128, 96), (128, 384)]
NO_B = NRB * 128 + 4 * 128 + 4 * 128


def emit_b(out):
    """s0  reference, per-row form: per row 16 x (LW bf16 pm masked to kv head j [128 keys, 16], MM fp8 V_(b,kt,j)) accumulated
           -> PSUM [16 heads, 128 d]
       s1  one LW per (row, key tile): bf16 p^T x sv of ALL 16 heads of the row, unmasked, triangular (16 (b + 1) columns, rows
           descending); 4 matmuls behind it (V of kv head j moving) into 4 PSUM regions R_j [partitions, 128 d], each region
           accumulating over the key tiles while the other regions' matmuls run in between. Valid rows of R_j: the heads of j.
           Row 1's V holds NaN codes. The 4 regions in ONE PSUM bank.
       s2  the same with one PSUM BANK per region (the layout of the weight projections' column runs)."""
    s = 0x4000 + 64
    A = {}
    for nm, sz in (("V8", 6144), ("PM", 384), ("PMM", 1536), ("OUT", 4 * NO_B)):
        A[nm] = s
        s += -(-sz // 64) * 64
    BK = lambda i: g.PSUM + g.BANK * i
    pool = bytearray(g.PROLOGUE)
    for i, nm in enumerate(("V8", "PM", "PMM")):
        rb = 4 * IN_B[i][1]
        pool += g.dma(8 + i, g.hbm(i), (rb, 1, 128, 1), g.sbuf(A[nm]), (g.PART_STRIDE, 1, 128, 1), rb)
    pe = bytearray(g.PROLOGUE)
    pa = bytearray(g.PROLOGUE) + g.slot(35)
    for i in range(3):
        pe += g.slot(160, wait=(8 + i, 16))
    V = lambda b, kt, j: A["V8"] + 128 * ((b * 4 + kt) * 4 + j)
    for b in range(NRB):
        for kt in range(4):
            for j in range(NKV):
                first, last = kt == 0 and j == 0, kt == 3 and j == 3
                pe += lw(A["PMM"] + 2 * (((kt * NRB + b) * 4 + j) * 16), 16, 128, BF16, 2)
                pe += mm(V(b, kt, j), 128, 128, 16, (1 if first else 0) | (2 if last else 0), BK(0) + 512 * b, FP8,
                         upd=n.SEM_PE if (b == NRB - 1 and last) else None)
    for b in reversed(range(NRB)):
        nc = 16 * (b + 1)
        for kt in range(4):
            pe += lw(A["PM"] + 2 * (kt * NRB * 16), nc, 128, BF16, 2)
            for j in range(NKV):
                pe += mm(V(b, kt, j), 128, 128, nc, (1 if kt == 0 else 0) | (2 if kt == 3 else 0), BK(1) + 512 * j, FP8,
                         upd=n.SEM_PE if (b == 0 and kt == 3 and j == 3) else None)
    for b in reversed(range(NRB)):
        nc = 16 * (b + 1)
        for kt in range(4):
            pe += lw(A["PM"] + 2 * (kt * NRB * 16), nc, 128, BF16, 2)
            for j in range(NKV):
                pe += mm(V(b, kt, j), 128, 128, nc, (1 if kt == 0 else 0) | (2 if kt == 3 else 0), BK(2 + j), FP8,
                         upd=n.SEM_PE if (b == 0 and kt == 3 and j == 3) else None)
    pa += act(BK(0), A["OUT"], NRB * 128, n.F_COPY, nch=16, wait=(n.SEM_PE, 1))
    pa += act(BK(1), A["OUT"] + 4 * NRB * 128, 4 * 128, n.F_COPY, wait=(n.SEM_PE, 2))
    for j in range(NKV):
        pa += act(BK(2 + j), A["OUT"] + 4 * (NRB * 128 + 512 + 128 * j), 128, n.F_COPY, wait=(n.SEM_PE, 3) if j == 0 else None)
    pa += act(g.IDENT, A["PM"], 1, n.F_COPY)
    ve = n.VeChain(0x4000)
    pool += g.slot(160, wait=(n.SEM_ACT, 7))
    pool += g.dma(18, g.sbuf(A["OUT"]), (g.PART_STRIDE, 1, 128, 1), g.hbm(len(IN_B)), (4 * NO_B, 1, 128, 1), 4 * NO_B)
    pool += g.slot(164, wait=(18, 16))
    sp = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": g.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}], "id": 0, "queue": "qSPSpillReload0",
        "semaphore": g.SEM_IDENT}
    streams = {"PE0.bin": bytes(pe), "Activation0.bin": bytes(pa), "DVE0.bin": bytes(ve.buf),
               "Pool0.bin": bytes(pool), "SP0.bin": g.PROLOGUE + g.dma_trigger("qSPSpillReload0")}
    return qr.container(out, streams, sp, IN_B, [(128, NO_B)], "rgprobeb", act_set="exp")


def main_b(work: Path):
    rng = np.random.default_rng(29)
    plan = work / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    codes = lambda shape: rng.integers(0, 0x78, shape).astype(np.uint8) | (rng.integers(0, 2, shape).astype(np.uint8) << 7)
    V8 = codes((128, NRB, 4, NKV, 128))
    V8[3::11, 1, :, :, 7] = 0x7F
    PM = rng.standard_normal((128, 4, NRB, NQ)).astype(np.float32)
    PMM = np.zeros((128, 4, NRB, NKV, NQ), np.float32)
    for j in range(NKV):
        PMM[:, :, :, j, G * j:G * j + G] = PM[:, :, :, G * j:G * j + G]
    ins = [V8.reshape(128, -1).view(np.float32), bf16_bits(PM).reshape(128, -1).view(np.float32),
           bf16_bits(PMM).reshape(128, -1).view(np.float32)]
    lines = []
    for i, a in enumerate(ins):
        assert a.shape == IN_B[i], (i, a.shape)
        np.ascontiguousarray(a).tofile(plan / f"in{i}.bin")
        lines.append(f"buf in{i} {a.nbytes} in{i}.bin")
    (plan / "rgprobeb.neff").write_bytes(emit_b(work / "e").read_bytes())
    lines += [f"buf O {4 * 128 * NO_B}", "step rgprobeb.neff " + ",".join(f"input{i}=in{i}" for i in range(len(ins)))
              + " output0=O", "out O", "iters 3"]
    (plan / "plan.txt").write_text("\n".join(lines) + "\n")
    neffchain_run.run(plan, work / "out", timeout=300)
    Ob = np.fromfile(work / "out" / "O", np.float32).reshape(128, NO_B)
    bits = lambda a: np.ascontiguousarray(a, np.float32).view(np.uint32)
    for b in range(NRB):
        ref = Ob[:16, 128 * b:128 * b + 128]                               # [16 heads, 128 d]
        for nm, o0 in (("s1 one bank ", NRB * 128), ("s2 four banks", NRB * 128 + 512)):
            got = np.stack([Ob[16 * b + h, o0 + 128 * (h // G):o0 + 128 * (h // G) + 128] for h in range(NQ)])
            print(f"{nm} shared-stationary PV row {b}: == per-row reference bitwise: {bool(np.array_equal(bits(got), bits(ref)))}"
                  f" | value-equal (nan == nan): {bool(np.array_equal(got, ref, equal_nan=True))} | NaN ref / got: "
                  f"{int(np.isnan(ref).sum())} / {int(np.isnan(got).sum())} | max rel diff "
                  f"{float(np.nanmax(np.abs(got - ref)) / np.nanmax(np.abs(ref))):.2e}")


# ---------------------------------------------------------------------------------------------------------------------
# probe C: per-row scalar ops with an ODD element count (odd batch sizes: rows 1, 3, .. and the last row come out wrong)
def emit_c(out):
    """Pool rsqrt (the rms 1 / sqrt, [128, M] f32) for M = 4, 5, 6, 7 elements; ACT copy with scale / bias for 5 elements."""
    s = 0x4000 + 64
    A = {}
    for nm, sz in (("X", 64), ("OUT", 4 * 64)):
        A[nm] = s
        s += -(-sz // 64) * 64
    pool = bytearray(g.PROLOGUE)
    pool += g.dma(8, g.hbm(0), (64, 1, 128, 1), g.sbuf(A["X"]), (g.PART_STRIDE, 1, 128, 1), 64)
    k = 0
    for i, m in enumerate((4, 5, 6, 7)):
        pool += n.pool_rsqrt(A["X"], A["OUT"] + 32 * i, m, wait=(8, 16) if i == 0 else None, upd=n.SEM_POOL)
        k += 1
    pa = bytearray(g.PROLOGUE) + g.slot(35)
    pa += n.act(A["X"], A["OUT"] + 128, 5, n.F_COPY, wait=(8, 16), upd=n.SEM_ACT, scale=0.5, bias=1.0)
    pa += n.act(A["X"], A["OUT"] + 160, 7, n.F_COPY, upd=n.SEM_ACT, scale=0.5, bias=1.0)
    pa += n.act(g.IDENT, A["X"] + 60, 1, n.F_COPY, upd=n.SEM_ACT)
    ve = n.VeChain(0x4000)
    pe = bytearray(g.PROLOGUE)
    pool += g.slot(160, wait=(n.SEM_POOL, k))
    pool += g.slot(160, wait=(n.SEM_ACT, 3))
    pool += g.dma(18, g.sbuf(A["OUT"]), (g.PART_STRIDE, 1, 128, 1), g.hbm(1), (256, 1, 128, 1), 256)
    pool += g.slot(164, wait=(18, 16))
    sp = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": g.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}], "id": 0, "queue": "qSPSpillReload0",
        "semaphore": g.SEM_IDENT}
    streams = {"PE0.bin": bytes(pe), "Activation0.bin": bytes(pa), "DVE0.bin": bytes(ve.buf),
               "Pool0.bin": bytes(pool), "SP0.bin": g.PROLOGUE + g.dma_trigger("qSPSpillReload0")}
    return qr.container(out, streams, sp, [(128, 16)], [(128, 64)], "rgprobec", act_set="exp")


def main_c(work: Path):
    rng = np.random.default_rng(31)
    plan = work / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    X = rng.uniform(0.05, 9.0, (128, 16)).astype(np.float32)
    X.tofile(plan / "in0.bin")
    (plan / "rgprobec.neff").write_bytes(emit_c(work / "e").read_bytes())
    (plan / "plan.txt").write_text(f"buf in0 {X.nbytes} in0.bin\nbuf O {4 * 128 * 64}\nstep rgprobec.neff input0=in0 output0=O\nout O\niters 3\n")
    neffchain_run.run(plan, work / "out", timeout=300)
    Ob = np.fromfile(work / "out" / "O", np.float32).reshape(128, 64)
    for i, m in enumerate((4, 5, 6, 7)):
        got = Ob[:, 8 * i:8 * i + m]
        ref = 1.0 / np.sqrt(X[:, :m].astype(np.float64))
        err = np.abs(got / ref - 1).max(0)
        print(f"c Pool rsqrt, {m} elements: max rel err per element {[float(f'{e:.1e}') for e in err]}")
    for o0, m in ((32, 5), (40, 7)):
        got = Ob[:, o0:o0 + m]
        ref = X[:, :m] * np.float32(0.5) + np.float32(1.0)
        print(f"c ACT copy(x * 0.5 + 1), {m} elements: max abs err per element {[float(f'{e:.1e}') for e in np.abs(got - ref).max(0)]}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "c":
        main_c(Path(sys.argv[1]))
    elif len(sys.argv) > 2 and sys.argv[2] == "b":
        main_b(Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]))
