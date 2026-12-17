#!/usr/bin/env python3
"""Device probe of the fp8-KV attention building blocks (trn1).

    python3 tools/kv8_probe.py WORKDIR

r0  scores: 4 x (LW fp8 qm_j [128 d, 16] , MM fp8 K^T_j [128 d, 512]) accumulated -> PSUM [16, 512]
r1  bf16 transposes: LW bf16 P[16, 128-col slice], MM bf16 identity [16, 16] -> PSUM [128, 4 x 16]
r2  bf16 PV: LW bf16 PM [128 keys, 16], MM bf16 V [128 keys, 128 d] (V = ACT cast fp8 -> bf16, in byte 0xAE)
r3  ACT exp(y * scale_ptr + bias_ptr) -> bf16 (16 partitions), widened by DVE
r4  DVE reduce-add with a bf16 input (row sums of r3's bf16)
r5  DMA with a zero source stride (one HBM row -> 4 partitions)
r6  DVE TT fp8 x fp8 -> fp8 (q8 broadcast pattern x 0/1 mask)
r7  mixed PV: LW bf16 PM, MM fp8 V
r8  DMA SB -> HBM, 1-byte elements, into an INPUT tensor (column 5 of [128, 64 B]), then read back
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glm_synth as g  # noqa: E402
import neffchain_run  # noqa: E402
import nisa as n  # noqa: E402
import qkv_rope_synth as qr  # noqa: E402
from batch_stream import flat, pat  # noqa: E402

BF16, FP8, F32 = 6, 14, g.FP32
NO = 1892
IN_SHAPES = [(128, 512), (128, 64), (128, 512), (128, 4), (128, 32), (128, 16), (128, 16)]
R = dict(r0=0, r1=512, r2=576, r3=704, r4=1216, r5=1220, r6=1732, r7=1748, r8=1876)


def lw(start, ncols, rows, dt, elem, wait=None):
    b = bytearray(n.ldweights(start + elem * (ncols - 1), ncols, rows, ncols, 0, wait=wait))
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
    for nm, sz in (("K8", 2048), ("Q", 256), ("Y", 2048), ("SC", 16), ("V8", 128), ("PM", 64), ("KC", 64),
                   ("OUT", 4 * NO), ("PB", 1024), ("IB", 256), ("PMB", 32), ("VB", 256), ("EB", 1024)):
        A[nm] = s
        s += -(-sz // 64) * 64
    O = lambda r: A["OUT"] + 4 * R[r]
    pool = bytearray(g.PROLOGUE)
    for i, nm in enumerate(("K8", "Q", "Y", "SC", "V8", "PM", "KC")):
        rb = 4 * IN_SHAPES[i][1]
        pool += g.dma(8 + i, g.hbm(i), (rb, 1, 128, 1), g.sbuf(A[nm]), (g.PART_STRIDE, 1, 128, 1), rb)
    # r5: zero-stride source: in2 row 0 (2048 B) -> partitions 0..3 of r5
    pool += g.dma(15, g.hbm(2), (0, 1, 4, 1), g.sbuf(O("r5")), (g.PART_STRIDE, 1, 4, 1), 2048)
    # r8: q8 byte 0 of each partition d -> KC[d, 5] (1-byte elements into the input tensor), then read back
    pool += g.dma(16, g.sbuf(A["Q"] + 64), (g.PART_STRIDE, 1, 128, 1), g.hbm(6, 5), (64, 1, 128, 1), 1,
                  wait=(8 + 1, 16))
    pool += g.dma(17, g.hbm(6), (64, 1, 128, 1), g.sbuf(O("r8")), (g.PART_STRIDE, 1, 128, 1), 64, wait=(16, 16))

    pe = bytearray(g.PROLOGUE)
    pa = bytearray(g.PROLOGUE) + g.slot(35)
    ve = n.VeChain(0x4000)
    c = {"act": 0, "pe": 0}

    def A_(ins):
        pa.extend(ins)
        c["act"] += 1
        return c["act"]
    # casts for the bf16 operands
    a_p = A_(act(A["Y"], A["PB"], 512, n.F_COPY, nch=16, out_dt=BF16, wait=(8 + 2, 16)))
    a_i = A_(act(g.IDENT, A["IB"], 128, n.F_COPY, out_dt=BF16, wait=(g.SEM_IDENT, 16)))
    a_pm = A_(act(A["PM"], A["PMB"], 16, n.F_COPY, out_dt=BF16, wait=(8 + 5, 16)))
    a_v = A_(act(A["V8"], A["VB"], 128, n.F_COPY, in_b=0xAE, out_dt=BF16, wait=(8 + 4, 16)))
    # r3: exp with both pointers, bf16 out
    a_e = A_(act(A["Y"], A["EB"], 512, n.F_EXP, nch=16, out_dt=BF16, wait=(8 + 3, 16),
                 scale_ptr=A["SC"], bias_ptr=A["SC"] + 4))
    # PE
    pe += g.slot(160, wait=(8, 16))
    pe += g.slot(160, wait=(8 + 1, 16))
    for j in range(4):
        pe += lw(A["Q"] + 16 * j, 16, 128, FP8, 1)
        pe += mm(A["K8"] + 512 * j, 512, 128, 16, 1 if j == 0 else (2 if j == 3 else 0), g.PSUM, FP8,
                 upd=n.SEM_PE if j == 3 else None)
    c["pe"] += 1
    pe_s = c["pe"]
    pe += g.slot(160, wait=(n.SEM_ACT, a_v))
    for kt in range(4):
        pe += lw(A["PB"] + 256 * kt, 128, 16, BF16, 2)
        pe += mm(A["IB"], 16, 16, 128, 3, g.PSUM + g.BANK + 64 * kt, BF16, upd=n.SEM_PE if kt == 3 else None)
    c["pe"] += 1
    pe_t = c["pe"]
    pe += lw(A["PMB"], 16, 128, BF16, 2)
    pe += mm(A["VB"], 128, 128, 16, 3, g.PSUM + 2 * g.BANK, BF16, upd=n.SEM_PE)
    c["pe"] += 1
    pe_v = c["pe"]
    pe += lw(A["PMB"], 16, 128, BF16, 2)
    pe += mm(A["V8"], 128, 128, 16, 3, g.PSUM + 3 * g.BANK, FP8, upd=n.SEM_PE)
    c["pe"] += 1
    pe_m = c["pe"]
    # ACT: PSUM -> OUT
    A_(act(g.PSUM, O("r0"), 512, n.F_COPY, nch=16, wait=(n.SEM_PE, pe_s)))
    A_(act(g.PSUM + g.BANK, O("r1"), 64, n.F_COPY, wait=(n.SEM_PE, pe_t)))
    A_(act(g.PSUM + 2 * g.BANK, O("r2"), 128, n.F_COPY, nch=16, wait=(n.SEM_PE, pe_v)))
    a_last = A_(act(g.PSUM + 3 * g.BANK, O("r7"), 128, n.F_COPY, nch=16, wait=(n.SEM_PE, pe_m)))
    # DVE
    def ts_w(src, dst, k, in_dt, out_dt, nch, wait=None, upd=None):
        b = bytearray(n.ts(src, dst, k, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, nch=nch, wait=wait, upd=upd))
        b[32], b[33] = in_dt, out_dt
        return bytes(b)

    def red(src, dst, k, nch, wait=None, upd=None):
        b = bytearray(n.reduce(src, dst, k, n.ALU_ADD, nch=nch, wait=wait, upd=upd))
        b[32] = BF16
        return bytes(b)

    def tt8(wait=None, upd=None):
        b = bytearray(64)
        g._head(b, 65, wait, upd)
        b[12], b[13], b[14], b[15] = 0xEE, FP8, n.ALU_MUL, 128
        pat(b, 16, A["Q"] + 64, (1, 0, 1), (16, 4, 1))
        pat(b, 32, A["Q"] + 128, *flat(64))
        pat(b, 48, O("r6"), *flat(64))
        return bytes(b)
    ve.op(lambda wait=None, upd=None: ts_w(A["EB"], O("r3"), 512, BF16, F32, 16, wait, upd), ext=(n.SEM_ACT, a_e))
    ve.op(lambda wait=None, upd=None: red(A["EB"], O("r4"), 512, 16, wait, upd))
    ve.op(tt8, ext=(8 + 1, 16))
    pool += g.slot(160, wait=(n.SEM_ACT, a_last))
    pool += g.slot(160, wait=(n.SEM_DVE, ve.n))
    pool += g.slot(160, wait=(15, 16))
    pool += g.slot(160, wait=(17, 16))
    pool += g.dma(18, g.sbuf(A["OUT"]), (g.PART_STRIDE, 1, 128, 1), g.hbm(len(IN_SHAPES)), (4 * NO, 1, 128, 1),
                  4 * NO)
    pool += g.slot(164, wait=(18, 16))
    sp = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": g.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}], "id": 0, "queue": "qSPSpillReload0",
        "semaphore": g.SEM_IDENT}
    streams = {"PE0.bin": bytes(pe), "Activation0.bin": bytes(pa), "DVE0.bin": bytes(ve.buf),
               "Pool0.bin": bytes(pool), "SP0.bin": g.PROLOGUE + g.dma_trigger("qSPSpillReload0")}
    return qr.container(out, streams, sp, IN_SHAPES, [(128, NO)], "kv8probe", act_set="exp")


def bf16(a):
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return ((((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32)).view(np.float32)


def main(work: Path):
    from hip_frontend import decode_e4m3
    rng = np.random.default_rng(11)
    plan = work / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    codes = lambda shape: rng.integers(0, 0x78, shape).astype(np.uint8) | (rng.integers(0, 2, shape).astype(np.uint8) << 7)
    K8 = codes((128, 4, 512))
    q8 = codes((128, 16))
    m01 = np.zeros((4, 16), np.uint8)
    for j in range(4):
        m01[j, 4 * j:4 * j + 4] = 0x38           # 1.0 in E4M3
    qm = (decode_e4m3(q8)[:, None, :] * decode_e4m3(m01)[None]).astype(np.float32)       # [128, 4, 16]
    from hip_frontend import encode_e4m3
    qm8 = encode_e4m3(qm.reshape(128, 64)).astype(np.uint8)
    Qb = np.zeros((128, 256), np.uint8)
    Qb[:, :64], Qb[:, 64:80], Qb[:, 128:192] = qm8, q8, np.tile(m01.reshape(-1), (128, 1))
    Y = (rng.standard_normal((128, 512)) * 2).astype(np.float32)
    SC = np.zeros((128, 4), np.float32)
    SC[:, 0] = rng.uniform(0.5, 1.5, 128)
    SC[:, 1] = rng.uniform(-3, 0, 128)
    V8 = codes((128, 128))
    PM = rng.standard_normal((128, 16)).astype(np.float32)
    KC = np.zeros((128, 64), np.uint8)
    ins = [K8.view(np.float32).reshape(128, 512), Qb.view(np.float32), Y, SC, V8.view(np.float32),
           PM, KC.view(np.float32)]
    lines = []
    for i, a in enumerate(ins):
        assert a.shape == IN_SHAPES[i], (i, a.shape)
        np.ascontiguousarray(a).tofile(plan / f"in{i}.bin")
        lines.append(f"buf in{i} {a.nbytes} in{i}.bin")
    (plan / "kv8probe.neff").write_bytes(emit(work / "e").read_bytes())
    lines += [f"buf O {4 * 128 * NO}", "step kv8probe.neff " + ",".join(f"input{i}=in{i}" for i in range(len(ins)))
              + " output0=O", "out O", "out in6", "iters 3"]
    (plan / "plan.txt").write_text("\n".join(lines) + "\n")
    neffchain_run.run(plan, work / "out", timeout=300)
    Ob = np.fromfile(work / "out" / "O", np.float32).reshape(128, NO)
    f64 = np.float64
    rel = lambda a, b: float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))
    dK = decode_e4m3(K8).astype(f64)
    exp0 = sum(qm.astype(f64)[:, j, :].T @ dK[:, j, :] for j in range(4))
    print("r0 fp8 scores [16,512] rel max err:", rel(Ob[:16, R["r0"]:R["r0"] + 512], exp0))
    P = bf16(Y[:16]).astype(f64)
    T = np.concatenate([P[:, 128 * k:128 * k + 128].T for k in range(4)], 1)
    print("r1 bf16 transposes exact:", np.array_equal(Ob[:, R["r1"]:R["r1"] + 64], T),
          rel(Ob[:, R["r1"]:R["r1"] + 64], T))
    Vf = decode_e4m3(V8).astype(f64)
    pv = bf16(PM).astype(f64).T @ Vf
    print("r2 bf16 PV (V via ACT fp8->bf16) rel max err:", rel(Ob[:16, R["r2"]:R["r2"] + 128], pv))
    e = np.exp(Y[:16].astype(f64) * SC[:16, :1] + SC[:16, 1:2])
    r3 = Ob[:16, R["r3"]:R["r3"] + 512]
    print("r3 exp(scale_ptr, bias_ptr) -> bf16 rel max err:", rel(r3, e), "bf16-exact vs bf16(exp):",
          float(np.mean(r3 == bf16(e.astype(np.float32)))))
    print("r4 reduce-add bf16 in, rel err vs sum(r3):", rel(Ob[:16, R["r4"]], r3.astype(f64).sum(1)))
    print("r5 zero-stride DMA rows 0..3 == Y[0]:", [bool(np.array_equal(Ob[p, R["r5"]:R["r5"] + 512], Y[0]))
                                                   for p in range(4)])
    r6 = np.ascontiguousarray(Ob[:, R["r6"]:R["r6"] + 16]).view(np.uint8)
    print("r6 DVE fp8 x fp8 -> fp8 exact:", np.array_equal(decode_e4m3(r6), qm.reshape(128, 64)))
    print("r7 mixed bf16 stat x fp8 mov rel max err:", rel(Ob[:16, R["r7"]:R["r7"] + 128], pv))
    kc = np.fromfile(work / "out" / "in6", np.uint8).reshape(128, 64)
    r8 = np.ascontiguousarray(Ob[:, R["r8"]:R["r8"] + 16]).view(np.uint8)
    print("r8 1-byte scatter into input: column 5 == q8[:,0]:", np.array_equal(kc[:, 5], q8[:, 0]),
          "others zero:", int(np.count_nonzero(np.delete(kc, 5, 1))) == 0,
          "read-back == :", np.array_equal(r8, kc))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
