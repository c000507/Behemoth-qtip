#!/usr/bin/env python3
"""Device probes for the tools/nisa.py builders (+ DVE RAW regression).

Each probe is one tiny graph: x [128, N] f32 -> program -> y [128, N] f32,
all probes in one neffchain run on trn1, each checked against numpy.

usage: python3 tools/nisa_probe.py WORKDIR
"""
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neffchain_run  # noqa: E402
import nisa as n  # noqa: E402
from direct_plan import ChainPlan, read_out  # noqa: E402
from qkv_rope_synth import container  # noqa: E402

N = 8
X, Y, T, U, SC = (n.SCRATCH0 + 64 + 256 * i for i in range(5))
XV = np.array([1.0, 4.0, 16.0, 0.25, -0.5, 2.0, -3.0, 0.125], np.float32)


def program(body, final, act_set="exp"):
    """body(eng) appends instructions; final = (sem, value) the out DMA waits on."""
    eng = {k: bytearray(n.PROLOGUE) for k in ("pe", "act", "pool", "sp")}
    eng["act"] += n.slot(35)
    rb = 4 * N
    eng["pool"] += n.dma(n.SEM_DMA0, n.hbm(0), (rb, 1, 128, 1), n.sbuf(X),
                         (n.PART_STRIDE, 1, 128, 1), rb)
    ve = n.VeChain(SC)
    body(eng, ve)
    eng["pool"] += n.dma(n.SEM_DMA0 + 1, n.sbuf(Y), (n.PART_STRIDE, 1, 128, 1), n.hbm(1),
                         (rb, 1, 128, 1), rb, wait=final(ve))
    eng["pool"] += n.slot(164, wait=(n.SEM_DMA0 + 1, 16))[:32] + bytes(32)
    streams = {"PE0.bin": bytes(eng["pe"]), "Activation0.bin": bytes(eng["act"]),
               "DVE0.bin": bytes(ve.buf), "Pool0.bin": bytes(eng["pool"]), "SP0.bin": bytes(eng["sp"])}
    return streams, act_set


IN = (n.SEM_DMA0, 16)
ACT1 = lambda ve: (n.SEM_ACT, 1)
DVE_ALL = lambda ve: (n.SEM_DVE, ve.n)


def p_pool_rsqrt(e, ve):
    e["pool"] += n.pool_rsqrt(X, Y, N, wait=IN)


def p_recip(e, ve):
    ve.op(n.reciprocal, X, Y, N, ext=IN)


def p_reduce_add(e, ve):
    ve.op(n.reduce, X, Y, N, n.ALU_ADD, ext=IN)


def p_reduce_max(e, ve):
    ve.op(n.reduce, X, Y, N, n.ALU_MAX, ext=IN)


def p_act_affine(e, ve):
    e["act"] += n.act(X, Y, N, n.F_COPY, wait=IN, upd=n.SEM_ACT, scale=0.5, bias=2.0)


def p_act_identity_affine(e, ve):
    e["act"] += n.act(X, Y, N, n.F_IDENTITY, wait=IN, upd=n.SEM_ACT, scale=0.5, bias=2.0)


def p_act_tanh(e, ve):
    e["act"] += n.act(X, Y, N, n.F_TANH, wait=IN, upd=n.SEM_ACT, scale=0.5)


def p_act_exp(e, ve):
    e["act"] += n.act(X, Y, N, n.F_EXP, wait=IN, upd=n.SEM_ACT, scale=-1.0)


def p_act_square(e, ve):
    e["act"] += n.act(X, Y, N, n.F_SQUARE, wait=IN, upd=n.SEM_ACT)


def p_act_scale_ptr(e, ve):
    e["act"] += n.act(X, Y, N, n.F_COPY, wait=IN, upd=n.SEM_ACT, scale_ptr=X + 12)


def p_act_bias_ptr(e, ve):
    e["act"] += n.act(X, Y, N, n.F_EXP, wait=IN, upd=n.SEM_ACT, bias_ptr=X + 4)


def p_dve_ts(e, ve):
    ve.op(n.ts, X, Y, N, n.ALU_ADD, 1.0, n.ALU_MUL, 0.5, ext=IN)


def p_dve_raw_chain(e, ve):
    """RAW regression: t = x*x; u = t+x; y = u*t (each reads the previous)."""
    ve.op(n.tensor_tensor, X, X, T, N, n.ALU_MUL, ext=IN)
    ve.op(n.tensor_tensor, T, X, U, N, n.ALU_ADD)
    ve.op(n.tensor_tensor, U, T, Y, N, n.ALU_MUL)


x = np.tile(XV, (128, 1))
_r = np.random.default_rng(5)
xr = (np.exp(_r.uniform(-8, 8, (128, N))) * _r.choice([-1, 1], (128, N))).astype(np.float32)
EXPMASK = float(np.frombuffer(np.uint32(0x7F800000).tobytes(), np.float32)[0])


def p_recip_rand(e, ve):
    ve.op(n.reciprocal, X, Y, N, ext=IN)


def p_and_expmask(e, ve):
    ve.op(n.ts, X, Y, N, 10, EXPMASK, n.ALU_BYPASS, 0.0, ext=IN)
with np.errstate(all="ignore"):
    PROBES = {
        "pool_rsqrt": (p_pool_rsqrt, lambda ve: (n.SEM_POOL, 1), 1 / np.sqrt(x)),
        "dve_reciprocal": (p_recip, DVE_ALL, 1 / x),
        "dve_reduce_add": (p_reduce_add, DVE_ALL, x.sum(1, keepdims=True)),
        "dve_reduce_max": (p_reduce_max, DVE_ALL, x.max(1, keepdims=True)),
        "act_copy_affine": (p_act_affine, ACT1, x * 0.5 + 2),
        "act_tanh": (p_act_tanh, ACT1, np.tanh(x * 0.5)),
        "act_exp": (p_act_exp, ACT1, np.exp(-x)),
        "act_square": (p_act_square, ACT1, x * x),
        "act_scale_ptr": (p_act_scale_ptr, ACT1, x * x[:, 3:4]),
        "act_bias_ptr": (p_act_bias_ptr, ACT1, np.exp(x + x[:, 1:2])),
        "dve_ts_add_mul": (p_dve_ts, DVE_ALL, (x + 1) * 0.5),
        "dve_raw_chain": (p_dve_raw_chain, DVE_ALL, (x * x + x) * x * x),
        "dve_recip_random": (p_recip_rand, DVE_ALL, 1 / xr),
        "dve_and_expmask": (p_and_expmask, DVE_ALL, np.exp2(np.floor(np.log2(np.abs(xr))))),
    }


RAND = ("dve_recip_random", "dve_and_expmask")


def main(work: Path):
    p = ChainPlan(work / "plan")
    p.buf("x", init=x)
    p.buf("xr", init=xr)
    for name, (body, final, _) in PROBES.items():
        streams, aset = program(body, final)
        sp = {"#comment": "none", "desc": [], "id": 0, "queue": "qSPSpillReload0",
              "semaphore": n.SEM_IDENT}
        neff = container(p.root / f"_{name}", streams, sp, [(128, N)], (128, N), name, act_set=aset)
        shutil.copy(neff, p.root / f"{name}.neff")
        shutil.rmtree(p.root / f"_{name}")
        p.buf(f"y_{name}", 128 * N * 4)
        p.step(p.root / f"{name}.neff", ["xr" if name in RAND else "x"], [f"y_{name}"])
        p.out(f"y_{name}")
    p.write(iters=1)
    neffchain_run.run(p.root, work / "out", timeout=600)
    ok = True
    for name, (_, _, ref) in PROBES.items():
        try:
            y = read_out(work / "out", f"y_{name}", (128, N))[:, :ref.shape[1]]
        except FileNotFoundError:
            print(f"{name:22s} NO OUTPUT"); ok = False; continue
        fin = np.isfinite(ref)
        d = (np.abs(y[fin] - ref[fin]) / np.maximum(np.abs(ref[fin]), 1e-30)).max() if name in RAND else \
            np.abs(y[fin] - ref[fin]).max() / max(np.abs(ref[fin]).max(), 1e-30)
        good = d < 1e-3
        ok &= good
        print(f"{name:22s} rel {d:.2e} {'PASS' if good else 'FAIL'}  row0 {np.round(y[0], 4)}")
    print("NISA PROBES PASS" if ok else "NISA PROBES FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
