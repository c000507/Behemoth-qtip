#!/usr/bin/env python3
"""Runtime collectives (all-reduce) inside directly emitted NEFFs.

ABI (docs/neuron-collectives.md, copied from neuronx-cc 2.26 all-reduce
NEFFs): the collective is a 128-byte pair on the Pool queue,

  PSEUDO_TRIGGER_COLLECTIVE2 (217): events (wait on the producer, update =
      increment the collective's completion semaphore), op @12 (4 = add),
      dtype @13, ctype @14 (1 = all-reduce), src0 address @16 + access
      pattern @24 (u32 1, u32 1, u32 num_elem, u32 1), src1 unused;
  PSEUDO_EXTENSION (218) = the TRIGGER_COLLECTIVE2_EXT struct: group / channel
      / stream ids (0), dst address @8 + the same pattern @16;

src and dst are `virtual` vars (runtime-allocated collective scratch,
`backing_variable_off`) addressed as (0x10 << 56) | (var_id << 32) | offset.
def.json carries cc_streams.num_streams = 1 and replica_groups; the NEFF is
loaded with nrt_load_collectives on every rank (neffchain `ccload`).

usage: python3 tools/cc_synth.py OUTDIR VARIANT
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glm_synth as g  # noqa: E402
import qkv_rope_synth as qr  # noqa: E402

OP_ADD, CT_ALLREDUCE = 4, 1
CC_SEM = 40                 # first collective completion semaphore (above the 8..39 DMA queue sets)
DT_F32, DT_BF16 = 0x0A, 0x06


def vaddr(var_id: int, off: int = 0) -> int:
    """Var-relative address (marker 0x10; var 0 = SB, so g.sbuf(a) is vaddr(0, a))."""
    return (0x10 << 56) | (var_id << 32) | off


def allreduce(src: int, dst: int, nelem: int, upd: int, wait=None, dtype=DT_F32,
              op=OP_ADD, stream=0, channel=0, group=0) -> bytes:
    """PSEUDO_TRIGGER_COLLECTIVE2 + PSEUDO_EXTENSION (128 B): dst = sum over
    the replica group of src (nelem elements). Completion increments `upd`."""
    a = bytearray(64)
    g._head(a, 217, wait, upd)
    a[12], a[13], a[14], a[15] = op, dtype, CT_ALLREDUCE, 0
    struct.pack_into("<QIIII", a, 16, src, 1, 1, nelem, 1)
    b = bytearray(64)
    b[0] = 218
    struct.pack_into("<HHH", b, 2, group, channel, stream)
    struct.pack_into("<QIIII", b, 8, dst, 1, 1, nelem, 1)
    return bytes(a) + bytes(b)


def nop(wait) -> bytes:
    return g.slot(164, wait=wait)


def _blank():
    return g.PROLOGUE


def _sp_dma(sem):
    return {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": g.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}],
        "id": 0, "queue": "qSPSpillReload0", "semaphore": sem}


def emit_allreduce(outdir, n=5120, reps=1, qsems=(8, 24), cc_sem=40, name="ar", direct=False,
                   distinct_sems=False, chain_bufs=False, voff=0, stream=0, channel=0, dtype=DT_F32):
    """input0 [n] f32 -> output0 [n] f32 = all-reduce sum over ranks {0, 1},
    `reps` times (rep k >= 2 all-reduces the previous result again, so
    output = 2^(reps-1) * sum). direct=True points the collective at the
    input / output vars themselves instead of virtual scratch vars.
    distinct_sems: collective k signals cc_sem + k (else all signal cc_sem,
    waits count up); chain_bufs: collective k reads virtual k, writes k + 1
    (else two virtual buffers ping-pong). voff: added to every virtual
    var's backing offset; stream / channel: PSEUDO_EXTENSION ids; dtype:
    the collective's element type (the graph's tensors stay f32-sized bytes;
    DT_BF16 all-reduces 2n bf16 values)."""
    nb = 4 * n
    vin, vout = 3, 4                          # var ids: input0 = 1, output0 = 2, then the virtuals
    pool = bytearray(_blank())
    d0, d1 = qsems[0], qsems[0] + 1
    if direct:
        src, dst = vaddr(1), vaddr(2)
        for k in range(reps):
            s_, t_ = (src, dst) if k == 0 else (dst, dst)
            pool += allreduce(s_, t_, n, upd=cc_sem, wait=(cc_sem, k) if k else None, stream=stream, channel=channel)
        pool += nop((cc_sem, reps))
        vv = []
    else:
        pool += g.dma(d0, g.hbm(0), (1, 1, 1, 1), vaddr(vin), (1, 1, 1, 1), nb)
        nbuf = reps + 1 if chain_bufs else 2
        bufs = [vin + i for i in range(nbuf)]
        sem = (lambda k: cc_sem + k) if distinct_sems else (lambda k: cc_sem)
        done = (lambda k: (sem(k), 1)) if distinct_sems else (lambda k: (cc_sem, k + 1))
        for k in range(reps):
            s_, t_ = bufs[k % nbuf], bufs[(k + 1) % nbuf]
            pool += allreduce(vaddr(s_), vaddr(t_), n * (2 if dtype == DT_BF16 else 1), upd=sem(k),
                              wait=(d0, 16) if k == 0 else done(k - 1), stream=stream, channel=channel, dtype=dtype)
        last = bufs[reps % nbuf]
        pool += g.dma(d1, vaddr(last), (1, 1, 1, 1), g.hbm(1), (1, 1, 1, 1), nb, wait=done(reps - 1))
        pool += nop((d1, 16))
        step = (nb + 4095) // 4096 * 4096
        vv = [(f"{name}_cc{i}", (i % 2) * step if not chain_bufs else 0, nb) for i in range(nbuf)]
        if not chain_bufs:
            vv = [(f"{name}_cc{i}", voff + i * step, nb) for i in range(nbuf)]
        else:   # the compiler's layout: consecutive buffers alternate between two offsets
            vv = [(f"{name}_cc{i}", voff + (i % 2) * step, nb) for i in range(nbuf)]
    streams = {"PE0.bin": _blank(), "Activation0.bin": _blank(), "DVE0.bin": _blank(),
               "Pool0.bin": bytes(pool), "SP0.bin": _blank()}
    return qr.container(outdir, streams, _sp_dma(qsems[1]), [(n,)], (n,), name, act_set="exp",
                        cc={"vvars": vv, "groups": [[0, 1]]}, qsems=qsems)


def emit_copy(outdir, n=5120, name="nocc"):
    """Same shape, no collective: output0 = input0 (one HBM->HBM DMA) - the
    launch-cost baseline for emit_allreduce."""
    nb = 4 * n
    pool = bytearray(_blank())
    pool += g.dma(8, g.hbm(0), (1, 1, 1, 1), g.hbm(1), (1, 1, 1, 1), nb)
    pool += nop((8, 16))
    streams = {"PE0.bin": _blank(), "Activation0.bin": _blank(), "DVE0.bin": _blank(),
               "Pool0.bin": bytes(pool), "SP0.bin": _blank()}
    return qr.container(outdir, streams, _sp_dma(24), [(n,)], (n,), name, act_set="exp")


VARIANTS = {
    "replica": dict(qsems=(24, 40), cc_sem=8),      # the compiler's semaphore layout
    "ours": dict(qsems=(8, 24), cc_sem=40),         # our container's queue sems, cc on 40
    "ours8": dict(qsems=(8, 24), cc_sem=40, reps=8),
    "ours64": dict(qsems=(8, 24), cc_sem=40, reps=64),
    "direct": dict(qsems=(8, 24), cc_sem=40, direct=True),
    "s8": dict(qsems=(8, 24), cc_sem=40, reps=8, distinct_sems=True),
    "b8": dict(qsems=(8, 24), cc_sem=40, reps=8, chain_bufs=True),
    "bf16": dict(qsems=(8, 24), cc_sem=40, dtype=DT_BF16),   # same 20 KB, read as 10240 bf16
    "b64": dict(qsems=(8, 24), cc_sem=40, reps=64, chain_bufs=True),
    "rb8": dict(qsems=(24, 40), cc_sem=8, reps=8, chain_bufs=True),     # compiler layout, 8 chained
    "rp8": dict(qsems=(24, 40), cc_sem=8, reps=8),                       # compiler layout, 8 ping-pong
    "sb8": dict(qsems=(8, 24), cc_sem=40, reps=8, distinct_sems=True, chain_bufs=True),
}

if __name__ == "__main__":
    out, v = Path(sys.argv[1]), sys.argv[2]
    print(emit_copy(out) if v == "nocc" else emit_allreduce(out, name=v, **VARIANTS[v]))
