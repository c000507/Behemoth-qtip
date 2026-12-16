#!/usr/bin/env python3
"""Instruction builders for hand-built single-graph NEFF programs (class A).

Re-exports the device-proven glm_synth builders and adds the ones the fused
decode block needs. Field layouts decoded from the frozen compiler oracles in
tools/oracle_sg00 (rmsg128 / softmax128 / sdpa_*); every new builder is
device-probed by tools/nisa_probe.py before use.

  act(...)         ACTIVATE op33 with immediate scale/bias, SB bias pointer,
                   or SB per-partition scale pointer (softmax pass-2 mode)
  reduce(...)      DVE TENSOR_REDUCE_ARITH op66 (free-axis sum/max per partition)
  reciprocal(...)  DVE RECIPROCAL op72
  pool_ts(...)     Pool (GpSimd) TENSOR_SCALAR op67 - RSQRT (ALU 29) is real
                   here (rmsg128 oracle), unlike the DVE RSQRT stub
  ts(...)          DVE tensor_scalar op67 (glm_synth layout, any two ALU ops)

ENGINE RULE (device finding 2026-12-16): DVE does not interlock read-after-
write between its own instructions. A DVE op that reads what an earlier DVE
op wrote must wait on that producer's semaphore update (SEM_DVE). Use
VeChain to emit DVE ops: it tracks the count and inserts the wait.
"""
from __future__ import annotations

import struct

from glm_synth import (BANK, FP32, IDENT, NBANKS, PART_STRIDE, PROLOGUE, PSUM,  # noqa: F401
                       SCRATCH0, SEM_ACT, SEM_DMA0, SEM_DVE, SEM_IDENT, SEM_PE, UPD_INC,
                       WAIT_GE, _head, _pattern, _put, dma, dma_trigger, hbm, ldweights,
                       matmul, memset, sbuf, slot, tensor_scalar, tensor_tensor)

SEM_POOL = 3           # Pool compute progress (rmsg128 oracle uses sem 3 for its Pool op67)
ALU_BYPASS, ALU_ADD, ALU_SUB, ALU_MUL, ALU_MAX, ALU_MIN = 0, 4, 5, 6, 8, 9
ALU_RSQRT = 29
F_IDENTITY, F_EXP, F_TANH, F_SQUARE, F_COPY = 1, 7, 6, 30, 0x80


def act(src, dst, n, func, nch=128, wait=None, upd=None, scale=1.0, bias=0.0,
        bias_ptr=None, scale_ptr=None):
    """ACTIVATE: dst = func(src * scale + bias). Device-probed (nisa_probe.py):
    copy(0x80) honours the immediate bias, identity(1) ignores it.
    scale: f32 immediate, or scale_ptr = SB address of one f32 per partition.
    bias:  f32 immediate, or bias_ptr = SB address of one f32 per partition."""
    b = bytearray(64)
    _head(b, 33, wait, upd)
    if bias_ptr is None:
        b[12], b[15] = 1, 1
        b[32] = 0xAA
        _put(b, 40, 'f', bias)
    else:
        b[32] = 0xAA           # softmax128 oracle pass-1 form (glm's 0x7A form ignores the ptr)
        _put(b, 40, 'I', bias_ptr)
    if scale_ptr is not None:
        b[13] = 1
        _put(b, 36, 'I', scale_ptr)
    else:
        _put(b, 36, 'f', scale)
    _pattern(b, 16, src, n)
    b[33], b[34], b[35] = FP32, nch, func
    _pattern(b, 48, dst, n)
    return bytes(b)


def _ve_pat(b, off, addr, num, step=1):
    """DVE op66/op72 access pattern: addr u32, steps (1,step,1), nums (1, num, 1)."""
    _put(b, off, 'I', addr)
    _put(b, off + 4, 'hHH', 1, step, 1)
    _put(b, off + 10, 'HHH', 1, num, 1)


def reduce(src, dst, n, alu, nch=128, wait=None, upd=None, step=1):
    """TENSOR_REDUCE_ARITH: dst[p] = reduce_alu(src[p, 0:n*step:step]) (one f32 per partition)."""
    b = bytearray(64)
    _head(b, 66, wait, upd)
    _ve_pat(b, 12, src, n, step)
    _put(b, 28, 'HH', 1, 1)
    b[32], b[33], b[34] = FP32, FP32, nch
    b[36], b[37] = alu, 2
    _ve_pat(b, 44, dst, 1)
    _put(b, 60, 'HH', 1, 1)
    return bytes(b)


def reciprocal(src, dst, n, nch=128, wait=None, upd=None):
    """RECIPROCAL: dst = 1/src elementwise, n per partition."""
    b = bytearray(64)
    _head(b, 72, wait, upd)
    _ve_pat(b, 12, src, n)
    _put(b, 28, 'HH', 1, 1)
    b[32], b[33], b[34] = FP32, FP32, nch
    _ve_pat(b, 44, dst, n)
    _put(b, 60, 'HH', 1, 1)
    return bytes(b)


def ts(src, dst, n, op0, imm0, op1=ALU_MUL, imm1=1.0, nch=128, wait=None, upd=None, opcode=67):
    """TENSOR_SCALAR (op67): dst = (src op0 imm0) op1 imm1. On DVE (glm layout) or,
    emitted into the Pool stream, on GpSimd (pool_ts)."""
    b = bytearray(64)
    _head(b, opcode, wait, upd)
    _pattern(b, 16, src, n)
    b[32], b[33], b[34] = FP32, FP32, nch
    b[36], b[37] = op0, op1
    _put(b, 40, 'ff', imm0, imm1)
    _pattern(b, 48, dst, n)
    return bytes(b)


def pool_rsqrt(src, dst, n, nch=128, wait=None, upd=SEM_POOL):
    """Pool engine rsqrt (rmsg128 oracle: op67 ALU 0x1d, op1 bypass, imms 0)."""
    return ts(src, dst, n, ALU_RSQRT, 0.0, ALU_BYPASS, 0.0, nch=nch, wait=wait, upd=upd)


class VeChain:
    """DVE stream with mandatory RAW ordering. Every op bumps SEM_DVE and waits
    for all previous DVE ops (SEM_DVE >= count): DVE is fully serialized. An
    external dependency (another engine's semaphore) is carried by a 1-element
    op on a scratch word placed first; the real op then waits on it via
    SEM_DVE. Cost: one tiny op per external wait."""

    def __init__(self, scratch):
        self.buf = bytearray(PROLOGUE)
        self.n = 0
        self.scratch = scratch

    def _emit(self, ins):
        self.buf += ins
        self.n += 1
        return self.n

    def op(self, builder, *a, ext=None, **kw):
        if ext is not None:
            # carrier: reads the (never DVE-written) identity, writes the scratch word
            self._emit(ts(IDENT, self.scratch, 1, ALU_BYPASS, 0.0, ALU_BYPASS, 0.0,
                          wait=ext, upd=SEM_DVE))
        w = (SEM_DVE, self.n) if self.n else None
        return self._emit(builder(*a, wait=w, upd=SEM_DVE, **kw))
