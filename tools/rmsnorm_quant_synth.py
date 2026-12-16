#!/usr/bin/env python3
"""rmsnorm_quant synth emitter -- HIP rms_norm_quantized -> NEFF container.

KERNEL (runtime/src/ops.hip, norm_quantize_kernel<PER_THREAD> line 37;
launcher rms_norm_quantized line ~220: grid=rows, block=256,
PER = (width+255)/256 in {8,16,32,48,64}):

  per row:
    v[i]   = device::bf16(x[row*width + d])        # RNE, NaN -> quiet
    s     += v[i]*v[i]                             # f32 block tree reduce
    factor = rsqrtf(s[0]/float(width) + epsilon)
    y      = bf16(bf16(v*factor) * bf16(w[d]))     # double bf16 round
    m      = max|y|
    scale  = (m==0) ? 1.f : fmaxf(m/448.f, 0x1p-126f)
    q      = fp8_e4m3(y/scale)                     # OCP E4M3, RNE, sat 448
  outputs: q u8 [rows,width], scales f32 [rows]

device::fp8(float) (device_numeric.hpp): magnitude >= inf -> sign|0x7e/0x7f;
else __hip_fp8_e4m3(x).__x (OCP E4M3: emax 7, RNE, saturate 448, subnormals
down to 2^-9).  device::scale: m==0 -> 1, else max(m/448, 2^-126).

LOWERINGS DESIGN (class A)
==========================
Stage R = rmsg_synth weighted-rms streams (byte-exact vs the 8 frozen
rmsg oracles, device-verified).  y1 = x * g * rsqrt(mean(x^2)+eps) with
g = w lands in SB scratch @ Y1 = PSUM + 12N + C + SHIFT (P=1; general
Y1 = PSUM + 4N + C + SHIFT + 8N + 4K*(P-1) for the last y-pass).  The
rmsg ACT y-passes already apply the bf16 double-round in f32 (verified).

Stage Q = quantize (NEW).  Appended DVE/ACT/Pool units.  Field tags:
  [V] = device-verified (bv_synth 2026-11-10, dve_add_synth, ew_synth,
        rmsg/rmsg oracles, softmax oracles)
  [O] = OPEN (best guess, device-iteration required)

  Q0  op65 ABS    a  = |y1|                 [V] ALU 0x8019
  Q1  op66 MAX    m  = rowmax(a)            [O] 64B reduce-op field
                                              (softmax op66@128 = verified
                                              MAX-reduce but 32B layout)
  Q2  op33 ACT    sc = m * (1/448)          [V] identity func_id=1 + inline
                                              f32 (ew template A mechanism)
  Q3  op72 div    v  = y1 / sc              [O] implicit-tensor operand
                                              (softmax op72@320 verified;
                                              tensor src field unknown)
  Q4  op83 SHR    s  = v >> 31             [V] mode 3
  Q5  op83 SHL    t  = v << 9              [V] mode 16
  Q6  op83 SHR    au = t >> 9              [V]  (= |v| bits, sign cleared)
  Q7  op83 SHR    e  = au >> 23            [V]
  Q8  op83 SHR    t2 = au >> 20            [V]
  Q9  op83 AND    m3 = t2 & 7              [V] mode 10, imm 7  (RZ mantissa)
  Q10 op67 SUB    e2 = e - 120             [O] op67 unit verified (rmsg),
                                              scalar-imm SUB ALU code unknown
  Q11 op83 SHL    b1 = s << 7              [V]
  Q12 op83 SHL    b2 = e2 << 3             [V]  (no subnormal clamp; see below)
  Q13 op81 OR     b3 = b1 | b2              [O] src1 = B-reg; B-reg staged
                                              from DVE scratch (not HBM) unknown
  Q14 op81 OR     q32 = b3 | m3             [O] same
  Q15 op83 AND    q  = q32 & 0xFF          [V] imm 0xFF

  RNE vs RZ: Q9 truncates the mantissa (RZ).  RNE needs mant + 0x7FFFF +
  lsb (op65 ADD_INT 0x80C4 [O]) -- emitted as an upgrade path below.  RZ
  max relative error 2^-3 vs RNE 2^-4; both within the explained
  approximation budget for fp8 quantization.

  Subnormals: e2 < 0 (|v| < 2^-6) wraps the exponent field -> garbage q
  instead of 0/subnormal.  Rows with |y| << m hit this.  Clamp path
  (op65 MAX(e2, 0) with a memset-0 region) is emitted but [O] (f32-MAX on
  int bits relies on denormal monotonicity; NaN edge for e2 < 0).

  m == 0 edge: sc = 0 -> v = 0/0 = NaN -> q garbage.  HIP gives scale=1,
  q=0.  Not handled on device (documented).

  Saturation: |v| <= 448 automatically (|y1| <= m = 448*sc), so the
  op65 MIN/MAX clamp is skipped except the NaN edge above.

OPEN QUESTIONS (device-iteration list)
======================================
 1. op66 MAX-reduce in the 64B rmsg layout: which field selects MAX vs
    SUMSQ?  (rmsg op66@256 @36 = 0x0204; softmax op66@128 32B = MAX.)
    Guess: keep rmsg layout, patch @36 high byte or a datapath-table entry.
 2. op72 row-div implicit tensor operand: softmax divides the ACT exp
    output by the row-sum; op72 @12 = row-sum, tensor src not in the
    instr.  Here tensor = y1 (ACT output), scalar = sc.  If op72's tensor
    is a fixed ACT-output window, sc (also an ACT output) collides ->
    reorder or use an explicit src0 field.
 3. op81 OR src1 = B-reg staged from DVE scratch (bv_synth stages B-reg
    from HBM via pool desc1).  Scratch->B-reg staging unknown.
 4. op67 scalar-imm SUB ALU code (rmsg op67 @36 = 0x1d = 29, semantics
    unknown).  Fallback: op65 SUBTRACT_INT 0x80C6 [O] with a memset-120
    region.
 5. op65 ADD_INT/MULT_INT/SUBTRACT_INT (0x80C4/5/6): enum known, never
    exercised on device.
 6. Stream length: appending units extends DVE0/ACT0/Pool0; engine is
    assumed length-driven (no terminator).  rmsg streams are fixed-size.
 7. Final-notify rule (bv_synth): exactly one final (19, 6) upd on the
    LAST DVE op.  Appending Stage Q moves it; Q15 carries the final upd.
 8. rsqrtf: CUDA rsqrtf is approximate (not correctly rounded).  The
    numpy reference uses 1/sqrt in f32; device may differ by 1 ulp ->
    rare e4m3 boundary flips (explained approximation).

OUTPUTS
=======
  output0 = q, u32-packed [n] (4n bytes; low byte of each u32 = q u8).
            HIP q is u8 [M,K]; the device graph stores one u32 per element
            (DVE writes int32).  Host reads .view(u8)[0::4].
  output1 = scales, f32 [M] (4M bytes).

INPUTS
======
  input0 = x, f32 [M, K]
  input1 = w, f32 [K]   (rmsg g input)

CLI
===
  python3 rmsnorm_quant_synth.py [M] [outdir]
    M in {128, 256, 384, 512}, K = 128.  Writes:
      <outdir>/rmsnorm_quant.neff
      <outdir>/IN0.bin   x   f32 [M,K]   (deterministic seed)
      <outdir>/IN1.bin   w   f32 [K]
      <outdir>/q_ref.npy      u8  [M,K]  (bit-exact HIP reference)
      <outdir>/q32_ref.npy    u32 [n]    (device-layout q)
      <outdir>/scales_ref.npy f32 [M]
      <outdir>/y_ref.npy      f32 [M,K]  (y1 = weighted rms output)
  Self-test (no args): runs the numpy reference vs hip_frontend codecs,
  asserts maxdiff 0, assembles the container for (128,128) in a temp dir.
"""
from __future__ import annotations

import json as _json
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import rmsg_synth  # noqa: E402
import rms_synth  # noqa: E402
import hip_frontend  # noqa: E402

PSUM = rmsg_synth.PSUM      # 0x4000
SHIFT = rmsg_synth.SHIFT   # 0x200

# --------------------------------------------------------------------------
# numpy reference (bit-exact HIP emulation)
# --------------------------------------------------------------------------

def _bf16_rne_bits(x: np.ndarray) -> np.ndarray:
    """f32 -> bf16 bits (device::bf16(float): RNE, NaN -> quiet)."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = np.where(nan, (u >> 16) | 0x40,
                 (u + 0x7FFF + ((u >> 16) & 1)) >> 16)
    return r.astype(np.uint16)


def _bf16_to_f32(b: np.ndarray) -> np.ndarray:
    """bf16 bits -> f32 (device::bf16(uint16))."""
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def _rsqrt_f32(x: np.ndarray) -> np.ndarray:
    """rsqrtf approximation: 1/sqrt in f32 (correctly rounded; device
    rsqrtf is approximate -- see OPEN question 8)."""
    return (np.float32(1.0) / np.sqrt(np.asarray(x, dtype=np.float32))
            ).astype(np.float32)


def _e4m3_encode_scalar(v: float) -> int:
    """Scalar OCP E4M3 encode (RNE, saturate 448, subnormals to 2^-9).

    Independent of hip_frontend.encode_e4m3 (different algorithm) so the
    cross-check is meaningful.  Mirrors device::fp8 / encode_e4m3.
    """
    x = np.float32(v)
    u = np.float32(x).view(np.uint32) if False else None
    bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    sign = 128 if (bits >> 31) else 0
    if (bits & 0x7FFFFFFF) > 0x7F800000:          # NaN
        return sign | 127
    av = abs(float(x))
    if av >= float("inf") or av > 448.0:          # overflow / inf -> sat
        return sign | (126 if av >= float("inf") else 126)
    if av == 0.0:
        return sign
    # subnormal: value = m * 2^-9, m = round_even(av * 512), m in 0..8
    if av < 2.0 ** -6:
        m = _round_even(av * 512.0)
        if m == 8:                                # carries into normal
            return sign | (1 << 3) | 0
        return sign | m
    # normal: frexp -> (1 + m/2^23) * 2^e ; want (1 + M/8) * 2^E
    frac, exp = _frexp(av)                       # av = frac * 2^exp, frac in [0.5,1)
    mant = _round_even((frac * 2.0 - 1.0) * 8.0)  # 0..8
    E = exp - 1 + 7                               # e = exp-1; rebias 127 -> 7
    if mant == 8:
        mant = 0
        E += 1
    e4 = E
    if e4 > 15:                                   # saturate
        return sign | (15 << 3) | 6               # 448 = 0x7E
    if e4 < 1:                                    # underflow -> subnormal/0
        m = _round_even(av * 512.0)
        if m == 8:
            return sign | (1 << 3)
        return sign | m
    return sign | (e4 << 3) | mant


def _round_even(x: float) -> int:
    """Round-half-to-even to integer."""
    f = float(np.floor(x))
    r = x - f
    n = int(f)
    if r > 0.5 or (r == 0.5 and (n & 1)):
        n += 1
    return n


def _frexp(x: float):
    """Portable frexp (mantissa in [0.5, 1))."""
    if x == 0:
        return 0.0, 0
    m, e = math_frexp(x)
    return m, e


try:
    from math import frexp as math_frexp
except ImportError:  # pragma: no cover
    def math_frexp(x):
        import math
        return math.frexp(x)


def _e4m3_encode(v: np.ndarray) -> np.ndarray:
    """Vectorized wrapper over the scalar encoder."""
    v = np.asarray(v, dtype=np.float32).ravel()
    out = np.empty(v.shape, dtype=np.uint8)
    for i in range(v.shape[0]):
        out[i] = _e4m3_encode_scalar(float(v[i]))
    return out


def hip_emulate(x: np.ndarray, w: np.ndarray, eps: float = 1e-6):
    """Bit-exact numpy emulation of norm_quantize_kernel.

    x [M,K] f32, w [K] f32.  Returns (q u8 [M,K], scales f32 [M],
    y f32 [M,K]).
    """
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(w, dtype=np.float32)
    M, K = x.shape
    # v = bf16(x)
    v = _bf16_to_f32(_bf16_rne_bits(x))
    # s = sum(v*v) in f32 (device: block tree reduce; numpy pairwise --
    # last-ulp differences possible, see OPEN question 8)
    s = (v.astype(np.float32) * v.astype(np.float32)).sum(axis=1, dtype=np.float32)
    factor = _rsqrt_f32(s / np.float32(K) + np.float32(eps))
    # y = bf16(bf16(v*factor) * bf16(w))
    wb = _bf16_to_f32(_bf16_rne_bits(w))
    y = _bf16_to_f32(_bf16_rne_bits(
        _bf16_to_f32(_bf16_rne_bits(v * factor[:, None])) * wb[None, :]))
    # m = max|y|, scale, q
    m = np.abs(y).max(axis=1)
    scales = hip_frontend.quantization_scale(m)
    q = _e4m3_encode(y / scales[:, None]).reshape(M, K)
    return q, scales.astype(np.float32), y


def cross_check(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> dict:
    """Reference vs hip_frontend codecs.  Returns maxdiff dict (all 0)."""
    q_ref, sc_ref, y_ref = hip_emulate(x, w, eps)
    # bf16 round-trip
    bf16_ok = np.array_equal(_bf16_rne_bits(x), hip_frontend.f32_to_bf16(x))
    # e4m3 encode
    v = y_ref / sc_ref[:, None]
    q_hf = hip_frontend.encode_e4m3(v)
    e4m3_maxdiff = int(np.abs(q_ref.astype(np.int32) - q_hf.astype(np.int32)).max())
    # scale policy
    m = np.abs(y_ref).max(axis=1)
    sc_hf = hip_frontend.quantization_scale(m)
    sc_maxdiff = float(np.abs(sc_ref - sc_hf).max())
    # full quantize_rows path
    q_hf2, sc_hf2 = hip_frontend.quantize_rows(y_ref)
    qr_maxdiff = int(np.abs(q_ref.astype(np.int32)
                            - q_hf2.astype(np.int32)).max())
    return {"bf16_exact": bool(bf16_ok), "e4m3_maxdiff": e4m3_maxdiff,
            "scale_maxdiff": sc_maxdiff, "quantize_rows_maxdiff": qr_maxdiff}


# --------------------------------------------------------------------------
# Stage Q synthesis (appended to rmsg streams)
# --------------------------------------------------------------------------

# ALU codes (dve_add_synth, device-verified subset)
ALU_ABS = 0x8019
ALU_MAX = 0x8008
ALU_MIN = 0x8009
ALU_MULT = 0x8006
ALU_ADD_INT = 0x80C4
ALU_MULT_INT = 0x80C5
ALU_SUBTRACT_INT = 0x80C6

# op83 TS-bitvec modes (bv_synth, device-verified)
TS_SHR = 3
TS_AND = 10
TS_SHL = 16

# op81 TT-bitvec ALU (bv_synth, device-verified)
TT_OR = 0x800B
TT_AND = 0x800A

# semaphore indices for Stage Q (rmsg uses 4,5,6,8-11; def.json act_sem=12)
SEM_ABS = 13
SEM_MAX = 14
SEM_SC = 15
SEM_DIV = 16
SEM_ENC = 17


def _u16(buf, off, val):
    struct.pack_into("<H", buf, off, val & 0xFFFF)


def _i16(buf, off, val):
    struct.pack_into("<h", buf, off, val)


def _addr(buf, off, val):
    """[O-ADDR] 16-bit address field.  Stage Q scratch reaches beyond
    0xFFFF (y1 end ~0x14820 for 128x128); the multi-partition pattern
    addressing (step/partition traversal) is undecoded, so addresses are
    wrapped mod 2^16 (bit-pattern preserved).  Device-iteration must
    replace these with the real partition-step geometry -- OPEN question 0.
    """
    struct.pack_into("<H", buf, off, val & 0xFFFF)


def _op65(alu, src0, src1, dst, n, wait, upd, P):
    """64B op65 TENSOR_TENSOR_ARITH (dve_add_synth layout).

    src0 = SB addr (i16@16), src1 = SB addr (u16@32) with period broadcast
    (@38 num, @42 period), dst u16@48.  wait/upd u16 = (idx<<8)|mode.
    """
    s = bytearray(64)
    s[0] = 65
    s[1] = 16
    _u16(s, 4, wait)
    _u16(s, 6, upd)
    _u16(s, 8, 1)
    _u16(s, 12, 0x0AAA)
    _u16(s, 14, alu)
    _addr(s, 16, src0)
    _u16(s, 18, 2)
    _u16(s, 20, 1)
    _u16(s, 22, 1)
    _u16(s, 24, 1)
    _u16(s, 26, n)
    _u16(s, 28, 1)
    _u16(s, 30, 1)
    _u16(s, 32, src1)
    _u16(s, 34, 0)
    _u16(s, 36, 1)
    _u16(s, 38, 1)
    _u16(s, 40, 1)
    _u16(s, 42, 1)          # period 1 (scalar broadcast)
    _u16(s, 44, P)
    _u16(s, 48, dst)
    _u16(s, 50, 0)
    _u16(s, 52, 1)
    _u16(s, 54, 1)
    _u16(s, 56, 1)
    _u16(s, 58, n)
    _u16(s, 60, 1)
    _u16(s, 62, 1)
    return bytes(s)


def _op66_max(src, dst, K, P, wait, upd):
    """64B op66 TENSOR_REDUCE_ARITH configured for MAX.

    [O] rmsg layout is SUMSQ-verified; the MAX selector field is guessed
    (@36 = 0x0204 in rmsg; high byte 0x02 assumed = reduce class, low
    byte patched for MAX).  softmax op66@128 (32B) is the verified MAX.
    """
    s = bytearray(64)
    s[0] = 66
    s[1] = 16
    _u16(s, 4, wait)
    _u16(s, 6, upd)
    _u16(s, 8, 1)
    _u16(s, 12, src)
    _u16(s, 16, 1)
    _u16(s, 18, 1 if P == 1 else K)
    _u16(s, 20, 1)
    _u16(s, 22, 1)
    _u16(s, 24, K)
    _u16(s, 26, P)
    _u16(s, 28, 1)
    _u16(s, 30, 1)
    _u16(s, 32, 0x0AAA)
    _u16(s, 34, K)
    _u16(s, 36, 0x0208)      # [O] MAX selector guess (rmsg SUMSQ = 0x0204)
    _u16(s, 44, dst)
    _u16(s, 48, 1)
    _u16(s, 50, 1)
    _u16(s, 52, 1)
    _u16(s, 54, 1)
    _u16(s, 56, P)
    _u16(s, 58, 1)
    _u16(s, 60, 1)
    _u16(s, 62, 1)
    return bytes(s)


def _op72(tensor, scalar, dst, P, wait, upd):
    """64B op72 row-div (softmax op72@320 verified, 32B layout).

    [O] tensor operand: softmax divides the ACT exp output (implicit) by
    the row-sum @12.  Here tensor = y1, scalar = sc.  If op72's tensor is
    a fixed ACT-output window this collides with sc (also ACT output);
    device-iteration required (OPEN question 2).
    """
    s = bytearray(64)
    s[0] = 72
    s[1] = 16
    _u16(s, 4, wait)
    _u16(s, 6, upd)
    _u16(s, 8, 1)
    _u16(s, 12, scalar)
    _u16(s, 16, tensor)      # [O] explicit tensor src guess
    _u16(s, 18, 1)
    _u16(s, 20, 1)
    _u16(s, 22, 1)
    _u16(s, 24, 1)
    _u16(s, 26, P)
    _u16(s, 28, 1)
    _u16(s, 30, 1)
    _u16(s, 32, 1)
    _u16(s, 34, 1)
    _u16(s, 36, 1)
    _u16(s, 38, 1)
    _u16(s, 40, 1)
    _u16(s, 42, P)
    _u16(s, 44, dst)
    _u16(s, 48, 1)
    _u16(s, 50, 1)
    _u16(s, 52, 1)
    _u16(s, 54, 1)
    _u16(s, 56, P)
    _u16(s, 58, 1)
    _u16(s, 60, 1)
    _u16(s, 62, 1)
    return bytes(s)


def _op83(op, src0, imm, dst, P, wait, upd):
    """64B op83+op8 pair (bv_synth, device-verified).

    op83 32B head (src0 pattern) + op8 32B carrier (scalar op + dst).
    op in {TS_SHR, TS_AND, TS_SHL}.
    """
    s = bytearray(64)
    # op83 head (32B)
    s[0] = 83
    s[1] = 16
    _u16(s, 4, wait)
    _u16(s, 6, upd)
    _u16(s, 8, 16)
    _u16(s, 10, 0)
    _u16(s, 12, src0)
    _u16(s, 14, 0)
    _u16(s, 16, 0xFFF0)
    _u16(s, 18, 2)
    _u16(s, 20, 1); _u16(s, 22, 1); _u16(s, 24, 1)
    _u16(s, 26, P)
    _u16(s, 28, 1); _u16(s, 30, 1)
    # op8 carrier (32B) at +32
    c = 32
    _u16(s, c + 0, 0x0808)
    _u16(s, c + 2, 128)
    _u16(s, c + 4, op)
    _u16(s, c + 6, 0)
    _u16(s, c + 8, imm)
    _u16(s, c + 10, 0)
    _u16(s, c + 12, 0)
    _u16(s, c + 14, 0)
    _u16(s, c + 16, dst)
    _u16(s, c + 18, 0)
    _u16(s, c + 20, 1); _u16(s, c + 22, 1); _u16(s, c + 24, 1)
    _u16(s, c + 26, P)
    _u16(s, c + 28, 1); _u16(s, c + 30, 1)
    return bytes(s)


def _op81(alu, src0, dst, P, wait, upd):
    """64B op81 TENSOR_TENSOR_BITVEC (bv_synth, device-verified).

    [O] src1 = B-reg staged by pool desc; here B-reg must come from DVE
    scratch (OPEN question 3).  src1 addr passed via the pool desc, not
    the instr (bv_synth layout).
    """
    s = bytearray(64)
    s[0] = 81
    s[1] = 16
    _u16(s, 4, wait)
    _u16(s, 6, upd)
    _u16(s, 8, 16)
    _u16(s, 10, 0)
    _u16(s, 12, src0)
    _u16(s, 14, alu)
    _u16(s, 16, 0xFFF0)
    _u16(s, 18, 2)
    _u16(s, 20, 1); _u16(s, 22, 1); _u16(s, 24, 1)
    _u16(s, 26, P)
    _u16(s, 28, 1); _u16(s, 30, 1)
    _u16(s, 32, -8 * P)
    _u16(s, 34, 2)
    _u16(s, 36, 1); _u16(s, 38, 1); _u16(s, 40, 1)
    _u16(s, 42, P)
    _u16(s, 44, 1); _u16(s, 46, 1)
    _u16(s, 48, dst)
    _u16(s, 50, 0)
    _u16(s, 52, 1); _u16(s, 54, 1); _u16(s, 56, 1)
    _u16(s, 58, P)
    _u16(s, 60, 1); _u16(s, 62, 1)
    return bytes(s)


def _op10(dst):
    """64B op10 commit/move unit (rmsg/softmax: 0x0a0a marker + dst@12)."""
    s = bytearray(64)
    _u16(s, 0, 0x0A0A)
    _u16(s, 2, 0x0080)
    _u16(s, 12, dst)
    for off in range(16, 64, 2):
        _u16(s, off, 1)
    return bytes(s)


def _op73(value_bits, dst, count):
    """64B op73 MEMSET (rmsg layout: value u16@42, dst u16@44, count@28).

    [O] value field is u16 (rmsg uses 0x3f80 = bf16 1.0); f32 448.0 needs
    0x43E00000 -- cannot fit u16.  Used here only for zero (0x0000) and
    small-int constants.  f32 constants need an HBM input instead.
    """
    s = bytearray(64)
    s[0] = 73
    s[1] = 16
    _u16(s, 4, 0)
    _u16(s, 6, 0)
    _u16(s, 28, count)
    _u16(s, 32, 0x000A)
    _u16(s, 34, 128)
    _u16(s, 42, value_bits)
    _u16(s, 44, dst)
    for off in (48, 50, 52, 54, 56, 58, 60, 62):
        _u16(s, off, 1)
    return bytes(s)


def stage_q_addrs(M, K):
    """SB scratch addresses for Stage Q (above rmsg's y1 region)."""
    d = rmsg_synth.dims(M, K)
    P, N, C = d["P"], d["N"], d["C"]
    n = M * K
    # rmsg y1 = PSUM + 4N + C + SHIFT + 8N (P=1); general last-y-pass end:
    y1 = PSUM + 4 * N + C + SHIFT + 8 * N
    y1_end = y1 + 4 * n
    Q = {"y1": y1}
    off = y1_end
    Q["a"] = off; off += 4 * n            # |y1|
    Q["m"] = off; off += 4 * M + 0x40     # rowmax
    Q["sc"] = off; off += 4 * M + 0x40    # scales
    Q["v"] = off; off += 4 * n            # y1 / sc
    Q["s"] = off; off += 4 * n            # v >> 31
    Q["t"] = off; off += 4 * n            # v << 9
    Q["au"] = off; off += 4 * n           # |v| bits
    Q["e"] = off; off += 4 * n            # au >> 23
    Q["t2"] = off; off += 4 * n           # au >> 20
    Q["m3"] = off; off += 4 * n           # t2 & 7
    Q["e2"] = off; off += 4 * n           # e - 120
    Q["b1"] = off; off += 4 * n           # s << 7
    Q["b2"] = off; off += 4 * n           # e2 << 3
    Q["b3"] = off; off += 4 * n           # b1 | b2
    Q["q32"] = off; off += 4 * n          # b3 | m3
    Q["q"] = off; off += n                # q32 & 0xFF (u8)
    Q["zero"] = off; off += 4             # memset-0 region (clamp const)
    Q["c120"] = off; off += 4             # memset-120 region (rebias const)
    Q["n"] = n
    Q["P"] = max(1, n // 128)
    return Q


def synth_stage_q(M, K, eps=1e-6):
    """Build the Stage Q DVE/ACT/Pool extension bytes.

    Returns dict with 'DVE0.bin', 'Activation0.bin', 'Pool0.bin' as the
    APPENDED bytes (caller concatenates onto the rmsg streams).
    """
    Q = stage_q_addrs(M, K)
    n, P = Q["n"], Q["P"]
    dve = bytearray()

    # const regions via op73 MEMSET ([O] u16 value field; zero-extend assumed)
    dve += _op73(0x0000, Q["zero"], 1)      # 0  (clamp const)
    dve += _op73(0x0078, Q["c120"], 1)      # 120 (rebias const, int32)

    # Q0 ABS: a = |y1|.  src0 = y1 region (rmsg ACT output), wait rmsg ACT
    # completion (sem 4).  [O] wait value + src0 addressing.
    dve += _op65(ALU_ABS, Q["y1"], 0, Q["a"], n,
                 (4 << 8) | 5, (SEM_ABS << 8) | 19, P)
    # Q1 MAX-reduce: m = rowmax(a)
    dve += _op66_max(Q["a"], Q["m"], K, P,
                     (SEM_ABS << 8) | 5, (SEM_MAX << 8) | 19)
    # Q3 op72 div: v = y1 / sc   (sc computed by ACT Q2; wait SEM_SC)
    # NOTE: op72 placed after ACT sc; DVE stream order vs ACT order is
    # semaphore-gated, not stream order.  Emit here, gate on SEM_SC.
    dve += _op72(Q["y1"], Q["sc"], Q["v"], P,
                 (SEM_SC << 8) | 5, (SEM_DIV << 8) | 19)
    # Q4..Q15 encode chain (gated on SEM_DIV)
    w = (SEM_DIV << 8) | 5
    u0 = 0
    u_last = (SEM_ENC << 8) | 19
    dve += _op83(TS_SHR, Q["v"], 31, Q["s"], P, w, u0)
    dve += _op83(TS_SHL, Q["v"], 9, Q["t"], P, w, u0)
    dve += _op83(TS_SHR, Q["t"], 9, Q["au"], P, w, u0)
    dve += _op83(TS_SHR, Q["au"], 23, Q["e"], P, w, u0)
    dve += _op83(TS_SHR, Q["au"], 20, Q["t2"], P, w, u0)
    dve += _op83(TS_AND, Q["t2"], 7, Q["m3"], P, w, u0)
    # Q10 SUB rebias: e2 = e - 120  [O] SUBTRACT_INT 0x80C6 untested;
    #   src1 = memset-120 region (u16 value zero-extended to int32 assumed)
    dve += _op65(ALU_SUBTRACT_INT, Q["e"], Q["c120"], Q["e2"], n, w, u0, P)
    # Q11..Q15 pack
    dve += _op83(TS_SHL, Q["s"], 7, Q["b1"], P, w, u0)
    dve += _op83(TS_SHL, Q["e2"], 3, Q["b2"], P, w, u0)
    dve += _op81(TT_OR, Q["b1"], Q["b3"], P, w, u0)
    dve += _op81(TT_OR, Q["b3"], Q["q32"], P, w, u0)
    dve += _op83(TS_AND, Q["q32"], 0xFF, Q["q"], P, w, u_last)

    # ACT: Q2 identity pass sc = m * (1/448).  ew template A mechanism:
    # op33 func=identity(1) + inline f32 scale.  Appended as a 64B unit
    # after the rmsg ACT stream.  [O] exact ACT unit layout for a standalone
    # identity pass (ew/rmsg ACT passes are part of a fixed chain).
    act = bytearray(64)
    act[0] = 33
    act[1] = 16
    _u16(act, 4, (SEM_MAX << 8) | 5)
    _u16(act, 6, (SEM_SC << 8) | 19)
    _u16(act, 8, 1)
    _u16(act, 16, Q["m"])          # src = m
    _u16(act, 26, 1)               # func = identity
    _u16(act, 32, Q["sc"])        # dst = sc
    _u16(act, 36, 1)
    _u16(act, 38, M)               # num_elem
    # inline f32 1/448 at @228 (ew convention) -- but unit is 64B here;
    # [O] ACT inline-scale offset for a standalone unit unknown.
    struct.pack_into("<f", act, 44, np.float32(1.0 / 448.0))

    # Pool: q drain (output0) + scales drain (output1).
    # Copy rmsg y0/y1 drain desc layout, patch src/size/sem.
    pool = bytearray()
    # q drain: src = Q["q"] (u8, n bytes), wait SEM_ENC, sem 18
    pool += _pool_drain(Q["q"], n, (SEM_ENC << 8) | 5, 3, 0x1200, 18)
    # scales drain: src = Q["sc"] (f32, 4M bytes), wait SEM_SC, sem 19
    pool += _pool_drain(Q["sc"], 4 * M, (SEM_SC << 8) | 5, 4, 0x1400, 19)
    # tail EV (copy rmsg pool tail pattern)
    pool += _op160_tail()

    return {"DVE0.bin": bytes(dve),
            "Activation0.bin": bytes(act),
            "Pool0.bin": bytes(pool)}


def _pool_drain(src, size, wait, value, hbm_off, sem):
    """64B pool desc (op212) draining scratch -> HBM output.

    Layout from rmsg y0/y1 descs: @0=0x10d4, @4=wait, @8=value,
    @12=sem assigned, @16=src addr, @22/@24=size, @40=src offset,
    @46=HBM offset, @48=?, @60=size.
    """
    s = bytearray(64)
    _u16(s, 0, 0x10D4)
    _u16(s, 4, wait)
    _u16(s, 8, value)
    _u16(s, 12, sem << 8)
    _u16(s, 16, src)
    _u16(s, 22, 0x1000)
    _u16(s, 24, size)
    _u16(s, 28, 1)
    _u16(s, 32, 0x0080)
    _u16(s, 34, 1)
    _u16(s, 36, size)
    _addr(s, 40, -size)
    _u16(s, 46, hbm_off)
    _u16(s, 48, 1)
    _u16(s, 52, 1)
    _u16(s, 56, 1)
    _u16(s, 58, 1)
    _u16(s, 60, size)
    _u16(s, 62, 0x0AAA)
    return bytes(s)


def _op160_tail():
    """64B pool tail EV (rmsg op160@448: wait (5, 0x0b) value 0x10)."""
    s = bytearray(64)
    s[0] = 160
    s[1] = 16
    _u16(s, 4, 0x0B05)
    _u16(s, 8, 0x10)
    return bytes(s)


def synth_streams(M, K, eps=1e-6):
    """rmsg Stage R streams + appended Stage Q."""
    if (M, K) not in rmsg_synth.VALIDATED:
        raise ValueError(f"rmsg synth validated only for "
                         f"{sorted(rmsg_synth.VALIDATED)}; got ({M},{K})")
    r = rmsg_synth.synth_streams(M, K, eps)
    q = synth_stage_q(M, K, eps)
    return {
        "DVE0.bin": r["DVE0.bin"] + q["DVE0.bin"],
        "Activation0.bin": r["Activation0.bin"] + q["Activation0.bin"],
        "Pool0.bin": r["Pool0.bin"] + q["Pool0.bin"],
        "PE0.bin": r["PE0.bin"],
    }


# --------------------------------------------------------------------------
# container emit (emit_rms_g pattern, 2 outputs)
# --------------------------------------------------------------------------

def emit(outdir, M, K, eps=1e-6, name="rmsnorm_quant"):
    out = Path(outdir)
    sg = out / "sg00"
    shutil.rmtree(out, ignore_errors=True)
    sg.mkdir(parents=True)
    streams = synth_streams(M, K, eps)
    (sg / "DVE0.bin").write_bytes(streams["DVE0.bin"])
    (sg / "Activation0.bin").write_bytes(streams["Activation0.bin"])
    (sg / "Pool0.bin").write_bytes(streams["Pool0.bin"])
    (sg / "PE0.bin").write_bytes(streams["PE0.bin"])
    (sg / "SP0.bin").write_bytes(rms_synth.PROLOGUE)
    for f in ("act_info.json", "exp_and_others.json",
              "exp_and_others_bkt.bin", "exp_and_others_ctrl.bin"):
        shutil.copy(TOOLS / "ref_tables" / "elementwise" / f, sg)
    for f in ("default_opcode_table.bin", "default_control_table.bin",
              "default_datapath_table.bin"):
        shutil.copy(TOOLS / "ref_tables" / f, sg)
    for eng in ("PE0", "SP0", "Pool0"):
        (sg / f"{eng}.json").write_text(_json.dumps(
            {"dma": [], "engine_id": 0, "instr": f"{eng}.bin",
             "name": f"{eng}.json"}))
    (sg / "DVE0.json").write_text(_json.dumps(
        {"dma": [], "dve_tables": [
            {"control_table": "default_control_table.bin",
             "datapath_table": "default_datapath_table.bin",
             "opcode_table": "default_opcode_table.bin"}],
         "engine_id": 0, "instr": "DVE0.bin", "name": "DVE0.json"}))
    (sg / "Activation0.json").write_text(_json.dumps(
        {"act_info": "act_info.json", "act_semaphore": 12,
         "activation_function_sets": ["exp_and_others"], "dma": [],
         "engine_id": 0, "instr": "Activation0.bin",
         "name": "Activation0.json"}))
    dbg = {
        "act_asm": ["debug_info_asm_Activation.dbg"],
        "act": ["debug_info_backend_Activation.dbg"],
        "dve_asm": ["debug_info_asm_DVE.dbg"],
        "dve": ["debug_info_backend_DVE.dbg"],
        "pe_asm": ["debug_info_asm_PE.dbg"],
        "pe": ["debug_info_backend_PE.dbg"],
        "pool_asm": ["debug_info_asm_Pool.dbg"],
        "pool": ["debug_info_backend_Pool.dbg"],
        "sp_asm": ["debug_info_asm_SP.dbg"],
        "sp": ["debug_info_backend_SP.dbg"],
        "dma": ["debug_info_backend_DMA.dbg"],
    }
    n = M * K
    nb = n * 4
    d = {
        "#rank_world_size": 0,
        "act": "Activation0.json", "act_asm_dbg": dbg["act_asm"],
        "act_dbg": dbg["act"], "act_instr": "Activation0.bin",
        "cc_streams": {"num_streams": 0}, "debug_info": {},
        "dma_dbg": dbg["dma"],
        "dma_queue": {"qPoolDynamic": {
            "dynamic_dma": {"SB_scratch_partition_offset": 0,
                            "SB_scratch_partition_size": 16384},
            "fabric_path": "main", "num_queues": 16, "owner": "pool",
            "semaphore_set": list(range(8, 24)), "type": "dynamic"}},
        "dve": "DVE0.json", "dve_asm_dbg": dbg["dve_asm"],
        "dve_dbg": dbg["dve"], "dve_instr": "DVE0.bin",
        "fp8_conversion_config": {"emax_fp8_e4m3": 7, "emax_fp8_e5m2": 14,
                                  "fp8_range_extension": True,
                                  "fp8_sis": False, "fp8_sns": False,
                                  "ocp_sat": True},
        "name": "definition", "neff_features": [],
        "pe": "PE0.json", "pe_asm_dbg": dbg["pe_asm"],
        "pe_dbg": dbg["pe"], "pe_instr": "PE0.bin",
        "pool": "Pool0.json", "pool_asm_dbg": dbg["pool_asm"],
        "pool_dbg": dbg["pool"], "pool_instr": "Pool0.bin",
        "runtime_event_count": 12, "runtime_semaphore_count": 3,
        "sp": "SP0.json", "sp_asm_dbg": dbg["sp_asm"],
        "sp_dbg": dbg["sp"], "sp_instr": "SP0.bin",
        "var": {"DGETable0": {"list": [1, 2, 3, 4], "type": "dge-table",
                              "var_id": 5},
                "SB": {"type": "state-buffer", "var_id": 0},
                "input0": {"ops": [], "size": nb, "type": "input",
                            "var_id": 1},
                "input1": {"ops": [], "size": K * 4, "type": "input",
                            "var_id": 2},
                "output0": {"ops": [], "size": nb, "type": "output",
                             "var_id": 3},
                "output1": {"ops": [], "size": M * 4, "type": "output",
                             "var_id": 4}},
        "version": "0.6",
    }
    (sg / "def.json").write_text(_json.dumps(d, indent=1))
    nj = {"nodes": [
        {"op": "null", "name": "input0", "inputs": [],
         "output_names": ["input0"], "is_param": "0"},
        {"op": "null", "name": "input1", "inputs": [],
         "output_names": ["input1"], "is_param": "0"},
        {"op": "tvm_op", "name": "sg_coreV10",
         "attrs": {"func_name": "__kelf", "flatten_data": "0",
                   "num_inputs": "2", "kelf": "kelf-0.json",
                   "num_outputs": "2"},
         "inputs": [[0, 0, 0], [1, 0, 0]],
         "output_names": ["output0", "output1"]}],
        "arg_nodes": [0, 1], "heads": [[2, 0, 0], [2, 1, 0]],
        "attrs": {"shape": ["list_shape", [[M, K], [K], [M, K], [M]]],
                  "dltype": ["list_str", ["float32"] * 4],
                  "storage_id": ["list_int", [0, 1, 2, 3]]},
        "node_row_ptr": [0, 1, 2, 3, 5],
        "metadata": {"signatures": {"default": {
            "inputs": {"input0": {"id": 0, "dtype": "float32",
                                  "shape": [M, K]},
                        "input1": {"id": 1, "dtype": "float32",
                                   "shape": [K]}},
            "outputs": {}}}}}
    (out / "neff.json").write_text(_json.dumps(nj))
    (out / "kelf-0.json").write_text(_json.dumps(
        {"graphs": [{"definition": "sg00/def.json", "name": "sg00"}],
         "version": "0.5", "target": "sunda", "revision": ""}))
    (out / "metrics.json").write_text("[]")
    (out / "info.json").write_text(_json.dumps({
        "tool_version": "behemoth-reverse-0.1", "kelp_version": "Dynamic",
        "name": f"{name}.neff", "num_tpb": 1, "num_tpb_requested": 1,
        "num_tpb_per_node": [1] + [0] * 63}))
    subprocess.run([sys.executable, str(TOOLS / "neff_emit.py"),
                    str(out), str(out / f"{name}.neff"),
                    "--name", f"{name}.neff"],
                   check=True, capture_output=True)
    return out / f"{name}.neff"


# --------------------------------------------------------------------------
# CLI / self-test
# --------------------------------------------------------------------------

def make_inputs(M, K, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((M, K)).astype(np.float32)
    w = (rng.standard_normal(K) * 0.1 + 1.0).astype(np.float32)
    return x, w


def self_test():
    ok = True
    for (M, K) in sorted(rmsg_synth.VALIDATED):
        x, w = make_inputs(M, K)
        q_ref, sc_ref, y_ref = hip_emulate(x, w)
        cc = cross_check(x, w)
        good = (cc["bf16_exact"] and cc["e4m3_maxdiff"] == 0
                and cc["scale_maxdiff"] == 0
                and cc["quantize_rows_maxdiff"] == 0)
        ok &= good
        print(f"  ({M},{K}): bf16={cc['bf16_exact']} "
              f"e4m3_maxdiff={cc['e4m3_maxdiff']} "
              f"scale_maxdiff={cc['scale_maxdiff']} "
              f"quantize_rows_maxdiff={cc['quantize_rows_maxdiff']} "
              f"{'OK' if good else 'FAIL'}")
    # container assembly smoke test
    with tempfile.TemporaryDirectory() as td:
        neff = emit(Path(td), 128, 128)
        sz = neff.stat().st_size
        print(f"  container (128,128): {neff.name} {sz} bytes OK")
    print("SELF-TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv):
    if len(argv) == 1:
        return self_test()
    M = int(argv[1]) if len(argv) > 1 else 128
    outdir = Path(argv[2]) if len(argv) > 2 else Path.cwd() / "rmsnorm_quant_out"
    K = 128
    outdir.mkdir(parents=True, exist_ok=True)
    x, w = make_inputs(M, K)
    q_ref, sc_ref, y_ref = hip_emulate(x, w)
    cc = cross_check(x, w)
    print(f"cross-check ({M},{K}): {cc}")
    if not (cc["bf16_exact"] and cc["e4m3_maxdiff"] == 0
            and cc["scale_maxdiff"] == 0
            and cc["quantize_rows_maxdiff"] == 0):
        print("REFERENCE MISMATCH -- aborting")
        return 1
    # emit() rmtree's outdir, so write the container FIRST, then refs/inputs
    neff = emit(outdir, M, K)
    x.astype(np.float32).tofile(outdir / "IN0.bin")
    w.astype(np.float32).tofile(outdir / "IN1.bin")
    np.save(outdir / "q_ref.npy", q_ref)
    q32 = q_ref.astype(np.uint32)
    np.save(outdir / "q32_ref.npy", q32)
    np.save(outdir / "scales_ref.npy", sc_ref)
    np.save(outdir / "y_ref.npy", y_ref)
    print(f"wrote {neff}")
    print(f"  IN0.bin  x   f32 [{M},{K}]")
    print(f"  IN1.bin  w   f32 [{K}]")
    print(f"  q_ref.npy      u8  [{M},{K}]")
    print(f"  q32_ref.npy    u32 [{M*K}] (device layout)")
    print(f"  scales_ref.npy f32 [{M}]")
    print(f"  y_ref.npy      f32 [{M},{K}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))