#!/usr/bin/env python3
"""DVE op65 TENSOR_TENSOR_ARITH emitter - elementwise a OP b (ADD default).

Decodes + device-proves the op65 "arith twin" so residual_add, the split-K
device-side merge and silu's add/div stages stop being blocked.

op65 GEOMETRY (decoded from the rmsg128 / rmsg256x256 / ew oracle DVE0
streams + libnrt DWARF, trn1 2026-12-16)
----------------------------------------
op65 = NEURON_ISA_TPB_OPCODE_TENSOR_TENSOR_ARITH_OP, struct
NEURON_ISA_TPB_S3S3D3_TT_STRUCT, one 64B instruction (head 32B + tail 32B).
It reads TWO staged tensors (src0, src1), applies one ALU op elementwise and
writes dst. In the elementwise container it is the n>128 "first pass":
pool stages x (sem8) and w (sem9) into DVE scratch, op65 combines them, the
ACTIVATE pass applies a constant scale, op212-out drains to HBM.

64B unit field map (byte offsets; u16 unless noted):
  @ 0  opcode (0x41 = 65)      @ 1  inst word len (0x10 = 16)
  @ 4  wait  u16 = (sem_idx<<8)|mode      @ 6  upd u16 = (sem_idx<<8)|mode
  @ 8  semaphore value
  @12  src0 pattern marker (0x0aaa)
  @14  ALU OP CODE  u16 = 0x8000 | NEURON_ISA_TPB_ALU_OP   <-- the op
  @16  src0 start addr (i16)   @18  src0 num (u16, =2 in the oracles)
  @26  src0 num_elem (u16)
  @32  src1 start addr (i16)   @34  src1 num (u16)
  @42  src1 num_elem (u16)     @44  pass count P (u16)
  @48  dst start addr (u16)    @58  dst num_elem (u16)
  (the rmsg synth patches @16/@26/@38/@42/@44/@48/@58; the ew template keeps
   @16=0, @18=512, @32=65536-8P, @34=2, @44=1 and lets pool staging place
   the operands - both are the same instruction, different operand wiring.)

ALU OP CODE (NEURON_ISA_TPB_ALU_OP, from libnrt.so DWARF; encoding 0x8000|op)
-----------------------------------------------------------------------------
  0 BYPASS        1 BITWISE_NOT   2 ARITH_SHIFT_LEFT  3 ARITH_SHIFT_RIGHT
  4 ADD      -> 0x8004   5 SUBTRACT -> 0x8005   6 MULT -> 0x8006 (the ew MUL)
  7 DIVIDE   -> 0x8007   8 MAX      -> 0x8008   9 MIN      -> 0x8009
 10 BITWISE_AND -> 0x800A  11 BITWISE_OR -> 0x800B  12 BITWISE_XOR -> 0x800C
 13 LOGICAL_AND  14 LOGICAL_OR  15 LOGICAL_XOR  16 LOGICAL_SHIFT_LEFT
 17 LOGICAL_SHIFT_RIGHT  18 IS_EQ  19 IS_GT  20 IS_GE  21 IS_LE  22 IS_LT
 23 ABSOLUTE_DIFF  24 IS_NE  25 ABSOLUTE_VALUE  26 POW  27 MOD  28 CRC32
 29 RSQRT -> 0x801D   196 ADD_INT  197 MULT_INT  198 SUBTRACT_INT

DEVICE PROOF (trn1 i-0adbefb8af607c610, neuronctl, f32, scale=1.0 passthrough)
------------------------------------------------------------------------------
  op65 ALU 0x8004 (ADD):  y == a+b  BIT-EXACT (maxdiff 0.0) at
      n in {1024, 4096, 8192} incl. edge values (0, +/-1e30, +/-0, 1e-30,
      cancelling pairs).  ALU 0x8006 (MUL) reproduces the ew y==a*b baseline.
  Same instruction, other ALU codes, also bit-exact at n=4096:
      0x8005 SUBTRACT (a-b), 0x8008 MAX, 0x8009 MIN.
  n<=128 uses the ew template B (op67 TENSOR_SCALAR_ARITH), not op65, so this
  emitter requires n>128 (the residual/merge/silu shapes all are).

ALU OP BEHAVIOR MAP (device-probed trn1 i-0adbefb8af607c610, n=1024, f32,
a=4.0 b=2.0 unless noted; 2026-12-16 divprobe2). The op65 ALU implements only
a subset; the rest are stubs with two distinct fallbacks (copy src0, or 0):
  REAL (compute):   0x8000 BYPASS=copy src0 | 0x8001 NOT=~a(int) | 0x8004 ADD
                    | 0x8005 SUB | 0x8006 MULT | 0x8008 MAX | 0x8009 MIN
                    | 0x8019 ABS | 0x801A POW (approx, NOT a^b: (4,2)->2.0,
                    (9,2)->4.0, (2,3)->0.5 - some reciprocal/root mix, unusable)
  STUB -> copy:     0x801B MOD (4%2 should be 0, got 4.0) | 0x801C CRC32
                    | 0x801D RSQRT | 0x801E | 0x801F  == y = src0 EXACTLY
                    (rsqrt(4)->4.0 not 0.5; rsqrt(0.25)->0.25 not 2.0;
                     rsqrt(-4)->-4.0 not NaN; rsqrt(0)->0.0 not inf)
  STUB -> zero:     0x8007 DIVIDE == y = 0.0 for EVERY input/order/encoding.
                    Edge cases kill the "reads operands elsewhere" theory:
                    5/0 -> 0.0 (not inf), 0/0 -> 0.0 (not NaN),
                    1e30/1e-30 -> 0.0 (not huge), 1/1 -> 0.0, swap -> 0.0,
                    0x0007 (no 0x8000 flag) -> 0.0. A real divider reading a
                    zero operand would yield inf/NaN; a constant clean 0.0 =
                    the divide unit is NOT WIRED, result register defaults 0.
  BYTE-DIFF: DIV / RSQRT containers are byte-identical to ADD across the whole
  DVE0 stream EXCEPT @206 (ALU low byte). src0/src1/dst addrs, wait/upd/sem,
  P all identical -> DIV=0 is NOT an operand-offset/wiring difference.
  CONSEQUENCE: op65 has NO working divide and NO working rsqrt. a/b and
  a*rsqrt(b*b) are BOTH unavailable on the DVE ALU. silu must avoid the DVE
  ALU divide: use the division-free tanh form silu(x)=0.5*x*(1+tanh(0.5*x))
  (ACT tanh_4p func_id 6 in exp_and_others table + DVE MULT/ADD, both proven),
  or route the divide through the ACT engine PWL-LUT (rms "sqrt/div" path),
  NOT op65 ALU 0x8007.

Unblocks: residual_add (state += x), split-K device-side merge (sum of S
partials via an op65 add chain), silu (the add-1 / div stages). Ping-pong dst
buffers still required for read-modify-write (memory 35).
"""
import struct
import subprocess
import sys
from pathlib import Path

import ew_synth

TOOLS = Path(__file__).resolve().parent

# NEURON_ISA_TPB_ALU_OP (libnrt DWARF), encoded 0x8000 | op on the op65 @14.
ALU_BYPASS = 0x8000
ALU_BITWISE_NOT = 0x8001
ALU_ARITH_SHIFT_LEFT = 0x8002
ALU_ARITH_SHIFT_RIGHT = 0x8003
ALU_ADD = 0x8004
ALU_SUBTRACT = 0x8005
ALU_MULT = 0x8006
ALU_DIVIDE = 0x8007
ALU_MAX = 0x8008
ALU_MIN = 0x8009
ALU_BITWISE_AND = 0x800A
ALU_BITWISE_OR = 0x800B
ALU_BITWISE_XOR = 0x800C
ALU_RSQRT = 0x801D
ALU_ADD_INT = 0x80C4
ALU_MULT_INT = 0x80C5
ALU_SUBTRACT_INT = 0x80C6

# op65 unit lives at DVE0 @192 in the ew template A; ALU code at unit @14.
OP65_SLOT = 192
ALU_OFF = OP65_SLOT + 14  # = 206


def _patch_alu(dve: bytearray, alu_op: int) -> None:
    """Set the op65 ALU code; assert the slot really is op65 (template A)."""
    if dve[OP65_SLOT] != 65:
        raise ValueError(
            f"DVE0 @{OP65_SLOT} is op{dve[OP65_SLOT]}, not op65 - op65 TT "
            f"arith needs the n>128 template A (n<=128 uses op67 template B)")
    struct.pack_into("<H", dve, ALU_OFF, alu_op & 0xFFFF)


def synth_streams(n: int, alu_op: int = ALU_ADD, scale: float = 1.0) -> dict:
    """Engine streams for y = scale*(a OP b). alu_op default ADD.

    Reuses the device-proved ew template A synthesis, then rewrites the op65
    ALU code. scale=1.0 makes the ACTIVATE pass an f32 bit-exact passthrough,
    so y == a OP b exactly.
    """
    if n <= 128:
        raise ValueError("op65 TT arith requires n>128 (template A)")
    streams = ew_synth.synth_streams(n, scale)
    dve = bytearray(streams["DVE0.bin"])
    _patch_alu(dve, alu_op)
    streams["DVE0.bin"] = bytes(dve)
    return streams


def emit_tt_arith(outdir, n: int, alu_op: int = ALU_ADD, scale: float = 1.0,
                  name: str | None = None) -> Path:
    """Emit a full NEFF container for y = scale*(a OP b). Returns the .neff.

    Builds the elementwise container (lift_hip.emit_elementwise), rewrites the
    op65 ALU code, repacks. Inputs input0/input1 = a/b, output0 = y.
    """
    import lift_hip
    out = Path(outdir)
    name = name or out.name
    lift_hip.emit_elementwise(out, n=n, scale=scale, name=name)
    dve_path = out / "sg00" / "DVE0.bin"
    dve = bytearray(dve_path.read_bytes())
    _patch_alu(dve, alu_op)
    dve_path.write_bytes(bytes(dve))
    neff = out / f"{name}.neff"
    subprocess.run([sys.executable, str(TOOLS / "neff_emit.py"),
                    str(out), str(neff), "--name", f"{name}.neff"],
                   check=True, capture_output=True)
    return neff


def emit_add(outdir, n: int, name: str | None = None) -> Path:
    """Convenience: y = a + b (residual_add / split-K merge primitive)."""
    return emit_tt_arith(outdir, n, alu_op=ALU_ADD, scale=1.0, name=name)


if __name__ == "__main__":
    # self-check: ADD container DVE0 differs from the MUL baseline only at @206
    import tempfile
    mul = synth_streams(4096, ALU_MULT)
    add = synth_streams(4096, ALU_ADD)
    d0, d1 = mul["DVE0.bin"], add["DVE0.bin"]
    diff = [i for i in range(len(d0)) if d0[i] != d1[i]]
    assert set(diff) <= {ALU_OFF, ALU_OFF + 1}, f"unexpected diff {diff}"
    assert struct.unpack_from("<H", d0, ALU_OFF)[0] == ALU_MULT
    assert struct.unpack_from("<H", d1, ALU_OFF)[0] == ALU_ADD
    print(f"self-check OK: MUL vs ADD differ only at @{ALU_OFF} "
          f"(0x{struct.unpack_from('<H', d0, ALU_OFF)[0]:04x} -> "
          f"0x{ALU_ADD:04x})")