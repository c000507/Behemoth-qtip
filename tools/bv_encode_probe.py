#!/usr/bin/env python3
"""bv_encode_probe.py - FP8-E4M3 quantize ENCODE, isolated device probe.

Emits ONE NEFF graph that encodes a pre-divided f32 row to E4M3 codes, plus a
numpy reference (RNE target) and an RZ bit-trick model (what the emitted
device chain actually computes), plus a --selftest that runs numpy-only.

The encode step is the Q4..Q15 tail of the Stage Q sketch in
tools/rmsnorm_quant_synth.py (input = the pre-divided row v, i.e. y1/scale
already computed upstream; this probe starts at |v|).  It is emitted as a
standalone 1-input / 1-output container so the bit-level chain can be
validated on trn1 without the rmsnorm/divide front half.

ENCODE CHAIN (v = pre-divided f32 row, q = u8 E4M3 code, one u32 per elem):

  au  = |v|                  op65 ABSOLUTE_VALUE 0x8019        [V]
  e   = au >> 23             op83 SHR  imm 23                  [V]  f32 exp field
  t2  = au >> 20             op83 SHR  imm 20                  [V]
  m3  = t2 & 7               op83 AND  imm 7                  [V]  RZ mantissa
  e2  = e - 120              op65 SUBTRACT_INT 0x80C6         [O]  rebias 127->7
  s0  = v >> 31              op83 SHR  imm 31                  [V]  sign bit
  b1  = s0 << 7              op83 SHL  imm 7                   [V]
  b2  = e2 << 3              op83 SHL  imm 3                   [V]
  b3  = b1 | b2              op65 BITWISE_OR 0x800B           [O]
  q32 = b3 | m3              op65 BITWISE_OR 0x800B           [O]
  q   = q32 & 0xFF            op83 AND  imm 0xFF               [V]

[V] = device-verified op. op83 SHR: bv_addr_probe trn1 2026-12-16 (corrected
     single-64B u32 layout, addr 0x14820). op65: dve_add_synth / silu_synth
     2026-12-16. op83 AND/SHL share the proven layout (op0 codes per
     tools/bitvec_isa_decode.md Q3).
[O] = OPEN, best guess, needs device iteration (see bitvec_encode.md Q3/Q4).

WHY RZ AND NOT RNE: the emitted chain truncates the mantissa (m3 = t2 & 7,
no rounding).  RNE needs mant + 0x7FFFF + lsb (op65 ADD_INT 0x80C4, never
exercised on device) - that is the documented upgrade path, not this probe.
RZ max relative error 2^-3 vs RNE 2^-4; both inside the fp8 quantization
approximation budget.  The numpy side ships BOTH: encode_ref (RNE target,
mirrors hip_frontend.encode_e4m3) and encode_rz (bit-trick model of the
device chain) so a device run can be compared against either.

KNOWN GAPS (flagged, not resolved offline):
  G1  op65 SUBTRACT_INT 0x80C6 (rebias e-120): enum known, never exercised;
      src1 num=1 (scalar broadcast) assumed to fan the single 120 across all
      n lanes. Fallback per rmsnorm sketch = op67 TENSOR_SCALAR_ARITH (unit
      verified in rmsg, scalar-imm SUB ALU code unknown).
  G2  op65 BITWISE_OR 0x800B (pack): op81 OR is device-proven but its src1
      is a B-register staged by pool desc1 (scratch->B-reg staging unknown).
      op65 BITWISE_OR keeps both operands in SB (no staging) but is unprobed.
  G3  op73 MEMSET value field (@42 u16) for the 120 constant: rmsnorm layout,
      zero-extend-to-int32 assumed; silu memset (device-proven) only ever
      writes 0.
  G4  [RESOLVED 2026-12-16] op83 address width. The corrected single-64B u32
      layout addresses scratch > 0xFFFF directly (bv_addr_probe ran op83 SHR at
      0x14820 on trn1, output = in>>4 exactly). No mod-2^16 wrap; the bv_synth
      u16 parse was a misparse (tools/bitvec_isa_decode.md Q4).
  G5  DVE->DVE chaining relies on stream order + ping-pong dst buffers
      (memory 35 chain-race fix); no per-op semaphores between DVE ops.

OUTPUT CONVENTION: output0 = q, one u32 per element (4n bytes); the DVE
writes int32, host reads .view(np.uint8)[0::4] to recover the u8 code.

CLI:
  python3 tools/bv_encode_probe.py [outdir]     # emit probe.neff + IN0.bin + refs
  python3 tools/bv_encode_probe.py --selftest   # numpy-only, print expected codes
  python3 tools/bv_encode_probe.py --compare dev/out0.bin   # device out vs refs

Device run (orchestrator):  neuronctl run probe.neff IN0.bin --out dev
"""
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent

# --- constants (silu_synth / dve_add_synth / bv_synth, device-verified) ---
SCRATCH0 = 0x4000
FP32 = 0x0A
WAIT_GE, UPD_INC = 5, 19
SEM_DMA_IN, SEM_DMA_OUT = 8, 12
SEM_DVE = 6
P_LANES = 128

# op65 ALU low bytes (full code = 0x8000 | low; silu tensor_tensor writes
# b[14]=low, b[15]=0x80).
ALU_ABS = 0x19          # 0x8019 ABSOLUTE_VALUE      [V]
ALU_BITWISE_OR = 0x0B   # 0x800B BITWISE_OR          [O]
ALU_SUBTRACT_INT = 0xC6  # 0x80C6 SUBTRACT_INT       [O]

# op83 TENSOR_SCALAR_BITVEC op0 codes (single byte @36; tools/bitvec_isa_decode.md
# Q3: 3=SHR, 10=AND, 16=SHL). The bv_synth "MODE u16 @36" was a misparse.
TS_MODE = {"shr": 3, "and": 10, "shl": 16}
INT32 = 8           # DTYPE INT32 (docs/neff-isa.md:142); bit-parallel int ops
NCH = 128            # num_active_channels (bv_addr_probe device-validated value)

E4M3_MAX = 448.0


# --- low-level field writers (silu_synth style) ---
def _put(b, off, fmt, *v):
    struct.pack_into('<' + fmt, b, off, *v)


def _u16(buf, off, val):
    struct.pack_into("<H", buf, off, val & 0xFFFF)


def _head(b, op, wait=None, upd=None):
    b[0], b[1] = op, 16
    if wait:
        sem, val = wait
        b[4], b[5] = WAIT_GE, sem
        _put(b, 8, 'I', val)
    if upd is not None:
        b[6], b[7] = UPD_INC, upd


def _pattern(b, off, addr, num, step=1, fill=1):
    _put(b, off, 'I', addr)
    _put(b, off + 4, 'hHH', step, fill, fill)
    _put(b, off + 10, 'HHH', num, 1, 1)


def slot(op=None, wait=None, upd=None):
    b = bytearray(64)
    if op is not None:
        _head(b, op, wait, upd)
    return bytes(b)


# --- op builders ---
def op65(alu_lo, src0, src1, dst, n, src1_num=None, wait=None, upd=None):
    """op65 TENSOR_TENSOR_ARITH (silu tensor_tensor layout, u32 addr patterns).

    alu_lo = low byte of the ALU code (full = 0x8000|alu_lo). src1_num=None
    -> n (full tensor); src1_num=1 -> scalar broadcast (rebias constant).
    """
    if src1_num is None:
        src1_num = n
    b = bytearray(64)
    _head(b, 65, wait, upd)
    b[12], b[13], b[14], b[15] = 0xAA, FP32, alu_lo & 0xFF, 0x80
    _pattern(b, 16, src0, n)
    _pattern(b, 32, src1, src1_num)
    _pattern(b, 48, dst, n)
    return bytes(b)


def op83(mode, src, imm, dst, n, wait=None, upd=None, nch=NCH, num=None):
    """op83 TENSOR_SCALAR_BITVEC: dst = mode(src, imm), ONE 64B instruction.

    Corrected layout (v2.NEURON_ISA_TPB_S3D3_TS_STRUCT; tools/bitvec_isa_decode.md;
    device-proven via tools/bv_addr_probe.py): u32 start_addr @16 (src) / @48
    (dst), marker @19/@51 = 0 (immediate), scalar block @32-47 (in/out dtype
    INT32, num_active_channels, op0 u8 @36, imm0 u32 @40). NOT the bv_synth
    "32B head + op8 32B carrier" split - that parse wrote u16 addresses and
    corrupted accumulator_cmd/dtype (bitvec_isa_decode.md Q4).

    num defaults to n (elements), nch to 128 - the bv_addr_probe device-validated
    values (SHR over 0x14820 returned in>>4 exactly). The dec8s_x compiler oracle
    uses nch=8 / num=1, so those are the first knobs to try if element coverage
    is wrong on device.
    """
    if num is None:
        num = n
    b = bytearray(64)
    _head(b, 83, wait, upd)
    _pattern(b, 16, src, num)
    _put(b, 32, 'BB', INT32, INT32)      # in_dtype, out_dtype (INT32=8)
    b[34] = nch                          # num_active_channels
    b[36] = TS_MODE[mode]               # op0: 3=SHR 10=AND 16=SHL
    _put(b, 40, 'I', imm)               # imm0_imm_bitvec_uint32 (shift / mask)
    _pattern(b, 48, dst, num)
    return bytes(b)


def op73_const(value_bits, dst, count):
    """op73 MEMSET fill region with a u16 value (rmsnorm _op73 layout).

    [G3] value field @42 unverified (silu memset only writes 0). value is
    zero-extended to int32 by assumption.
    """
    s = bytearray(64)
    s[0], s[1] = 73, 16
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


def hbm(table_index, offset=0):
    return (0x20 << 56) | (table_index << 32) | offset


def sbuf(addr):
    return (0x10 << 56) | addr


def dma(sem, src, src_dims, dst, dst_dims, elem, wait=None):
    """PSEUDO_DMA_DIRECT2D: completion adds 16 to semaphore `sem`."""
    b = bytearray(64)
    _head(b, 212, wait)
    b[13], b[14] = sem, 16
    _put(b, 16, 'Q', src)
    _put(b, 24, 'IIHHH', src_dims[0], src_dims[1], src_dims[2], src_dims[3], elem)
    _put(b, 40, 'Q', dst)
    _put(b, 48, 'IIHHH', dst_dims[0], dst_dims[1], dst_dims[2], dst_dims[3], elem)
    b[62], b[63] = FP32, FP32
    return bytes(b)


PROLOGUE = slot(177) + slot(204)


def layout(n):
    """Deterministic SB allocator: every intermediate gets its own buffer
    (ping-pong, memory 35 chain-race fix). Returns dict name -> addr."""
    names = ['v', 'au', 'e', 't2', 'm3', 'e2', 's0', 'b1', 'b2', 'b3',
             'q32', 'q', 'c120']
    lay = {}
    off = SCRATCH0
    for nm in names:
        lay[nm] = off
        off += 4 * n          # one u32 per element slot
    return lay


def synth_streams(n):
    """-> dict of engine streams for the encode chain over n elements."""
    if n <= 0 or (n + 127) // 128 > 4095:
        raise ValueError(f"n={n} out of range (1..~524160)")
    lay = layout(n)
    pe = bytearray(PROLOGUE)
    sp = bytearray(PROLOGUE)
    act = bytearray(PROLOGUE)
    dve = bytearray(PROLOGUE)
    pool = bytearray(PROLOGUE)

    rowb = 4 * n
    # Pool: v HBM->SB (sem 8), q SB->HBM (sem 12, waits DVE completion sem 6)
    pool += dma(SEM_DMA_IN, hbm(0), (rowb, 1, 1, 1), sbuf(lay['v']),
                (rowb, 1, 1, 1), rowb)
    pool += dma(SEM_DMA_OUT, sbuf(lay['q']), (rowb, 1, 1, 1), hbm(1),
                (rowb, 1, 1, 1), rowb, wait=(SEM_DVE, 1))
    pool += slot(164, wait=(SEM_DMA_OUT, 16))[:32] + bytes(32)

    # DVE encode chain (stream order; only the first input-reading op waits
    # the input DMA, the last op carries the single final completion update).
    # G3: memset the 120 rebias constant.
    dve += op73_const(0x0078, lay['c120'], 1)
    # au = |v|  (waits input DMA)
    dve += op65(ALU_ABS, lay['v'], 0, lay['au'], n, wait=(SEM_DMA_IN, 16))
    # e = au >> 23 ; t2 = au >> 20 ; m3 = t2 & 7
    dve += op83("shr", lay['au'], 23, lay['e'], n)
    dve += op83("shr", lay['au'], 20, lay['t2'], n)
    dve += op83("and", lay['t2'], 7, lay['m3'], n)
    # G1: e2 = e - 120 (SUBTRACT_INT, scalar-broadcast src1 num=1)
    dve += op65(ALU_SUBTRACT_INT, lay['e'], lay['c120'], lay['e2'], n,
                src1_num=1)
    # s0 = v >> 31 ; b1 = s0 << 7 ; b2 = e2 << 3
    dve += op83("shr", lay['v'], 31, lay['s0'], n)
    dve += op83("shl", lay['s0'], 7, lay['b1'], n)
    dve += op83("shl", lay['e2'], 3, lay['b2'], n)
    # G2: b3 = b1 | b2 ; q32 = b3 | m3
    dve += op65(ALU_BITWISE_OR, lay['b1'], lay['b2'], lay['b3'], n)
    dve += op65(ALU_BITWISE_OR, lay['b3'], lay['m3'], lay['q32'], n)
    # q = q32 & 0xFF  (final op carries the single (19,6) completion update)
    dve += op83("and", lay['q32'], 0xFF, lay['q'], n, upd=SEM_DVE)

    return {'PE0.bin': bytes(pe), 'SP0.bin': bytes(sp), 'DVE0.bin': bytes(dve),
            'Activation0.bin': bytes(act), 'Pool0.bin': bytes(pool)}


# --- numpy reference (encode-only) ---
def _round_even(x):
    f = np.floor(x)
    r = x - f
    nn = f.astype(np.uint64)
    return (nn + ((r > 0.5) | ((r == 0.5) & (nn & 1)))).astype(np.uint64)


def encode_ref(x):
    """f32 -> u8 E4M3 (RNE), mirrors hip_frontend.encode_e4m3 / numeric.hpp.

    Finite overflow + inf saturate to +-448; NaN keeps sign; subnormals to
    2^-9. This is the TARGET the device chain should approach (it emits RZ).
    """
    shape = np.shape(x)
    x = np.asarray(x, dtype=np.float32).ravel()
    sign = np.where(np.signbit(x), 128, 0).astype(np.uint8)
    out = np.zeros(x.shape, dtype=np.uint8)
    nan = np.isnan(x)
    out[nan] = sign[nan] | 127
    fin = ~nan
    xf = np.minimum(np.abs(x[fin]).astype(np.float32), E4M3_MAX)
    sf = sign[fin]
    sub = xf < 2.0 ** -6
    out_sub = sf | _round_even(xf * 512.0).astype(np.uint8)
    frac, exp = np.frexp(xf)
    frac = (frac * 2).astype(np.float32)
    mant = _round_even((frac - 1.0) * 8.0).astype(np.uint8)
    enc_exp = exp + 6
    carry = mant == 8
    mant = np.where(carry, 0, mant).astype(np.uint8)
    enc_exp = np.where(carry, enc_exp + 1, enc_exp)
    enc = np.minimum(126, (enc_exp.astype(np.uint32) << 3) | mant.astype(np.uint32))
    out_norm = sf | enc.astype(np.uint8)
    out[fin] = np.where(sub, out_sub, out_norm)
    return out.reshape(shape)


def encode_rz(x):
    """Bit-trick model of the emitted device chain (RZ, no rounding).

    Mirrors op83 SHR/SHL/AND + op65 ABS/SUBTRACT_INT/BITWISE_OR exactly,
    including exponent-field wraparound for |v| < 2^-6 and the lack of any
    subnormal/saturation handling. Used to predict device output.
    """
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    au = bits & np.uint32(0x7FFFFFFF)
    e = (au >> np.uint32(23)) & np.uint32(0xFF)
    t2 = au >> np.uint32(20)
    m3 = t2 & np.uint32(7)
    e2 = e - np.uint32(120)              # wraps for e < 120 (subnormal/zero)
    s0 = (bits >> np.uint32(31)) & np.uint32(1)
    b1 = s0 << np.uint32(7)
    b2 = e2 << np.uint32(3)              # wraps
    b3 = b1 | b2
    q32 = b3 | m3
    return (q32 & np.uint32(0xFF)).astype(np.uint8)


def make_inputs(n, seed=0):
    """-> (v f32 [n], q_ref u8 [n], q_rz u8 [n]) for a pre-divided row.

    Deterministic: edge cases first (zero, +-0, saturation, subnormal, RNE
    boundary), then a seeded random tail.
    """
    edge = np.array([
        0.0, -0.0, 1.0, -1.0, 448.0, -448.0, 500.0, -500.0,
        0.5, -0.5, 2.0 ** -6, -(2.0 ** -6), 2.0 ** -7, 2.0 ** -9, 2.0 ** -10,
        1.5, -2.25, 3.0, 7.0, 447.9, 100.0, 0.1, 1e-30, -1e-30,
        2.0 ** -9 * 1.5, 448.0 * (1 + 2.0 ** -4), float('inf'), float('-inf'),
        float('nan'),
    ], dtype=np.float32)
    rng = np.random.default_rng(seed)
    tail = (rng.standard_normal(max(0, n - edge.size)) * 8.0).astype(np.float32)
    v = np.concatenate([edge, tail]).astype(np.float32)[:n]
    if v.size < n:
        v = np.concatenate([v, np.zeros(n - v.size, np.float32)])
    return v, encode_ref(v), encode_rz(v)


# --- container emit (1 input / 1 output, silu pattern) ---
def emit(outdir, n, name='probe'):
    out = Path(outdir)
    shutil.rmtree(out, ignore_errors=True)
    sg = out / 'sg00'
    sg.mkdir(parents=True)
    streams = synth_streams(n)
    for fn, data in streams.items():
        (sg / fn).write_bytes(data)
    # ACT is a prologue-only passthrough (encode needs no activation). Ship
    # the elementwise exp_and_others set + default DVE tables (nrt_load
    # requires the tables; a prologue-only ACT with the set present is the
    # device-proven ew template-B shape).
    for f in ('act_info.json', 'exp_and_others.json', 'exp_and_others_bkt.bin',
              'exp_and_others_ctrl.bin'):
        shutil.copy(TOOLS / 'ref_tables' / 'elementwise' / f, sg / f)
    for f in ('default_opcode_table.bin', 'default_control_table.bin',
              'default_datapath_table.bin'):
        shutil.copy(TOOLS / 'ref_tables' / f, sg / f)
    eng = lambda fn, **kw: json.dumps({"dma": [], "engine_id": 0, "instr": fn,
                                       "name": fn.replace('.bin', '.json'), **kw})
    (sg / 'PE0.json').write_text(eng('PE0.bin'))
    (sg / 'Pool0.json').write_text(eng('Pool0.bin'))
    (sg / 'DVE0.json').write_text(eng('DVE0.bin', dve_tables=[
        {"control_table": "default_control_table.bin",
         "datapath_table": "default_datapath_table.bin",
         "opcode_table": "default_opcode_table.bin"}]))
    (sg / 'Activation0.json').write_text(json.dumps({
        "act_info": "act_info.json", "act_semaphore": 12,
        "activation_function_sets": ["exp_and_others"],
        "dma": [], "engine_id": 0, "instr": "Activation0.bin",
        "name": "Activation0.json"}))
    (sg / 'SP0.json').write_text(json.dumps({"dma": [], "engine_id": 0,
                                              "instr": "SP0.bin", "name": "SP0.json"}))
    nbytes = 4 * n
    var = {"SB": {"type": "state-buffer", "var_id": 0},
           "input0": {"ops": [], "size": nbytes, "type": "input", "var_id": 1},
           "output0": {"ops": [], "size": nbytes, "type": "output", "var_id": 2},
           "DGETable0": {"list": [1, 2], "type": "dge-table", "var_id": 3}}
    queue = lambda owner, sems, dyn: dict(
        ({"dynamic_dma": {"SB_scratch_partition_offset": 0,
                          "SB_scratch_partition_size": 16384}} if dyn else {}),
        fabric_path="main", num_queues=16, owner=owner, semaphore_set=sems,
        type="dynamic" if dyn else "data")
    d = {"#rank_world_size": 0, "act": "Activation0.json", "act_asm_dbg": [],
         "act_dbg": [], "act_instr": "Activation0.bin",
         "cc_streams": {"num_streams": 0}, "debug_info": {}, "dma_dbg": [],
         "dma_queue": {"qPoolDynamic": queue("pool", list(range(8, 24)), True),
                       "qSPSpillReload0": queue("sp", list(range(24, 40)), False)},
         "dve": "DVE0.json", "dve_asm_dbg": [], "dve_dbg": [], "dve_instr": "DVE0.bin",
         "fp8_conversion_config": {"emax_fp8_e4m3": 7, "emax_fp8_e5m2": 14,
                                    "fp8_range_extension": True, "fp8_sis": False,
                                    "fp8_sns": False, "ocp_sat": True},
         "name": "definition", "neff_features": [], "pe": "PE0.json",
         "pe_asm_dbg": [], "pe_dbg": [], "pe_instr": "PE0.bin", "pool": "Pool0.json",
         "pool_asm_dbg": [], "pool_dbg": [], "pool_instr": "Pool0.bin",
         "runtime_event_count": 12, "runtime_semaphore_count": 3, "sp": "SP0.json",
         "sp_asm_dbg": [], "sp_dbg": [], "sp_instr": "SP0.bin", "var": var,
         "version": "0.6"}
    (sg / 'def.json').write_text(json.dumps(d, indent=1))
    nj = {"nodes": [
        {"op": "null", "name": "input0", "inputs": [], "output_names": ["input0"],
         "is_param": "0"},
        {"op": "tvm_op", "name": "sg_coreV10",
         "attrs": {"func_name": "__kelf", "flatten_data": "0", "num_inputs": "1",
                   "kelf": "kelf-0.json", "num_outputs": "1"},
         "inputs": [[0, 0, 0]], "output_names": ["output0"]}],
        "arg_nodes": [0], "heads": [[1, 0, 0]],
        "attrs": {"shape": ["list_shape", [[1, n]] * 2],
                  "dltype": ["list_str", ["float32"] * 2],
                  "storage_id": ["list_int", [0, 1]]},
        "node_row_ptr": [0, 1, 2],
        "metadata": {"signatures": {"default": {
            "inputs": {"input0": {"id": 0, "dtype": "float32", "shape": [1, n]}},
            "outputs": {}}}}}
    (out / 'neff.json').write_text(json.dumps(nj))
    (out / 'kelf-0.json').write_text(json.dumps(
        {"graphs": [{"definition": "sg00/def.json", "name": "sg00"}],
         "version": "0.5", "target": "sunda", "revision": ""}))
    (out / 'metrics.json').write_text('[]')
    (out / 'info.json').write_text(json.dumps({
        "tool_version": "behemoth-bv-encode-probe-0.1", "kelp_version": "Dynamic",
        "name": f"{name}.neff", "num_tpb": 1, "num_tpb_requested": 1,
        "num_tpb_per_node": [1] + [0] * 63}))
    subprocess.run([sys.executable, str(TOOLS / 'neff_emit.py'), str(out),
                    str(out / f'{name}.neff'), '--name', f'{name}.neff'],
                   check=True, capture_output=True)
    return out / f'{name}.neff'


def build(outdir, n=256, seed=0):
    """Emit container + IN0.bin + reference npys. Returns (neff_path, v)."""
    out = Path(outdir)
    neff = emit(out, n)
    v, q_ref, q_rz = make_inputs(n, seed)
    (out / 'IN0.bin').write_bytes(v.astype(np.float32).tobytes())
    np.save(out / 'q_ref.npy', q_ref)
    np.save(out / 'q_rz.npy', q_rz)
    return neff, v


def compare(dev_out, v):
    """Compare a device output buffer (bytes, one u32/elem) vs the refs."""
    q32 = np.frombuffer(dev_out, dtype=np.uint32)
    q_dev = (q32 & 0xFF).astype(np.uint8)
    q_ref = encode_ref(v)
    q_rz = encode_rz(v)
    return {"dev_vs_rne": int(np.sum(q_dev != q_ref)),
            "dev_vs_rz": int(np.sum(q_dev != q_rz)),
            "rz_vs_rne": int(np.sum(q_rz != q_ref)), "n": q_dev.size}


def selftest(n=256, seed=0):
    v, q_ref, q_rz = make_inputs(n, seed)
    print(f"== bv_encode_probe selftest (n={n}, numpy-only) ==")
    print(f"{'idx':>4} {'v':>14} {'RNE':>6} {'RZ':>6}  note")
    notes = []
    for i in range(min(n, 32)):
        note = "" if q_ref[i] == q_rz[i] else "RZ!=RNE"
        print(f"{i:>4} {v[i]:>14.6g} 0x{q_ref[i]:02x}  0x{q_rz[i]:02x}  {note}")
    rz_vs_rne = int(np.sum(q_rz != q_ref))
    print(f"\nRZ-vs-RNE mismatches over n={n}: {rz_vs_rne}")
    # cross-check the reference against the two existing implementations
    try:
        import hip_frontend
        a = encode_ref(v)
        b = hip_frontend.encode_e4m3(v)
        print(f"encode_ref vs hip_frontend.encode_e4m3: maxdiff "
              f"{int(np.sum(a != b))} mismatches")
    except Exception as e:  # noqa: BLE001
        print(f"hip_frontend cross-check skipped: {e}")
    try:
        import rmsnorm_quant_synth as rqs
        xs = v[:32]
        ref = encode_ref(xs)
        mism = 0
        for j, x in enumerate(xs):
            if np.isnan(x):
                continue
            if rqs._e4m3_encode_scalar(float(x)) != int(ref[j]):
                mism += 1
        print(f"encode_ref vs rmsnorm_quant_synth._e4m3_encode_scalar (first 32 "
              f"finite): {mism} mismatches")
    except Exception as e:  # noqa: BLE001
        print(f"rmsnorm cross-check skipped: {e}")
    return 0


def main(argv):
    if '--selftest' in argv:
        return selftest()
    if '--compare' in argv:
        i = argv.index('--compare')
        dev = Path(argv[i + 1])
        n = 256
        v, _, _ = make_inputs(n)
        r = compare(dev.read_bytes(), v)
        print(json.dumps(r))
        return 0
    outdir = argv[1] if len(argv) > 1 else '/tmp/opencode/bv_encode'
    n = 256
    neff, v = build(outdir, n)
    _, q_ref, q_rz = make_inputs(n)
    print(f"emitted {neff}")
    print(f"IN0.bin  f32[{n}]  q_ref.npy u8[{n}]  q_rz.npy u8[{n}]")
    print(f"device:  neuronctl run {neff} IN0.bin --out dev")
    print(f"compare: python3 {Path(__file__).name} --compare dev/out0")
    print(f"RZ-vs-RNE mismatches (numpy prediction): {int(np.sum(q_rz != q_ref))}")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))