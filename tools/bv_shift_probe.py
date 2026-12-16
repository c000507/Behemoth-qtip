#!/usr/bin/env python3
"""bv_shift_probe.py - op83 TENSOR_SCALAR_BITVEC SHR signedness device probe.

Question this probe answers on trn1: does op83 SHR do an ARITHMETIC shift
(sign-extending, high bits fill with the sign bit) or a LOGICAL shift
(zero-filling) on inputs whose sign bit IS set (negative f32 bit patterns)?

Why this probe exists:
  bv_addr_probe.py (the device-proven u32-address probe) used inputs in [0,1)
  so the sign bit was CLEAR; arithmetic == logical there, so it could NOT
  discriminate ashr vs lshr.  This probe keeps bv_addr_probe's exact,
  device-proven container geometry (op83 SHR, src == dst == 0x14820, 1-input
  / 1-output shr-oracle shape) and changes ONLY the input values: every input
  is a NEGATIVE f32, so its u32 bit pattern has bit 31 set.

THE TEST
  One op83 (ts_shift, SHR imm 4) with src == dst == 0x14820 (in place).
  Input f32 row (all negatives) is DMA'd to scratch 0x14820, shifted in
  place, DMA'd back to HBM.  The reference computes BOTH models:

    ashr:  x.view(int32)  >> 4   (sign bit fills)
    lshr:  x.view(uint32) >> 4   (zero fills)

  For every negative input the two differ in the top bits, e.g.

    -1.0 = 0xBF800000
      ashr 4 -> 0xFBF80000   (top nibble 1111 = sign fill)
      lshr 4 -> 0x0BF80000   (top nibble 0000 = zero fill)

  --compare diffs the device out0 (uint32) against both references and
  reports which one the device matched (or neither).

PREDICTION (offline): ASHR.  The compiler oracle `a >> 4` (op83 SHR) was
bit-exact vs jnp.right_shift on signed int32 (arithmetic), and the DVE op
runs with in_dtype = INT32.  This probe is the device confirmation.

EMITTED op83 (single 64B instruction, compiler layout - identical geometry
to the device-proven bv_addr_probe.py):

    @0  opcode 83, word_len 16
    @4  wait (mode/idx), @8 GE value          @6 update (mode/idx)
    @12 accumulator_cmd = 0
    @16 src_mem_pattern_start_addr  u32 = 0x14820   (marker @19 = 0)
    @20 src pattern: step=1 fill=1 fill=1 num=N 1 1
    @32 in_dtype=8 (INT32)  @33 out_dtype=8  @34 num_active_channels
    @36 op0=3 (SHR)  @40 imm0_imm_bitvec_uint32 = shift
    @48 dst_mem_pattern_start_addr  u32 = 0x14820   (marker @51 = 0)
    @52 dst pattern: step=1 fill=1 fill=1 num=N 1 1

CLI:
  python3 tools/bv_shift_probe.py [outdir]        # emit probe.neff + IN0.bin
  python3 tools/bv_shift_probe.py --selftest      # numpy only, no device
  python3 tools/bv_shift_probe.py --compare dev/out0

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

# --- probe geometry (identical to the device-proven bv_addr_probe) ---
PROBE_ADDR = 0x14820      # scratch offset, deliberately > 0xFFFF (u32 addr)
SHIFT = 4
INT32 = 8
OP0_SHR = 3
NCH = 128                # num_active_channels (bv_addr_probe device-proven)

# --- engine constants (silu_synth / bv_synth, device-verified) ---
FP32 = 0x0A
WAIT_GE, UPD_INC = 5, 19
SEM_DMA_IN, SEM_DVE, SEM_DMA_OUT = 8, 6, 12

# --- fixed negative inputs: sign bit set, spanning magnitudes ---
FIXED_NEG = np.array([-1.0, -2.5, -1e-3, -448.0, -0.15], dtype=np.float32)


# --- low-level field writers (bv_addr_probe style) ---
def _put(b, off, fmt, *v):
    struct.pack_into('<' + fmt, b, off, *v)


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


PROLOGUE = slot(177) + slot(204)


# --- op builders ---
def op83_shr(src, dst, shift, n, wait=None, upd=None, nch=NCH, num=None):
    """op83 TENSOR_SCALAR_BITVEC: dst = src >> shift, single 64B instruction.

    u32 start_addr at @16 (src) and @48 (dst) per v2.NEURON_ISA_TPB_S3D3_TS_STRUCT.
    """
    if num is None:
        num = n
    b = bytearray(64)
    _head(b, 83, wait, upd)
    _pattern(b, 16, src, num)
    _put(b, 32, 'BB', INT32, INT32)      # in_dtype, out_dtype
    b[34] = nch                          # num_active_channels
    b[36] = OP0_SHR                      # op0 = SHR
    _put(b, 40, 'I', shift)              # imm0_imm_bitvec_uint32
    _pattern(b, 48, dst, num)
    return bytes(b)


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


def synth_streams(n):
    """-> dict of engine streams for the in-place op83 shift over n elements."""
    if n <= 0 or (n + 127) // 128 > 4095:
        raise ValueError(f"n={n} out of range (1..~524160)")
    pe = bytearray(PROLOGUE)
    sp = bytearray(PROLOGUE)
    act = bytearray(PROLOGUE)
    dve = bytearray(PROLOGUE)
    pool = bytearray(PROLOGUE)

    rowb = 4 * n
    # Pool: input HBM->SB @PROBE_ADDR (sem 8); output SB->HBM (sem 12, waits DVE sem 6)
    pool += dma(SEM_DMA_IN, hbm(0), (rowb, 1, 1, 1), sbuf(PROBE_ADDR),
                (rowb, 1, 1, 1), rowb)
    pool += dma(SEM_DMA_OUT, sbuf(PROBE_ADDR), (rowb, 1, 1, 1), hbm(1),
                (rowb, 1, 1, 1), rowb, wait=(SEM_DVE, 1))
    pool += slot(164, wait=(SEM_DMA_OUT, 16))[:32] + bytes(32)

    # DVE: single in-place op83 SHR, waits input DMA (sem 8 >= 16), updates sem 6
    dve += op83_shr(PROBE_ADDR, PROBE_ADDR, SHIFT, n,
                    wait=(SEM_DMA_IN, 16), upd=SEM_DVE)

    return {'PE0.bin': bytes(pe), 'SP0.bin': bytes(sp), 'DVE0.bin': bytes(dve),
            'Activation0.bin': bytes(act), 'Pool0.bin': bytes(pool)}


# --- numpy reference: BOTH shift models ---
def shift_refs(x, shift=SHIFT):
    """f32 row (negatives) -> (y_ashr u32, y_lshr u32).

    ashr: view int32, >> shift  (sign-extending; numpy signed >> is arithmetic)
    lshr: view uint32, >> shift (zero-filling)
    """
    x = np.asarray(x, dtype=np.float32)
    y_ashr = (x.view(np.int32) >> np.int32(shift)).view(np.uint32)
    y_lshr = x.view(np.uint32) >> np.uint32(shift)
    return y_ashr, y_lshr


def make_inputs(n, seed=0):
    """-> (x f32 [n] ALL NEGATIVE, y_ashr u32 [n], y_lshr u32 [n]).

    First len(FIXED_NEG) elements are the fixed negatives; the rest are
    random negatives spanning magnitudes.  Every element has bit 31 set, so
    ashr and lshr differ on EVERY element (asserted here).
    """
    rng = np.random.default_rng(seed)
    rand = (-rng.uniform(1e-6, 1000.0, n - len(FIXED_NEG))).astype(np.float32)
    x = np.concatenate([FIXED_NEG, rand]).astype(np.float32)
    bits = x.view(np.uint32)
    assert np.all(bits & np.uint32(0x80000000) != 0), "input sign bit not set"
    y_ashr, y_lshr = shift_refs(x)
    assert np.all(y_ashr != y_lshr), "ashr == lshr on some input; probe meaningless"
    return x, y_ashr, y_lshr


# --- container emit (1 input / 1 output, bv_addr_probe pattern) ---
def emit(outdir, n, name='probe'):
    out = Path(outdir)
    shutil.rmtree(out, ignore_errors=True)
    sg = out / 'sg00'
    sg.mkdir(parents=True)
    streams = synth_streams(n)
    for fn, data in streams.items():
        (sg / fn).write_bytes(data)
    # ACT is a prologue-only passthrough (the shift needs no activation). Ship
    # the elementwise exp_and_others set + default DVE tables (nrt_load requires
    # the tables; a prologue-only ACT with the set present is the device-proven
    # ew template-B shape).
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
        "tool_version": "behemoth-bv-shift-probe-0.1", "kelp_version": "Dynamic",
        "name": f"{name}.neff", "num_tpb": 1, "num_tpb_requested": 1,
        "num_tpb_per_node": [1] + [0] * 63}))
    subprocess.run([sys.executable, str(TOOLS / 'neff_emit.py'), str(out),
                    str(out / f'{name}.neff'), '--name', f'{name}.neff'],
                   check=True, capture_output=True)
    return out / f'{name}.neff'


def build(outdir, n=1024, seed=0):
    """Emit container + IN0.bin + both reference npys. Returns (neff_path, x)."""
    out = Path(outdir)
    neff = emit(out, n)
    x, y_ashr, y_lshr = make_inputs(n, seed)
    (out / 'IN0.bin').write_bytes(x.astype(np.float32).tobytes())
    np.save(out / 'y_ashr.npy', y_ashr)
    np.save(out / 'y_lshr.npy', y_lshr)
    return neff, x


def compare(dev_out, n=1024):
    """Compare a device output buffer (bytes, one u32/elem) vs BOTH references.

    Reports mismatch counts vs ashr and vs lshr and a verdict of which the
    device matched.
    """
    dev = np.frombuffer(dev_out, dtype=np.uint32)[:n]
    x, y_ashr, y_lshr = make_inputs(n)
    mism_ashr = int(np.sum(dev != y_ashr))
    mism_lshr = int(np.sum(dev != y_lshr))
    unchanged = int(np.sum(dev == x.view(np.uint32)))
    if mism_ashr == 0 and mism_lshr == 0:
        verdict = "BOTH (impossible: inputs discriminate; check n)"
    elif mism_ashr == 0:
        verdict = "ASHR (arithmetic, sign-filling)"
    elif mism_lshr == 0:
        verdict = "LSHR (logical, zero-filling)"
    else:
        verdict = "NEITHER (device output matches no model)"
    return {"n": int(dev.size),
            "mismatches_vs_ashr": mism_ashr,
            "mismatches_vs_lshr": mism_lshr,
            "equal_to_input_unshifted": unchanged,
            "verdict": verdict}


def selftest(n=1024, seed=0):
    x, y_ashr, y_lshr = make_inputs(n, seed)
    print(f"== bv_shift_probe selftest (n={n}, numpy-only) ==")
    # 1. every input has the sign bit set
    bits = x.view(np.uint32)
    assert np.all(bits & np.uint32(0x80000000) != 0), "sign bit not set"
    print(f"  inputs: all {n} sign bits set (negative f32)  OK")
    # 2. ashr != lshr on EVERY element (the comparison is meaningful)
    assert np.all(y_ashr != y_lshr), "ashr == lshr somewhere; probe meaningless"
    print(f"  ashr != lshr on all {n} elements  OK")
    # 3. worked example: -1.0 = 0xBF800000
    one = np.float32(-1.0)
    assert one.view(np.uint32) == np.uint32(0xBF800000)
    a, l = shift_refs(one.reshape(1))
    assert a[0] == np.uint32(0xFBF80000), f"ashr(-1.0,4) = {a[0]:#010x}"
    assert l[0] == np.uint32(0x0BF80000), f"lshr(-1.0,4) = {l[0]:#010x}"
    print(f"  worked example: -1.0=0xBF800000 >>4: ashr=0xFBF80000 "
          f"lshr=0x0BF80000  OK")
    # 4. emitted op83 carries u32 addresses, correct fields
    b = op83_shr(PROBE_ADDR, PROBE_ADDR, SHIFT, n)
    src = struct.unpack_from('<I', b, 16)[0]
    dst = struct.unpack_from('<I', b, 48)[0]
    assert src == PROBE_ADDR and dst == PROBE_ADDR, "addr fields wrong"
    assert PROBE_ADDR > 0xFFFF, "probe addr not above 0xFFFF"
    assert b[0] == 83 and b[1] == 16, "op83 header wrong"
    assert b[36] == OP0_SHR, "op0 not SHR"
    assert struct.unpack_from('<I', b, 40)[0] == SHIFT, "imm0 not shift"
    print(f"  op83: src@16={src:#x} dst@48={dst:#x} (u32, >0xFFFF)  OK")
    # 5. streams build and the DVE stream is prologue + one 64B op83
    streams = synth_streams(n)
    dve = streams['DVE0.bin']
    assert len(dve) == 128 + 64, f"DVE stream len {len(dve)} != 192"
    assert dve[128] == 83, "DVE op not op83 at offset 128"
    print(f"  streams: DVE0.bin = prologue(128B) + op83(64B)  OK")
    print("\nselftest PASS - probe is structurally sound; run on trn1 to confirm")
    return 0


def main(argv):
    if '--selftest' in argv:
        return selftest()
    if '--compare' in argv:
        i = argv.index('--compare')
        dev = Path(argv[i + 1])
        r = compare(dev.read_bytes())
        print(json.dumps(r))
        return 0
    outdir = argv[1] if len(argv) > 1 else '/tmp/opencode/bv_shift'
    n = 1024
    neff, x = build(outdir, n)
    print(f"emitted {neff}")
    print(f"IN0.bin  f32[{n}] (all negative)  y_ashr.npy / y_lshr.npy  "
          f"probe_addr={PROBE_ADDR:#x}")
    print(f"device:  neuronctl run {neff} IN0.bin --out dev")
    print(f"compare: python3 {Path(__file__).name} --compare dev/out0")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))