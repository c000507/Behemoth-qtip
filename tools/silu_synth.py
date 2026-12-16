#!/usr/bin/env python3
"""Standalone silu lowering: y = silu(gate) * up = gate * sigmoid(gate) * up.

Port of the device-proven glm_synth silu chain (Behemoth-qtip-glm-nocc, trn1
2026-11-11) stripped of the PE/matmul machinery. One NEFF graph, one NeuronCore,
f32, 128 partitions:

  Pool  DIRECT2D DMA: gate HBM->SB, up HBM->SB, out SB->HBM
  ACT   sigmoid(gate) -> sig            (op33, func 5, sigmoid_and_others LUT)
  DVE   memset(bias=0)                  (op73, the ACT additive bias vector)
        silu = gate * sig               (op65 MULT)
        out  = silu * up                (op65 MULT)

Engine handshakes (semaphores):
  8  gate DMA done (+16)      9  up DMA done (+16)     12 out DMA done (+16)
  5  memset done (+1)         4  ACT sigmoid done (+1) 6  second MULT done (+1)

Chain: gate DMA -> memset -> ACT sigmoid -> MULT(gate*sig) -> MULT(silu*up) -> out DMA.
DVE executes in stream order, so the second MULT sees `silu` from the first; it
waits on the up-DMA semaphore for `up`.

ACT LUT: sigmoid_and_others (func_id 5), shipped complete (truncated bkt = all-NaN).
"""
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
PSUM = 0x02000000
SCRATCH0 = 0x4000
PART_STRIDE = 0x40000
FP32 = 0x0A
ALU_MUL = 6
ACT_SIGMOID = 5
WAIT_GE, UPD_INC = 5, 19
SEM_DMA_GATE, SEM_DMA_UP, SEM_DMA_OUT = 8, 9, 12
SEM_MEMSET, SEM_ACT, SEM_DVE = 5, 4, 6

# Device-proven element counts (op65 MULT chain, template-A style P passes).
# P*16 must fit u16 -> P <= 4095 -> n <= ~524160.
VALIDATED = {1024, 4096, 8192}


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


def activate(src, dst, n, func, nch=128, wait=None, upd=None, bias_ptr=None):
    """ACTIVATE: dst = func(src * 1.0 + bias)."""
    b = bytearray(64)
    _head(b, 33, wait, upd)
    if bias_ptr is None:
        b[12], b[15] = 1, 1
        b[32] = 0xAA
    else:
        b[32] = 0x7A
        _put(b, 40, 'I', bias_ptr)
    _pattern(b, 16, src, n)
    b[33], b[34], b[35] = FP32, nch, func
    _put(b, 36, 'f', 1.0)
    _pattern(b, 48, dst, n)
    return bytes(b)


def tensor_tensor(src0, src1, dst, n, alu, wait=None, upd=None):
    """TENSOR_TENSOR_ARITH (opcode 65): dst = src0 alu src1."""
    b = bytearray(64)
    _head(b, 65, wait, upd)
    b[12], b[13], b[14], b[15] = 0xAA, FP32, alu, 128
    _pattern(b, 16, src0, n)
    _pattern(b, 32, src1, n)
    _pattern(b, 48, dst, n)
    return bytes(b)


def memset(dst):
    """MEMSET (opcode 73) of one f32 per partition (the ACT bias vector)."""
    b = bytearray(64)
    b[0], b[1] = 73, 16
    b[28] = 1
    b[32], b[34] = 5, 128
    _put(b, 44, 'I', dst)
    _put(b, 48, 'HHHHHHHH', *([1] * 8))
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


PROLOGUE = slot(177) + slot(204)


def layout(n):
    """Deterministic SB allocator: gate/up/sig/silu/out/bias upward from SCRATCH0."""
    return {
        'gate': SCRATCH0,
        'up': SCRATCH0 + 4 * n,
        'sig': SCRATCH0 + 8 * n,
        'silu': SCRATCH0 + 12 * n,
        'out': SCRATCH0 + 16 * n,
        'bias': SCRATCH0 + 20 * n,
    }


def synth_streams(n):
    """-> dict of engine streams for y = silu(gate) * up over n elements."""
    if n <= 0 or (n + 127) // 128 > 4095:
        raise ValueError(f"n={n} out of range (1..~524160)")
    lay = layout(n)
    pe = bytearray(PROLOGUE)
    sp = bytearray(PROLOGUE)
    act = bytearray(PROLOGUE)
    dve = bytearray(PROLOGUE)
    pool = bytearray(PROLOGUE)

    # Pool: gate HBM->SB (sem 8), up HBM->SB (sem 9), out SB->HBM (sem 12, waits MULT2)
    rowb = 4 * n
    pool += dma(SEM_DMA_GATE, hbm(0), (rowb, 1, 1, 1), sbuf(lay['gate']), (rowb, 1, 1, 1), rowb)
    pool += dma(SEM_DMA_UP, hbm(1), (rowb, 1, 1, 1), sbuf(lay['up']), (rowb, 1, 1, 1), rowb)
    pool += dma(SEM_DMA_OUT, sbuf(lay['out']), (rowb, 1, 1, 1), hbm(2), (rowb, 1, 1, 1), rowb,
                wait=(SEM_DVE, 3))
    pool += slot(164, wait=(SEM_DMA_OUT, 16))[:32] + bytes(32)

    # ACT: sigmoid(gate) -> sig, waits memset (sem 5), updates ACT (sem 4)
    act += slot(35)
    act += activate(lay['gate'], lay['sig'], n, ACT_SIGMOID,
                    wait=(SEM_MEMSET, 1), upd=SEM_ACT, bias_ptr=lay['bias'])

    # DVE: memset(bias), MULT(gate*sig -> silu), MULT(silu*up -> out)
    dve += memset(lay['bias'])
    # memset must finish before ACT reads bias; chain memset off the gate DMA.
    # (memset is the first DVE op; it waits gate DMA sem 8, updates sem 5.)
    # Rebuild memset with the wait/update head:
    dve[-64:] = bytearray(_memset_headed(lay['bias'], wait=(SEM_DMA_GATE, 16), upd=SEM_MEMSET))
    # RAW rule (DVE does not interlock its own read-after-write, see nisa.py):
    # MULT1 bumps SEM_DVE; a 1-element carrier op (up*up -> out[0], later
    # overwritten by MULT2) holds the up-DMA wait; MULT2 waits SEM_DVE >= 2.
    dve += tensor_tensor(lay['gate'], lay['sig'], lay['silu'], n, ALU_MUL,
                         wait=(SEM_ACT, 1), upd=SEM_DVE)
    dve += tensor_tensor(lay['up'], lay['up'], lay['out'], 1, ALU_MUL,
                         wait=(SEM_DMA_UP, 16), upd=SEM_DVE)
    dve += tensor_tensor(lay['silu'], lay['up'], lay['out'], n, ALU_MUL,
                         wait=(SEM_DVE, 2), upd=SEM_DVE)

    return {'PE0.bin': bytes(pe), 'SP0.bin': bytes(sp), 'DVE0.bin': bytes(dve),
            'Activation0.bin': bytes(act), 'Pool0.bin': bytes(pool)}


def _memset_headed(dst, wait=None, upd=None):
    b = bytearray(64)
    _head(b, 73, wait, upd)
    b[28] = 1
    b[32], b[34] = 5, 128
    _put(b, 44, 'I', dst)
    _put(b, 48, 'HHHHHHHH', *([1] * 8))
    return bytes(b)


SIGMOID_SET = TOOLS / 'ref_tables' / 'sigmoid'


def emit(outdir, n, name='silu'):
    """Write the NEFF for y = silu(gate) * up; returns its path."""
    out = Path(outdir)
    shutil.rmtree(out, ignore_errors=True)
    sg = out / 'sg00'
    sg.mkdir(parents=True)
    streams = synth_streams(n)
    for fn, data in streams.items():
        (sg / fn).write_bytes(data)
    for f in ('act_info.json', 'sigmoid_and_others.json', 'sigmoid_and_others_bkt.bin',
              'sigmoid_and_others_ctrl.bin'):
        shutil.copy(SIGMOID_SET / f, sg / f)
    for f in ('default_opcode_table.bin', 'default_control_table.bin', 'default_datapath_table.bin'):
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
        "activation_function_sets": ["sigmoid_and_others"],
        "dma": [], "engine_id": 0, "instr": "Activation0.bin", "name": "Activation0.json"}))
    (sg / 'SP0.json').write_text(json.dumps({"dma": [], "engine_id": 0, "instr": "SP0.bin",
                                             "name": "SP0.json"}))
    nbytes = 4 * n
    var = {"SB": {"type": "state-buffer", "var_id": 0},
           "input0": {"ops": [], "size": nbytes, "type": "input", "var_id": 1},
           "input1": {"ops": [], "size": nbytes, "type": "input", "var_id": 2},
           "output0": {"ops": [], "size": nbytes, "type": "output", "var_id": 3},
           "DGETable0": {"list": [1, 2, 3], "type": "dge-table", "var_id": 4}}
    queue = lambda owner, sems, dyn: dict(
        ({"dynamic_dma": {"SB_scratch_partition_offset": 0, "SB_scratch_partition_size": 16384}} if dyn else {}),
        fabric_path="main", num_queues=16, owner=owner, semaphore_set=sems,
        type="dynamic" if dyn else "data")
    d = {"#rank_world_size": 0, "act": "Activation0.json", "act_asm_dbg": [], "act_dbg": [],
         "act_instr": "Activation0.bin", "cc_streams": {"num_streams": 0}, "debug_info": {},
         "dma_dbg": [], "dma_queue": {"qPoolDynamic": queue("pool", list(range(8, 24)), True),
                                       "qSPSpillReload0": queue("sp", list(range(24, 40)), False)},
         "dve": "DVE0.json", "dve_asm_dbg": [], "dve_dbg": [], "dve_instr": "DVE0.bin",
         "fp8_conversion_config": {"emax_fp8_e4m3": 7, "emax_fp8_e5m2": 14,
                                    "fp8_range_extension": True, "fp8_sis": False,
                                    "fp8_sns": False, "ocp_sat": True},
         "name": "definition", "neff_features": [], "pe": "PE0.json", "pe_asm_dbg": [],
         "pe_dbg": [], "pe_instr": "PE0.bin", "pool": "Pool0.json", "pool_asm_dbg": [],
         "pool_dbg": [], "pool_instr": "Pool0.bin", "runtime_event_count": 12,
         "runtime_semaphore_count": 3, "sp": "SP0.json", "sp_asm_dbg": [], "sp_dbg": [],
         "sp_instr": "SP0.bin", "var": var, "version": "0.6"}
    (sg / 'def.json').write_text(json.dumps(d, indent=1))
    nj = {"nodes": [
        {"op": "null", "name": "input0", "inputs": [], "output_names": ["input0"], "is_param": "0"},
        {"op": "null", "name": "input1", "inputs": [], "output_names": ["input1"], "is_param": "0"},
        {"op": "tvm_op", "name": "sg_coreV10",
         "attrs": {"func_name": "__kelf", "flatten_data": "0", "num_inputs": "2",
                   "kelf": "kelf-0.json", "num_outputs": "1"},
         "inputs": [[0, 0, 0], [1, 0, 0]], "output_names": ["output0"]}],
        "arg_nodes": [0, 1], "heads": [[2, 0, 0]],
        "attrs": {"shape": ["list_shape", [[1, n]] * 3],
                  "dltype": ["list_str", ["float32"] * 3],
                  "storage_id": ["list_int", [0, 1, 2]]},
        "node_row_ptr": [0, 1, 2, 3],
        "metadata": {"signatures": {"default": {
            "inputs": {"input0": {"id": 0, "dtype": "float32", "shape": [1, n]},
                       "input1": {"id": 1, "dtype": "float32", "shape": [1, n]}},
            "outputs": {}}}}}
    (out / 'neff.json').write_text(json.dumps(nj))
    (out / 'kelf-0.json').write_text(json.dumps(
        {"graphs": [{"definition": "sg00/def.json", "name": "sg00"}],
         "version": "0.5", "target": "sunda", "revision": ""}))
    (out / 'metrics.json').write_text('[]')
    (out / 'info.json').write_text(json.dumps({
        "tool_version": "behemoth-silu-synth-0.1", "kelp_version": "Dynamic",
        "name": f"{name}.neff", "num_tpb": 1, "num_tpb_requested": 1,
        "num_tpb_per_node": [1] + [0] * 63}))
    subprocess.run([sys.executable, str(TOOLS / 'neff_emit.py'), str(out),
                    str(out / f'{name}.neff'), '--name', f'{name}.neff'],
                   check=True, capture_output=True)
    return out / f'{name}.neff'


def make_inputs(n, seed=0):
    """-> (gate f32, up f32, y_ref f32) with y_ref = silu(gate) * up."""
    import numpy as np
    rng = np.random.default_rng(seed)
    gate = rng.standard_normal(n).astype(np.float32)
    up = rng.standard_normal(n).astype(np.float32)
    y_ref = (gate / (1.0 + np.exp(-gate.astype(np.float64))) * up).astype(np.float32)
    return gate, up, y_ref


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    out = sys.argv[2] if len(sys.argv) > 2 else f'/tmp/opencode/silusynth/{n}'
    p = emit(out, n)
    print(f"emitted {p}")