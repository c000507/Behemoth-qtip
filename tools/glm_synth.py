#!/usr/bin/env python3
"""Own synthesis of the GLM-5.3 dense SwiGLU-with-limit MLP as ONE NEFF graph (no neuronx-cc anywhere).

    out[M, H] = (silu(min(x Wg, L)) * clamp(x Wu, -L, L)) Wd        (glm_graphs.dense_block, f32)
    inputs: x [M, H], wg [H, F], wu [H, F], wd [F, H]  (= gate_proj.T, up_proj.T, down_proj.T)  f32 row-major

Every instruction byte is produced by the builders below from (M, H, F, L) and a memory layout; nothing is copied
from a compiled NEFF. The instruction field layouts and the engine handshakes were decoded from neuronx-cc 2.26
builds of the same function (OFFLINE oracles). The program STRUCTURE is ours, not the compiler's (the compiler
lets DVE read PSUM banks directly and needs no intermediate SB copies; we stage through SB, which the device
validated as correct and equally fast); check_oracles() is therefore a NUMERIC reference only, not a byte diff.

Device-validated (trn1, 2026-11-11): M in {1(padded),2,4,8,16,32,64,128} x (H,F) in {(256,512),(256,256),
(128,128),(512,512)} rel-L2 <= 1.9e-7 vs the f32 CPU oracle, 6/9 bit-exact vs the neuronx-cc build of the same
function, latency parity with it within noise (neuron/tests/glm_nocc_dense.py).

Engine program (one NeuronCore, f32, 128 partitions):
  Pool  5 DIRECT2D DMA descriptors: x -> SB (M partitions), wg/wu/wd -> SB (128 partitions, H/128 resp. F/128
        k-tiles per partition), out SB -> HBM after the last ACT copy; NOP waiting for the out DMA.
  SP    DMA trigger of the identity-matrix load (file var -> SB 0x2fe00, needed for PE transposes).
  PE    1. x^T: per 128-wide k-tile of x, LW(x rows, reversed) x MM(identity) -> PSUM  (2 fp32 passes)
        2. gate^T / up^T: per 128-wide f-tile, accumulate over k-tiles LW(w tile) x MM(x^T tile) -> PSUM bank
        3. out^T: per h-tile accumulate over f-tiles LW(wd tile) x MM(act^T tile) -> PSUM bank
        4. out: per h-tile LW(out^T tile, reversed) x MM(identity) -> PSUM final bank
  ACT   x^T PSUM -> SB copy; sigmoid(gate'); out^T PSUM -> SB copies; out PSUM -> SB copy
  DVE   memset(bias 0); gate' = min(max(g, -FLT_MAX), L); silu = gate' * sigmoid; u' = min(max(u, -L), L);
        act = silu * u'
  Semaphores: 5 = PE progress (+1 per finished accumulation group), 4 = ACT progress, 6 = DVE progress,
  8.. = one per DMA descriptor (+16 on completion), 24 = identity load.
"""
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
PSUM = 0x02000000
IDENT = 0x2FE00                 # identity [128 x 128] f32, 512 B per partition, top of SB
SCRATCH0 = 0x4000               # first SB byte above the dynamic-DMA scratch partition (16 KiB)
PART_STRIDE = 0x40000           # SB partition stride in DMA address space
BANK = 0x800                    # PSUM bank: 2 KiB per partition
NBANKS = 8
FP32 = 0x0A
ALU_MUL, ALU_MAX, ALU_MIN = 6, 8, 9
ACT_SIGMOID, ACT_COPY = 5, 0x80
NEG_FLT_MAX = -3.4028234663852886e38
WAIT_GE, UPD_INC = 5, 19
SEM_PE, SEM_ACT, SEM_DVE, SEM_IDENT, SEM_DMA0 = 5, 4, 6, 24, 8


def _put(b, off, fmt, *v):
    struct.pack_into('<' + fmt, b, off, *v)


def _f32bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


# ------------------------------------------------------------------------------------------------ instruction builders
def _head(b, op, wait=None, upd=None):
    """Common 12-byte head: opcode, word length 16, events (wait mode/sem, update mode/sem, wait value)."""
    b[0], b[1] = op, 16
    if wait:
        sem, val = wait
        b[4], b[5] = WAIT_GE, sem
        _put(b, 8, 'I', val)
    if upd is not None:
        b[6], b[7] = UPD_INC, upd


def _pattern(b, off, addr, num, step=1, fill=1):
    """Engine access pattern: start u32, 3 steps u16, 3 counts u16 (dims 1, 2 unused = `fill`)."""
    _put(b, off, 'I', addr)
    _put(b, off + 4, 'hHH', step, fill, fill)
    _put(b, off + 10, 'HHH', num, 1, 1)


def slot(op=None, wait=None, upd=None):
    """32-byte single-slot instruction + its 32-byte zero pad (177 prefetch hint, 204 marker, 160 event, 35 table load)."""
    b = bytearray(64)
    if op is not None:
        _head(b, op, wait, upd)
    return bytes(b)


def ldweights(src_end, n, rows, cols, mode, wait=None):
    """LDWEIGHTS: read `n` elements per partition backwards from src_end (rows partitions active)."""
    b = bytearray(64)
    _head(b, 1, wait)
    _put(b, 16, 'I', src_end)
    _put(b, 20, 'hHH', -1, 0, 0)
    _put(b, 26, 'HHH', n, 1, 1)
    b[32], b[33] = FP32, mode                       # in_dtype, fp32_mode (pass 1 / 2)
    b[38], b[39] = rows, cols                       # num_active_rows / cols
    b[44], b[45], b[46] = 0x0F, 0x0F, 0x02          # row_grp, col_grp, xbus_sel
    return bytes(b)


def matmul(a_src, n, rows, cols, mode, acc, dst, dn, upd=None):
    """MATMUL: moving data a_src (n columns) through the loaded weights into PSUM dst (dn elements)."""
    b = bytearray(64)
    _head(b, 2, None, upd)
    _put(b, 16, 'I', a_src)
    _put(b, 20, 'hHH', 1, 0, 0)
    _put(b, 26, 'HHH', n, 1, 1)
    b[32], b[33] = FP32, mode
    b[38], b[39] = rows, cols
    b[43] = acc                                     # psum_accumulate_flags: 1 start, 0 mid, 2 end
    b[44], b[45], b[46] = 0x0F, 0x0F, 0x10
    _put(b, 48, 'I', dst)
    _put(b, 52, 'hHH', 1, 0, 0)
    _put(b, 58, 'HHH', dn, 1, 1)
    return bytes(b)


def activate(src, dst, n, func, nch=128, wait=None, upd=None, bias_ptr=None):
    """ACTIVATE: dst = func(src * 1.0 + bias). func = copy (imm bias 0) or a LUT function with an SB bias vector."""
    b = bytearray(64)
    _head(b, 33, wait, upd)
    if bias_ptr is None:
        b[12], b[15] = 1, 1                         # imm_src, bias_src = immediate
        b[32] = 0xAA
    else:
        b[32] = 0x7A
        _put(b, 40, 'I', bias_ptr)
    _pattern(b, 16, src, n)
    b[33], b[34], b[35] = FP32, nch, func
    _put(b, 36, 'f', 1.0)                           # scale
    _pattern(b, 48, dst, n)
    return bytes(b)


def tensor_scalar(src, dst, n, op0, imm0, op1, imm1, wait=None, upd=None):
    """TENSOR_SCALAR_ARITH (opcode 67): dst = (src op0 imm0) op1 imm1 over 128 partitions x n."""
    b = bytearray(64)
    _head(b, 67, wait, upd)
    _pattern(b, 16, src, n)
    b[32], b[33], b[34] = FP32, FP32, 128
    b[36], b[37] = op0, op1
    _put(b, 40, 'ff', imm0, imm1)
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
    """PSEUDO_DMA_DIRECT2D: for c1 in count1: for c0 in count0: copy `elem` bytes; dims = (stride0, stride1, count0,
    count1). Completion adds 16 to semaphore `sem`."""
    b = bytearray(64)
    _head(b, 212, wait)
    b[13], b[14] = sem, 16
    _put(b, 16, 'Q', src)
    _put(b, 24, 'IIHHH', src_dims[0], src_dims[1], src_dims[2], src_dims[3], elem)
    _put(b, 40, 'Q', dst)
    _put(b, 48, 'IIHHH', dst_dims[0], dst_dims[1], dst_dims[2], dst_dims[3], elem)
    b[62], b[63] = FP32, FP32
    return bytes(b)


def dma_trigger(queue):
    b = bytearray(64)
    b[0], b[1] = 193, 16
    q = queue.encode()
    b[12:12 + len(q)] = q
    return bytes(b)


PROLOGUE = slot(177) + slot(204)


# ------------------------------------------------------------------------------------------------ layout
def check_shape(M, H, F):
    # M = 1 is degenerate on the PE (num_active_rows = 1 LDWEIGHTS/MATMUL geometry computes garbage);
    # emit() pads it to M = 2 with an all-zero second row (silu(0) * 0 * clamp(0) = exact 0 output row).
    if not (2 <= M <= 128):
        raise ValueError(f'M={M}: rows must be 2..128 (one partition per row; M = 1 is padded to 2 by emit)')
    if H % 128 or F % 128 or H < 128 or F < 128:
        raise ValueError('H and F must be multiples of 128')
    KT, FT = H // 128, F // 128
    if 4 * M * KT > BANK:
        raise ValueError(f'x^T ({KT} tiles x {M} cols) exceeds one PSUM bank')
    if 4 * H > BANK:
        raise ValueError(f'H={H}: the final [M, H] PSUM tile exceeds one bank (H <= 512)')
    if 2 * FT > NBANKS:
        raise ValueError(f'F={F}: gate+up tiles need {2 * FT} PSUM banks, 8 available (F <= 512)')
    if 4 * M > BANK:
        raise ValueError('M too large for a PSUM tile')


def own_layout(M, H, F):
    """Deterministic allocator. SB: weights + x top-down under the identity, scratch upward from 0x4008.
    PSUM: x^T bank 0, gate/up tiles one bank each, down tiles reuse the gate banks, final reuses an up bank."""
    check_shape(M, H, F)
    KT, FT, HT = H // 128, F // 128, H // 128
    x = IDENT - 4 * H
    wu = x - KT * 4 * F
    wd = wu - FT * 4 * H
    wg = wd - KT * 4 * F
    s = SCRATCH0 + 8
    lay = {'x': x, 'wg': wg, 'wu': wu, 'wd': wd, 'bias': SCRATCH0}
    for name, size in (('xT', KT * M), ('gc', FT * M), ('sig', FT * M), ('silu', FT * M), ('uc', FT * M),
                       ('act', FT * M), ('oT', HT * M), ('out', H)):
        lay[name] = s
        s += 4 * size
    if s > wg:
        raise ValueError('SB overflow')
    banks = [PSUM + BANK * i for i in range(NBANKS)]
    # x^T lives in bank 0; the gate/up tiles take banks 1.. and wrap onto bank 0 (free: the first gate LDWEIGHTS
    # waits for the ACT copy of x^T, and PE runs in order). At the down phase every bank has been drained (its
    # LDWEIGHTS waits for the last DVE op), so down tiles take banks 1.. and the final tile the next free bank.
    ring = banks[1:] + banks[:1]
    lay['p_xT'] = banks[0]
    lay['p_gate'] = ring[:FT]
    lay['p_up'] = ring[FT:2 * FT]
    lay['p_down'] = ring[:HT]
    lay['p_out'] = ring[HT]
    return lay


# ------------------------------------------------------------------------------------------------ program
def build(M, H, F, L, lay=None):
    """-> dict of engine streams + the SP dma json for out = dense_mlp(x) with swiglu_limit L."""
    lay = lay or own_layout(M, H, F)
    KT, FT, HT = H // 128, F // 128, H // 128
    pe, act, dve, pool = bytearray(PROLOGUE), bytearray(PROLOGUE), bytearray(PROLOGUE), bytearray(PROLOGUE)
    sp = bytearray(PROLOGUE) + dma_trigger('qSPSpillReload0')
    act += slot(35)
    pe_n = act_n = dve_n = 0                         # semaphore counts after each producer step

    def pe_group(pairs, wait_first, rows, cols, n, dst, dn, mm_mode, transpose, signal=True):
        """One accumulation group: list of (lw_src_end, mm_src) per k-tile, 2 fp32 passes each (LW fp32_mode 1, 2).
        Transposes (moving data = identity, MM fp32_mode 2) start/end per pass pair; projections accumulate over all
        k-tiles (start, mid.., end). Only a signalling group's last MATMUL increments the PE semaphore."""
        nonlocal pe, pe_n
        steps = [(lw, a, p) for lw, a in pairs for p in (1, 2)]
        for i, (lw, a, p) in enumerate(steps):
            pe += ldweights(lw, cols, rows, cols, p, wait=wait_first if i == 0 else None)
            if transpose:
                acc = 1 if p == 1 else 2
            else:
                acc = 1 if i == 0 else (2 if i == len(steps) - 1 else 0)
            last = signal and i == len(steps) - 1
            pe += matmul(a, n, rows, cols, mm_mode, acc, dst, dn, upd=SEM_PE if last else None)
        pe_n += 1 if signal else 0

    # identity + x^T (transposes of the x k-tiles into one PSUM bank)
    pe += slot(160, wait=(SEM_IDENT, 16))
    for kt in range(KT):
        pe_group([(lay['x'] + 512 * kt + 0x1FC, IDENT)], (SEM_DMA0, 16) if kt == 0 else None,
                 M, 128, M, lay['p_xT'] + 4 * M * kt, M, 2, True, signal=kt == KT - 1)
    act += activate(lay['p_xT'], lay['xT'], KT * M, ACT_COPY, wait=(SEM_PE, pe_n), upd=SEM_ACT)
    act_n += 1
    xT_ready = act_n

    # gate^T and up^T tiles: accumulate over k-tiles
    def proj(w, banks, first_wait):
        groups = []
        for ft in range(FT):
            pairs = [(w + kt * 4 * F + ft * 512 + 0x1FC, lay['xT'] + 4 * M * kt) for kt in range(KT)]
            pe_group(pairs, first_wait if ft == 0 else None, 128, 128, M, banks[ft], M, 3, False)
            groups.append(pe_n)
        return groups

    pe += slot(160, wait=(SEM_DMA0 + 1, 16))
    g_done = proj(lay['wg'], lay['p_gate'], (SEM_ACT, xT_ready))
    u_done = proj(lay['wu'], lay['p_up'], (SEM_DMA0 + 2, 16))

    # DVE: bias memset, gate clamp, sigmoid (ACT), silu, up clamp, product
    dve += memset(lay['bias'])
    for ft in range(FT):
        dve += tensor_scalar(lay['p_gate'][ft], lay['gc'] + 4 * M * ft, M, ALU_MAX, NEG_FLT_MAX, ALU_MIN, L,
                             wait=(SEM_PE, g_done[ft]), upd=SEM_DVE if ft == FT - 1 else None)
    dve_n += 1
    act += activate(lay['gc'], lay['sig'], FT * M, ACT_SIGMOID, wait=(SEM_DVE, dve_n), upd=SEM_ACT,
                    bias_ptr=lay['bias'])
    act_n += 1
    dve += tensor_tensor(lay['gc'], lay['sig'], lay['silu'], FT * M, ALU_MUL, wait=(SEM_ACT, act_n))
    for ft in range(FT):
        dve += tensor_scalar(lay['p_up'][ft], lay['uc'] + 4 * M * ft, M, ALU_MAX, -L, ALU_MIN, L,
                             wait=(SEM_PE, u_done[ft]), upd=SEM_DVE if ft == FT - 1 else None)
    dve_n += 1
    dve += tensor_tensor(lay['silu'], lay['uc'], lay['act'], FT * M, ALU_MUL, wait=(SEM_DVE, dve_n), upd=SEM_DVE)
    dve_n += 1

    # out^T tiles: accumulate over f-tiles; ACT copies each to SB
    pe += slot(160, wait=(SEM_DMA0 + 3, 16))
    for ht in range(HT):
        pairs = [(lay['wd'] + kt * 4 * H + ht * 512 + 0x1FC, lay['act'] + 4 * M * kt) for kt in range(FT)]
        pe_group(pairs, (SEM_DVE, dve_n) if ht == 0 else None, 128, 128, M, lay['p_down'][ht], M, 3, False)
    d_done = pe_n
    oT_ready = []
    for ht in range(HT):
        act += activate(lay['p_down'][ht], lay['oT'] + 4 * M * ht, M, ACT_COPY, wait=(SEM_PE, d_done - HT + 1 + ht),
                        upd=SEM_ACT)
        act_n += 1
        oT_ready.append(act_n)

    # out = (out^T)^T per h-tile into the final bank; ACT copies [M, H] to SB; DMA to HBM
    for ht in range(HT):
        pe_group([(lay['oT'] + 4 * M * ht + 4 * M - 4, IDENT)], (SEM_ACT, oT_ready[ht]), 128, M, 128,
                 lay['p_out'] + 512 * ht, 128, 2, True, signal=ht == HT - 1)
    act += activate(lay['p_out'], lay['out'], H, ACT_COPY, nch=M, wait=(SEM_PE, pe_n), upd=SEM_ACT)
    act_n += 1

    rowb = 4 * H
    pool += dma(SEM_DMA0, hbm(0), (rowb, 1, M, 1), sbuf(lay['x']), (PART_STRIDE, 1, M, 1), rowb)
    for i, (name, rows, width) in enumerate((('wg', H, F), ('wu', H, F), ('wd', F, H))):
        rb = 4 * width
        pool += dma(SEM_DMA0 + 1 + i, hbm(1 + i), (128 * rb, rb, rows // 128, 128), sbuf(lay[name]),
                    (rb, PART_STRIDE, rows // 128, 128), rb)
    out_sem = SEM_DMA0 + 4
    pool += dma(out_sem, sbuf(lay['out']), (PART_STRIDE, 1, M, 1), hbm(4), (rowb, 1, M, 1), rowb,
                wait=(SEM_ACT, act_n))
    pool += slot(164, wait=(out_sem, 16))[:32] + bytes(32)
    sp_dma = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}],
        "id": 0, "queue": "qSPSpillReload0", "semaphore": SEM_IDENT}
    return {'PE0.bin': bytes(pe), 'Activation0.bin': bytes(act), 'DVE0.bin': bytes(dve),
            'Pool0.bin': bytes(pool), 'SP0.bin': bytes(sp)}, sp_dma


# ------------------------------------------------------------------------------------------------ container
REF = TOOLS / 'ref_tables'
SIGMOID_SET = REF / 'sigmoid'                     # engine LUT data (sigmoid_and_others + act_info), frozen


def emit(outdir, M, H, F, L, name='glm_dense', lay=None):
    """Write the NEFF for the dense MLP; returns its path. Own container assembly (def/neff/kelf json, tar, header).

    M = 1 is emitted as M = 2 (the PE cannot do num_active_rows = 1): the exposed input0 is [2, H] and the caller
    pads the second row with zeros; output row 1 is then exactly 0 and row 0 is the M = 1 result."""
    import numpy as np
    import io
    if M == 1:
        M = 2
    out = Path(outdir)
    shutil.rmtree(out, ignore_errors=True)
    sg = out / 'sg00'
    sg.mkdir(parents=True)
    streams, sp_dma = build(M, H, F, L, lay)
    for fn, data in streams.items():
        (sg / fn).write_bytes(data)
    for f in ('act_info.json', 'sigmoid_and_others.json', 'sigmoid_and_others_bkt.bin', 'sigmoid_and_others_ctrl.bin'):
        shutil.copy(SIGMOID_SET / f, sg / f)
    for f in ('default_opcode_table.bin', 'default_control_table.bin', 'default_datapath_table.bin'):
        shutil.copy(REF / f, sg / f)
    eng = lambda fn, **kw: json.dumps({"dma": [], "engine_id": 0, "instr": fn, "name": fn.replace('.bin', '.json'), **kw})
    (sg / 'PE0.json').write_text(eng('PE0.bin'))
    (sg / 'Pool0.json').write_text(eng('Pool0.bin'))
    (sg / 'DVE0.json').write_text(eng('DVE0.bin', dve_tables=[{"control_table": "default_control_table.bin",
                                                                 "datapath_table": "default_datapath_table.bin",
                                                                 "opcode_table": "default_opcode_table.bin"}]))
    (sg / 'Activation0.json').write_text(json.dumps({
        "act_info": "act_info.json", "act_semaphore": 12, "activation_function_sets": ["sigmoid_and_others"],
        "dma": [], "engine_id": 0, "instr": "Activation0.bin", "name": "Activation0.json"}))
    (sg / 'SP0.json').write_text(json.dumps({"dma": [sp_dma], "engine_id": 0, "instr": "SP0.bin", "name": "SP0.json"}))
    buf = io.BytesIO()
    np.save(buf, np.eye(128, dtype=np.float32).reshape(128, 128, 1, 1))
    (sg / 'identity_0_sg0000.npy').write_bytes(buf.getvalue())
    shapes = [[M, H], [H, F], [H, F], [F, H]]
    var = {"SB": {"type": "state-buffer", "var_id": 0}}
    for i, s in enumerate(shapes):
        var[f"input{i}"] = {"ops": [], "size": 4 * s[0] * s[1], "type": "input", "var_id": 1 + i}
    var["output0"] = {"ops": [], "size": 4 * M * H, "type": "output", "var_id": 5}
    var["identity_0_sg0000"] = {"alignment": 65536, "fabric_path": "main", "file_name": "identity_0_sg0000.npy",
                                "ops": [], "size": 65536, "type": "file", "var_id": 6}
    var["DGETable0"] = {"list": [1, 2, 3, 4, 5], "type": "dge-table", "var_id": 7}
    queue = lambda owner, sems, dyn: dict(
        ({"dynamic_dma": {"SB_scratch_partition_offset": 0, "SB_scratch_partition_size": 16384}} if dyn else {}),
        fabric_path="main", num_queues=16, owner=owner, semaphore_set=sems, type="dynamic" if dyn else "data")
    d = {"#rank_world_size": 0, "act": "Activation0.json", "act_asm_dbg": [], "act_dbg": [],
         "act_instr": "Activation0.bin", "cc_streams": {"num_streams": 0}, "debug_info": {}, "dma_dbg": [],
         "dma_queue": {"qPoolDynamic": queue("pool", list(range(8, 24)), True),
                       "qSPSpillReload0": queue("sp", list(range(24, 40)), False)},
         "dve": "DVE0.json", "dve_asm_dbg": [], "dve_dbg": [], "dve_instr": "DVE0.bin",
         "fp8_conversion_config": {"emax_fp8_e4m3": 7, "emax_fp8_e5m2": 14, "fp8_range_extension": True,
                                   "fp8_sis": False, "fp8_sns": False, "ocp_sat": True},
         "name": "definition", "neff_features": [], "pe": "PE0.json", "pe_asm_dbg": [], "pe_dbg": [],
         "pe_instr": "PE0.bin", "pool": "Pool0.json", "pool_asm_dbg": [], "pool_dbg": [], "pool_instr": "Pool0.bin",
         "runtime_event_count": 12, "runtime_semaphore_count": 3, "sp": "SP0.json", "sp_asm_dbg": [], "sp_dbg": [],
         "sp_instr": "SP0.bin", "var": var, "version": "0.6"}
    (sg / 'def.json').write_text(json.dumps(d, indent=1))
    nin = len(shapes)
    nodes = [{"op": "null", "name": f"input{i}", "inputs": [], "output_names": [f"input{i}"], "is_param": "0"}
             for i in range(nin)]
    nodes.append({"op": "tvm_op", "name": "sg_coreV10",
                  "attrs": {"func_name": "__kelf", "flatten_data": "0", "num_inputs": str(nin),
                            "kelf": "kelf-0.json", "num_outputs": "1"},
                  "inputs": [[i, 0, 0] for i in range(nin)], "output_names": ["output0"]})
    nj = {"nodes": nodes, "arg_nodes": list(range(nin)), "heads": [[nin, 0, 0]],
          "attrs": {"shape": ["list_shape", shapes + [[M, H]]], "dltype": ["list_str", ["float32"] * (nin + 1)],
                    "storage_id": ["list_int", list(range(nin + 1))]},
          "node_row_ptr": list(range(nin + 2)),
          "metadata": {"signatures": {"default": {
              "inputs": {f"input{i}": {"id": i, "dtype": "float32", "shape": s} for i, s in enumerate(shapes)},
              "outputs": {}}}}}
    (out / 'neff.json').write_text(json.dumps(nj))
    (out / 'kelf-0.json').write_text(json.dumps({"graphs": [{"definition": "sg00/def.json", "name": "sg00"}],
                                                  "version": "0.5", "target": "sunda", "revision": ""}))
    (out / 'metrics.json').write_text('[]')
    (out / 'info.json').write_text(json.dumps({"tool_version": "behemoth-glm-synth-0.1", "kelp_version": "Dynamic",
                                                "name": f"{name}.neff", "num_tpb": 1, "num_tpb_requested": 1,
                                                "num_tpb_per_node": [1] + [0] * 63}))
    subprocess.run([sys.executable, str(TOOLS / 'neff_emit.py'), str(out), str(out / f'{name}.neff'),
                    '--name', f'{name}.neff'], check=True, capture_output=True)
    return out / f'{name}.neff'


# ------------------------------------------------------------------------------------------------ oracle check
def oracle_layout(sg, M, H, F):
    """Read ONLY the address choices (SB buffers, PSUM banks) of a compiler oracle; build() makes every byte."""
    KT, FT, HT = H // 128, F // 128, H // 128
    pool = (sg / 'Pool0.bin').read_bytes()
    dve = (sg / 'DVE0.bin').read_bytes()
    actb = (sg / 'Activation0.bin').read_bytes()
    pe = (sg / 'PE0.bin').read_bytes()
    u32 = lambda b, o: struct.unpack_from('<I', b, o)[0]
    lay = {'x': u32(pool, 128 + 40), 'wg': u32(pool, 192 + 40), 'wu': u32(pool, 256 + 40), 'wd': u32(pool, 320 + 40),
           'out': u32(pool, 384 + 16), 'bias': u32(dve, 128 + 44)}
    acts = [actb[o:o + 64] for o in range(192, len(actb), 64)]
    lay['p_xT'], lay['xT'] = u32(acts[0], 16), u32(acts[0], 48)
    lay['gc'], lay['sig'] = u32(acts[1], 16), u32(acts[1], 48)
    lay['p_down'] = [u32(a, 16) for a in acts[2:2 + HT]]
    lay['oT'] = u32(acts[2], 48)
    lay['p_out'] = u32(acts[-1], 16)
    dv = [dve[o:o + 64] for o in range(192, len(dve), 64)]
    lay['p_gate'] = [u32(dv[i], 16) for i in range(FT)]
    lay['silu'] = u32(dv[FT], 48)
    lay['p_up'] = [u32(dv[FT + 1 + i], 16) for i in range(FT)]
    lay['uc'] = u32(dv[FT + 1], 48)
    lay['act'] = u32(dv[-1], 48)
    return lay


def check_oracles(root):
    """Byte-diff build() against every dense oracle dir root/dense_MxHxF/x/sg00 (L = 10)."""
    ok = True
    for d in sorted(Path(root).glob('dense_*x*x*')):
        M, H, F = map(int, d.name.split('_')[1].split('x'))
        sg = d / 'x' / 'sg00'
        streams, _ = build(M, H, F, 10.0, oracle_layout(sg, M, H, F))
        for fn, data in streams.items():
            want = (sg / fn).read_bytes()
            same = data == want
            ok &= same
            diff = '' if same else ' first diff @%d (len %d vs %d)' % (
                next((i for i in range(min(len(data), len(want))) if data[i] != want[i]), min(len(data), len(want))),
                len(data), len(want))
            print(f'{d.name:22s} {fn:16s} {"BYTE-EXACT" if same else "DIFF"}{diff}')
    return ok


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        sys.exit(0 if check_oracles(sys.argv[2]) else 1)
    M, H, F = map(int, sys.argv[2].split('x'))
    print(emit(sys.argv[1], M, H, F, float(sys.argv[3]) if len(sys.argv) > 3 else 10.0))
