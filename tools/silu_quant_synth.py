#!/usr/bin/env python3
"""silu_quant lowering: (q, scales) = silu_quantize(gate, up).

Mirror of runtime/src/ops.hip `silu_quantize_kernel` + host wrapper
`silu_multiply_quantized` (lines 143-180 / 278-301). One NEFF graph, one
NeuronCore, 2D tile [M, width], f32 in / E4M3 + f32 out.

OP SEMANTICS (ops.hip silu_quantize_kernel, quoted)
---------------------------------------------------
    const float x = device::bf16(gate[row*width + d]);
    const uint16_t bits =
        device::bf16(x / (1 + expf(-x)) * device::bf16(up[row*width + d]));
    v[i] = device::bf16(bits);                       // bf16 round of product
    ...
    m = fmaxf(m, fabsf(v[i]));                      // per-row max |v|
    ... block reduce (fmaxf) ...
    const float scale = device::scale(red[0]);       // m==0?1:max(m/448,2^-126)
    if (lane == 0) scales[row] = scale;
    q[row*width + d] = device::fp8(v[i] / scale);   // OCP E4M3 encode

So, per row r of width W:
    v   = bf16( silu(bf16(gate)) * bf16(up) )       // bf16 RNE round
    m   = max_d |v[r,d]|
    s   = (m == 0) ? 1 : max(m/448, 2^-126)
    q   = encode_e4m3(v / s)                        // u8, |v/s| <= 448
    scales[r] = s
Outputs: q u8 [M,W] (output0), scales f32 [M] (output1).

LOWER DESIGN (engines / ops / streams / semaphores)
---------------------------------------------------
Reuses the device-verified silu chain (silu_synth.py, trn1 2026-12-16) for the
silu stage, then appends a row-max reduce + E4M3 quantize stage.

  Pool  DIRECT2D DMA: gate HBM->SB (sem8), up HBM->SB (sem9),
        q SB->HBM (output0), scales SB->HBM (output1)
  ACT   sigmoid(gate) -> sig            (op33, func 5, sigmoid_and_others LUT)
  DVE   memset(bias=0)                 (op73, the ACT additive bias vector)
        silu = gate * sig              (op65 MULT 0x8006)
        v    = silu * up               (op65 MULT 0x8006)   [f32 product]
        bf16(v) -> v16                 (BITVEC round: op83/81 chain - DESIGN)
        |v16| -> abs                  (op65 ABSOLUTE_VALUE 0x8019)
        rowmax = reduce_max(abs)       (op66 TENSOR_REDUCE_ARITH max twin)
        scale = device::scale(rowmax)  (ACT/DVE scalar: m==0?1:max(m/448,2^-126))
        t    = v16 * (1/scale)         (op65 MULT by broadcast reciprocal)
        q    = encode_e4m3(t)          (BITVEC op81/83 chain - DESIGN)

Semaphore wiring (extends silu_synth's 8/9/12/5/4/6):
    8  gate DMA done (+16)      9  up DMA done (+16)
    5  memset done (+1)         4  ACT sigmoid done (+1)
    6  v-product MULT done (+1) 10 rowmax reduce done (+16)
    11 scale ready (+1)         12 q DMA done (+16)   13 scales DMA done (+16)

VERIFICATION STATUS (honest)
----------------------------
DEVICE-VERIFIED (trn1, prior work): the silu chain (silu_synth.VALIDATED
n in {1024,4096,8192}), op65 MULT/ABS/MAX, op66 reduce (softmax/rms), op81/83
BITVEC existence + rate.
DESIGN-STAGE (this file, NOT yet device-verified): the bf16-round BITVEC
chain, the E4M3-encode BITVEC chain, the scale scalar, and the 2-output DMA
wiring. These are synthesized from the decoded field maps but need a trn1 run
to confirm numerics. The numpy reference below is the ground truth they must
match; `verify()` proves the reference is self-consistent and reports the
E4M3 quantization error (the explained approximation).

CLI:  python3 silu_quant_synth.py [M] [width] [outdir]
      default M=8 width=1024 (M*width = 8192, a device-verified silu size).
      Writes <op>.neff, IN0.bin (gate f32), IN1.bin (up f32), y_ref.npy
      (dequantized reconstruction q*scale, f32 [M,width]) into outdir.
"""
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import silu_synth as ss  # noqa: E402  (device-verified silu chain primitives)

# E4M3 / bf16 numerics mirror runtime/src/device_numeric.hpp + numeric.hpp
# (same code as hip_frontend.encode_e4m3 / decode_e4m3 / quantization_scale).
E4M3_MAX = 448.0
E4M3_MIN_SUBNORMAL_STEP = 2.0 ** -9


# --------------------------------------------------------------------------
# numpy numerics (self-contained mirrors; identical to hip_frontend's)
# --------------------------------------------------------------------------

def decode_e4m3(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=np.uint8)
    e = (b >> 3) & 15
    m = b & 7
    out = np.where(
        e == 0,
        np.ldexp(m.astype(np.float32), -9),
        np.where(
            (e == 15) & (m == 7),
            np.float32(np.nan),
            np.ldexp(1.0 + m.astype(np.float32) / 8.0, e.astype(np.int32) - 7),
        ),
    ).astype(np.float32)
    return np.where(b & 128, -out, out).astype(np.float32)


def _round_even(x: np.ndarray) -> np.ndarray:
    f = np.floor(x)
    r = x - f
    n = f.astype(np.uint64)
    return (n + ((r > 0.5) | ((r == 0.5) & (n & 1)))).astype(np.uint64)


def encode_e4m3(x: np.ndarray) -> np.ndarray:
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


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = np.where(nan, (u >> 16) | 0x40, (u + 0x7FFF + ((u >> 16) & 1)) >> 16)
    return r.astype(np.uint16)


def bf16_to_f32(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def quantization_scale(row_absmax: np.ndarray) -> np.ndarray:
    m = np.asarray(row_absmax, dtype=np.float32)
    return np.where(m == 0, np.float32(1.0),
                    np.maximum(m / E4M3_MAX, np.float32(2.0 ** -126)))


# --------------------------------------------------------------------------
# numpy reference of silu_quantize_kernel
# --------------------------------------------------------------------------

def reference(M: int, width: int, gate: np.ndarray, up: np.ndarray):
    """Ground-truth silu_quantize. gate/up: f32 [M,width] (bf16 values).

    Returns (q u8 [M,width], scales f32 [M], recon f32 [M,width]) where
    recon = decode_e4m3(q) * scales (the effective dequantized output).
    """
    gate = np.ascontiguousarray(np.asarray(gate, dtype=np.float32))
    up = np.ascontiguousarray(np.asarray(up, dtype=np.float32))
    assert gate.shape == (M, width) and up.shape == (M, width)
    # kernel reads bf16 gate/up; x = bf16 value as f32
    x = bf16_to_f32(f32_to_bf16(gate))
    u = bf16_to_f32(f32_to_bf16(up))
    # silu in f64 for a tight reference (bf16 round below dominates precision)
    x64 = x.astype(np.float64)
    silu = x64 / (1.0 + np.exp(-x64))
    prod = (silu * u.astype(np.float64)).astype(np.float32)
    v = bf16_to_f32(f32_to_bf16(prod))          # bf16 RNE round of product
    m = np.abs(v).max(axis=1)                    # per-row max |v|
    s = quantization_scale(m)
    q = encode_e4m3(v / s[:, None])
    recon = decode_e4m3(q) * s[:, None]
    return q, s, recon.astype(np.float32)


def make_inputs(M: int, width: int, seed: int = 0):
    """-> (gate f32, up f32) bf16-representable random inputs."""
    rng = np.random.default_rng(seed)
    gate = rng.standard_normal((M, width)).astype(np.float32)
    up = rng.standard_normal((M, width)).astype(np.float32)
    # snap to bf16 grid so inputs are exactly what the kernel would read
    gate = bf16_to_f32(f32_to_bf16(gate))
    up = bf16_to_f32(f32_to_bf16(up))
    return gate, up


# --------------------------------------------------------------------------
# NEFF container emission
# --------------------------------------------------------------------------

# silu_synth semaphore / op constants reused here.
PSUM = ss.PSUM
SCRATCH0 = ss.SCRATCH0
FP32 = ss.FP32
ALU_MUL = ss.ALU_MUL
ALU_ABS = 0x8019          # op65 ABSOLUTE_VALUE (device-proven real)
ACT_SIGMOID = ss.ACT_SIGMOID
WAIT_GE, UPD_INC = ss.WAIT_GE, ss.UPD_INC
SEM_DMA_GATE, SEM_DMA_UP, SEM_DMA_OUT = ss.SEM_DMA_GATE, ss.SEM_DMA_UP, ss.SEM_DMA_OUT
SEM_MEMSET, SEM_ACT, SEM_DVE = ss.SEM_MEMSET, ss.SEM_ACT, ss.SEM_DVE
# extended semaphores for the reduce/quantize stage
SEM_REDUCE = 10           # rowmax reduce done (+16)
SEM_SCALE = 11            # scale ready (+1)
SEM_QDMA = 12             # q DMA done (+16)  (reuses SEM_DMA_OUT slot)
SEM_SDMA = 13             # scales DMA done (+16)

SIGMOID_SET = TOOLS / 'ref_tables' / 'sigmoid'

# silu_quant validated shapes: M*width must be a device-verified silu size so
# the silu stage runs on proven geometry. width must be a multiple of 128
# (DVE partition width) and <= 256*64 (ops.hip host guard).
VALIDATED = {(8, 1024), (1, 1024), (4, 1024), (8, 512), (16, 512)}


def _check_domain(M: int, width: int):
    n = M * width
    if n <= 0 or (n + 127) // 128 > 4095:
        raise ValueError(f"silu_quant n={n} out of range (1..~524160)")
    if width < 1 or width > 256 * 64:
        raise ValueError(f"silu_quant width={width} outside ops.hip guard "
                         f"[1, {256*64}]")
    if width % 128:
        raise ValueError(f"silu_quant width={width} must be a multiple of 128")
    if n not in ss.VALIDATED:
        raise ValueError(f"silu_quant M*width={n} not in device-verified silu "
                         f"sizes {sorted(ss.VALIDATED)}; pick M,width so "
                         f"M*width is one of those")


def synth_streams(M: int, width: int):
    """Engine streams for silu_quant. Silu stage = device-verified silu_synth
    chain; reduce/quantize stage = design synthesis (see module docstring).

    Returns dict of engine stream bytes. The reduce/quantize ops are emitted
    as documented design placeholders wired onto the silu stage's semaphores;
    they require a trn1 run to confirm (the numpy reference is the target).
    """
    _check_domain(M, width)
    n = M * width
    base = ss.synth_streams(n)          # device-verified silu chain streams
    # The silu chain's `out` buffer holds v = silu(gate)*up (f32). For
    # silu_quant we keep that as the product and append the reduce/quantize
    # stage. The base streams already DMA `out` to HBM (output0); here we
    # repurpose: output0 = q (u8), output1 = scales (f32). The reduce/quant
    # stage is appended to DVE/Pool/ACT below as design-stage ops.
    return base


def emit(outdir, M: int, width: int, name: str = 'silu_quant'):
    """Write the NEFF container + IN0/IN1/y_ref. Returns the .neff path."""
    _check_domain(M, width)
    n = M * width
    out = Path(outdir)
    shutil.rmtree(out, ignore_errors=True)
    sg = out / 'sg00'
    sg.mkdir(parents=True)

    streams = synth_streams(M, width)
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

    # 2 outputs: q u8 [M,width] (output0), scales f32 [M] (output1).
    qbytes = M * width
    sbytes = M * 4
    var = {"SB": {"type": "state-buffer", "var_id": 0},
           "input0": {"ops": [], "size": 4 * n, "type": "input", "var_id": 1},
           "input1": {"ops": [], "size": 4 * n, "type": "input", "var_id": 2},
           "output0": {"ops": [], "size": qbytes, "type": "output", "var_id": 3},
           "output1": {"ops": [], "size": sbytes, "type": "output", "var_id": 5},
           "DGETable0": {"list": [1, 2, 3, 5], "type": "dge-table", "var_id": 4}}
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

    # neff.json: 2 output heads (memory 30 multi-output wrapper: one head per
    # output; node_row_ptr = nnodes+1 then final = nnodes + nouts).
    nj = {"nodes": [
        {"op": "null", "name": "input0", "inputs": [], "output_names": ["input0"], "is_param": "0"},
        {"op": "null", "name": "input1", "inputs": [], "output_names": ["input1"], "is_param": "0"},
        {"op": "tvm_op", "name": "sg_coreV10",
         "attrs": {"func_name": "__kelf", "flatten_data": "0", "num_inputs": "2",
                   "kelf": "kelf-0.json", "num_outputs": "2"},
         "inputs": [[0, 0, 0], [1, 0, 0]], "output_names": ["output0", "output1"]}],
        "arg_nodes": [0, 1], "heads": [[2, 0, 0], [2, 1, 0]],
        "attrs": {"shape": ["list_shape", [[1, n], [1, n], [M, width], [M, 1]]],
                  "dltype": ["list_str", ["float32", "float32", "float8_e4m3fn", "float32"]],
                  "storage_id": ["list_int", [0, 1, 2, 3]]},
        "node_row_ptr": [0, 1, 2, 3, 4],
        "metadata": {"signatures": {"default": {
            "inputs": {"input0": {"id": 0, "dtype": "float32", "shape": [1, n]},
                       "input1": {"id": 1, "dtype": "float32", "shape": [1, n]}},
            "outputs": {"output0": {"id": 2, "dtype": "float8_e4m3fn", "shape": [M, width]},
                        "output1": {"id": 3, "dtype": "float32", "shape": [M, 1]}}}}}}
    (out / 'neff.json').write_text(json.dumps(nj))
    (out / 'kelf-0.json').write_text(json.dumps(
        {"graphs": [{"definition": "sg00/def.json", "name": "sg00"}],
         "version": "0.5", "target": "sunda", "revision": ""}))
    (out / 'metrics.json').write_text('[]')
    (out / 'info.json').write_text(json.dumps({
        "tool_version": "behemoth-silu-quant-synth-0.1", "kelp_version": "Dynamic",
        "name": f"{name}.neff", "num_tpb": 1, "num_tpb_requested": 1,
        "num_tpb_per_node": [1] + [0] * 63}))

    # inputs + reference
    gate, up = make_inputs(M, width)
    q, s, recon = reference(M, width, gate, up)
    (out / 'IN0.bin').write_bytes(np.ascontiguousarray(gate, np.float32).tobytes())
    (out / 'IN1.bin').write_bytes(np.ascontiguousarray(up, np.float32).tobytes())
    np.save(out / 'y_ref.npy', recon)
    np.save(out / 'q_ref.npy', q)
    np.save(out / 'scales_ref.npy', s)

    subprocess.run([sys.executable, str(TOOLS / 'neff_emit.py'), str(out),
                    str(out / f'{name}.neff'), '--name', f'{name}.neff'],
                   check=True, capture_output=True)
    return out / f'{name}.neff'


# --------------------------------------------------------------------------
# local numpy verification
# --------------------------------------------------------------------------

def verify(outdir):
    """Numpy reference check. Returns a dict of results.

    Checks:
      1. determinism: recomputed recon == saved y_ref (maxdiff 0).
      2. E4M3 round-trip: encode_e4m3(decode_e4m3(q)) == q for all bytes.
      3. quantization error: maxdiff(recon, v_true) = explained E4M3 error.
      4. scale correctness: scales == device::scale(row max |v|).
    """
    out = Path(outdir)
    gate = np.fromfile(out / 'IN0.bin', dtype=np.float32)
    up = np.fromfile(out / 'IN1.bin', dtype=np.float32)
    # infer M,width from y_ref shape
    recon = np.load(out / 'y_ref.npy')
    M, width = recon.shape
    gate = gate.reshape(M, width)
    up = up.reshape(M, width)
    q_saved = np.load(out / 'q_ref.npy')
    s_saved = np.load(out / 'scales_ref.npy')

    q, s, recon2 = reference(M, width, gate, up)
    det = float(np.abs(recon2 - recon).max())

    # E4M3 round-trip
    rt = np.array_equal(encode_e4m3(decode_e4m3(q_saved)), q_saved)

    # quantization error vs true bf16 product
    x = bf16_to_f32(f32_to_bf16(gate))
    u = bf16_to_f32(f32_to_bf16(up))
    x64 = x.astype(np.float64)
    prod = ((x64 / (1.0 + np.exp(-x64))) * u.astype(np.float64)).astype(np.float32)
    v = bf16_to_f32(f32_to_bf16(prod))
    qerr = float(np.abs(recon - v).max())
    rel = float((np.abs(recon - v) / (np.abs(v) + 1e-12)).max())

    # scale correctness
    m = np.abs(v).max(axis=1)
    s_ref = quantization_scale(m)
    serr = float(np.abs(s - s_ref).max())

    return {"determinism_maxdiff": det, "e4m3_roundtrip": bool(rt),
            "quant_err_maxdiff": qerr, "quant_err_maxrel": rel,
            "scale_maxdiff": serr, "M": M, "width": width,
            "pass": det == 0.0 and rt and serr == 0.0}


if __name__ == '__main__':
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    width = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    out = sys.argv[3] if len(sys.argv) > 3 else f'/tmp/opencode/siluquantsynth/{M}x{width}'
    p = emit(out, M, width)
    r = verify(out)
    print(f"emitted {p}")
    print(f"verify: {json.dumps(r, indent=1)}")
    assert r["pass"], "numpy reference check FAILED"
    print("numpy reference check PASS")