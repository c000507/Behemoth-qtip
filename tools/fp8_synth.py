#!/usr/bin/env python3
"""fp8 E4M3 x fp8 E4M3 matmul NEFF synthesis (class A, no cc/jax).

y[M,N] = x[M,K] @ w[K,N], x and w native fp8 E4M3 (1 byte/elem), y f32.

Built by patching the device-proven fp32 synthesis (mm_synth.synth /
synth_pool) for the native-fp8 geometry decoded in docs/fp8-staging-probe.md:

  * LW/MM companion half: in_dtype 10 -> 14 (FP8_EXP4), b1 -> 0 (the fp8
    matmul runs a single accumulation stream, no dual-ring PSUM), ring -> 0.
  * Pool DMA descs: row-size fields = N * elem_size (fp8 -> N, fp32 -> 4N),
    end marker @62/@63 = in/out dtype = 0x0e0e. desc0 stages x (row = K),
    desc1 stages w (row = N), desc2 drains y and STAYS f32 (4N, 0x0a0a).
  * identity: fp8 eye shipped as a <V2 npy (the nrt loader whitelist accepts
    <f4/<V2 and rejects <u8/<V1); the byte stream reads as the fp8 eye under
    the MM's 1-byte/elem in_dtype=14 pattern.
  * def.json input sizes in bytes (M*K, K*N), output0 = M*N*4; neff.json
    dltype = [float8_e4m3fn, float8_e4m3fn, float32].

DEVICE STATUS (2026-12-16): this patched-fp32 emitter runs but returns
zeros/NaN. tools/fp8_pe_probe.py found the working native-fp8 encoding:
ONE pass per k-tile (byte 33 = 0; the fp32 two-pass structure kept here
doubles the product), accumulate flags start|end = 3 for a single tile
(1 / 0 / 2 across k-tiles), LW src_end = tile start + 127 bytes with num =
128 elements, and the MOVING operand must be fp8 too (fp32 moving data with
fp8 weights returns 0). Probe: K=N=128, M=4, bit-exact vs the decoded-E4M3
f64 reference. This file has not been rewritten to that encoding yet.

The numpy reference decodes the fp8 inputs with hip_frontend.decode_e4m3 and
matmuls in f32, so maxdiff isolates device fp8 numerics from quantization.
"""
import io
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mm_synth as ms  # noqa: E402

E4M3_ONE = 0x38  # OCP E4M3 byte for 1.0

# Pool0.bin descriptor offsets (3 x 64B op212 after the 128B prologue).
_D0, _D1, _D2 = 128, 192, 256


def _u16(buf, off, val):
    struct.pack_into("<H", buf, off, val & 0xFFFF)


# ----------------------------- stream patches -------------------------------

def patch_pe0(pe: bytes) -> bytes:
    """in_dtype=14, b1=0, ring=0 on every LW/MM companion half."""
    pe = bytearray(pe)
    n = len(pe) // 32
    for i in range(n):
        if pe[i * 32] in (1, 2):  # LW / MM main unit; companion = next 32B
            c = (i + 1) * 32
            if c + 32 <= len(pe):
                pe[c] = 14        # in_dtype = FP8_EXP4
                pe[c + 1] = 0     # b1 = 0 (single accumulation stream)
                pe[c + 11] = 0    # ring select disabled
    return bytes(pe)


def patch_pool(pool: bytes, M, K, N) -> bytes:
    """1B/elem DMA row sizes + fp8 end markers on the x/w descs; y stays f32."""
    pool = bytearray(pool)
    # desc0: x in. row size 4K -> K (fields @24/@36/@60).
    for rel in (24, 36, 60):
        _u16(pool, _D0 + rel, K)
    _u16(pool, _D0 + 62, 0x0E0E)
    # desc1: w in. row size 4N -> N (kcls>=1 fields @28/@36/@48/@60).
    for rel in (28, 36, 48, 60):
        _u16(pool, _D1 + rel, N)
    _u16(pool, _D1 + 62, 0x0E0E)
    # desc2: y out. f32 drain unchanged (4N row, 0x0a0a).
    return bytes(pool)


# ------------------------------- identity -----------------------------------

IDENTITY_BYTES = 65536  # match the fp32 identity var the desc geometry fits


def fp8_identity_npy() -> bytes:
    """eye(128) as fp8 E4M3, shipped as <V2 (loader whitelist).

    The 16384-byte fp8 eye leads a 65536-byte <V2 var (32768 x 2B, zero
    padded). The var must be the same 65536 B the fp32 identity desc
    geometry reads (rows=256, to_off=0x30000-rows=tof); a smaller var trips
    TDRV mem_ref_to_addr "invalid offset". The MM reads the leading 16384 B
    as the eye under in_dtype=14 (1 byte/elem).
    """
    eye = (np.eye(128, dtype=np.float32) * E4M3_ONE).astype(np.uint8)
    eye_bytes = eye.tobytes()                       # 16384 bytes
    padded = eye_bytes + b"\x00" * (IDENTITY_BYTES - len(eye_bytes))
    a = np.frombuffer(padded, dtype=np.dtype("V2")).reshape(256, 128, 1, 1)
    buf = io.BytesIO()
    np.save(buf, a)
    return buf.getvalue()


def identity_desc_fp8(M, K, N):
    """SP0.json identity-refill desc retyped for fp8 (geometry as fp32)."""
    d = ms.identity_desc(M, K, N)
    desc = dict(d["desc"][0])
    desc["from_dtype"] = "float8_e4m3fn"
    desc["to_dtype"] = "float8_e4m3fn"
    d = dict(d)
    d["desc"] = [desc]
    return d


# ------------------------------ container ----------------------------------

def _json(o):
    return json.dumps(o)


def emit_fp8_matmul(outdir, M, K, N, name="matmul_fp8"):
    """Emit a native-fp8 matmul NEFF for (M,K,N). Returns the .neff path."""
    import act_synth as _as
    out = Path(outdir)
    shutil.rmtree(out, ignore_errors=True)
    sg = out / "sg00"
    sg.mkdir(parents=True, exist_ok=True)

    pe = patch_pe0(ms.synth(M, K, N))
    pool = patch_pool(ms.synth_pool(M, K, N), M, K, N)
    (sg / "PE0.bin").write_bytes(pe)
    (sg / "Pool0.bin").write_bytes(pool)
    (sg / "Activation0.bin").write_bytes(_as.synth_act(M, K, N))
    (sg / "DVE0.bin").write_bytes(bytes.fromhex(ms.UNIVERSAL_DVE_HEX))
    (sg / "SP0.bin").write_bytes(bytes.fromhex(ms.UNIVERSAL_SP_HEX))
    for j in ("act_info.json", "exp_and_others.json", "exp_and_others_bkt.bin",
              "exp_and_others_ctrl.bin", "default_opcode_table.bin",
              "default_control_table.bin", "default_datapath_table.bin"):
        srcp = Path(__file__).parent / "ref_tables" / j
        if srcp.exists():
            shutil.copy(srcp, sg / j)

    (sg / "PE0.json").write_text(_json(
        {"dma": [], "engine_id": 0, "instr": "PE0.bin", "name": "PE0.json"}))
    (sg / "Pool0.json").write_text(_json(
        {"dma": [], "engine_id": 0, "instr": "Pool0.bin", "name": "Pool0.json"}))
    (sg / "DVE0.json").write_text(_json(
        {"dma": [], "engine_id": 0, "instr": "DVE0.bin", "name": "DVE0.json"}))
    (sg / "Activation0.json").write_text(_json(
        {"act_info": "act_info.json", "act_semaphore": 12,
         "activation_function_sets": ["exp_and_others"], "dma": [], "engine_id": 0,
         "instr": "Activation0.bin", "name": "Activation0.json"}))
    (sg / "SP0.json").write_text(_json(
        {"dma": [identity_desc_fp8(M, K, N)], "engine_id": 0,
         "instr": "SP0.bin", "name": "SP0.json"}))

    ivn, ifn, isz, ivid = ("identity_0_sg0000", "identity_0_sg0000.npy",
                           IDENTITY_BYTES, 4)
    A, B, Y = M * K * 1, K * N * 1, M * N * 4
    sets = ms.QUEUE_SETS
    d = {
        "#rank_world_size": 0,
        "act": "Activation0.json", "act_asm_dbg": [], "act_dbg": [],
        "act_instr": "Activation0.bin",
        "cc_streams": {"num_streams": 0}, "debug_info": {}, "dma_dbg": [],
        "dma_queue": {q: ({"dynamic_dma": {"SB_scratch_partition_offset": 0,
                                           "SB_scratch_partition_size": 16384},
                           "fabric_path": "main", "num_queues": 16, "owner": "pool",
                           "semaphore_set": s, "type": "dynamic"}
                         if q == "qPoolDynamic" else
                         {"fabric_path": "main", "num_queues": 16,
                          "owner": q.startswith("qSP") and "sp" or "pool",
                          "semaphore_set": s, "type": "data"})
                      for q, s in sets.items()},
        "dve": "DVE0.json", "dve_asm_dbg": [], "dve_dbg": [], "dve_instr": "DVE0.bin",
        "fp8_conversion_config": {"emax_fp8_e4m3": 7, "emax_fp8_e5m2": 14,
                                  "fp8_range_extension": True, "fp8_sis": False,
                                  "fp8_sns": False, "ocp_sat": True},
        "name": "definition", "neff_features": [],
        "pe": "PE0.json", "pe_asm_dbg": [], "pe_dbg": [], "pe_instr": "PE0.bin",
        "pool": "Pool0.json", "pool_asm_dbg": [], "pool_dbg": [], "pool_instr": "Pool0.bin",
        "runtime_event_count": 12, "runtime_semaphore_count": 3,
        "sp": "SP0.json",
        "sp_asm_dbg": [], "sp_dbg": [], "sp_instr": "SP0.bin",
        "var": {"SB": {"type": "state-buffer", "var_id": 0},
                "input0": {"ops": [], "size": A, "type": "input", "var_id": 1},
                "input1": {"ops": [], "size": B, "type": "input", "var_id": 2},
                "output0": {"ops": [], "size": Y, "type": "output", "var_id": 3},
                ivn: {"alignment": 65536, "fabric_path": "main", "file_name": ifn,
                      "ops": [], "size": isz, "type": "file", "var_id": ivid},
                "DGETable0": {"list": [1, 2, 3], "type": "dge-table", "var_id": 5}},
        "version": "0.6",
    }
    (sg / "def.json").write_text(json.dumps(d, indent=1))
    (sg / ifn).write_bytes(fp8_identity_npy())

    (out / "info.json").write_text(_json({
        "tool_version": "behemoth-reverse-0.1", "kelp_version": "Dynamic",
        "name": f"{name}.neff", "num_tpb": 1, "num_tpb_requested": 1,
        "num_tpb_per_node": [1] + [0] * 63}))
    nj = {
        "nodes": [
            {"op": "null", "name": "input0", "inputs": [], "output_names": ["input0"], "is_param": "0"},
            {"op": "null", "name": "input1", "inputs": [], "output_names": ["input1"], "is_param": "0"},
            {"op": "tvm_op", "name": "sg_coreV10",
             "attrs": {"func_name": "__kelf", "flatten_data": "0", "num_inputs": "2",
                       "kelf": "kelf-0.json", "num_outputs": "1"},
             "inputs": [[0, 0, 0], [1, 0, 0]], "output_names": ["output0"]}],
        "arg_nodes": [0, 1], "heads": [[2, 0, 0]],
        "attrs": {"shape": ["list_shape", [[M, K], [K, N], [M, N]]],
                  "dltype": ["list_str", ["float8_e4m3fn", "float8_e4m3fn", "float32"]],
                  "storage_id": ["list_int", [0, 1, 2]]},
        "node_row_ptr": [0, 1, 2, 3],
        "metadata": {"signatures": {"default": {
            "inputs": {"input0": {"id": 0, "dtype": "float8_e4m3fn", "shape": [M, K]},
                       "input1": {"id": 1, "dtype": "float8_e4m3fn", "shape": [K, N]}},
            "outputs": {}}}},
    }
    (out / "neff.json").write_text(_json(nj))
    (out / "kelf-0.json").write_text(_json(
        {"graphs": [{"definition": "sg00/def.json", "name": "sg00"}],
         "version": "0.5", "target": "sunda", "revision": ""}))
    (out / "metrics.json").write_text("[]")
    subprocess.run([sys.executable, str(Path(__file__).parent / "neff_emit.py"),
                    str(out), str(out / f"{name}.neff"), "--name", f"{name}.neff"],
                   check=True, capture_output=True)
    return out / f"{name}.neff"


# ------------------------------- reference ----------------------------------

def make_fp8_inputs(M, K, N, seed=0):
    """Random f32 x/w quantized to fp8 E4M3 + the f32 decode reference."""
    from hip_frontend import decode_e4m3, encode_e4m3
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (M, K)).astype(np.float32)
    w = rng.normal(0, 1, (K, N)).astype(np.float32)
    xq = encode_e4m3(x)
    wq = encode_e4m3(w)
    y_ref = decode_e4m3(xq) @ decode_e4m3(wq)   # f32 reference
    return xq.astype(np.uint8), wq.astype(np.uint8), y_ref


if __name__ == "__main__":
    M, K, N = 64, 384, 128
    out = emit_fp8_matmul(Path(f"/tmp/opencode/fp8synth/{M}_{K}_{N}"), M, K, N)
    print("emitted", out)