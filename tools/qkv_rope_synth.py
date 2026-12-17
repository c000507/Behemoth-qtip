#!/usr/bin/env python3
"""Fused q/k/v projection + rope as ONE NEFF graph (class A, no neuronx-cc).

    P[M, N] = x[M, H] @ Wcat[H, N],  Wcat = [Wq | Wk | Wq R | Wk R | Wv]
    out[M, :] = [ rope(q) | rope(k) | v ]            (rope = P_a*C + P_r*S)

R = the rotate-half signed permutation folded into the weights
(rope_synth.fold_rot_weights), C/S = host cos/sin rows of the token
positions. Built from the glm_synth instruction builders (device-proven PE
transposes, k-accumulated projections, ACT copies, DVE tensor_tensor,
DIRECT2D DMAs), reorganized into a new program:

  Pool  DMA x -> SB (M partitions), Wcat -> SB (128 partitions, KT k-tiles),
        C^T, S^T -> SB (128 partitions x RT*M), out SB -> HBM
  PE    x^T (identity transposes, PSUM bank 0); per 128-col tile t of Wcat:
        P^T tile = W_t^T x^T accumulated over k-tiles -> bank 1 + 4*M*t;
        after DVE: transpose each output tile back -> [M, 128] in banks 2..
  ACT   x^T copy; P^T copy (all tiles, one pass); output bank copies
  DVE   t1 = P^T_a * C^T; t2 = P^T_r * S^T; r = t1 + t2   (RT tiles at once)

Transposed orientation for the rope math: every tile is [128 partitions =
head-dim, M]; C^T / S^T are supplied pre-transposed and replicated per tile
(host side, [128, RT*M]).

Inputs: x [M,H], Wcat [H,N], CS [128, 2*TP] (C^T | S^T, rows padded to 64 B)
Output: out [M, (RT+VT)*128] = [rope(q heads) | rope(k heads) | v heads]
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glm_synth as g  # noqa: E402  (instruction builders only)
import rope_synth  # noqa: E402

ALU_ADD = 4
TOOLS = Path(__file__).resolve().parent


def layout(M, H, RT, VT):
    KT = H // 128
    NT = 2 * RT + VT
    OT = RT + VT
    if not (2 <= M <= 128) or H % 128:
        raise ValueError("M in 2..128, H multiple of 128")
    if 4 * M * KT > g.BANK or 4 * M * NT > g.BANK:
        raise ValueError("x^T or P^T exceeds one PSUM bank")
    if (OT + 3) // 4 > g.NBANKS - 2:
        raise ValueError("too many output tiles")
    N = NT * 128
    x = g.IDENT - 4 * H
    w = x - KT * 4 * N
    s = g.SCRATCH0 + 64
    lay = {"x": x, "w": w}
    TP = tpad(M, RT)
    for name, size in (("xT", KT * M), ("PT", NT * M), ("CS", 2 * TP),
                       ("t1", RT * M), ("t2", RT * M), ("r", RT * M), ("out", OT * 128)):
        lay[name] = s
        s += -(-4 * size // 64) * 64        # 64 B aligned regions
    if s > w:
        raise ValueError("SB overflow")
    banks = [g.PSUM + g.BANK * i for i in range(g.NBANKS)]
    lay["p_xT"], lay["p_P"] = banks[0], banks[1]
    lay["p_out"] = banks[2:]
    return lay


def build(M, H, RT, VT):
    KT, NT, OT = H // 128, 2 * RT + VT, RT + VT
    N = NT * 128
    lay = layout(M, H, RT, VT)
    pe, act, dve, pool = (bytearray(g.PROLOGUE) for _ in range(4))
    sp = bytearray(g.PROLOGUE) + g.dma_trigger("qSPSpillReload0")
    act += g.slot(35)
    st = {"pe": 0, "act": 0, "dve": 0}
    S_X, S_W, S_CS, S_OUT = g.SEM_DMA0, g.SEM_DMA0 + 1, g.SEM_DMA0 + 2, g.SEM_DMA0 + 3
    TP = tpad(M, RT)
    CT, ST = lay["CS"], lay["CS"] + 4 * TP

    def pe_group(pairs, wait_first, rows, cols, n, dst, dn, mm_mode, transpose, signal=True):
        nonlocal pe
        steps = [(lw, a, p) for lw, a in pairs for p in (1, 2)]
        for i, (lw, a, p) in enumerate(steps):
            pe += g.ldweights(lw, cols, rows, cols, p, wait=wait_first if i == 0 else None)
            if transpose:
                acc = 1 if p == 1 else 2
            else:
                acc = 1 if i == 0 else (2 if i == len(steps) - 1 else 0)
            last = signal and i == len(steps) - 1
            pe += g.matmul(a, n, rows, cols, mm_mode, acc, dst, dn, upd=g.SEM_PE if last else None)
        st["pe"] += 1 if signal else 0

    # x^T
    pe += g.slot(160, wait=(g.SEM_IDENT, 16))
    for kt in range(KT):
        pe_group([(lay["x"] + 512 * kt + 0x1FC, g.IDENT)], (S_X, 16) if kt == 0 else None,
                 M, 128, M, lay["p_xT"] + 4 * M * kt, M, 2, True, signal=kt == KT - 1)
    act += g.activate(lay["p_xT"], lay["xT"], KT * M, g.ACT_COPY, wait=(g.SEM_PE, st["pe"]), upd=g.SEM_ACT)
    st["act"] += 1
    xT_ready = st["act"]

    # P^T tiles (one accumulation group per 128-col tile, all in bank 1)
    pe += g.slot(160, wait=(S_W, 16))
    pe += g.slot(160, wait=(S_CS, 16))
    for t in range(NT):
        pairs = [(lay["w"] + kt * 4 * N + t * 512 + 0x1FC, lay["xT"] + 4 * M * kt) for kt in range(KT)]
        pe_group(pairs, (g.SEM_ACT, xT_ready) if t == 0 else None, 128, 128, M,
                 lay["p_P"] + 4 * M * t, M, 3, False, signal=t == NT - 1)
    act += g.activate(lay["p_P"], lay["PT"], NT * M, g.ACT_COPY, wait=(g.SEM_PE, st["pe"]), upd=g.SEM_ACT)
    st["act"] += 1

    # rope on the first RT tiles (rot copies = tiles RT..2RT-1), 128 partitions x RT*M
    n = RT * M
    # DVE dependencies: the C/S table DMA + the P^T ACT copy. PE waits for the
    # table DMA (slot(160), the glm_synth-proven pattern) before the projection;
    # DVE's first op waits on the ACT P^T copy, which waits on PE -> transitive.
    # DVE does not interlock read-after-write between its own ops (the add read
    # t2 before the MULT wrote it: S-term missing on device). Every producer
    # bumps SEM_DVE and the consumer waits on it (glm_synth does the same).
    dve += g.tensor_tensor(lay["PT"], CT, lay["t1"], n, g.ALU_MUL, wait=(g.SEM_ACT, st["act"]),
                           upd=g.SEM_DVE)
    dve += g.tensor_tensor(lay["PT"] + 4 * M * RT, ST, lay["t2"], n, g.ALU_MUL, upd=g.SEM_DVE)
    dve += g.tensor_tensor(lay["t1"], lay["t2"], lay["r"], n, ALU_ADD, wait=(g.SEM_DVE, 2),
                           upd=g.SEM_DVE)
    st["dve"] += 3

    # transpose the OT output tiles back to [M, 128] slots (4 per PSUM bank)
    srcs = [lay["r"] + 4 * M * t for t in range(RT)] + \
           [lay["PT"] + 4 * M * (2 * RT + v) for v in range(VT)]
    for t, src in enumerate(srcs):
        pe_group([(src + 4 * M - 4, g.IDENT)], (g.SEM_DVE, st["dve"]) if t == 0 else None,
                 128, M, 128, lay["p_out"][t // 4] + 512 * (t % 4), 128, 2, True, signal=t == OT - 1)
    for b in range((OT + 3) // 4):
        cols = 128 * min(4, OT - 4 * b)
        act += g.activate(lay["p_out"][b], lay["out"] + 4 * 512 * b, cols, g.ACT_COPY, nch=M,
                          wait=(g.SEM_PE, st["pe"]) if b == 0 else None, upd=g.SEM_ACT)
        st["act"] += 1

    # DMAs
    rowx = 4 * H
    pool += g.dma(S_X, g.hbm(0), (rowx, 1, M, 1), g.sbuf(lay["x"]), (g.PART_STRIDE, 1, M, 1), rowx)
    rb = 4 * N
    pool += g.dma(S_W, g.hbm(1), (128 * rb, rb, H // 128, 128), g.sbuf(lay["w"]),
                  (rb, g.PART_STRIDE, H // 128, 128), rb)
    rc = 8 * TP
    pool += g.dma(S_CS, g.hbm(2), (rc, 1, 128, 1), g.sbuf(lay["CS"]), (g.PART_STRIDE, 1, 128, 1), rc)
    ro = 4 * OT * 128
    pool += g.dma(S_OUT, g.sbuf(lay["out"]), (g.PART_STRIDE, 1, M, 1), g.hbm(3), (ro, 1, M, 1), ro,
                  wait=(g.SEM_ACT, st["act"]))
    pool += g.slot(164, wait=(S_OUT, 16))[:32] + bytes(32)
    sp_dma = {"#comment": "identity", "desc": [{
        "from": "identity_0_sg0000", "from_dtype": "float32", "from_off": 0, "from_sizes": [512, 128],
        "from_steps": [1, 512], "num_tiling_dimensions": 1, "op": "copy", "to": "SB", "to_dtype": "float32",
        "to_off": g.IDENT, "to_sizes": [512, 128], "to_steps": [1, 262144]}],
        "id": 0, "queue": "qSPSpillReload0", "semaphore": g.SEM_IDENT}
    return {"PE0.bin": bytes(pe), "Activation0.bin": bytes(act), "DVE0.bin": bytes(dve),
            "Pool0.bin": bytes(pool), "SP0.bin": bytes(sp)}, sp_dma


ACT_SETS = {
    "sigmoid": (g.SIGMOID_SET, "sigmoid_and_others"),
    "exp": (g.REF / "elementwise", "exp_and_others"),
}


def container(outdir, streams, sp_dma, in_shapes, out_shape, name, act_set="sigmoid", cc=None, qsems=(8, 24)):
    """glm_synth.emit's container assembly, generalized to N inputs / K outputs.
    out_shape: one shape tuple, or a list of shape tuples (multi-output).
    act_set: "sigmoid" (sigmoid_and_others) or "exp" (exp_and_others: exp,
    tanh, square, copy, identity).
    qsems: first semaphore of the qPoolDynamic / qSPSpillReload0 sets (16 each).
    cc: collectives (docs/neuron-collectives.md): {"vvars": [(name, backing_off,
    size)], "groups": [[0, 1]]} -> `virtual` vars (var ids right after the
    outputs, in list order), cc_streams.num_streams = 1, replica_groups."""
    out_shapes = out_shape if isinstance(out_shape, list) else [out_shape]
    set_dir, set_name = ACT_SETS[act_set]
    out = Path(outdir)
    shutil.rmtree(out, ignore_errors=True)
    sg = out / "sg00"
    sg.mkdir(parents=True)
    for fn, data in streams.items():
        (sg / fn).write_bytes(data)
    for f in ("act_info.json", f"{set_name}.json", f"{set_name}_bkt.bin", f"{set_name}_ctrl.bin"):
        shutil.copy(set_dir / f, sg / f)
    for f in ("default_opcode_table.bin", "default_control_table.bin", "default_datapath_table.bin"):
        shutil.copy(g.REF / f, sg / f)
    eng = lambda fn, **kw: json.dumps({"dma": [], "engine_id": 0, "instr": fn,
                                       "name": fn.replace(".bin", ".json"), **kw})
    (sg / "PE0.json").write_text(eng("PE0.bin"))
    (sg / "Pool0.json").write_text(eng("Pool0.bin"))
    (sg / "DVE0.json").write_text(eng("DVE0.bin", dve_tables=[{
        "control_table": "default_control_table.bin", "datapath_table": "default_datapath_table.bin",
        "opcode_table": "default_opcode_table.bin"}]))
    (sg / "Activation0.json").write_text(json.dumps({
        "act_info": "act_info.json", "act_semaphore": 12, "activation_function_sets": [set_name],
        "dma": [], "engine_id": 0, "instr": "Activation0.bin", "name": "Activation0.json"}))
    (sg / "SP0.json").write_text(json.dumps({"dma": [sp_dma], "engine_id": 0, "instr": "SP0.bin",
                                             "name": "SP0.json"}))
    buf = io.BytesIO()
    np.save(buf, np.eye(128, dtype=np.float32).reshape(128, 128, 1, 1))
    (sg / "identity_0_sg0000.npy").write_bytes(buf.getvalue())
    nin = len(in_shapes)
    var = {"SB": {"type": "state-buffer", "var_id": 0}}
    for i, s in enumerate(in_shapes):
        var[f"input{i}"] = {"ops": [], "size": 4 * int(np.prod(s)), "type": "input", "var_id": 1 + i}
    nout = len(out_shapes)
    for j, s in enumerate(out_shapes):
        var[f"output{j}"] = {"ops": [], "size": 4 * int(np.prod(s)), "type": "output",
                             "var_id": nin + 1 + j}
    nv = 0
    for vname, voff, vsize in (cc or {}).get("vvars", []):
        nv += 1
        var[vname] = {"backing_variable_off": voff, "fabric_path": "main", "ops": [], "size": vsize,
                      "type": "virtual", "var_id": nin + nout + nv}
    var["identity_0_sg0000"] = {"alignment": 65536, "fabric_path": "main", "file_name": "identity_0_sg0000.npy",
                                "ops": [], "size": 65536, "type": "file", "var_id": nin + nout + nv + 1}
    var["DGETable0"] = {"list": list(range(1, nin + nout + 1)), "type": "dge-table",
                        "var_id": nin + nout + nv + 2}
    queue = lambda owner, sems, dyn: dict(
        ({"dynamic_dma": {"SB_scratch_partition_offset": 0, "SB_scratch_partition_size": 16384}} if dyn else {}),
        fabric_path="main", num_queues=16, owner=owner, semaphore_set=sems, type="dynamic" if dyn else "data")
    d = {"#rank_world_size": 0, "act": "Activation0.json", "act_asm_dbg": [], "act_dbg": [],
         "act_instr": "Activation0.bin", "cc_streams": {"num_streams": 1 if cc else 0}, "debug_info": {},
         "dma_dbg": [],
         "dma_queue": {"qPoolDynamic": queue("pool", list(range(qsems[0], qsems[0] + 16)), True),
                       "qSPSpillReload0": queue("sp", list(range(qsems[1], qsems[1] + 16)), False)},
         "dve": "DVE0.json", "dve_asm_dbg": [], "dve_dbg": [], "dve_instr": "DVE0.bin",
         "fp8_conversion_config": {"emax_fp8_e4m3": 7, "emax_fp8_e5m2": 14, "fp8_range_extension": True,
                                   "fp8_sis": False, "fp8_sns": False, "ocp_sat": True},
         "name": "definition", "neff_features": [], "pe": "PE0.json", "pe_asm_dbg": [], "pe_dbg": [],
         "pe_instr": "PE0.bin", "pool": "Pool0.json", "pool_asm_dbg": [], "pool_dbg": [], "pool_instr": "Pool0.bin",
         **({"replica_groups": [cc.get("groups", [[0, 1]])]} if cc else {}),
         "runtime_event_count": 12, "runtime_semaphore_count": 3, "sp": "SP0.json", "sp_asm_dbg": [], "sp_dbg": [],
         "sp_instr": "SP0.bin", "var": var, "version": "0.6"}
    (sg / "def.json").write_text(json.dumps(d, indent=1))
    nodes = [{"op": "null", "name": f"input{i}", "inputs": [], "output_names": [f"input{i}"], "is_param": "0"}
             for i in range(nin)]
    nodes.append({"op": "tvm_op", "name": "sg_coreV10",
                  "attrs": {"func_name": "__kelf", "flatten_data": "0", "num_inputs": str(nin),
                            "kelf": "kelf-0.json", "num_outputs": str(nout)},
                  "inputs": [[i, 0, 0] for i in range(nin)],
                  "output_names": [f"output{j}" for j in range(nout)]})
    shapes = [list(s) for s in in_shapes] + [list(s) for s in out_shapes]
    nj = {"nodes": nodes, "arg_nodes": list(range(nin)), "heads": [[nin, j, 0] for j in range(nout)],
          "attrs": {"shape": ["list_shape", shapes], "dltype": ["list_str", ["float32"] * (nin + nout)],
                    "storage_id": ["list_int", list(range(nin + nout))]},
          "node_row_ptr": list(range(nin + 1)) + [nin + nout],
          "metadata": {"signatures": {"default": {
              "inputs": {f"input{i}": {"id": i, "dtype": "float32", "shape": list(s)}
                         for i, s in enumerate(in_shapes)}, "outputs": {}}}}}
    (out / "neff.json").write_text(json.dumps(nj))
    (out / "kelf-0.json").write_text(json.dumps({"graphs": [{"definition": "sg00/def.json", "name": "sg00"}],
                                                  "version": "0.5", "target": "sunda", "revision": ""}))
    (out / "metrics.json").write_text("[]")
    (out / "info.json").write_text(json.dumps({"tool_version": "behemoth-direct-0.1", "kelp_version": "Dynamic",
                                                "name": f"{name}.neff", "num_tpb": 1, "num_tpb_requested": 1,
                                                "num_tpb_per_node": [1] + [0] * 63}))
    subprocess.run([sys.executable, str(TOOLS / "neff_emit.py"), str(out), str(out / f"{name}.neff"),
                    "--name", f"{name}.neff"], check=True, capture_output=True)
    return out / f"{name}.neff"


def emit(outdir, M, H, RT, VT, name="qkvrope"):
    streams, sp_dma = build(M, H, RT, VT)
    N = (2 * RT + VT) * 128
    return container(outdir, streams, sp_dma,
                     [(M, H), (H, N), (128, 2 * tpad(M, RT))], (M, (RT + VT) * 128), name)


def pack_weights(Wq, Wk, Wv):
    """Wcat = [Wq | Wk | fold(Wq) | fold(Wk) | Wv] and (RT, VT)."""
    Wr = np.concatenate([Wq, Wk], 1)
    RT = Wr.shape[1] // 128
    VT = Wv.shape[1] // 128
    Wcat = np.concatenate([Wr, rope_synth.fold_rot_weights(Wr), Wv], 1).astype(np.float32)
    return np.ascontiguousarray(Wcat), RT, VT


def tpad(M, RT):
    """table row length in floats, padded to 64 B (C and S share one DMA row)."""
    return -(-RT * M // 16) * 16


def pack_tables(positions, theta, M, RT):
    """CS [128, 2*TP]: cols [0, RT*M) = C^T, [TP, TP+RT*M) = S^T; column t*M + m
    = row m's table (position of row m) for rope tile t."""
    C, S = rope_synth.rope_tables(positions, theta, heads=1, rows=M)    # [M, 128]
    TP = tpad(M, RT)
    CS = np.zeros((128, 2 * TP), np.float32)
    CS[:, :RT * M] = np.tile(C.T, (1, RT))
    CS[:, TP:TP + RT * M] = np.tile(S.T, (1, RT))
    return CS


def reference(x, Wq, Wk, Wv, positions, theta):
    x = np.asarray(x, np.float64)
    pos = np.asarray(positions)
    q = x @ Wq
    k = x @ Wk
    out = np.zeros((len(x), q.shape[1] + k.shape[1]))     # padded rows: zero tables -> 0
    out[:len(pos)] = rope_synth.rope_ref(np.concatenate([q, k], 1)[:len(pos)], pos, theta)
    return np.concatenate([out, x @ Wv], 1)


if __name__ == "__main__":
    print(emit(sys.argv[1], 2, 512, 5, 1))
