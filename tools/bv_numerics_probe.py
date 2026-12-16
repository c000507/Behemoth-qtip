#!/usr/bin/env python3
"""bv_numerics_probe.py - DVE BITVEC shift/bitwise numerics probe.

Emits standalone 1-input / 1-output NEFF containers that exercise the DVE
TS-BITVEC ops (op83 SHR/SHL/AND + the op8 scalar carrier) and compares the
device output against numpy references.  Settles, on device:

  Q1  SHR signedness.  Arithmetic (ashr, sign-filling) vs logical (lshr,
      zero-filling).  The compiler oracle `a>>4` is bit-exact vs jnp
      .right_shift (int32 default = ashr), but the task hint "cast to uint32
      before >>" reads as lshr.  A single SHR op over an input that contains
      negatives discriminates: ashr(-5,1) = -3, lshr(-5,1) = 0x7FFFFFFF.
  Q3  Chain race.  Adjacent DVE ops writing then reading the SAME dst buffer
      race: [shr x->Y][shl Y->Y] yields y = 2x (shl reads the pre-shr value).
      Ping-pong dst buffers are the fix.  The probe emits the shared-dst race
      form by default and models the correct sequential result in numpy.

Documentation-only (NOT device-probed here; see bitvec_numerics.md):
  Q2  op81 TT-BITVEC and/or/xor ALU codes (0x800A/B/C); 0x8006 = MUL belongs
      to the arith twin op65, not op81.  op81 needs two staged tensor
      operands, which the 1-input container does not provide.
  Q4  int32 = 4 B/elem; P (pass count = n/128) does not change the per-element
      result (P = per-channel overhead, not a coverage gate - memory 35).

Container shape = the device-validated 1-input shr oracle (bvw_shr):
  x staged HBM->SB by pool desc0 (sem 8, +16); DVE op83 chain; y drained
  SB->HBM by pool desc1 (sem 12, +16, waits the DVE completion sem 6).
  ACT = prologue-only passthrough (activation_function_sets = [], exactly the
  dequant128 oracle shape, which loads + runs).  Pool copies use the silu
  flat-1D op212 geometry (device-proven for HBM<->SB); the DVE op83 fields
  follow the shr-oracle law (head rel16 = -4P, rel26 = P; carrier rel26 = P).

SB addresses (shr-oracle convention): x @ 0, y @ 4n, tmp @ 8n.

Usage:
  bv_numerics_probe.py [--mode shr|shl|and|chain] [--n N] [--rounds R]
                       [--shift S] [--mask M] [--outdir DIR] [--pingpong]
                       [--selftest] [--compare DEVDIR]

  --selftest        numpy-only: reference math + emitted-stream structure.
  --compare DEVDIR   read DEVDIR/out0 (neff_io2 / neurond output) as int32
                    and diff against every reference for the mode.
"""
import argparse
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
FP32 = 0x0A
WAIT_GE, UPD_INC = 5, 19
SEM_X, SEM_Y, SEM_DVE = 8, 12, 6          # x-DMA, y-DMA, DVE-completion sems
UPD_LAST = (SEM_DVE << 8) | UPD_INC       # byte6 = mode 19, byte7 = sem 6
TS_MODE = {"shr": 3, "and": 10, "shl": 16}
N_DEFAULT = 4096
SEED = 0
PROLOGUE_LEN = 128                        # slot(177) + slot(204), 64 B each


def _u16(buf, off, val):
    struct.pack_into("<H", buf, off, val & 0xFFFF)


def _put(b, off, fmt, *v):
    struct.pack_into("<" + fmt, b, off, *v)


def slot(op=None, wait=None, upd=None):
    """64 B instruction slot (32 B head + 32 B zero tail)."""
    b = bytearray(64)
    if op is not None:
        b[0], b[1] = op, 16
        if wait is not None:
            sem, val = wait
            b[4], b[5] = WAIT_GE, sem
            _put(b, 8, "I", val)
        if upd is not None:
            b[6], b[7] = UPD_INC, upd
    return bytes(b)


def hbm(table_index, offset=0):
    return (0x20 << 56) | (table_index << 32) | offset


def sbuf(addr):
    return (0x10 << 56) | addr


def dma(sem, src, dst, nbytes, wait=None):
    """PSEUDO_DMA_DIRECT2D flat-1D copy (silu geometry); completion += 16."""
    b = bytearray(64)
    b[0], b[1] = 212, 16
    if wait is not None:
        wsem, wval = wait
        b[4], b[5] = WAIT_GE, wsem
        _put(b, 8, "I", wval)
    b[13], b[14] = sem, 16
    _put(b, 16, "Q", src)
    _put(b, 24, "IIHHH", nbytes, 1, 1, 1, nbytes)
    _put(b, 40, "Q", dst)
    _put(b, 48, "IIHHH", nbytes, 1, 1, 1, nbytes)
    b[62], b[63] = FP32, FP32
    return bytes(b)


def ts_op(op, src, imm, dst, P, wait=None, upd=0):
    """64 B op83 (TENSOR_SCALAR_BITVEC) + op8 (scalar carrier) pair.

    Field law from the validated shr oracle (bv_pscale.patch_dve_P):
      op83 head  rel16 = -4P, rel26 = P
      op8 carrier rel26 = P
    op83 head: wait u16@4 = (sem<<8)|mode, upd u16@6, GE u32@8, src0 u16@12.
    op8 carrier: marker 0x0808@0, 128@2, MODE u16@4, IMM u16@8, dst u16@16.
    """
    s = bytearray(32)
    s[0], s[1] = 83, 16
    if wait is not None:
        wsem, wval = wait
        _u16(s, 4, (wsem << 8) | WAIT_GE)
        _put(s, 8, "I", wval)
    _u16(s, 6, upd)
    _u16(s, 12, src)
    _u16(s, 14, 0)
    _u16(s, 16, (-4 * P) & 0xFFFF)        # rel16 = -4P (shr-oracle law)
    _u16(s, 18, 2)
    _u16(s, 20, 1); _u16(s, 22, 1); _u16(s, 24, 1)
    _u16(s, 26, P)                        # rel26 = P
    _u16(s, 28, 1); _u16(s, 30, 1)
    c = bytearray(32)
    _u16(c, 0, 0x0808)
    _u16(c, 2, 128)
    _u16(c, 4, TS_MODE[op])
    _u16(c, 6, 0)
    _u16(c, 8, imm)
    _u16(c, 16, dst)
    _u16(c, 20, 1); _u16(c, 22, 1); _u16(c, 24, 1)
    _u16(c, 26, P)                        # carrier rel26 = P
    _u16(c, 28, 1); _u16(c, 30, 1)
    return bytes(s) + bytes(c)


def build_chain(mode, n, rounds, shift, mask, pingpong):
    """-> (list of op dicts, final dst addr).

    shr/shl/and: one op, x -> y.
    chain: `rounds` x [shr shift][shl shift].  Default = shared-dst race form
    (both write y).  --pingpong: shr x->tmp, shl tmp->y (final still at y).
    """
    P = max(1, n // 128)
    ax, ay, atmp = 0, 4 * n, 8 * n
    chain = []
    if mode in ("shr", "shl", "and"):
        imm = mask if mode == "and" else shift
        chain.append({"op": mode, "src": ax, "imm": imm, "dst": ay})
        return chain, ay
    # chain mode
    for _ in range(rounds):
        if pingpong:
            chain.append({"op": "shr", "src": ax, "imm": shift, "dst": atmp})
            chain.append({"op": "shl", "src": atmp, "imm": shift, "dst": ay})
        else:
            chain.append({"op": "shr", "src": ax, "imm": shift, "dst": ay})
            chain.append({"op": "shl", "src": ay, "imm": shift, "dst": ay})
    return chain, ay


def synth_streams(mode, n, rounds=2, shift=1, mask=0xF, pingpong=False):
    """-> dict of engine stream bytes for the probe container."""
    P = max(1, n // 128)
    chain, final = build_chain(mode, n, rounds, shift, mask, pingpong)
    rowb = 4 * n

    # DVE: prologue + op83 chain; last op carries the (19, 6) completion upd.
    dve = bytearray(slot(177) + slot(204))
    for i, st in enumerate(chain):
        wait = (SEM_X, 16) if i == 0 else (SEM_X, 16)
        upd = UPD_LAST if i == len(chain) - 1 else 0
        dve += ts_op(st["op"], st["src"], st["imm"], st["dst"], P,
                     wait=wait, upd=upd)

    # Pool: stage x (sem 8), drain y (sem 12, waits DVE sem 6), op164 tail.
    pool = bytearray(slot(177) + slot(204))
    pool += dma(SEM_X, hbm(0), sbuf(0), rowb)
    pool += dma(SEM_Y, sbuf(4 * n), hbm(1), rowb, wait=(SEM_DVE, 1))
    pool += slot(164, wait=(SEM_Y, 16))[:32] + bytes(32)

    # ACT: prologue only (no activation), dequant128 shape.
    act = bytearray(slot(177) + slot(204))
    pe = bytearray(slot(177) + slot(204))
    sp = bytearray(slot(177) + slot(204))
    return {"PE0.bin": bytes(pe), "SP0.bin": bytes(sp), "DVE0.bin": bytes(dve),
            "Activation0.bin": bytes(act), "Pool0.bin": bytes(pool),
            "_chain": chain, "_final": final, "_P": P}

def emit(outdir, mode, n=N_DEFAULT, rounds=2, shift=1, mask=0xF,
         pingpong=False, name=None):
    """Write the NEFF container; returns its path.  1-input / 1-output."""
    out = Path(outdir)
    name = name or f"bv_{mode}_{n}"
    shutil.rmtree(out, ignore_errors=True)
    sg = out / "sg00"
    sg.mkdir(parents=True)
    streams = synth_streams(mode, n, rounds, shift, mask, pingpong)
    for fn in ("PE0.bin", "SP0.bin", "DVE0.bin", "Activation0.bin", "Pool0.bin"):
        (sg / fn).write_bytes(streams[fn])
    for f in ("act_info.json", "default_opcode_table.bin",
              "default_control_table.bin", "default_datapath_table.bin"):
        shutil.copy(TOOLS / "ref_tables" / f, sg / f)
    eng = lambda fn: json.dumps({"dma": [], "engine_id": 0, "instr": fn,
                                 "name": fn.replace(".bin", ".json")})
    (sg / "PE0.json").write_text(eng("PE0.bin"))
    (sg / "SP0.json").write_text(eng("SP0.bin"))
    (sg / "Pool0.json").write_text(eng("Pool0.bin"))
    (sg / "DVE0.json").write_text(json.dumps({
        "dma": [], "engine_id": 0, "instr": "DVE0.bin", "name": "DVE0.json",
        "dve_tables": [{"control_table": "default_control_table.bin",
                        "datapath_table": "default_datapath_table.bin",
                        "opcode_table": "default_opcode_table.bin"}]}))
    (sg / "Activation0.json").write_text(json.dumps({
        "act_info": "act_info.json", "act_semaphore": 12,
        "activation_function_sets": [], "dma": [], "engine_id": 0,
        "instr": "Activation0.bin", "name": "Activation0.json"}))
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
         "dve": "DVE0.json", "dve_asm_dbg": [], "dve_dbg": [],
         "dve_instr": "DVE0.bin",
         "fp8_conversion_config": {"emax_fp8_e4m3": 7, "emax_fp8_e5m2": 14,
                                   "fp8_range_extension": True, "fp8_sis": False,
                                   "fp8_sns": False, "ocp_sat": True},
         "name": "definition", "neff_features": [], "pe": "PE0.json",
         "pe_asm_dbg": [], "pe_dbg": [], "pe_instr": "PE0.bin",
         "pool": "Pool0.json", "pool_asm_dbg": [], "pool_dbg": [],
         "pool_instr": "Pool0.bin", "runtime_event_count": 12,
         "runtime_semaphore_count": 3, "sp": "SP0.json", "sp_asm_dbg": [],
         "sp_dbg": [], "sp_instr": "SP0.bin", "var": var, "version": "0.6"}
    (sg / "def.json").write_text(json.dumps(d, indent=1))
    nj = {"nodes": [
        {"op": "null", "name": "input0", "inputs": [],
         "output_names": ["input0"], "is_param": "0"},
        {"op": "tvm_op", "name": "sg_coreV10",
         "attrs": {"func_name": "__kelf", "flatten_data": "0",
                   "num_inputs": "1", "kelf": "kelf-0.json", "num_outputs": "1"},
         "inputs": [[0, 0, 0]], "output_names": ["output0"]}],
        "arg_nodes": [0], "heads": [[1, 0, 0]],
        "attrs": {"shape": ["list_shape", [[n], [n]]],
                  "dltype": ["list_str", ["float32", "float32"]],
                  "storage_id": ["list_int", [0, 1]]},
        "node_row_ptr": [0, 1, 2],
        "metadata": {"signatures": {"default": {
            "inputs": {"input0": {"id": 0, "dtype": "float32", "shape": [n]}},
            "outputs": {}}}}}
    (out / "neff.json").write_text(json.dumps(nj))
    (out / "kelf-0.json").write_text(json.dumps(
        {"graphs": [{"definition": "sg00/def.json", "name": "sg00"}],
         "version": "0.5", "target": "sunda", "revision": ""}))
    (out / "metrics.json").write_text("[]")
    (out / "info.json").write_text(json.dumps({
        "tool_version": "behemoth-bv-probe-0.1", "kelp_version": "Dynamic",
        "name": f"{name}.neff", "num_tpb": 1, "num_tpb_requested": 1,
        "num_tpb_per_node": [1] + [0] * 63}))
    subprocess.run([sys.executable, str(TOOLS / "neff_emit.py"), str(out),
                    str(out / f"{name}.neff"), "--name", f"{name}.neff"],
                   check=True, capture_output=True)
    return out / f"{name}.neff"


def make_inputs(n, seed=SEED):
    """int32 x with negatives (so ashr != lshr) and a wide magnitude spread."""
    rng = np.random.default_rng(seed)
    x = rng.integers(-(2 ** 24), 2 ** 24, n, dtype=np.int64).astype(np.int32)
    x[:8] = np.array([-1, -5, 0, 1, -2 ** 31, 2 ** 31 - 1, 5, -16],
                     dtype=np.int64).astype(np.int32)
    return x


def _shl_wrap(x, shift):
    u = x.view(np.uint32)
    with np.errstate(over="ignore"):
        r = u << np.uint32(shift & 31)
    return r.view(np.int32)


def reference(mode, x, shift=1, mask=0xF, rounds=2):
    """-> dict of numpy reference arrays for the mode."""
    u = x.view(np.uint32)
    if mode == "shr":
        return {"ashr": np.right_shift(x, np.int32(shift)),
                "lshr": (u >> np.uint32(shift & 31)).view(np.int32)}
    if mode == "shl":
        return {"wrap": _shl_wrap(x, shift)}
    if mode == "and":
        return {"and": x & np.int32(mask)}
    if mode == "chain":
        y = x.copy()
        for _ in range(rounds):
            y = np.right_shift(y, np.int32(shift))
            y = _shl_wrap(y, shift)
        return {"sequential": y}
    raise ValueError(mode)


def selftest():
    """numpy-only: reference math + emitted-stream structure.  No device."""
    ok = True

    def chk(name, cond):
        nonlocal ok
        ok = ok and cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    x = np.array([-1, -5, 0, 1, 5, -16, 255, -256], dtype=np.int32)
    r = reference("shr", x, shift=1)
    chk("ashr(-5,1) == -3", r["ashr"][1] == -3)
    chk("ashr(-1,1) == -1", r["ashr"][0] == -1)
    chk("lshr(-1,1) == 0x7FFFFFFF", r["lshr"][0] == 0x7FFFFFFF)
    chk("ashr != lshr on negatives", not np.array_equal(r["ashr"], r["lshr"]))
    chk("ashr(5,1) == 2", r["ashr"][4] == 2)
    chk("lshr(5,1) == 2", r["lshr"][4] == 2)
    chk("shl(-1,1) == -2 (wrap)", reference("shl", x, 1)["wrap"][0] == -2)
    chk("shl(2**30,1) wraps", reference("shl",
        np.array([2 ** 30], np.int32), 1)["wrap"][0] == -2 ** 31)
    chk("and(-1,0xF) == 0xF",
        reference("and", x, mask=0xF)["and"][0] == 0xF)
    # chain sequential idempotence: (x>>1)<<1 == x & ~1, stable over rounds
    s1 = reference("chain", x, shift=1, rounds=1)["sequential"]
    s4 = reference("chain", x, shift=1, rounds=4)["sequential"]
    chk("chain sequential idempotent", np.array_equal(s1, s4))
    chk("chain == x & ~1", np.array_equal(s1, x & np.int32(~1)))

    # emitted-stream structure (n=256 -> P=2, single shr op)
    st = synth_streams("shr", 256)
    dve = st["DVE0.bin"]
    chk("DVE len == 128 + 64", len(dve) == 192)
    chk("DVE[128] == op83", dve[128] == 83)
    chk("DVE[160] == op8 carrier", dve[160] == 8)
    chk("DVE[129] == wl 16", dve[129] == 16)
    P = st["_P"]
    chk("op83 rel16 == -4P", struct.unpack_from("<H", dve, 128 + 16)[0] == (-4 * P) & 0xFFFF)
    chk("op83 rel26 == P", struct.unpack_from("<H", dve, 128 + 26)[0] == P)
    chk("carrier rel26 == P", struct.unpack_from("<H", dve, 160 + 26)[0] == P)
    chk("carrier MODE == 3 (shr)", struct.unpack_from("<H", dve, 160 + 4)[0] == 3)
    chk("last op upd == UPD_LAST",
        struct.unpack_from("<H", dve, len(dve) - 64 + 6)[0] == UPD_LAST)
    pool = st["Pool0.bin"]
    chk("Pool[128] == op212", pool[128] == 212)
    chk("Pool desc0 sem == 8", pool[128 + 13] == SEM_X)
    chk("Pool desc1 == op212", pool[192] == 212)
    chk("Pool desc1 sem == 12", pool[192 + 13] == SEM_Y)
    act = st["Activation0.bin"]
    chk("ACT == prologue only (128B)", len(act) == 128)
    chk("ACT[0] == op177", act[0] == 177)
    chk("ACT[64] == op204", act[64] == 204)

    # full emit round-trip (writes files, packs NEFF)
    out = Path("/tmp/opencode/bvprobe_selftest")
    neff = emit(out, "shr", 256)
    chk("emit produced NEFF", neff.exists() and neff.stat().st_size > 1024)
    chk("sg00 has def.json", (out / "sg00" / "def.json").exists())
    chk("sg00 has act_info.json", (out / "sg00" / "act_info.json").exists())

    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def compare(devdir, mode, x, shift=1, mask=0xF, rounds=2):
    """Read a device output dir and diff against every reference."""
    p = Path(devdir)
    raw = None
    for cand in ("out0", "out0.bin", "out0.dat"):
        if (p / cand).is_file():
            raw = (p / cand).read_bytes()
            break
    if raw is None:
        print(f"no out0 in {devdir} (expected out0 / out0.bin / out0.dat)")
        return 1
    y = np.frombuffer(raw, dtype=np.int32)
    print(f"device out0: {len(y)} int32 ({len(raw)} B) from {p / 'out0'}")
    if len(y) != len(x):
        print(f"LENGTH MISMATCH: dev={len(y)} input={len(x)}")
    refs = reference(mode, x, shift, mask, rounds)
    any_match = False
    for name, r in refs.items():
        m = min(len(y), len(r))
        diff = y[:m] != r[:m]
        if not diff.any():
            any_match = True
            verdict = "MATCH"
        else:
            verdict = f"{int(diff.sum())} MISMATCH"
        print(f"  ref {name:11s}: {verdict}")
        if diff.any():
            for i in np.nonzero(diff)[0][:6]:
                print(f"    [{i}] x={x[i]:12d} dev={y[i]:12d} ref={r[i]:12d}")
    if not any_match:
        print("  device matches NO reference model - unexpected")
    return 0 if any_match else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["shr", "shl", "and", "chain"],
                    default="shr")
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--shift", type=int, default=1)
    ap.add_argument("--mask", type=lambda s: int(s, 0), default=0xF)
    ap.add_argument("--outdir", default="/tmp/opencode/bvprobe")
    ap.add_argument("--pingpong", action="store_true",
                    help="chain mode: separate dst buffers (shr x->tmp, shl tmp->y)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--compare", default=None, metavar="DEVDIR")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    x = make_inputs(args.n)
    if args.compare:
        return compare(args.compare, args.mode, x, args.shift, args.mask,
                       args.rounds)

    out = Path(args.outdir) / f"bv_{args.mode}_{args.n}"
    neff = emit(out, args.mode, args.n, args.rounds, args.shift, args.mask,
                args.pingpong)
    in0 = out / "IN0.bin"
    in0.write_bytes(x.tobytes())
    print(f"emitted {neff}")
    print(f"input  {in0} ({len(x) * 4} B, int32 x{args.n})")
    print(f"run:   neuronctl run {neff} {in0} --iters 1 --out {out}")
    print(f"then:  bv_numerics_probe.py --mode {args.mode} --n {args.n} "
          f"--compare {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
