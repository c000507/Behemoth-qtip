#!/usr/bin/env python3
"""Probe undocumented DVE opcodes by patching the ew container op65 slot.

Base = emit_elementwise(n=4096, scale=1.0) container (device-validated,
y = x bit-exact). DVE0.bin layout:
  @0   op177 prologue      @64  op204 epilogue
  @128 op160 EVENT_SEM     @192 op65 64B (head 32B + tail 32B)

Round-1 probe: replace op65 slot with target opcode, keep event wiring
(wait sem4 GE / upd sem6 mode19 val1) so the ACT pass still fires, keep
src0=0 / dst=0x4000 / P fields. Observe: load ok? exec status? out0?

Usage: opprobe2.py build OUTDIR OP1 OP2 ...
       opprobe2.py instr OP [off size val ...]   (dump one instr hex)
"""
import struct
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).parent
sys.path.insert(0, str(TOOLS))

# op65 64B template (EW_A_DVE0 @192, n=4096 scale=1.0), head+tail
OP65 = bytes.fromhex(
    "411000000504130601000000aa0a068000000002010001000100400001000100"
    "00fe020001000100010040000100010000400000010001000100400001000100"
)
SLOT = 192  # op65 offset in DVE0.bin


def make_instr(opcode, overrides=(), wl=None):
    """64B instr = OP65 template, byte0=opcode, apply (off,size,val) overrides."""
    instr = bytearray(OP65)
    instr[0] = opcode
    if wl is not None:
        instr[1] = wl
    for off, size, val in overrides:
        if size == 1:
            instr[off] = val & 0xFF
        elif size == 2:
            struct.pack_into("<H", instr, off, val & 0xFFFF)
        elif size == 4:
            struct.pack_into("<I", instr, off, val & 0xFFFFFFFF)
        else:
            raise ValueError(f"bad size {size}")
    return bytes(instr)


def build_probe(outdir: Path, opcode, overrides=(), wl=None, n=4096, scale=1.0):
    from lift_hip import emit_elementwise
    outdir = Path(outdir)
    emit_elementwise(outdir, n=n, scale=scale, name=outdir.name)
    dve_path = outdir / "sg00" / "DVE0.bin"
    dve = bytearray(dve_path.read_bytes())
    assert len(dve) == 256 and dve[SLOT] == 65, f"unexpected DVE layout"
    dve[SLOT:SLOT + 64] = make_instr(opcode, overrides, wl)
    dve_path.write_bytes(bytes(dve))
    neff = outdir / f"{outdir.name}.neff"
    subprocess.run([sys.executable, str(TOOLS / "neff_emit.py"),
                    str(outdir), str(neff), "--name", f"{outdir.name}.neff"],
                   check=True, capture_output=True)
    return neff


# opcode -> human name (for reporting)
NAMES = {
    34: "ACTIVATE_QUANTIZE", 36: "ACTIVATION_READ_ACCUMULATOR",
    68: "TENSOR_SCALAR_PTR_ARITH_OP", 84: "TENSOR_SCALAR_PTR_BITVEC_OP",
    105: "LOAD_MASK_SELECT", 106: "STREAM_SHUFFLE", 107: "STREAM_TRANSPOSE",
    108: "MAX8", 109: "MATCH_VALUE_LOAD", 110: "FIND_INDEX8",
    111: "MATCH_REPLACE8", 112: "TENSOR_SCALAR_IMM_LD_ARITH",
    113: "TENSOR_SCALAR_IMM_LD_BITVEC", 114: "COPY_PREDICATED",
    115: "ROI_ALIGN", 116: "TENSOR_SCALAR_ADDR",
    118: "RAND", 119: "RAND_GET_STATE", 120: "RAND_SET_STATE",
    121: "EMBEDDING_UPDATE", 124: "CROSS_LANE_REDUCE_ARITH",
    125: "CROSS_LANE_REDUCE_BITVEC", 126: "IOTA", 127: "DROPOUT",
}


def main():
    cmd = sys.argv[1]
    if cmd == "instr":
        op = int(sys.argv[2])
        ov = []
        args = sys.argv[3:]
        for i in range(0, len(args), 3):
            ov.append((int(args[i]), int(args[i + 1]), int(args[i + 2])))
        b = make_instr(op, ov)
        print(b.hex())
    elif cmd == "build":
        outbase = Path(sys.argv[2])
        ops = [int(x) for x in sys.argv[3:]]
        for op in ops:
            od = outbase / f"op{op:03d}"
            p = build_probe(od, op)
            print(f"{op:3d} {NAMES.get(op,'?'):32s} {p} {p.stat().st_size}")
    else:
        raise SystemExit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    main()