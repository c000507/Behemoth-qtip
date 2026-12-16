#!/usr/bin/env python3
"""residual_add NEFF emitters: y = a + b and y = a + scale*b.

Semantics source: runtime/src/ops.hip
  residual_kernel:         state[i] = bf16(bf16(state[i]) + bf16(x[i]))
  residual_scaled_kernel:  t = bf16(bf16(x[i]) * scale[i % width])
                           state[i] = bf16(bf16(state[i]) + t)

The device path is f32 (no bf16 rounding); the runtime applies the bf16
casts. Both emitters build on the device-proven op65 TT-arith container
(tools/dve_add_synth.py, ALU ADD 0x8004) and the ew MULT baseline
(tools/ew_synth.py template A).

RMW contract (memory 35): output0 is a SEPARATE HBM variable, never
aliased to input0/input1. Adjacent DVE ops that write then read the same
dst race. Runtime for state += x: input0 = state, input1 = x, read
output0, then state <- output0 (copy or buffer swap = ping-pong).
Host-mediated ping-pong is safe; in-stream write-then-read is not.

residual_add:        single container, y = a + b (op65 ADD, ACT scale 1.0).
residual_add_scaled: two-container chain, both device-proven ops:
                       mul: t = b * s_tiled   (ew MULT, ACT scale 1.0)
                       add: y = a + t         (op65 ADD)
                    s_tiled = per-column scale tiled to n (n = rows*width),
                    or full(n, s) for scalar scale. Ping-pong via HBM:
                    mul output0 = t feeds add input1.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).parent
sys.path.insert(0, str(TOOLS))

import dve_add_synth  # noqa: E402

# n values device-verified (trn1, neuronctl, maxdiff vs f32 numpy).
# The underlying op65 ADD/MULT streams are device-proven for these n
# (commits 4bcee07 / ew baseline); emit guards reject others.
VALIDATED: set[int] = {1024, 4096, 8192}

_MAX_P = 4095  # DVE sem counter = P*16 must fit u16


def check_domain(n: int) -> int:
    """Raise unless n is inside the op65 template-A emitter domain."""
    if n <= 128:
        raise ValueError(f"resadd: n={n} <= 128 (op65 template A requires "
                         f"n>128; template B is scalar-only)")
    p = (n + 127) // 128
    if p > _MAX_P:
        raise ValueError(f"resadd: n={n} needs P={p} > {_MAX_P} (u16 sem "
                         f"counter overflow)")
    if n not in VALIDATED:
        raise ValueError(f"resadd: n={n} not device-validated "
                         f"({sorted(VALIDATED)}); run tools/resadd_device.sh")
    return p


_check_domain = check_domain


def tile_scale(scale, n: int, width: int | None = None) -> np.ndarray:
    """Per-column scale (len width) tiled to n, or scalar broadcast to n.

    n must be a multiple of width for the vector case (rows*width layout).
    """
    scale = np.asarray(scale, dtype=np.float32)
    if scale.ndim == 0:
        return np.full(n, float(scale), dtype=np.float32)
    if width is None:
        width = scale.shape[0]
    if scale.shape != (width,):
        raise ValueError(f"resadd: scale shape {scale.shape} != ({width},)")
    if n % width != 0:
        raise ValueError(f"resadd: n={n} not a multiple of width={width}")
    return np.tile(scale, n // width).astype(np.float32)


def residual_add_ref(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """f32 reference: y = a + b."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return (a + b).astype(np.float32)


def residual_add_scaled_ref(a: np.ndarray, b: np.ndarray, scale,
                            width: int | None = None) -> np.ndarray:
    """f32 reference: y = a + b * scale[col] (scale tiled like tile_scale)."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    s = tile_scale(scale, a.shape[0], width)
    return (a + b * s).astype(np.float32)


def emit_residual_add(outdir, n: int, name: str = "resadd") -> Path:
    """Emit y = a + b (op65 ADD 0x8004). Returns the .neff path.

    Inputs input0 = a, input1 = b; output0 = y (separate buffer, RMW-safe).
    """
    _check_domain(n)
    return dve_add_synth.emit_add(Path(outdir), n, name=name)


def emit_residual_add_scaled(outdir, n: int, scale, width: int | None = None,
                             name: str = "resadd_scaled") -> dict:
    """Emit y = a + scale*b as a two-container chain. Returns dict:

      mul    : .neff, t = b * s_tiled  (ew MULT, ACT scale 1.0)
      add    : .neff, y = a + t        (op65 ADD)
      s_tiled: raw f32 file (n,) for the mul input1
      dir     : output directory

    Driver: run mul with (b, s_tiled) -> t; run add with (a, t) -> y.
    """
    _check_domain(n)
    import lift_hip
    out = Path(outdir)
    s_tiled = tile_scale(scale, n, width)
    mul_dir = out / "mul"
    add_dir = out / "add"
    mul = lift_hip.emit_elementwise(mul_dir, n=n, scale=1.0,
                                    name=f"{name}_mul")
    add = dve_add_synth.emit_add(add_dir, n, name=f"{name}_add")
    s_path = out / "s_tiled.f32"
    s_path.write_bytes(np.ascontiguousarray(s_tiled).tobytes())
    return {"mul": mul, "add": add, "s_tiled": s_path, "dir": out,
            "s_tiled_arr": s_tiled}


def emit_neff_cpp(outdir, n: int, name: str = "resadd") -> Path:
    """Emit y = a + b via the C++ assembler (emit_neff add <n>).

    Cross-check path: the C++ build_add family must produce the same
    streams as the Python emitter.
    """
    _check_domain(n)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    exe = TOOLS / "neuron_asm" / "emit_neff"
    if not exe.exists():
        raise FileNotFoundError(f"{exe} not built (make -C tools/neuron_asm)")
    subprocess.run([str(exe), "add", str(n), "--out", str(out / f"{name}.neff"),
                    "--tables", str(TOOLS / "ref_tables"), "--name", name],
                   check=True, capture_output=True)
    return out / f"{name}.neff"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("family", choices=["add", "scaled_add"])
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--scale", type=float, default=2.5)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--out", default="/tmp/resadd")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    name = a.name or ("resadd" if a.family == "add" else "resadd_scaled")
    if a.family == "add":
        print(emit_residual_add(a.out, a.n, name))
    else:
        r = emit_residual_add_scaled(a.out, a.n, a.scale, a.width, name)
        for k in ("mul", "add", "s_tiled"):
            print(k, r[k])