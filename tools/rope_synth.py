#!/usr/bin/env python3
"""rope lowering for the direct (no neuronx-cc) path: weight-folded rotate-half.

HIP semantics (runtime/src/ops.hip rope_kernel), per row r, head h, d in [0,64):
    angle = pos[r] * theta^(-2d/128)
    a, b  = x[r,h,d], x[r,h,d+64]
    x[r,h,d]    = a*cos - b*sin
    x[r,h,d+64] = b*cos + a*sin
i.e.  rope(x) = x*C + rot(x)*S   with C = [cos, cos], S = [sin, sin] (per row)
and   rot(x)[d] = -x[d+64], rot(x)[d+64] = x[d]   (a fixed signed permutation).

Why this shape (see tools/rope_feasibility.md): sin/cos cannot be made on
device (no ACT range reduction, DVE DIVIDE/MOD stubs), and the pairwise
rotation cannot be done by contiguous elementwise DVE ops. Both go away:
  * C/S depend only on (position, d) -> host computes them once per token
    position (64 sincos per position, shared by every head and every layer)
    and ships them as inputs. Interface: rope(x, C, S) instead of rope(x, pos).
  * rot(x) is linear in x, and x = h @ W for q/k, so rot(x) = h @ (W R):
    fold R into a second copy of the q/k projection columns (exact: signed
    column permutation, no rounding). The projection emits x and rot(x).
Device work = 3 class-A containers per [rows,128*heads] tile, all already
device-proven emitters: t1 = x*C (emit_elementwise MULT), t2 = rot(x)*S
(same NEFF), y = t1 + t2 (emit_residual_add, op65 ADD). No new stream synth.

Cost of the fold: q/k projection N grows by (heads + kv_heads)*128 columns.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

HEAD_DIM = 128
HALF = 64


def rot_half(x: np.ndarray, head_dim: int = HEAD_DIM) -> np.ndarray:
    """rot(x) over the last axis, per head of width head_dim."""
    s = x.reshape(*x.shape[:-1], -1, head_dim)
    h = head_dim // 2
    return np.concatenate([-s[..., h:], s[..., :h]], axis=-1).reshape(x.shape)


def fold_rot_weights(W: np.ndarray, head_dim: int = HEAD_DIM) -> np.ndarray:
    """W [K, heads*head_dim] -> W_rot with  h @ W_rot == rot(h @ W)  exactly."""
    return rot_half(W, head_dim)  # rot acts on the output (column) axis


def inv_freq(theta: float, head_dim: int = HEAD_DIM) -> np.ndarray:
    d = np.arange(head_dim // 2, dtype=np.float64)
    return np.power(np.float64(theta), -2.0 * d / head_dim)


def rope_tables(positions, theta: float, heads: int = 1,
                head_dim: int = HEAD_DIM, rows: int | None = None):
    """C, S f32 [rows, heads*head_dim]. Row r = positions[r]; rows beyond
    len(positions) (padding) are zero (padded rows then rope to 0)."""
    pos = np.asarray(positions, dtype=np.float64)
    rows = rows or len(pos)
    ang = pos[:, None] * inv_freq(theta, head_dim)[None, :]          # f64 angle
    c = np.concatenate([np.cos(ang), np.cos(ang)], axis=1)
    s = np.concatenate([np.sin(ang), np.sin(ang)], axis=1)
    C = np.zeros((rows, heads * head_dim), np.float32)
    S = np.zeros((rows, heads * head_dim), np.float32)
    C[:len(pos)] = np.tile(c, (1, heads)).astype(np.float32)
    S[:len(pos)] = np.tile(s, (1, heads)).astype(np.float32)
    return C, S


def rope_ref(x: np.ndarray, positions, theta: float, head_dim: int = HEAD_DIM):
    """HIP rope_kernel math in f64 (no bf16 rounding; the direct path is f32).
    x [rows, heads*head_dim]."""
    x = x.astype(np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    ang = pos[:, None] * inv_freq(theta, head_dim)[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    v = x.reshape(x.shape[0], -1, head_dim)
    a, b = v[..., :head_dim // 2], v[..., head_dim // 2:]
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1).reshape(x.shape)


VALIDATED = {1024, 4096, 8192}   # n per container = resadd_synth.VALIDATED


def emit_rope(outdir: Path, n: int) -> dict:
    """Emit the two NEFFs of the rope chain for an n-element tile.
    Returns {"mul": path, "add": path}. Chain (inputs in0,in1 -> out0):
        t1 = mul(x, C); t2 = mul(xr, S); y = add(t1, t2)."""
    import lift_hip
    if n not in VALIDATED:
        raise ValueError(f"rope tile n={n} outside {sorted(VALIDATED)}")
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    lift_hip.emit_elementwise(out / "_mul", n=n, name="rope_mul", scale=1.0)
    lift_hip.emit_residual_add(out / "_add", n, name="rope_add")
    res = {}
    for k, d, nm in (("mul", "_mul", "rope_mul"), ("add", "_add", "rope_add")):
        dst = out / f"{nm}_{n}.neff"
        shutil.copy(out / d / f"{nm}.neff", dst)
        shutil.rmtree(out / d)
        res[k] = dst
    return res


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    K, H = 64, 3
    W = rng.standard_normal((K, H * HEAD_DIM))
    h = rng.standard_normal((5, K))
    assert np.array_equal(h @ fold_rot_weights(W), rot_half(h @ W))
    pos = [0, 1, 17, 4095, 131071]
    C, S = rope_tables(pos, 1e6, heads=H)
    x = h @ W
    y = x * C + rot_half(x) * S
    err = np.abs(y - rope_ref(x, pos, 1e6)).max()
    assert err < 1e-4, err
    print(f"rope_synth self-test OK (fold exact, table form vs HIP math {err:.2e})")
