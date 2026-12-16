#!/usr/bin/env python3
"""HIP frontend: runtime/src/*.hip -> HipOp IR -> class-A NEFF emitters.

Phase 1+2 of docs/hip-frontend-design.md:
  (1) kernel registry + regex parser (no C++ AST; the kernel set is closed)
  (2) projection.hip math -> Matmul(M,K,N) + scale params
  (3) host-side weight reconstruct: codebook[codes] -> f32 W, scales folded
  (4) wire to lift_hip.emit_matmul_synth (class A, no neuronx-cc / jax)

The projection math (all modes reduce to it):

    y[rows, out] = (x_fp8[rows, in] @ W_fp8[in, out]) * xs[row] * bs * ws[col]

with x_fp8 = quantize_rows(bf16 x) (per-row max -> E4M3 scale), W_fp8 from
codes u16 + codebook u8[65536][8] (E4M3 bytes), xs/ws/bs the epilogue scales.

For NEFF the epilogue folds host-side:
    W_folded[k, n] = W[k, n] * bs * ws[n]      (exact in f32)
    x_pre[m, k]    = x_fp8[m, k] * xs[m]       (xs depends on the activation,
                                                so it is pre-scaled into x)
    y = x_pre @ W_folded                       (emit_matmul_synth)

Phase 3 (this module) closes the two remaining gaps of the contract:

  row-scale epilogue  y *= xs[row]
      scale_output / merge_projection apply xs per output row. Folding xs
      into x (x_pre = decode(xq) * xs[row]) is exact in f32 and needs no
      extra op, so it is the default. apply_row_scale() below is the explicit
      elementwise form (y[i] *= xs[i // N]) for callers that want the op
      separated, and build_projection_plan(..., epilogue="op") wires the
      two-container chain (matmul -> emit_elementwise with xs broadcast).

  split-K merge  y = sum_parts partial
      projection.hip SplitK splits p.in into ceil(in / split_width)
      partitions (split_width = 512), runs a matmul per partition into a
      partial buffer, and merge_projection sums them before the epilogue.
      build_splitk_plan() reproduces that: K is cut on split_width boundaries
      (code-group aligned, mult of 8), each partition is its own
      emit_matmul_synth step with the epilogue already folded, and the merge
      is the sum of the partials. execute_splitk_plan() emits one NEFF per
      partition; the driver runs each and sums the partials host-side (a
      device-side multi-input add needs a DVE ADD op that is not yet decoded,
      see docs/hip-frontend-design.md risk #4).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# FP8 E4M3 / BF16 numerics (mirror runtime/include/behemoth/numeric.hpp and
# runtime/src/device_numeric.hpp; OCP E4M3: max finite 448, signed zero,
# RNE, inf saturates to +-448, NaN keeps sign)
# --------------------------------------------------------------------------

E4M3_MAX = 448.0
E4M3_MIN_SUBNORMAL_STEP = 2.0 ** -9  # ldexp(1, -9): subnormal quantum


def decode_e4m3(b: np.ndarray) -> np.ndarray:
    """u8 E4M3 bytes -> f32 (decode_e4m3 in numeric.hpp, vectorized)."""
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
    """f32 -> u8 E4M3 (encode_e4m3 in numeric.hpp, vectorized).

    Finite overflow and infinities saturate to +-448; NaNs retain sign.
    """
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
    # subnormal path: value = m * 2^-9, m = round_even(x * 512)
    out_sub = sf | _round_even(xf * 512.0).astype(np.uint8)
    # normal path: frexp-based (matches encode_e4m3 exactly)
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
    """f32 -> bf16 bits (device::bf16(float): RNE, NaN -> quiet)."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = np.where(nan, (u >> 16) | 0x40, (u + 0x7FFF + ((u >> 16) & 1)) >> 16)
    return r.astype(np.uint16)


def bf16_to_f32(b: np.ndarray) -> np.ndarray:
    """bf16 bits -> f32 (device::bf16(uint16))."""
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def quantization_scale(row_absmax: np.ndarray) -> np.ndarray:
    """device::scale / quantization_scale: m == 0 -> 1, else max(m/448, 2^-126)."""
    m = np.asarray(row_absmax, dtype=np.float32)
    return np.where(m == 0, np.float32(1.0), np.maximum(m / E4M3_MAX, np.float32(2.0 ** -126)))


def quantize_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror of quantize_kernel (attention.hip): per-row max-abs E4M3 quant.

    x: f32 [rows, width] (already bf16-rounded if the source is bf16).
    Returns (xq u8 [rows, width], xs f32 [rows]).
    """
    x = np.asarray(x, dtype=np.float32)
    m = np.abs(x).max(axis=1)
    s = quantization_scale(m)
    q = encode_e4m3(x / s[:, None])
    return q, s


# --------------------------------------------------------------------------
# Weight reconstruct: codes + codebook -> dense f32 W  (reconstruct_kernel
# math in numpy; design doc 4.4)
# --------------------------------------------------------------------------


def reconstruct_weights(
    codes: np.ndarray,
    codebook: np.ndarray,
    K: int,
    N: int,
    group_major: bool = True,
) -> np.ndarray:
    """Dense f32 weights [K, N] from the quantized projection storage.

    codes:    u16. group_major: [K/8, N] (code_index = g*N + n);
              row_major: [N, K/8] (code_index = n*(K/8) + g).
    codebook: u8 [65536, 8] - each code selects 8 packed E4M3 bytes, one per
              k position inside the 8-wide group.
    W[8g + j, n] = decode_e4m3(codebook[codes[g, n] * 8 + j]).
    """
    codes = np.asarray(codes, dtype=np.uint16)
    codebook = np.asarray(codebook, dtype=np.uint8)
    G = K // 8
    assert codebook.shape == (65536, 8), f"codebook must be [65536, 8], got {codebook.shape}"
    if group_major:
        assert codes.shape == (G, N), f"group-major codes must be [K/8, N], got {codes.shape}"
        c = codes
    else:
        assert codes.shape == (N, G), f"row-major codes must be [N, K/8], got {codes.shape}"
        c = codes.T
    # book_bytes[g, n, j] = codebook[codes[g, n], j]  -> shape (G, N, 8)
    book_bytes = codebook[c.astype(np.uint32)]
    # W[8g + j, n] = book_bytes[g, n, j]
    w = decode_e4m3(book_bytes).transpose(0, 2, 1).reshape(K, N)
    return np.ascontiguousarray(w, dtype=np.float32)


def fold_scales(W: np.ndarray, bs: float, ws: np.ndarray | None) -> np.ndarray:
    """W *= bs * ws[col] (merge_projection / scale_output epilogue, host-side)."""
    W = np.asarray(W, dtype=np.float32).copy()
    W *= np.float32(bs)
    if ws is not None:
        W *= np.asarray(ws, dtype=np.float32)[None, :]
    return W


# --------------------------------------------------------------------------
# Phase 1: kernel registry + regex parser
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelSpec:
    name: str
    op: str  # matmul | reconstruct | merge_scale | scale_epilogue | quantize | rmsnorm | ...
    file: str
    note: str = ""


KERNELS: dict[str, KernelSpec] = {
    # projection.hip - all reduce to the projection math (design doc 1.2)
    "fused_projection": KernelSpec("fused_projection", "matmul", "projection.hip",
                                   "WMMA 16x16x32 fp8, split-K template"),
    "tiled_projection": KernelSpec("tiled_projection", "matmul", "projection.hip",
                                   "64-col tiles, ktile 64/128"),
    "pipelined_projection": KernelSpec("pipelined_projection", "matmul", "projection.hip",
                                       "register prefetch, row_tiles 1/2/4"),
    "sorted_projection": KernelSpec("sorted_projection", "matmul", "projection.hip",
                                    "exact int64 fixed-point 2^-18 variant"),
    "sorted_lds_gemm": KernelSpec("sorted_lds_gemm", "matmul", "projection.hip",
                                  "decode->LDS->WMMA"),
    "lane_projection": KernelSpec("lane_projection", "matmul", "projection.hip",
                                  "lane-owns-row GEMV"),
    "reconstruct_kernel": KernelSpec("reconstruct_kernel", "reconstruct", "projection.hip",
                                     "codes+codebook -> dense fp8"),
    "sorted_lds_reconstruct": KernelSpec("sorted_lds_reconstruct", "reconstruct",
                                         "projection.hip", "sorted stream -> dense fp8"),
    "merge_projection": KernelSpec("merge_projection", "merge_scale", "projection.hip",
                                   "sum partials + epilogue scales"),
    "scale_output": KernelSpec("scale_output", "scale_epilogue", "projection.hip",
                               "y *= xs[row] * bs * ws[col]"),
    # ops.hip (Phase 4 scope; registry entries so the parser stays honest)
    "cast_kernel": KernelSpec("cast_kernel", "scale", "ops.hip"),
    "norm_kernel": KernelSpec("norm_kernel", "rmsnorm", "ops.hip"),
    "norm_quantize_kernel": KernelSpec("norm_quantize_kernel", "rmsnorm_quant", "ops.hip"),
    "residual_kernel": KernelSpec("residual_kernel", "add", "ops.hip"),
    "residual_scaled_kernel": KernelSpec("residual_scaled_kernel", "scaled_add", "ops.hip"),
    "silu_kernel": KernelSpec("silu_kernel", "silu", "ops.hip"),
    "silu_quantize_kernel": KernelSpec("silu_quantize_kernel", "silu_quant", "ops.hip"),
    "rope_kernel": KernelSpec("rope_kernel", "rope", "ops.hip"),
    "rope_quantize_kernel": KernelSpec("rope_quantize_kernel", "rope_quant", "ops.hip"),
    "embed_kernel": KernelSpec("embed_kernel", "gather", "ops.hip"),
    # attention.hip - quantize helpers used by projection's run()
    "quantize_kernel": KernelSpec("quantize_kernel", "quantize", "attention.hip"),
    "conversion_kernel": KernelSpec("conversion_kernel", "quantize", "attention.hip"),
}

_KERNEL_RE = re.compile(
    r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*\(", re.DOTALL)
_GEOMETRY_RE = re.compile(
    r"PipelineGeometry\{\s*ProjectionMode::(\w+),\s*(\d+),\s*(\d+),\s*(\d+)"
    r"(?:,\s*(\d+))?\s*\}")
_LAUNCH_RE = re.compile(r"(\w+)\s*(?:<[^;]*?>)?\s*<<<")


@dataclass
class HipOp:
    """One extracted math op. Shapes are symbolic names resolved at emit time."""

    kind: str                      # "matmul"
    M: str = "rows"                # batch rows
    K: str = "p.in"                # input features
    N: str = "p.out"               # output features
    bs: str = "p.codebook_scale"   # scalar codebook scale
    ws: str = "p.row_scale"        # per-column weight scale [N]
    xs: str = "w.input_scale"      # per-row activation scale [M]
    group_major: bool = True
    modes: list = field(default_factory=list)


@dataclass
class ParseResult:
    file: str
    kernels: list[str]
    ops: list[HipOp]
    geometries: dict  # mode -> (ktile, columns, split, row_tiles)
    launches: list[tuple]  # (kernel, template_args, arg_names)


def extract_kernels(src: str) -> list[str]:
    return _KERNEL_RE.findall(src)


def check_registry(kernels: list[str], file: str) -> None:
    unknown = [k for k in kernels if k not in KERNELS]
    if unknown:
        raise RuntimeError(
            f"{file}: kernels missing from the registry (frontend must fail "
            f"loudly, not guess): {unknown}")


def extract_geometries(src: str) -> dict:
    geos = {}
    for m in _GEOMETRY_RE.finditer(src):
        mode, ktile, columns, split, row_tiles = m.groups()
        geos[mode] = (int(ktile), int(columns), int(split),
                      int(row_tiles) if row_tiles else 1)
    return geos


def extract_run_ops(src: str) -> HipOp:
    """Extract the projection math op from run()'s parameter usage.

    run() references rows / p.in / p.out / p.codebook_scale / p.row_scale /
    w.input_scale and calls quantize_rows(input, w.input, w.input_scale, ...).
    If any of those disappear the parse fails loudly.
    """
    run_m = re.search(r"void ProjectionRunner::run\(const GpuProjection &p, Call &call", src)
    if not run_m:
        raise RuntimeError("run() not found - parser needs updating")
    body = src[run_m.start():]
    needed = ["rows", "p.in", "p.out", "p.codebook_scale", "p.row_scale",
              "w.input_scale", "quantize_rows"]
    missing = [n for n in needed if n not in body]
    if missing:
        raise RuntimeError(f"run() lost expected params: {missing}")
    group_major = "p.code_layout == CodeLayout::GroupMajor" in body
    return HipOp(kind="matmul", group_major=group_major)


def extract_launches(src: str) -> list[tuple]:
    """Kernel launch sites: (kernel name, template args or None)."""
    out = []
    for m in _LAUNCH_RE.finditer(src):
        name = m.group(1)
        if name in KERNELS:
            pre = src[max(0, m.start() - 200):m.start()]
            tm = re.search(r"(\w+)\s*<([^<>]*(?:<[^<>]*>[^<>]*)*)>\s*$", pre)
            out.append((name, tm.group(2) if tm else None))
    return out


def parse_hip_file(path: str | Path) -> ParseResult:
    path = Path(path)
    src = path.read_text()
    kernels = extract_kernels(src)
    if not kernels:
        raise RuntimeError(f"{path}: no __global__ kernels found")
    check_registry(kernels, path.name)
    geometries = extract_geometries(src)
    ops: list[HipOp] = []
    launches: list[tuple] = []
    if path.name == "projection.hip":
        ops.append(extract_run_ops(src))
        launches = extract_launches(src)
    return ParseResult(file=str(path), kernels=kernels, ops=ops,
                       geometries=geometries, launches=launches)


# --------------------------------------------------------------------------
# Phase 2: Matmul IR -> emit_matmul_synth wiring
# --------------------------------------------------------------------------


@dataclass
class EmitStep:
    emitter: str            # "emit_matmul_synth"
    args: dict              # M, K, N
    tensors: dict           # "input0"/"input1" -> f32 ndarray


@dataclass
class EmitPlan:
    steps: list[EmitStep]
    shapes: dict            # M, K, N (for guards / reporting)
    merge: dict | None = None   # split-K: {"kind": "sum", "parts": int}
    epilogue: str = "fold"      # "fold" (xs pre-scaled into x) | "op" (elementwise row scale)


# Shapes the synth matmul emitter is device-proven for (design doc 4.4 /
# memory 21-22: M mult of 16, 32-64 family first; K/N inside the decoded
# literal-table families). The emitter itself raises outside its domain; the
# frontend checks first and reports clearly.
_MATMUL_Mult = 16


def check_matmul_domain(M: int, K: int, N: int) -> None:
    if M % _MATMUL_Mult != 0 or M < 32:
        raise ValueError(
            f"hip_frontend: M={M} outside emit_matmul_synth domain "
            f"(mult of {_MATMUL_Mult}, >= 32; decode GEMV M 1-16 not synth-supported)")
    if K % 8 != 0:
        raise ValueError(f"hip_frontend: K={K} not a multiple of the code group size 8")
    if N < 1:
        raise ValueError(f"hip_frontend: N={N} invalid")


def build_projection_plan(
    M: int, K: int, N: int,
    codes: np.ndarray, codebook: np.ndarray,
    bs: float, ws: np.ndarray | None,
    xq: np.ndarray, xs: np.ndarray,
    group_major: bool = True,
    epilogue: str = "fold",
) -> tuple[EmitPlan, dict]:
    """HIP quantized projection -> EmitPlan + reference.

    Host-side work (design doc 4.4):
      W        = reconstruct_weights(codes, codebook)        (reconstruct_kernel)
      W_folded = W * bs * ws[col]                            (epilogue fold)

    epilogue="fold" (default): the row scale xs is pre-scaled into x
      x_pre = decode(xq) * xs[row]
      y_ref = x_pre @ W_folded          (single emit_matmul_synth step)
    epilogue="op": the row-scale epilogue (scale_output's y[i] *= xs[i // N])
      is a separate elementwise op applied after the matmul:
      step 1 = emit_matmul_synth(M, K, N) on decode(xq)   (no xs)
      step 2 = emit_elementwise(n = M*N, scale = 1.0) with
               input1 = xs[row] broadcast over the columns
      y_ref  = (decode(xq) @ W_folded) * xs[row]
    """
    check_matmul_domain(M, K, N)
    W = reconstruct_weights(codes, codebook, K, N, group_major)
    W_folded = fold_scales(W, bs, ws)
    x_dec = decode_e4m3(xq).astype(np.float32)
    xs = np.asarray(xs, dtype=np.float32)
    assert x_dec.shape == (M, K), f"xq shape {x_dec.shape} != ({M}, {K})"
    Wf64 = W_folded.astype(np.float64)
    if epilogue == "fold":
        x_pre = (x_dec * xs[:, None]).astype(np.float32)
        y_ref = (x_pre.astype(np.float64) @ Wf64).astype(np.float32)
        steps = [EmitStep(emitter="emit_matmul_synth", args={"M": M, "K": K, "N": N},
                          tensors={"input0": np.ascontiguousarray(x_pre, np.float32),
                                   "input1": np.ascontiguousarray(W_folded, np.float32)})]
        ref = {"W": W, "W_folded": W_folded, "x_dec": x_dec, "x_pre": x_pre,
               "y_ref": y_ref}
    elif epilogue == "op":
        xs_bcast = row_scale_broadcast(xs, N)
        y_ref = ((x_dec.astype(np.float64) @ Wf64)
                 * xs.astype(np.float64)[:, None]).astype(np.float32)
        steps = [
            EmitStep(emitter="emit_matmul_synth", args={"M": M, "K": K, "N": N},
                     tensors={"input0": np.ascontiguousarray(x_dec, np.float32),
                              "input1": np.ascontiguousarray(W_folded, np.float32)}),
            EmitStep(emitter="emit_elementwise", args={"n": M * N, "scale": 1.0},
                     tensors={"input0": None,  # device-side: matmul out0 feeds this
                              "input1": xs_bcast}),
        ]
        ref = {"W": W, "W_folded": W_folded, "x_dec": x_dec, "xs_bcast": xs_bcast,
               "y_ref": y_ref}
    else:
        raise ValueError(f"hip_frontend: unknown epilogue {epilogue!r} "
                         f"(want 'fold' or 'op')")
    plan = EmitPlan(steps=steps, shapes={"M": M, "K": K, "N": N}, epilogue=epilogue)
    return plan, ref


# --------------------------------------------------------------------------
# Phase 3: row-scale epilogue + split-K merge
# --------------------------------------------------------------------------

# projection.hip: constexpr int split_width = 512; SplitK parts = ceil(in/512)
SPLIT_WIDTH = 512


def split_k_parts(K: int, split_width: int = SPLIT_WIDTH) -> int:
    """Number of split-K partitions: ceil(K / split_width) (merge_projection)."""
    return (K + split_width - 1) // split_width


def split_k_widths(K: int, split_width: int = SPLIT_WIDTH) -> list[int]:
    """Partition K sizes: split_width chunks, last = remainder.

    K and split_width are multiples of the code group size 8, so every
    partition width is a multiple of 8 (matmul-domain safe).
    """
    parts = split_k_parts(K, split_width)
    widths = [split_width] * (parts - 1)
    widths.append(K - split_width * (parts - 1))
    return widths


def apply_row_scale(y: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Explicit row-scale epilogue: y[i, j] *= xs[i] (scale_output math).

    y: [M, N] f32; xs: [M] f32. Returns a new f32 array. This is the
    elementwise form of the epilogue; build_projection_plan folds the same
    scale into x instead (exact in f32, no extra op).
    """
    y = np.asarray(y, dtype=np.float32).copy()
    y *= np.asarray(xs, dtype=np.float32)[:, None]
    return y


def row_scale_broadcast(xs: np.ndarray, N: int) -> np.ndarray:
    """xs[row] tiled to a flat [M*N] f32 vector (emit_elementwise 'w' form)."""
    xs = np.asarray(xs, dtype=np.float32)
    return np.repeat(xs, N).astype(np.float32)


def build_splitk_plan(
    M: int, K: int, N: int,
    codes: np.ndarray, codebook: np.ndarray,
    bs: float, ws: np.ndarray | None,
    xq: np.ndarray, xs: np.ndarray,
    split_width: int = SPLIT_WIDTH,
    group_major: bool = True,
) -> tuple[EmitPlan, dict]:
    """HIP quantized projection with split-K -> EmitPlan (N matmul steps) + ref.

    Mirrors projection.hip SplitK + merge_projection: K is cut into
    ceil(K / split_width) partitions; each partition runs
    emit_matmul_synth(M, part_K, N) with the epilogue (xs, bs, ws) folded in;
    the merge is the sum of the partials. y_ref = sum_parts partial (f64 acc).
    """
    check_matmul_domain(M, K, N)
    widths = split_k_widths(K, split_width)
    W = reconstruct_weights(codes, codebook, K, N, group_major)
    W_folded = fold_scales(W, bs, ws)
    x_pre = (decode_e4m3(xq) * np.asarray(xs, dtype=np.float32)[:, None]).astype(np.float32)
    assert x_pre.shape == (M, K), f"xq shape {x_pre.shape} != ({M}, {K})"
    steps: list[EmitStep] = []
    y_ref = np.zeros((M, N), np.float64)
    k_off = 0
    for w in widths:
        check_matmul_domain(M, w, N)
        x_part = np.ascontiguousarray(x_pre[:, k_off:k_off + w], np.float32)
        W_part = np.ascontiguousarray(W_folded[k_off:k_off + w, :], np.float32)
        steps.append(EmitStep(emitter="emit_matmul_synth",
                              args={"M": M, "K": w, "N": N},
                              tensors={"input0": x_part, "input1": W_part}))
        y_ref += x_part.astype(np.float64) @ W_part.astype(np.float64)
        k_off += w
    y_ref = y_ref.astype(np.float32)
    plan = EmitPlan(steps=steps, shapes={"M": M, "K": K, "N": N},
                    merge={"kind": "sum", "parts": len(steps)})
    return plan, {"W": W, "W_folded": W_folded, "x_pre": x_pre, "y_ref": y_ref,
                  "widths": widths}


def execute_splitk_plan(plan: EmitPlan, outdir: str | Path,
                        name: str = "proj") -> list[dict]:
    """Emit one NEFF per split-K partition; write each partition's raw inputs.

    Returns a list of {"neff", "in0", "in1", "M", "K", "N"} (one per partition,
    in merge order). The driver runs each and sums the partials (the merge);
    a device-side multi-input add needs a DVE ADD op that is not yet decoded.
    """
    import lift_hip
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    assert plan.merge is not None and plan.merge["kind"] == "sum"
    results = []
    for i, step in enumerate(plan.steps):
        M, K, N = step.args["M"], step.args["K"], step.args["N"]
        sub = out / f"part{i:02d}"
        neff = lift_hip.emit_matmul_synth(outdir=sub, M=M, K=K, N=N,
                                          name=f"{name}_p{i}")
        in0 = sub / "in0"
        in1 = sub / "in1"
        in0.write_bytes(step.tensors["input0"].tobytes())
        in1.write_bytes(step.tensors["input1"].tobytes())
        results.append({"neff": str(neff), "in0": str(in0), "in1": str(in1),
                        "M": M, "K": K, "N": N})
    return results


def execute_plan(plan: EmitPlan, outdir: str | Path, name: str = "proj") -> dict:
    """Run the plan through the class-A emitters; write neff + raw inputs.

    epilogue="fold": one matmul container.
      Returns {"neff": path, "in0": path, "in1": path}.
    epilogue="op": two-container chain (matmul -> elementwise row scale).
      Returns {"chain": [{"emitter", "neff", "in0", "in1"}, ...]} in run
      order; the elementwise step's in0 is None at emit time - the driver
      feeds the matmul's device out0 into it. Input files are raw f32
      (neff_io2 / neurond read bytes, sizes from def.json: matmul
      input0 = M*K*4, input1 = K*N*4; elementwise in0/in1 = n*4).
    """
    import lift_hip

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    if plan.epilogue == "fold":
        assert len(plan.steps) == 1 and plan.steps[0].emitter == "emit_matmul_synth"
        step = plan.steps[0]
        M, K, N = step.args["M"], step.args["K"], step.args["N"]
        neff = lift_hip.emit_matmul_synth(outdir=out, M=M, K=K, N=N, name=name)
        in0 = out / "in0"
        in1 = out / "in1"
        in0.write_bytes(step.tensors["input0"].tobytes())
        in1.write_bytes(step.tensors["input1"].tobytes())
        return {"neff": neff, "in0": in0, "in1": in1}
    # epilogue="op": matmul -> elementwise row-scale chain
    assert len(plan.steps) == 2
    mm, ew = plan.steps
    assert mm.emitter == "emit_matmul_synth" and ew.emitter == "emit_elementwise"
    M, K, N = mm.args["M"], mm.args["K"], mm.args["N"]
    mm_dir = out / "mm"
    mm_neff = lift_hip.emit_matmul_synth(outdir=mm_dir, M=M, K=K, N=N,
                                         name=f"{name}_mm")
    mm_in0 = mm_dir / "in0"
    mm_in1 = mm_dir / "in1"
    mm_in0.write_bytes(mm.tensors["input0"].tobytes())
    mm_in1.write_bytes(mm.tensors["input1"].tobytes())
    n, scale = ew.args["n"], ew.args["scale"]
    ew_dir = out / "ew"
    ew_neff = lift_hip.emit_elementwise(outdir=ew_dir, n=n, scale=scale,
                                        name=f"{name}_ew")
    ew_in1 = ew_dir / "in1"
    ew_in1.write_bytes(ew.tensors["input1"].tobytes())
    return {"chain": [
        {"emitter": "emit_matmul_synth", "neff": mm_neff, "in0": mm_in0, "in1": mm_in1},
        {"emitter": "emit_elementwise", "neff": ew_neff, "in0": None, "in1": ew_in1},
    ]}