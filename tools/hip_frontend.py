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
       partition; the driver runs each and merge_partials() sums the partials
       host-side. The device-side merge (op65 ADD chain over the partials,
       no host round-trip) lives in tools/splitk_merge_synth.py and is
       device-validated (trn1, maxdiff 9.775e-06, bit-identical to the
       host-side merge).

Phase 4 (this module) wires the ops.hip primitives that have existing
class-A emitters (OPS_WIRE + build_op_plan + execute_op_plan):

  rms_norm  -> emit_rmsnorm      cast      -> emit_elementwise
  dequant   -> emit_dequant      softmax   -> emit_softmax
  embed     -> emit_gather

Ops without an emitter (silu/rope/*_quantize) are registered
as unimplemented; build_op_plan raises UnimplementedOpError naming the
emitter work each requires (design doc section 8).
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
    # class-A emitter this kernel wires to (None = unimplemented, see needs)
    emitter: str | None = None
    # for unimplemented ops: what emitter work each requires (design doc 8)
    needs: str = ""


class UnimplementedOpError(RuntimeError):
    """Op parsed from HIP but no class-A emitter exists for it yet."""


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
    # ops.hip (Phase 4 scope; registry entries so the parser stays honest).
    # emitter = class-A emitter this kernel wires to; needs = what an
    # unimplemented op requires (design doc section 8).
    "cast_kernel": KernelSpec("cast_kernel", "scale", "ops.hip",
                              "y = bf16(x * scale[i%width])",
                              emitter="emit_elementwise"),
    "norm_kernel": KernelSpec("norm_kernel", "rmsnorm", "ops.hip",
                              "y = x * rsqrt(mean(x^2)+eps) * w",
                              emitter="emit_rmsnorm"),
    "norm_quantize_kernel": KernelSpec("norm_quantize_kernel", "rmsnorm_quant", "ops.hip",
        "fused rmsnorm + per-row max + E4M3 quant + scale out",
        needs="emit_rmsnorm + quantize direction: DVE row-max reduce (op66 "
              "max twin) + E4M3 encode (BITVEC op81/83 or ACT LUT) + scale "
              "writeback. Engine: DVE + ACT."),
    "residual_kernel": KernelSpec("residual_kernel", "add", "ops.hip",
                                  "state += x",
                                  emitter="emit_residual_add"),
    "residual_scaled_kernel": KernelSpec("residual_scaled_kernel", "scaled_add", "ops.hip",
                                         "state += bf16(x * scale[col])",
                                         emitter="emit_residual_add_scaled"),
    "silu_kernel": KernelSpec("silu_kernel", "silu", "ops.hip",
                               "y = silu(gate) * up",
                               needs="silu(x) = x/(1+exp(-x)): ACT exp pass "
                               "on gate (exp LUT exists - softmax uses it) "
                               "-> DVE add-1 -> DVE div -> DVE mul by up. "
                               "Engine: ACT + DVE. Alt: custom ACT function "
                               "table."),
    "silu_quantize_kernel": KernelSpec("silu_quantize_kernel", "silu_quant", "ops.hip",
                                       "silu + per-row max + E4M3 quant",
                                       needs="silu chain + DVE row-max "
                                       "reduce (op66 max) + E4M3 encode "
                                       "(BITVEC op81/83 or ACT LUT) + scale "
                                       "writeback. Engine: DVE + ACT."),
    "rope_kernel": KernelSpec("rope_kernel", "rope", "ops.hip",
                               "rotate-half sincos in place",
                               emitter="emit_rope"),
    "rope_quantize_kernel": KernelSpec("rope_quantize_kernel", "rope_quant", "ops.hip",
                                       "rope q/k + per-head E4M3 quant of q",
                                       needs="rope chain + per-head max "
                                       "reduce + E4M3 encode of q (k stays "
                                       "bf16). Engine: SP + ACT + DVE."),
    "embed_kernel": KernelSpec("embed_kernel", "gather", "ops.hip",
                                 "row gather by token index",
                                 emitter="emit_gather"),
    # attention.hip - quantize helpers used by projection's run()
    "quantize_kernel": KernelSpec("quantize_kernel", "quantize", "attention.hip"),
    "conversion_kernel": KernelSpec("conversion_kernel", "quantize", "attention.hip"),
}

@dataclass(frozen=True)
class OpWire:
    """Op-kind -> class-A emitter binding (Phase 4 wiring table).

    Covers ops.hip host wrappers plus dequant/softmax, which are host-level
    ops of the qtip/attention paths rather than ops.hip kernels.
    """

    op: str
    emitter: str | None          # class-A emitter, None = unimplemented
    needs: str = ""               # emitter work required when unimplemented


OPS_WIRE: dict[str, OpWire] = {
    # --- wired to existing class-A emitters (device-proven) ---
    "rmsnorm": OpWire("rmsnorm", "emit_rmsnorm"),
    "scale": OpWire("scale", "emit_elementwise"),
    "dequant": OpWire("dequant", "emit_dequant"),
    "softmax": OpWire("softmax", "emit_softmax"),
    "gather": OpWire("gather", "emit_gather"),
    "silu": OpWire("silu", "emit_silu"),
    # --- unimplemented: no class-A emitter yet (design doc section 8) ---
    "rmsnorm_quant": OpWire("rmsnorm_quant", None,
        "emit_rmsnorm + quantize direction: DVE row-max reduce (op66 max "
        "twin) + E4M3 encode (BITVEC op81/83 or ACT LUT) + scale writeback. "
        "Engine: DVE + ACT."),
    "add": OpWire("add", "emit_residual_add"),
    "scaled_add": OpWire("scaled_add", "emit_residual_add_scaled"),
    "silu_quant": OpWire("silu_quant", None,
        "silu chain + DVE row-max reduce (op66 max) + E4M3 encode "
        "(BITVEC op81/83 or ACT LUT) + scale writeback. Engine: DVE + ACT."),
    # rope: host sincos tables + weight-folded rotate-half (tools/rope_synth.py).
    # Interface change vs ops.hip: rope(x, xr, C, S) with xr = h @ fold(W),
    # C/S = per-position cos/sin rows. Chain = mul, mul, add (class A).
    "rope": OpWire("rope", "emit_rope"),
    "rope_quant": OpWire("rope_quant", None,
        "rope chain + per-head max reduce + E4M3 encode of q (k stays "
        "bf16). Engine: SP + ACT + DVE."),
}


def wire_op(op: str) -> OpWire:
    """Look up an op's emitter binding; unknown op fails loudly."""
    try:
        return OPS_WIRE[op]
    except KeyError:
        raise RuntimeError(
            f"hip_frontend: op {op!r} not in OPS_WIRE (registry must be "
            f"updated with the .hip source)") from None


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


# ops.hip host wrappers: each launches one kernel; the wrapper name is the
# unit of analysis (design doc 4.1 step 5). Maps to the OPS_WIRE op kind.
_OPS_HIP_WRAPPERS = {
    "cast_scaled": "scale",
    "rms_norm": "rmsnorm",
    "rms_norm_quantized": "rmsnorm_quant",
    "residual_add_scaled": "scaled_add",
    "rope_quantize": "rope_quant",
    "residual_add": "add",
    "silu_multiply": "silu",
    "silu_multiply_quantized": "silu_quant",
    "rope": "rope",
    "embed": "gather",
    "select_rows": "gather",
}


def extract_ops_hip_ops(src: str) -> list[HipOp]:
    """ops.hip host wrappers present in the source -> op list (fail loud)."""
    found = {}
    for fn, op in _OPS_HIP_WRAPPERS.items():
        if re.search(rf"\bvoid\s+{fn}\s*\(", src):
            found[fn] = op
    if not found:
        raise RuntimeError("ops.hip: no known host wrappers found - parser "
                           "needs updating")
    return [HipOp(kind=op) for op in found.values()]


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
    elif path.name == "ops.hip":
        ops = extract_ops_hip_ops(src)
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
    op: str = ""                 # Phase 4: op kind for single-op plans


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


def merge_partials(partials) -> np.ndarray:
    """Split-K merge: sum the partition partials (merge_projection math).

    Accepts f32 arrays or paths to raw f32 out0 files (one per partition,
    merge order). Returns the summed [M, N] f32 array. The epilogue
    (xs * bs * ws) is already folded into the partitions by
    build_splitk_plan, so the merge is a plain sum. Device-side alternative:
    tools/splitk_merge_synth.py chains op65 ADDs over the partials on-device
    (device-validated: 2 partitions of K=1024, maxdiff 9.775e-06 vs numpy,
    bit-identical to this host-side merge; trn1, target < 1e-4).
    """
    total = None
    for p in partials:
        a = np.asarray(p, dtype=np.float32) if isinstance(p, np.ndarray) \
            else np.fromfile(p, dtype=np.float32)
        total = a.copy() if total is None else total + a
    assert total is not None, "merge_partials: no partials"
    return total


def execute_splitk_plan(plan: EmitPlan, outdir: str | Path,
                        name: str = "proj") -> list[dict]:
    """Emit one NEFF per split-K partition; write each partition's raw inputs.

    Returns a list of {"neff", "in0", "in1", "M", "K", "N"} (one per partition,
    in merge order). The driver runs each and sums the partials with
    merge_partials() (host-side merge) or chains op65 ADDs over them on the
    device (tools/splitk_merge_synth.py, device-side merge).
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

# --------------------------------------------------------------------------
# Phase 4: ops.hip primitives -> existing class-A emitters
#
# rms_norm   -> emit_rmsnorm      (rms_synth.VALIDATED: (M,128), M 128..512)
# cast       -> emit_elementwise  (y = scale*x*w; n <= ~524160)
# dequant    -> emit_dequant      (deq_synth.VALIDATED: M{64,128} x K family)
# softmax    -> emit_softmax      (sf_synth.VALIDATED: 8 shapes)
# gather     -> emit_gather       (gather_synth.VALIDATED: 8 (N,K,M) shapes)
#
# Ops WITHOUT an emitter (silu/rope/*_quantize) are registered
# as unimplemented: build_op_plan raises UnimplementedOpError naming the
# emitter work each needs (OPS_WIRE[*].needs, design doc section 8).
# --------------------------------------------------------------------------


def _rms_domain() -> set:
    import rms_synth
    return set(rms_synth.VALIDATED)


def _softmax_domain() -> set:
    import sf_synth
    return set(sf_synth.VALIDATED)


def _dequant_domain() -> set:
    import deq_synth
    return set(deq_synth.VALIDATED)


def build_rmsnorm_plan(M: int, K: int, eps: float = 1e-6,
                       x: np.ndarray | None = None) -> tuple[EmitPlan, dict]:
    """norm_kernel / rms_norm -> emit_rmsnorm (unweighted form).

    y = x * rsqrt(mean(x^2, axis=-1) + eps). The per-column weight w[d] of
    norm_kernel is NOT in emit_rmsnorm; compose it with emit_elementwise
    (memory 24: rms + g-mul PASS 1.8e-07). x: [M, K] f32 (default: seeded).
    """
    if (M, K) not in _rms_domain():
        raise ValueError(f"hip_frontend: rmsnorm ({M},{K}) outside "
                         f"emit_rmsnorm domain {sorted(_rms_domain())}")
    if x is None:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((M, K)).astype(np.float32)
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    assert x.shape == (M, K), f"x shape {x.shape} != ({M},{K})"
    xf = x.astype(np.float64)
    y_ref = (xf * (1.0 / np.sqrt((xf * xf).mean(axis=1, keepdims=True) + eps))
             ).astype(np.float32)
    step = EmitStep(emitter="emit_rmsnorm", args={"M": M, "K": K, "eps": eps},
                    tensors={"input0": x})
    plan = EmitPlan(steps=[step], shapes={"M": M, "K": K}, op="rmsnorm")
    return plan, {"x": x, "y_ref": y_ref, "eps": eps}


def build_cast_plan(n: int, x: np.ndarray, w: np.ndarray | None = None,
                    scale: float = 1.0) -> tuple[EmitPlan, dict]:
    """cast_kernel / cast_scaled -> emit_elementwise (y = scale*x*w).

    cast_scaled's y = bf16(x * scale[i%width]) maps to emit_elementwise with
    w = the per-column scale tiled to n and scale = 1.0 (the bf16 cast is a
    host boundary cast - design doc risk #7). x, w: [n] f32.
    """
    if n <= 0 or (n + 127) // 128 > 4095:
        raise ValueError(f"hip_frontend: cast n={n} outside emit_elementwise "
                         f"range (1..~524160)")
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32).ravel())
    assert x.shape == (n,), f"x shape {x.shape} != ({n},)"
    if w is None:
        w = np.ones(n, np.float32)
    w = np.ascontiguousarray(np.asarray(w, dtype=np.float32).ravel())
    assert w.shape == (n,), f"w shape {w.shape} != ({n},)"
    y_ref = (x.astype(np.float64) * w.astype(np.float64)
             * np.float64(scale)).astype(np.float32)
    step = EmitStep(emitter="emit_elementwise", args={"n": n, "scale": scale},
                    tensors={"input0": x, "input1": w})
    plan = EmitPlan(steps=[step], shapes={"n": n}, op="scale")
    return plan, {"x": x, "w": w, "y_ref": y_ref, "scale": scale}


def build_dequant_plan(M: int, K: int, q: np.ndarray,
                       s: np.ndarray) -> tuple[EmitPlan, dict]:
    """dequant -> emit_dequant (y = q.cast(f32) * s[col]).

    q: u8 [M, K] quantized weights; s: f32 [K] per-column scale.
    """
    if (M, K) not in _dequant_domain():
        raise ValueError(f"hip_frontend: dequant ({M},{K}) outside "
                         f"emit_dequant domain {sorted(_dequant_domain())}")
    q = np.ascontiguousarray(np.asarray(q, dtype=np.uint8))
    s = np.ascontiguousarray(np.asarray(s, dtype=np.float32).ravel())
    assert q.shape == (M, K), f"q shape {q.shape} != ({M},{K})"
    assert s.shape == (K,), f"s shape {s.shape} != ({K},)"
    y_ref = (q.astype(np.float32).astype(np.float64)
             * s.astype(np.float64)[None, :]).astype(np.float32)
    step = EmitStep(emitter="emit_dequant", args={"M": M, "K": K},
                    tensors={"input0": q, "input1": s})
    plan = EmitPlan(steps=[step], shapes={"M": M, "K": K}, op="dequant")
    return plan, {"q": q, "s": s, "y_ref": y_ref}


def build_softmax_plan(M: int, K: int,
                       x: np.ndarray | None = None) -> tuple[EmitPlan, dict]:
    """softmax -> emit_softmax (rowwise, axis=-1).

    x: [M, K] f32 (default: seeded). y_ref computed in f64 for a tight
    reference (device uses the exp LUT; maxdiff ~1e-6, memory 56).
    """
    if (M, K) not in _softmax_domain():
        raise ValueError(f"hip_frontend: softmax ({M},{K}) outside "
                         f"emit_softmax domain {sorted(_softmax_domain())}")
    if x is None:
        rng = np.random.default_rng(1)
        x = rng.standard_normal((M, K)).astype(np.float32)
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    assert x.shape == (M, K), f"x shape {x.shape} != ({M},{K})"
    xf = x.astype(np.float64)
    e = np.exp(xf - xf.max(axis=1, keepdims=True))
    y_ref = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    step = EmitStep(emitter="emit_softmax", args={"M": M, "K": K},
                    tensors={"input0": x})
    plan = EmitPlan(steps=[step], shapes={"M": M, "K": K}, op="softmax")
    return plan, {"x": x, "y_ref": y_ref}


_OP_BUILDERS = {
    "rmsnorm": lambda p: build_rmsnorm_plan(p["M"], p["K"], p.get("eps", 1e-6),
                                            p.get("x")),
    "scale": lambda p: build_cast_plan(p["n"], p["x"], p.get("w"),
                                       p.get("scale", 1.0)),
    "dequant": lambda p: build_dequant_plan(p["M"], p["K"], p["q"], p["s"]),
    "softmax": lambda p: build_softmax_plan(p["M"], p["K"], p.get("x")),
    "add": lambda p: build_add_plan(p["n"], p["a"], p["b"]),
    "scaled_add": lambda p: build_scaled_add_plan(p["n"], p["a"], p["b"],
                                                   p["scale"], p.get("width")),
    "gather": lambda p: build_gather_plan(p["N"], p["K"], p["M"],
                                           p["table"], p["indices"]),
    "silu": lambda p: build_silu_plan(p["n"], p["gate"], p["up"]),
    "rope": lambda p: build_rope_plan(p["x"], p["xr"], p["positions"],
                                      p.get("theta", 1e6)),
}


def build_rope_plan(x, xr, positions, theta: float = 1e6
                    ) -> tuple[EmitPlan, dict]:
    """rope_kernel -> 3-container chain (tools/rope_synth.py):
        t1 = x * C  (emit_elementwise), t2 = xr * S (emit_elementwise),
        y = t1 + t2 (emit_residual_add).
    x [rows, heads*128] = projection output, xr = the same projection with
    rope_synth.fold_rot_weights(W) (= rot_half(x) exactly). positions [R]
    (R <= rows; padded rows get zero tables). C/S built host-side.
    Device-verified (tools/direct_ops_device.py): rows 64, R 16, pos to
    131071, maxabs 6.4e-07 vs the HIP rope math.
    """
    import rope_synth
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    xr = np.ascontiguousarray(np.asarray(xr, dtype=np.float32))
    if x.shape != xr.shape or x.ndim != 2 or x.shape[1] % rope_synth.HEAD_DIM:
        raise ValueError(f"hip_frontend: rope x/xr shapes {x.shape}/{xr.shape}")
    rows, width = x.shape
    n = rows * width
    if n not in rope_synth.VALIDATED:
        raise ValueError(f"hip_frontend: rope n={n} outside {sorted(rope_synth.VALIDATED)}")
    C, S = rope_synth.rope_tables(positions, theta, heads=width // rope_synth.HEAD_DIM,
                                  rows=rows)
    pos = np.asarray(positions)
    y_ref = np.zeros((rows, width), np.float32)
    y_ref[:len(pos)] = rope_synth.rope_ref(x[:len(pos)], pos, theta)
    steps = [EmitStep("emit_elementwise", {"n": n, "scale": 1.0},
                      {"input0": x.ravel(), "input1": C.ravel()}),
             EmitStep("emit_elementwise", {"n": n, "scale": 1.0},
                      {"input0": xr.ravel(), "input1": S.ravel()}),
             EmitStep("emit_residual_add", {"n": n},
                      {"input0": None, "input1": None})]  # device: t1, t2
    plan = EmitPlan(steps=steps, shapes={"rows": rows, "width": width, "n": n}, op="rope")
    return plan, {"C": C, "S": S, "y_ref": y_ref}


def build_add_plan(n: int, a, b) -> tuple[EmitPlan, dict]:
    """residual_add: y = a + b (op65 DVE ADD 0x8004, single container).

    RMW contract (memory 35): output0 is a separate HBM variable. Runtime
    state += x feeds input0=state, input1=x, reads output0, then
    state <- output0 (copy or buffer swap). Never alias state as input and
    output (in-stream write-then-read races).
    """
    import resadd_synth
    resadd_synth.check_domain(n)
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    b = np.ascontiguousarray(np.asarray(b, dtype=np.float32))
    if a.shape != (n,) or b.shape != (n,):
        raise ValueError(f"hip_frontend: add a/b shape {a.shape}/{b.shape} "
                         f"!= ({n},)")
    y_ref = resadd_synth.residual_add_ref(a, b)
    step = EmitStep(emitter="emit_residual_add", args={"n": n},
                    tensors={"input0": a, "input1": b})
    plan = EmitPlan(steps=[step], shapes={"n": n}, op="add")
    return plan, {"a": a, "b": b, "y_ref": y_ref}


def build_scaled_add_plan(n: int, a, b, scale, width: int | None = None
                          ) -> tuple[EmitPlan, dict]:
    """residual_add_scaled: y = a + b*scale[col], two-container chain.

    mul: t = b * s_tiled (ew MULT) -> add: y = a + t (op65 ADD).
    s_tiled = per-column scale tiled to n (n = rows*width), or scalar
    broadcast. Ping-pong via HBM: mul output0 feeds add input1.
    """
    import resadd_synth
    resadd_synth.check_domain(n)
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    b = np.ascontiguousarray(np.asarray(b, dtype=np.float32))
    if a.shape != (n,) or b.shape != (n,):
        raise ValueError(f"hip_frontend: scaled_add a/b shape "
                         f"{a.shape}/{b.shape} != ({n},)")
    s_tiled = resadd_synth.tile_scale(scale, n, width)
    y_ref = resadd_synth.residual_add_scaled_ref(a, b, scale, width)
    step = EmitStep(emitter="emit_residual_add_scaled",
                    args={"n": n, "scale": scale, "width": width},
                    tensors={"input0": a, "input1": b, "s_tiled": s_tiled})
    plan = EmitPlan(steps=[step], shapes={"n": n, "width": width or 0},
                    op="scaled_add")
    return plan, {"a": a, "b": b, "s_tiled": s_tiled, "y_ref": y_ref}


def build_gather_plan(N: int, K: int, M: int, table: np.ndarray,
                      indices: np.ndarray) -> tuple[EmitPlan, dict]:
    """embed_kernel / embed / select_rows -> emit_gather.

    y[M, K] = table[indices[M], :]: table [N, K] f32, indices [M] int32.
    gather_synth.VALIDATED = 8 byte-exact (N,K,M) shapes; M=256 is a
    distinct code path (guarded out).
    """
    import gather_synth
    if not gather_synth.validated(N, K, M):
        raise ValueError(f"hip_frontend: gather (N={N}, K={K}, M={M}) outside "
                         f"emit_gather domain {sorted(gather_synth.VALIDATED)}")
    table = np.ascontiguousarray(np.asarray(table, dtype=np.float32))
    indices = np.ascontiguousarray(np.asarray(indices, dtype=np.int32).ravel())
    assert table.shape == (N, K), f"table shape {table.shape} != ({N},{K})"
    assert indices.shape == (M,), f"indices shape {indices.shape} != ({M},)"
    y_ref = table[indices].astype(np.float32)
    step = EmitStep(emitter="emit_gather", args={"N": N, "K": K, "M": M},
                    tensors={"input0": table, "input1": indices})
    plan = EmitPlan(steps=[step], shapes={"N": N, "K": K, "M": M}, op="gather")
    return plan, {"table": table, "indices": indices, "y_ref": y_ref}


def build_silu_plan(n: int, gate, up) -> tuple[EmitPlan, dict]:
    """silu_kernel / silu_multiply -> emit_silu: y = silu(gate) * up.

    silu_synth.VALIDATED = {1024, 4096, 8192} device-proven sizes. Chain:
    gate-DMA -> memset(bias=0) -> ACT sigmoid (func 5) -> MULT(gate,sig) ->
    MULT(silu,up) -> out-DMA. input0 = gate, input1 = up, output0 = y
    (separate buffer; RMW ping-pong contract, memory 35).
    """
    import silu_synth
    if n not in silu_synth.VALIDATED:
        raise ValueError(f"hip_frontend: silu n={n} outside emit_silu domain "
                         f"{sorted(silu_synth.VALIDATED)}")
    gate = np.ascontiguousarray(np.asarray(gate, dtype=np.float32))
    up = np.ascontiguousarray(np.asarray(up, dtype=np.float32))
    if gate.shape != (n,) or up.shape != (n,):
        raise ValueError(f"hip_frontend: silu gate/up shape {gate.shape}/"
                         f"{up.shape} != ({n},)")
    g64 = gate.astype(np.float64)
    y_ref = (g64 / (1.0 + np.exp(-g64)) * up.astype(np.float64)
             ).astype(np.float32)
    step = EmitStep(emitter="emit_silu", args={"n": n},
                    tensors={"input0": gate, "input1": up})
    plan = EmitPlan(steps=[step], shapes={"n": n}, op="silu")
    return plan, {"gate": gate, "up": up, "y_ref": y_ref}


def build_op_plan(op: str, **params) -> tuple[EmitPlan, dict]:
    """Dispatch an op kind to its plan builder; unimplemented ops raise.

    op: a key of OPS_WIRE. params: builder kwargs (M/K/n/x/q/s/eps/scale/w).
    """
    w = wire_op(op)
    if w.emitter is None:
        raise UnimplementedOpError(
            f"hip_frontend: op {op!r} has no class-A emitter yet. "
            f"Emitter work required: {w.needs}")
    try:
        builder = _OP_BUILDERS[op]
    except KeyError:
        raise RuntimeError(
            f"hip_frontend: op {op!r} wired to {w.emitter} but has no plan "
            f"builder (add one to _OP_BUILDERS)") from None
    return builder(params)


# Raw input file layout per emitter (name -> dtype). execute_op_plan writes
# each tensor as raw bytes in this order; sizes come from the emitter's
# def.json (rmsnorm/softmax input0 = M*K*4; dequant input0 = M*K u8,
# input1 = K*4; elementwise input0/1 = n*4).
_OP_INPUT_DTYPES = {
    "emit_rmsnorm": {"input0": "f32"},
    "emit_softmax": {"input0": "f32"},
    "emit_dequant": {"input0": "u8", "input1": "f32"},
    "emit_elementwise": {"input0": "f32", "input1": "f32"},
    "emit_residual_add": {"input0": "f32", "input1": "f32"},
    "emit_matmul_synth": {"input0": "f32", "input1": "f32"},
    "emit_gather": {"input0": "f32", "input1": "i32"},
    "emit_silu": {"input0": "f32", "input1": "f32"},
}
_DTYPE_NP = {"f32": np.float32, "u8": np.uint8, "i32": np.int32}


def execute_op_plan(plan: EmitPlan, outdir: str | Path,
                    name: str = "op") -> dict:
    """Emit a single-step ops plan; write neff + raw inputs.

    Returns {"neff": path, "inputs": {name: path}, "dtypes": {name: dtype}}.
    The driver feeds these to neurond/neuronctl (input order = input0,
    input1, ...) and compares out0 against the plan's y_ref.
    """
    import lift_hip
    assert len(plan.steps) == 1, "execute_op_plan handles single-step plans"
    step = plan.steps[0]
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    fn = getattr(lift_hip, step.emitter)
    neff = fn(outdir=out, name=name, **step.args)
    dtypes = _OP_INPUT_DTYPES[step.emitter]
    inputs = {}
    for iname, dt in dtypes.items():
        t = step.tensors[iname]
        p = out / iname
        p.write_bytes(np.ascontiguousarray(t, _DTYPE_NP[dt]).tobytes())
        inputs[iname] = p
    return {"neff": neff, "inputs": inputs, "dtypes": dtypes,
            "op": plan.op, "shapes": plan.shapes}


def execute_scaled_add_plan(plan: EmitPlan, outdir: str | Path,
                            name: str = "resadd_scaled") -> dict:
    """Emit the residual_add_scaled two-container chain; write raw inputs.

    Returns {"chain": [mul_neff, add_neff], "inputs": {a,b,s_tiled}, ...}.
    Driver feed order: mul(input1=b, input1=s_tiled) -> t;
    add(input0=a, input1=t) -> y. Compare y against the plan's y_ref.
    """
    import lift_hip
    assert len(plan.steps) == 1 and plan.op == "scaled_add"
    step = plan.steps[0]
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    r = lift_hip.emit_residual_add_scaled(outdir=out, name=name, **step.args)
    inputs = {}
    for iname in ("input0", "input1", "s_tiled"):
        p = out / f"{iname}.f32"
        p.write_bytes(np.ascontiguousarray(step.tensors[iname],
                                           np.float32).tobytes())
        inputs[iname] = p
    return {"chain": [r["mul"], r["add"]], "inputs": inputs,
            "op": plan.op, "shapes": plan.shapes}
