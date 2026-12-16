#!/usr/bin/env python3
"""HIP frontend Phase 1+2 test: parse -> Matmul IR -> NEFF -> numpy compare.

Design doc 5, Phase 2 exit criterion: HIP math (numpy reference of the
projection.hip kernel formula) vs NEFF output, shape M=64 K=384 N=128,
no cc/jax in the emit path.

Local part (this script):
  1. parser: projection.hip + ops.hip, registry coverage, op extraction
  2. fp8 E4M3 / bf16 codec round-trips (all 256 bytes + known vectors)
  3. reconstruct_weights unit test (group-major + row-major)
  4. synthetic quantized projection -> emit NEFF + raw inputs + y_ref

Device part (tools/hip_frontend_device.sh):
  neuronctl run proj.neff in0 in1 -> out0; compare vs y_ref, maxdiff < 1e-4.

Run: python3 tools/hip_frontend_test.py [outdir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import hip_frontend as hf  # noqa: E402

REPO = TOOLS.parent
M, K, N = 64, 384, 128
MAXDIFF_TARGET = 1e-4


def fail(msg: str) -> None:
    raise AssertionError(msg)


# ---------------------------------------------------------------- phase 1


def test_parser() -> None:
    res = hf.parse_hip_file(REPO / "runtime/src/projection.hip")
    expected = {"fused_projection", "tiled_projection", "pipelined_projection",
                "sorted_projection", "sorted_lds_gemm", "lane_projection",
                "reconstruct_kernel", "sorted_lds_reconstruct", "merge_projection",
                "scale_output"}
    if not expected.issubset(set(res.kernels)):
        fail(f"projection.hip kernels missing: {expected - set(res.kernels)}")
    if len(res.ops) != 1 or res.ops[0].kind != "matmul":
        fail(f"projection.hip did not yield one matmul op: {res.ops}")
    op = res.ops[0]
    if (op.M, op.K, op.N) != ("rows", "p.in", "p.out"):
        fail(f"op shape params wrong: {op}")
    if not op.group_major:
        fail("expected group-major default code layout")
    # geometry table: 14 pipelined modes
    if len(res.geometries) != 14:
        fail(f"expected 14 pipeline geometries, got {len(res.geometries)}")
    g = res.geometries["PipelinedR4K128"]
    if g != (128, 64, 1024, 4):
        fail(f"PipelinedR4K128 geometry wrong: {g}")
    # every launched kernel is registered (launch extraction is informational)
    launched = {name for name, _ in res.launches}
    unknown = launched - set(hf.KERNELS)
    if unknown:
        fail(f"launched kernels not in registry: {unknown}")

    res2 = hf.parse_hip_file(REPO / "runtime/src/ops.hip")
    expected_ops = {"cast_kernel", "norm_kernel", "norm_quantize_kernel",
                    "residual_kernel", "residual_scaled_kernel", "silu_kernel",
                    "silu_quantize_kernel", "rope_kernel", "rope_quantize_kernel",
                    "embed_kernel"}
    if not expected_ops.issubset(set(res2.kernels)):
        fail(f"ops.hip kernels missing: {expected_ops - set(res2.kernels)}")
    print(f"[parser] projection.hip: {len(res.kernels)} kernels, "
          f"{len(res.geometries)} geometries, op={res.ops[0].kind} "
          f"({res.ops[0].M},{res.ops[0].K},{res.ops[0].N}) OK")
    print(f"[parser] ops.hip: {len(res2.kernels)} kernels OK")


# ---------------------------------------------------------------- phase 2a


def test_codecs() -> None:
    # all 256 E4M3 bytes round-trip: encode(decode(b)) == b
    b = np.arange(256, dtype=np.uint8)
    dec = hf.decode_e4m3(b)
    enc = hf.encode_e4m3(dec)
    bad = np.flatnonzero(enc != b)
    if bad.size:
        fail(f"e4m3 round-trip failed at bytes {bad.tolist()}")
    # known vectors (runtime verify_device source list + RNE cases)
    f32 = np.float32
    cases = [
        (448.0, 0x7E), (1000.0, 0x7E), (-0.0, 0x80), (1.0625, 0x38),
        (np.inf, 0x7E), (-np.inf, 0xFE),
        (f32(np.finfo(f32).max), 0x7E), (f32(-np.finfo(f32).max), 0xFE),
        (f32(np.nan), 0x7F), (f32(-np.nan), 0xFF),
        (2.0 ** -6, 0x08), (2.0 ** -7, 0x04), (2.0 ** -9, 0x01), (1.0, 0x38),
        (-1.0, 0xB8), (0.0, 0x00),
    ]
    for v, want in cases:
        got = int(hf.encode_e4m3(np.array([v], dtype=f32))[0])
        if got != want:
            fail(f"encode_e4m3({v}) = {got:#04x}, want {want:#04x}")
    # decode spot checks
    if hf.decode_e4m3(np.array([0x7E], np.uint8))[0] != 448.0:
        fail("decode 0x7e != 448")
    if not np.isnan(hf.decode_e4m3(np.array([0x7F], np.uint8))[0]):
        fail("decode 0x7f not NaN")
    # bf16 round-trip: relative error <= 2^-8
    rng = np.random.default_rng(7)
    x = rng.standard_normal(4096).astype(f32)
    rt = hf.bf16_to_f32(hf.f32_to_bf16(x))
    rel = np.abs(rt - x) / np.maximum(np.abs(x), 1e-30)
    if rel.max() > 2.0 ** -7:
        fail(f"bf16 round-trip rel err {rel.max()}")
    # quantize_rows: zero row -> scale 1, q 0; max row -> scale = m/448
    xq, xs = hf.quantize_rows(np.zeros((2, 8), f32))
    if xs[0] != 1.0 or xq.any():
        fail("zero-row quantize wrong")
    row = np.array([[1.0] * 8 + [448.0]], f32)
    xq, xs = hf.quantize_rows(row)
    if abs(xs[0] - 1.0) > 1e-12 or xq[0, 8] != 0x7E:
        fail(f"max-row quantize wrong: xs={xs}, q={xq}")
    print("[codecs] e4m3 round-trip 256/256, known vectors, bf16, quantize_rows OK")


def test_reconstruct() -> None:
    rng = np.random.default_rng(11)
    G, Nn = 6, 5
    Kk = G * 8
    codes_gm = rng.integers(0, 65536, size=(G, Nn), dtype=np.uint16)
    book = rng.integers(0, 126, size=(65536, 8), dtype=np.uint8)  # avoid NaN bytes
    W = hf.reconstruct_weights(codes_gm, book, Kk, Nn, group_major=True)
    # spot check: W[8g+j, n] == decode(book[codes[g,n], j])
    for _ in range(20):
        g, n = int(rng.integers(0, G)), int(rng.integers(0, Nn))
        j = int(rng.integers(0, 8))
        code = int(codes_gm[g, n])
        want = hf.decode_e4m3(np.array([book[code, j]], np.uint8))[0]
        got = float(W[8 * g + j, n])
        if not ((got == want) or (np.isnan(got) and np.isnan(want))):
            fail(f"reconstruct mismatch at ({8*g+j},{n}): {got} != {want}")
    # row-major layout: codes[n, g]
    codes_rm = np.ascontiguousarray(codes_gm.T)
    W2 = hf.reconstruct_weights(codes_rm, book, Kk, Nn, group_major=False)
    if not np.array_equal(W, W2):
        fail("row-major reconstruct != group-major")
    # scale fold
    ws = rng.standard_normal(Nn).astype(np.float32)
    Wf = hf.fold_scales(W, 0.25, ws)
    if not np.allclose(Wf[:, 3], W[:, 3] * 0.25 * ws[3], rtol=1e-6):
        fail("fold_scales wrong")
    print("[reconstruct] group-major + row-major + fold OK")


# ---------------------------------------------------------------- phase 2b


def build_test_projection(outdir: Path) -> dict:
    """Synthetic quantized projection in the projection.hip storage format.

    Weights: piecewise-constant over k-groups of 8 (one code per group),
    E4M3-quantized; codebook[c] = byte c repeated 8x (a valid 65536x8 book).
    Activations: bf16 -> quantize_rows (per-row max E4M3).
    """
    rng = np.random.default_rng(2026)
    G = K // 8
    # --- weights: codes + codebook -------------------------------------
    W_grouped = rng.standard_normal((G, N)).astype(np.float32)
    Wq = hf.encode_e4m3(W_grouped)                      # u8 bytes [G, N]
    codebook = np.zeros((65536, 8), np.uint8)
    codebook[np.arange(256), :] = np.arange(256, dtype=np.uint8)[:, None]
    codes = Wq.astype(np.uint16)                        # code c -> byte c
    bs = 0.5
    ws = (0.5 + rng.random(N)).astype(np.float32)       # positive col scales
    # --- activations ----------------------------------------------------
    x_bf = hf.f32_to_bf16(rng.standard_normal((M, K)).astype(np.float32))
    x = hf.bf16_to_f32(x_bf)
    xq, xs = hf.quantize_rows(x)
    # --- plan + reference ------------------------------------------------
    plan, ref = hf.build_projection_plan(M, K, N, codes, codebook, bs, ws,
                                          xq, xs, group_major=True)
    # HIP-faithful reference: (xq @ W_recon) * xs * bs * ws  (f64 accumulate)
    W_recon = ref["W"]
    y_hip = (hf.decode_e4m3(xq).astype(np.float64) @ W_recon.astype(np.float64))
    y_hip *= xs.astype(np.float64)[:, None]
    y_hip *= bs
    y_hip *= ws.astype(np.float64)[None, :]
    y_hip = y_hip.astype(np.float32)
    d = np.abs(y_hip - ref["y_ref"].astype(np.float64)).max()
    if d > 1e-4:
        fail(f"folded vs HIP-form reference diverge: {d}")
    # reconstruct round-trip must be exact (codebook[c] = byte c)
    if not np.array_equal(W_recon, hf.decode_e4m3(Wq).astype(np.float32)
                          .repeat(8, axis=0)):
        fail("reconstruct round-trip not exact")
    # --- emit -------------------------------------------------------------
    paths = hf.execute_plan(plan, outdir, name="proj")
    y_ref = ref["y_ref"]
    np.save(outdir / "y_ref.npy", y_ref)
    manifest = {
        "M": M, "K": K, "N": N, "bs": bs,
        "maxdiff_target": MAXDIFF_TARGET,
        "y_ref_shape": list(y_ref.shape),
        "files": {k: str(v) for k, v in paths.items()},
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[e2e] emitted {paths['neff']} ({paths['neff'].stat().st_size} bytes)")
    print(f"[e2e] in0={M*K*4}B in1={K*N*4}B y_ref {y_ref.shape} "
          f"range [{y_ref.min():.3f}, {y_ref.max():.3f}]")
    return manifest


# ---------------------------------------------------------------- phase 3


def build_test_projection_op(outdir: Path) -> dict:
    """Phase 3: row-scale epilogue as an explicit op (epilogue="op").

    matmul on decode(xq) (no xs) -> emit_elementwise y = y_raw * xs[row],
    the scale_output kernel's y[i] *= xs[i // N] as a device op. y_ref must
    equal the HIP-form reference (xq @ W) * xs * bs * ws, and the
    apply_row_scale helper must reproduce the same epilogue.
    """
    rng = np.random.default_rng(2027)
    G = K // 8
    W_grouped = rng.standard_normal((G, N)).astype(np.float32)
    Wq = hf.encode_e4m3(W_grouped)
    codebook = np.zeros((65536, 8), np.uint8)
    codebook[np.arange(256), :] = np.arange(256, dtype=np.uint8)[:, None]
    codes = Wq.astype(np.uint16)
    bs = 0.5
    ws = (0.5 + rng.random(N)).astype(np.float32)
    x_bf = hf.f32_to_bf16(rng.standard_normal((M, K)).astype(np.float32))
    x = hf.bf16_to_f32(x_bf)
    xq, xs = hf.quantize_rows(x)
    plan, ref = hf.build_projection_plan(M, K, N, codes, codebook, bs, ws,
                                         xq, xs, group_major=True, epilogue="op")
    if plan.epilogue != "op" or len(plan.steps) != 2:
        fail(f"op plan wrong: epilogue={plan.epilogue} steps={len(plan.steps)}")
    # HIP-faithful reference (f64): (xq @ W_recon) * xs * bs * ws
    W_recon = ref["W"]
    y_hip = (hf.decode_e4m3(xq).astype(np.float64) @ W_recon.astype(np.float64))
    y_hip *= xs.astype(np.float64)[:, None]
    y_hip *= bs
    y_hip *= ws.astype(np.float64)[None, :]
    y_hip = y_hip.astype(np.float32)
    d = np.abs(y_hip - ref["y_ref"].astype(np.float64)).max()
    if d > 1e-4:
        fail(f"op epilogue vs HIP-form reference diverge: {d}")
    # apply_row_scale + row_scale_broadcast must reproduce the op epilogue
    y_raw = (hf.decode_e4m3(xq).astype(np.float64) @ W_recon.astype(np.float64)
             ).astype(np.float32)
    y_ep = hf.apply_row_scale(y_raw, xs)
    y_ep *= np.float32(bs)
    y_ep *= ws.astype(np.float32)[None, :]
    if np.abs(y_ep - ref["y_ref"]).max() > 1e-4:
        fail("apply_row_scale epilogue != op y_ref")
    # the elementwise input1 must be xs tiled over columns
    xb = ref["xs_bcast"]
    if xb.shape != (M * N,) or not np.array_equal(xb, np.repeat(xs, N)):
        fail("row_scale_broadcast wrong")
    # emit the two-container chain
    paths = hf.execute_plan(plan, outdir, name="projop")
    y_ref = ref["y_ref"]
    np.save(outdir / "y_ref.npy", y_ref)
    manifest = {
        "M": M, "K": K, "N": N, "bs": bs,
        "epilogue": "op",
        "maxdiff_target": MAXDIFF_TARGET,
        "y_ref_shape": list(y_ref.shape),
        "chain": [{k: (str(v) if v is not None else None) for k, v in s.items()}
                  for s in paths["chain"]],
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[e2e-op] emitted chain: "
          f"{[Path(s['neff']).name for s in paths['chain']]}")
    print(f"[e2e-op] mm in0={M*K*4}B in1={K*N*4}B ew n={M*N} "
          f"y_ref range [{y_ref.min():.3f}, {y_ref.max():.3f}]")
    return manifest


def build_test_splitk(outdir: Path, M: int = 64, K: int = 1024,
                      N: int = 128) -> dict:
    """Phase 3: split-K projection -> N partition NEFFs + merged y_ref.

    K=1024 with split_width=512 -> 2 partitions of 512 (both device-proven
    buckets: 64_512_128). The merge is the sum of the partials; y_ref is the
    f64 sum, checked against the HIP-form reference (xq @ W) * xs * bs * ws.
    """
    rng = np.random.default_rng(202601)
    G = K // 8
    W_grouped = rng.standard_normal((G, N)).astype(np.float32)
    Wq = hf.encode_e4m3(W_grouped)
    codebook = np.zeros((65536, 8), np.uint8)
    codebook[np.arange(256), :] = np.arange(256, dtype=np.uint8)[:, None]
    codes = Wq.astype(np.uint16)
    bs = 0.5
    ws = (0.5 + rng.random(N)).astype(np.float32)
    x_bf = hf.f32_to_bf16(rng.standard_normal((M, K)).astype(np.float32))
    x = hf.bf16_to_f32(x_bf)
    xq, xs = hf.quantize_rows(x)
    plan, ref = hf.build_splitk_plan(M, K, N, codes, codebook, bs, ws, xq, xs)
    # HIP-faithful reference (f64): (xq @ W_recon) * xs * bs * ws
    W_recon = ref["W"]
    y_hip = (hf.decode_e4m3(xq).astype(np.float64) @ W_recon.astype(np.float64))
    y_hip *= xs.astype(np.float64)[:, None]
    y_hip *= bs
    y_hip *= ws.astype(np.float64)[None, :]
    y_hip = y_hip.astype(np.float32)
    d = np.abs(y_hip - ref["y_ref"].astype(np.float64)).max()
    if d > 1e-4:
        fail(f"split-K sum vs HIP-form reference diverge: {d}")
    # row-scale epilogue helper must equal the fold
    y_ep = hf.apply_row_scale(
        (hf.decode_e4m3(xq).astype(np.float64) @ W_recon.astype(np.float64)
         ).astype(np.float32), xs)
    y_ep *= np.float32(bs)
    y_ep *= ws.astype(np.float32)[None, :]
    if np.abs(y_ep - ref["y_ref"]).max() > 1e-4:
        fail("apply_row_scale epilogue != folded y_ref")
    # emit one NEFF per partition
    parts = hf.execute_splitk_plan(plan, outdir, name="proj")
    y_ref = ref["y_ref"]
    np.save(outdir / "y_ref.npy", y_ref)
    manifest = {
        "M": M, "K": K, "N": N, "bs": bs,
        "split_width": hf.SPLIT_WIDTH,
        "parts": plan.merge["parts"],
        "widths": ref["widths"],
        "maxdiff_target": MAXDIFF_TARGET,
        "y_ref_shape": list(y_ref.shape),
        "part_files": parts,
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[splitk] {plan.merge['parts']} partitions widths={ref['widths']} "
          f"-> {[Path(p['neff']).name for p in parts]}")
    print(f"[splitk] y_ref {y_ref.shape} range [{y_ref.min():.3f}, "
          f"{y_ref.max():.3f}]")
    return manifest


def test_ops_wiring() -> None:
    """Phase 4: ops.hip parse -> OPS_WIRE coverage + plan builders + guards."""
    res = hf.parse_hip_file(REPO / "runtime/src/ops.hip")
    kinds = {op.kind for op in res.ops}
    expected = {"scale", "rmsnorm", "rmsnorm_quant", "add", "scaled_add",
                "silu", "silu_quant", "rope", "rope_quant", "gather"}
    if not expected.issubset(kinds):
        fail(f"ops.hip ops missing: {expected - kinds}")
    # every parsed op kind has a wire entry
    for k in kinds:
        hf.wire_op(k)
    # wired ops bind to class-A emitters
    wired = {op: w.emitter for op, w in hf.OPS_WIRE.items() if w.emitter}
    if wired != {"rmsnorm": "emit_rmsnorm", "scale": "emit_elementwise",
                 "dequant": "emit_dequant", "softmax": "emit_softmax",
                 "add": "emit_residual_add",
                 "scaled_add": "emit_residual_add_scaled",
                 "gather": "emit_gather", "silu": "emit_silu",
                 "rope": "emit_rope"}:
        fail(f"unexpected wired set: {wired}")
    # unimplemented ops raise UnimplementedOpError with a needs message
    for op in ("silu_quant", "rope_quant", "rmsnorm_quant"):
        try:
            hf.build_op_plan(op, M=128, K=128)
        except hf.UnimplementedOpError as e:
            if "Emitter work required" not in str(e):
                fail(f"unimplemented error lacks needs: {e}")
        else:
            fail(f"op {op} should be unimplemented")
    # plan builders: y_ref vs independent numpy
    rng = np.random.default_rng(7)
    M, K = 128, 128
    x = rng.standard_normal((M, K)).astype(np.float32)
    plan, ref = hf.build_rmsnorm_plan(M, K, eps=1e-6, x=x)
    xf = x.astype(np.float64)
    y = (xf / np.sqrt((xf * xf).mean(axis=1, keepdims=True) + 1e-6)).astype(np.float32)
    if np.abs(y - ref["y_ref"]).max() > 0:
        fail("rmsnorm y_ref mismatch")
    n = 1024
    xc = rng.standard_normal(n).astype(np.float32)
    wc = (0.5 + rng.random(n)).astype(np.float32)
    plan, ref = hf.build_cast_plan(n, xc, wc, scale=2.0)
    y = (xc * wc * 2.0).astype(np.float32)
    if np.abs(y - ref["y_ref"]).max() > 1e-5:
        fail("cast y_ref mismatch")
    q = rng.integers(0, 256, (M, K)).astype(np.uint8)
    s = (0.25 + rng.random(K)).astype(np.float32)
    plan, ref = hf.build_dequant_plan(M, K, q, s)
    y = (q.astype(np.float32) * s[None, :]).astype(np.float32)
    if np.abs(y - ref["y_ref"]).max() > 0:
        fail("dequant y_ref mismatch")
    plan, ref = hf.build_softmax_plan(M, K, x=x)
    xf = x.astype(np.float64)
    e = np.exp(xf - xf.max(axis=1, keepdims=True))
    y = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    if np.abs(y - ref["y_ref"]).max() > 1e-6:
        fail("softmax y_ref mismatch")
    # residual_add / residual_add_scaled plan builders
    n = 1024
    ra = rng.standard_normal(n).astype(np.float32)
    rb = rng.standard_normal(n).astype(np.float32)
    plan, ref = hf.build_op_plan("add", n=n, a=ra, b=rb)
    y = (ra + rb).astype(np.float32)
    if np.abs(y - ref["y_ref"]).max() > 0:
        fail("add y_ref mismatch")
    width = 256
    rsc = rng.standard_normal(width).astype(np.float32)
    plan, ref = hf.build_op_plan("scaled_add", n=n, a=ra, b=rb, scale=rsc,
                                  width=width)
    s_tiled = np.tile(rsc, n // width)
    y = (ra + rb * s_tiled).astype(np.float32)
    if np.abs(y - ref["y_ref"]).max() > 0:
        fail("scaled_add y_ref mismatch")
    # scalar scale broadcast
    plan, ref = hf.build_op_plan("scaled_add", n=n, a=ra, b=rb, scale=2.5)
    y = (ra + rb * 2.5).astype(np.float32)
    if np.abs(y - ref["y_ref"]).max() > 0:
        fail("scaled_add scalar y_ref mismatch")
    # gather (embed / select_rows): y[M, K] = table[indices[M], :]
    Nn, Kn, Mn = 256, 128, 64
    table = rng.standard_normal((Nn, Kn)).astype(np.float32)
    idx = rng.integers(0, Nn, Mn).astype(np.int32)
    plan, ref = hf.build_op_plan("gather", N=Nn, K=Kn, M=Mn, table=table,
                                  indices=idx)
    y = table[idx]
    if np.abs(y - ref["y_ref"]).max() > 0:
        fail("gather y_ref mismatch")
    try:
        hf.build_op_plan("gather", N=256, K=128, M=256,
                         table=np.zeros((256, 128), np.float32),
                         indices=np.zeros(256, np.int32))
    except ValueError:
        pass
    else:
        fail("gather M=256 should raise (distinct code path)")
    # silu: y = silu(gate) * up
    import silu_synth
    ns = sorted(silu_synth.VALIDATED)[0]
    gate = rng.standard_normal(ns).astype(np.float32)
    up = rng.standard_normal(ns).astype(np.float32)
    plan, ref = hf.build_op_plan("silu", n=ns, gate=gate, up=up)
    g64 = gate.astype(np.float64)
    y = (g64 / (1.0 + np.exp(-g64)) * up.astype(np.float64)).astype(np.float32)
    if np.abs(y - ref["y_ref"]).max() > 0:
        fail("silu y_ref mismatch")
    try:
        hf.build_op_plan("silu", n=2048, gate=np.zeros(2048, np.float32),
                         up=np.zeros(2048, np.float32))
    except ValueError:
        pass
    else:
        fail("silu n=2048 should raise (outside VALIDATED)")
    # domain guards
    try:
        hf.build_op_plan("add", n=128, a=np.zeros(128, np.float32),
                         b=np.zeros(128, np.float32))
    except ValueError:
        pass
    else:
        fail("add n=128 should raise (template A requires n>128)")
    # domain guards
    try:
        hf.build_rmsnorm_plan(64, 64)
    except ValueError:
        pass
    else:
        fail("rmsnorm (64,64) should raise")
    try:
        hf.build_softmax_plan(128, 192)
    except ValueError:
        pass
    else:
        fail("softmax (128,192) should raise")
    print(f"[ops] {len(res.ops)} ops parsed, {len(wired)} wired, "
          f"{len(hf.OPS_WIRE) - len(wired)} unimplemented, builders OK")


def build_test_ops(outdir: Path) -> dict:
    """Phase 4: emit the wired ops for device validation.

    rmsnorm (128,128), dequant (128,128), softmax (128,128), cast (n=1024):
    all inside device-validated emitter domains. Writes per-op dirs with
    neff + raw inputs + y_ref.npy + manifest.json for the device driver.
    """
    rng = np.random.default_rng(42)
    M, K = 128, 128
    ops_out = {}
    # rmsnorm
    x = rng.standard_normal((M, K)).astype(np.float32)
    plan, ref = hf.build_rmsnorm_plan(M, K, eps=1e-6, x=x)
    r = hf.execute_op_plan(plan, outdir / "rmsnorm", name="rms")
    np.save(outdir / "rmsnorm" / "y_ref.npy", ref["y_ref"])
    ops_out["rmsnorm"] = r
    # dequant
    q = rng.integers(0, 256, (M, K)).astype(np.uint8)
    s = (0.25 + rng.random(K)).astype(np.float32)
    plan, ref = hf.build_dequant_plan(M, K, q, s)
    r = hf.execute_op_plan(plan, outdir / "dequant", name="deq")
    np.save(outdir / "dequant" / "y_ref.npy", ref["y_ref"])
    ops_out["dequant"] = r
    # softmax
    x = rng.standard_normal((M, K)).astype(np.float32)
    plan, ref = hf.build_softmax_plan(M, K, x=x)
    r = hf.execute_op_plan(plan, outdir / "softmax", name="smax")
    np.save(outdir / "softmax" / "y_ref.npy", ref["y_ref"])
    ops_out["softmax"] = r
    # cast (elementwise scale)
    n = 1024
    xc = rng.standard_normal(n).astype(np.float32)
    wc = (0.5 + rng.random(n)).astype(np.float32)
    plan, ref = hf.build_cast_plan(n, xc, wc, scale=2.0)
    r = hf.execute_op_plan(plan, outdir / "cast", name="cast")
    np.save(outdir / "cast" / "y_ref.npy", ref["y_ref"])
    ops_out["cast"] = r
    # residual_add (op65 ADD, y = a + b)
    n = 1024
    ra = rng.standard_normal(n).astype(np.float32)
    rb = rng.standard_normal(n).astype(np.float32)
    plan, ref = hf.build_op_plan("add", n=n, a=ra, b=rb)
    r = hf.execute_op_plan(plan, outdir / "resadd", name="resadd")
    np.save(outdir / "resadd" / "y_ref.npy", ref["y_ref"])
    ops_out["resadd"] = r
    # gather (embed / select_rows): y[M, K] = table[indices[M], :]
    Nn, Kn, Mn = 256, 128, 64
    table = rng.standard_normal((Nn, Kn)).astype(np.float32)
    idx = rng.integers(0, Nn, Mn).astype(np.int32)
    plan, ref = hf.build_op_plan("gather", N=Nn, K=Kn, M=Mn, table=table,
                                  indices=idx)
    r = hf.execute_op_plan(plan, outdir / "gather", name="gather")
    np.save(outdir / "gather" / "y_ref.npy", ref["y_ref"])
    ops_out["gather"] = r
    # silu: y = silu(gate) * up
    import silu_synth
    ns = sorted(silu_synth.VALIDATED)[0]
    gate = rng.standard_normal(ns).astype(np.float32)
    up = rng.standard_normal(ns).astype(np.float32)
    plan, ref = hf.build_op_plan("silu", n=ns, gate=gate, up=up)
    r = hf.execute_op_plan(plan, outdir / "silu", name="silu")
    np.save(outdir / "silu" / "y_ref.npy", ref["y_ref"])
    ops_out["silu"] = r
    manifest = {"maxdiff_target": MAXDIFF_TARGET,
                "ops": {k: {"neff": str(v["neff"]),
                            "inputs": {n2: str(p) for n2, p in v["inputs"].items()},
                            "dtypes": v["dtypes"]}
                        for k, v in ops_out.items()}}
    # residual_add_scaled (two-container chain: mul -> add)
    width = 256
    rsc = rng.standard_normal(width).astype(np.float32)
    plan, ref = hf.build_op_plan("scaled_add", n=n, a=ra, b=rb, scale=rsc,
                                 width=width)
    r2 = hf.execute_scaled_add_plan(plan, outdir / "resadd_scaled",
                                     name="resadd_scaled")
    np.save(outdir / "resadd_scaled" / "y_ref.npy", ref["y_ref"])
    manifest["scaled_add"] = {
        "chain": [str(p) for p in r2["chain"]],
        "inputs": {n2: str(p) for n2, p in r2["inputs"].items()},
        "feed": {"mul": ["input1", "s_tiled"], "add": ["input0", "MUL_OUT"]},
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[ops-device] emitted {len(ops_out) + 1} ops: "
          f"{sorted(ops_out) + ['resadd_scaled']} -> {outdir}")
    return manifest


def main() -> int:
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/hip_frontend_e2e")
    outdir.mkdir(parents=True, exist_ok=True)
    test_parser()
    test_codecs()
    test_reconstruct()
    test_ops_wiring()
    build_test_projection(outdir)
    build_test_projection_op(outdir / "op")
    build_test_splitk(outdir / "splitk")
    build_test_ops(outdir / "ops")
    print("ALL LOCAL TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())