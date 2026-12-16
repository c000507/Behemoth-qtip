# HIP → NEFF Frontend Design

Status: DESIGN ONLY (no implementation). Goal: parse `runtime/src/*.hip` → tile IR →
NEFF via the class-A emitters, with no neuronx-cc / jax anywhere in the emit path.

Inputs analyzed: `runtime/src/projection.hip` (1955 lines), `runtime/src/ops.hip`
(324 lines), `tools/tile_ir.py` (305 lines), plus the emitter surface in
`tools/lift_hip.py` and the `*_synth.py` modules (all class A per
`tools/no_cc_check.py`).

---

## 1. projection.hip structure analysis

### 1.1 File layout

| Region | Lines | Content |
|---|---|---|
| Host: mode tables | 15–135 | `ProjectionMode` enum (31 modes), name/layout/sort predicates |
| Host: geometry tables | 136–212 | `PipelineGeometry{mode, ktile, columns, split, row_tiles}`, `dispatch_pipeline` template dispatch |
| Host: BLAS plan | 213–284 | hipBLASLt descriptors (FP8 E4M3 in, FP32 out, OP_T) |
| Host: tuning | 285–358, 1809–1953 | autotune: 7 interleaved rounds + 3 ABBA pairs, candidate sets per (rows, layout) |
| Device: reconstruct | 363–372 | `reconstruct_kernel`: codes+codebook → dense FP8 weights |
| Device: scale_output | 373–378 | `y *= xs[row] * bs * ws[col]` |
| Device: fused_projection | 379–436 | WMMA 16×16×32 FP8, codebook gather, split-K template |
| Device: tiled_projection | 452–514 | 64-col tiles, ktile 64/128, bank-staggered LDS (`b_stride = ktile+16`) |
| Device: pipelined_projection | 517–647 | register double-buffer prefetch, `row_tiles` 1/2/4 share weight gather |
| Device: sorted family | 648–1167 | codebook-major layouts: `sorted_projection` (exact int64 fixed-point 2⁻¹⁸ via LDS atomics), `sorted_lds_gemm` (decode→LDS→WMMA), `sorted_lds_reconstruct`, lane decode helpers |
| Device: lane_projection | 1168–1354 | lane-owns-row GEMV, persistent blocks, `dot4_f32_fp8_fp8` |
| Device: merge_projection | 1355–1371 | sum partials + scale + optional bf16 cast |
| Host: run() | 1541–1954 | quantize → mode dispatch → merge/cast |

### 1.2 Operations performed

The file implements ONE math operation in many performance variants:

```
y[rows, out] = (x_fp8[rows, in] @ W_fp8[in, out]) * xs[row] * bs * ws[col]
```

- **Matmul**: FP8 E4M3 × FP8 E4M3 → FP32 accumulate (rocwmma `fragment<accumulator,16,16,32,float>`, `mma_sync`). K-loop in steps of 32 (WMMA) or `ktile` (tiled/pipelined).
- **Dequant/gather**: weights are NOT dense. Each output column `col` and K-group `k/8` holds a 16-bit code; `book[code]` = 8 packed FP8 bytes (one `uint64_t`). The gather `book[codes[code_index(k/8, col, ...))]` IS the dequant. `reconstruct_kernel` materializes the dense form.
- **Elementwise epilogue**: row-scale `xs` (activation quant scale) × codebook scale `bs` × optional per-column weight scale `ws`.
- **Split-K reduction**: `merge_projection` sums `partial[parts][rows][out]` then applies the epilogue.
- **Norm/quant/rope/silu/residual/embed**: NOT in projection.hip — those live in ops.hip.

### 1.3 Tile structure

- **M tiling**: 16 rows per WMMA tile (`row0 = blockIdx.y * 16`); pipelined variants own `16 * row_tiles` rows (row_tiles ∈ {1,2,4}) so one codebook gather feeds 32/64 batch rows.
- **N tiling**: `columns` ∈ {32, 64, 128} per block (`col0 = blockIdx.x * columns`); 4 waves own disjoint 16-col accumulator strips.
- **K tiling**: WMMA step 32; tiled/pipelined `ktile` ∈ {64, 128}; split-K partitions of 512/1024/2048 (`split_width`, `tiled_split_width`, geometry `split`).
- **Weight layout**: `CodeLayout::GroupMajor` = `[in/8][out]` (coalesced column loads) or `RowMajor` = `[out][in/8]`. Code tensor `u16[out][in/8]`, codebook `u8[65536][8]` (FP8 E4M3 entries), 8 weights per code.
- **Quantization format**: FP8 E4M3 (`rocwmma::float8_t`), group size 8 along K, per-row activation scale `xs`, per-column weight scale `ws`, scalar codebook scale `bs`.
- **Sorted/lane layouts**: delta-coded codebook-major streams (per-chunk base code + popcount delta planes; lane variant = per-lane running codes + 9-bit delta nibbles). Pure storage compression — same math.

### 1.4 Data flow (canonical, fused/pipelined family)

```
bf16 x[rows,in]
  → quantize_rows (ops side)        → x_fp8 u8[rows,in] + xs f32[rows]
  → per (row-tile, col-tile, split):
      gather codes → book[code] (8B FP8 vectors)
      stage A(x) + B(w) tiles to LDS
      WMMA fp8×fp8 → f32 acc over K
      (split) write partial[part][rows][out]
  → merge_projection: sum parts, y = sum * xs[row] * bs * ws[col]
      (optional fused bf16 cast)
```

### 1.5 HIP-specific constructs needing special handling

| Construct | Where | Frontend handling |
|---|---|---|
| rocwmma fragments / `load_matrix_sync` / `mma_sync` / `store_matrix_sync` | all GEMM kernels | **Drop.** NEFF PE matmul is the equivalent; tile geometry (16×16×32) is irrelevant to NEFF (128×128 PE tiles). Only the math (fp8×fp8→f32) matters. |
| `__shared__` LDS + `__syncthreads` + `projection_lds_barrier` (amdgcn fence/s_barrier) | tiled/pipelined/sorted | **Drop.** NEFF DMA staging replaces LDS. |
| `__builtin_amdgcn_dot4_f32_fp8_fp8`, `wmma_f32_16x16x16_fp8_fp8_w32_gfx12` | sorted/lane | **Drop** (gfx12 intrinsics; PE matmul covers). |
| `__builtin_amdgcn_raw_buffer_load_b128` + cache policy, `make_buffer_rsrc` | sorted decode | **Drop** (streaming perf detail). |
| `__hip_atomic_fetch_add` int64 LDS, `sorted_exact_fixed18` | sorted_projection | **Drop.** Exact fixed-point is a GPU optimization; NEFF uses fp32 PE accumulation (numerics differ slightly — see risks). |
| `__builtin_amdgcn_readfirstlane`, `__shfl_xor`, `__builtin_popcount` | sorted/lane | **Drop** (cross-lane plumbing). |
| Template dispatch (`dispatch_pipeline`, `dispatch_sorted_db/rows`, lambda templates) | host | **Parse**: template args = tile geometry; needed only to know which kernel variant, not the math. |
| hipBLASLt (`hipblasLtMatmul*`) | host Blas mode | **Ignore** (host library path; NEFF has no BLAS). |
| Autotune timing (hipEvent, `tune_candidates`) | host | **Ignore** (no device math). |
| `__builtin_bit_cast`, `ext_vector_type`, `asm volatile("" ::: "memory")` | scattered | **Ignore** (compiler-ordering / type-punning). |

Key insight: **every HIP-specific construct is a performance mechanism, not semantics.**
The frontend extracts semantics (op + shapes + scales) and discards the mechanism.

---

## 2. ops.hip primitives

| Kernel | Math | NEFF emitter today |
|---|---|---|
| `cast_kernel` / `cast_scaled` | `y = bf16(x * scale[i%width])` | `emit_elementwise` (f32 out; bf16 cast = gap) |
| `norm_kernel` / `rms_norm` | RMSNorm: `y = x * rsqrt(mean(x²)+eps) * w` | `emit_rmsnorm` (VALIDATED M∈{128..512}, K=128) |
| `norm_quantize_kernel` | RMSNorm + per-row max + FP8 quant + scale out | **gap** (quantize direction unimplemented) |
| `residual_kernel` / `residual_add` | `state += x` | **gap** (no add emitter) |
| `residual_scaled_kernel` | `state += bf16(x*scale)` | **gap** |
| `silu_kernel` / `silu_multiply` | `y = silu(gate) * up` | **gap** (exp LUT exists in ACT tables; silu pass unimplemented) |
| `silu_quantize_kernel` | silu + row-max + FP8 quant | **gap** |
| `rope_kernel` / `rope_quantize` | rotate-half sincos + optional quant | **gap** (needs positions input, pow/sincos) |
| `embed_kernel` / `embed` / `select_rows` | row gather by index | **gap** (pool-indirect gather op218/op167 proven on device, not emitted) |

ops.hip is simpler than projection.hip: one block per row, 256 threads, shared-memory
tree reductions, bf16 round-trips. Same rule applies — reductions/rounding are
mechanism; the frontend maps the math.

---

## 3. Existing tile IR (tools/tile_ir.py)

v1 IR: `Tensor`, `DmaCopy`, `Events`, `LdWeights`, `Matmul`, `SemWait`, `SemUpdate`,
`Plan`. Emitters: `emit_pe_stream`, `emit_sp_stream`, `build_def_json`, `sb_layout`.
`lift_tiled_projection` already encodes the projection.hip → (LW, MM) mapping at the
plan level (x/W staging + k-tile LW/MM loop), and `lift_norm` sketches RMSNorm.

The IR is matmul-centric. The class-A emitters (`lift_hip.py` + `*_synth.py`) go far
beyond it (DVE/ACT/Pool streams, elementwise, rms, softmax, dequant, sdpa). The
frontend should target the **emitter API**, using tile_ir only where a plan-level
representation helps; it does not need to grow DVE/ACT op types.

### Emitter surface (all class A, `no_cc_check.py` green)

| Emitter | Signature | Validated domain |
|---|---|---|
| `emit_matmul_synth` | `(outdir, M, K, N)` | arbitrary M/K/N; device-proven families (direct/wring/col, M 32–64) |
| `emit_elementwise` | `(outdir, n, scale)` | n ≤ ~524k (P ≤ 4095); y = scale·x·w |
| `emit_rmsnorm` | `(outdir, M, K, eps)` | (M,128), M ∈ {128..512 step 128} |
| `emit_dequant` | `(outdir, M, K)` | M∈{64,128}, K∈{128,192,256} (M128: 64..256 ×64) |
| `emit_softmax` | `(outdir, M, K)` | 6 shapes {(128,128),(96,384),(128,256),(64,128),(256,128),(256,256)} |
| `emit_sdpa` | `(outdir, h, M, S, d)` | 29 frozen shapes |
| rmsg_synth (rms+g) | `(M, K, eps)` | 8 shapes |

---

## 4. Frontend architecture

```
runtime/src/*.hip
   │  (1) kernel registry + host-dispatch parser
   ▼
HipOp list  (op kind, shapes, scales, quant params)
   │  (2) op → emitter binding + shape guard
   ▼
tile IR / emitter call plan
   │  (3) emit_* (class A)
   ▼
NEFF container  →  trn1  →  numpy compare
```

### 4.1 Parser: registry + pattern extraction, NOT a general C++ AST

projection.hip/ops.hip are C++20 with templates, lambdas, hipBLASLt, nlohmann::json —
a general parser is overkill and brittle. The kernel set is **closed and known**.
Design: a **kernel registry** (hand-maintained table) + lightweight regex extraction
of call sites and template instantiations.

Registry entry per kernel:

```python
KERNELS = {
  "fused_projection":   KernelSpec(op="matmul",  math="fp8_gemm", ...),
  "tiled_projection":  KernelSpec(op="matmul",  ...),
  "pipelined_projection": KernelSpec(op="matmul", ...),
  "sorted_projection": KernelSpec(op="matmul",  note="exact fixed-point variant"),
  "sorted_lds_gemm":    KernelSpec(op="matmul", ...),
  "lane_projection":    KernelSpec(op="matmul", ...),
  "reconstruct_kernel": KernelSpec(op="reconstruct"),
  "merge_projection":   KernelSpec(op="merge_scale"),
  "norm_kernel":        KernelSpec(op="rmsnorm"),
  "cast_kernel":        KernelSpec(op="scale"),
  ...
}
```

Extraction steps (regex over the source, no compilation):

1. **Kernel inventory**: `__global__ void (\w+)` → confirm every kernel is in the
   registry; unknown kernel = hard error (frontend must fail loudly, not guess).
2. **Host call sites**: parse `run()` launches — `<<<grid, block>>>` lines give kernel
   name + template args + argument order. Map argument positions to names from the
   kernel signature (`rows, in, out` etc.).
3. **Template geometry**: `dispatch_pipeline` / `dispatch_sorted_*` switch bodies give
   `(ktile, columns, split, row_tiles)` per mode. Needed only to record which variant
   the host would pick; NEFF emit ignores geometry (PE tiles are fixed 128×128).
4. **Shape params**: from the `run()` signature and `GpuProjection` fields
   (`p.in`, `p.out`, `rows`, `p.codebook_scale`, `p.row_scale`, `p.code_layout`).
   M = rows, K = in, N = out.
5. **ops.hip wrappers**: host functions (`rms_norm`, `silu_multiply`, ...) are the
   unit of analysis — each wrapper name maps 1:1 to an op; kernel template args
   (`PER_THREAD`) are perf detail, dropped.

Why regex not AST: the files change rarely, the op set is closed, and a wrong parse
fails the registry check. An AST (libclang/pycparser) can be added later if the
source grows; the registry interface stays the same.

### 4.2 IR mapping: HIP op → tile IR op → emitter

| HIP construct | Tile IR op | Emitter | Notes |
|---|---|---|---|
| fused/tiled/pipelined/sorted/lane projection (math) | `Matmul(M,K,N)` | `emit_matmul_synth` | weights dense fp8→f32 on host (see 4.4) |
| `reconstruct_kernel` | host-side weight materialization | — (host preprocess) | codes+codebook → dense W; trivial numpy |
| `merge_projection` (split-K sum + scale) | `ReduceAdd` + `Scale` | **gap** | needs multi-input add emitter |
| epilogue `* xs[row] * bs * ws[col]` | `Scale(row_bcast, col_bcast)` | **gap** (emit_elementwise is single-scale) | fold `bs*ws[col]` into W host-side; `xs[row]` = row scale |
| `norm_kernel` | `RmsNorm(M,K,eps)` | `emit_rmsnorm` | direct |
| `cast_kernel` | `Scale(n)` | `emit_elementwise` | bf16 output = gap (f32 only today) |
| `norm_quantize_kernel` | `RmsNorm` + `RowQuant` | **gap** | quantize direction |
| `silu_kernel` | `Silu(gate,up)` | **gap** | ACT exp LUT exists; silu pass new |
| `residual_kernel` | `Add` | **gap** | |
| `rope_kernel` | `RoPE` | **gap** | positions input + sincos |
| `embed_kernel` | `Gather` | **gap** | pool-indirect gather proven, not emitted |
| hipBLASLt mode | — | skip | host path |
| autotune/timing | — | skip | no device math |

### 4.3 Emitter integration

Frontend emits a **plan** = ordered list of `(emitter, args, tensor binding)`:

```python
@dataclass
class EmitPlan:
    steps: list[EmitStep]   # each: emitter fn + kwargs + io tensor names
```

- Single-op projections → one `emit_matmul_synth` step.
- Chains (e.g. rms → proj → residual) → multiple steps; multi-step graph fusion
  (one NEFF, many nodes) is a later phase — today's emitters are one-graph-per-op,
  so the plan starts as separate containers.
- Shape guards: every emitter raises outside its VALIDATED domain; the frontend
  checks **before** emitting and reports a clear "shape X not supported by emitter Y"
  instead of a raw ValueError.

### 4.4 Shape / quant handling

- **M/K/N**: `rows`, `p.in`, `p.out` from the host call site. M must satisfy the
  emitter family (matmul synth: M mult of 16, device-proven 32–64 first).
- **Quant params**: group = 8 (K/8 groups), codebook 65536×8 FP8 E4M3,
  `code_layout` GroupMajor/RowMajor. For NEFF the frontend does **host-side
  reconstruct**: `W = numpy[codebook[codes]]` reshaped to [K, N] f32 (or bf16).
  This is exactly `reconstruct_kernel`'s math in numpy — no device gather needed.
- **Scales**: `bs` (codebook scalar) and `ws` (per-column) fold into W host-side
  (`W *= bs * ws[None, :]`) — exact in f32. `xs` (per-row activation scale) stays a
  runtime input: it depends on the activation, so it must be an epilogue scale op
  (gap) or the graph must take pre-scaled x.
- **Sorted/lane layouts**: decode to dense codes first (host numpy, same as
  `sorted_lds_reconstruct`), then the same reconstruct path.

---

## 5. Implementation plan

### Phase 1 — registry + parser (no emit)
- `tools/hip_frontend.py`: kernel registry, regex extraction of kernels + call sites
  + template geometry from projection.hip and ops.hip.
- Output: `HipOp` list with shapes/scales; unit test = parse both files, assert every
  kernel recognized, assert `run()` dispatch resolves to expected ops for known modes.
- Exit criterion: projection.hip → `[Matmul(M,K,N) + scale params]`, ops.hip → op list.

### Phase 2 — matmul binding (first end-to-end)
- Bind `Matmul` → `emit_matmul_synth` with host-side weight reconstruct (numpy).
- Device-validate one shape end-to-end: HIP math (numpy reference of the kernel
  formula) vs NEFF output on trn1. Start with a shape inside the proven families
  (e.g. M=64, K=384, N=128).
- Exit criterion: HIP→NEFF→trn1 vs numpy reference, no cc/jax in path.

### Phase 3 — epilogue scales + merge
- New emitter work: row-scale epilogue (`y *= xs[row]`) and split-K merge
  (multi-input add). Either extend emit_elementwise or add a small `emit_scale_row`
  / `emit_merge` synth.
- This unlocks the full projection contract (all modes reduce to gemm + epilogue).

### Phase 4 — ops.hip primitives
- Wire existing: `rms_norm` → `emit_rmsnorm`, `cast_scaled` → `emit_elementwise`.
- New synth work in priority order: `residual_add` (simplest), `silu_multiply`
  (ACT exp LUT reuse), `embed/select_rows` (gather), `norm_quantize` /
  `silu_quantize` (quant direction), `rope` (last — needs positions + trig).

### Phase 5 — chains
- Multi-op plans (rms→proj→residual) as separate containers first; single-graph
  fusion later (the gen-path block emitter proved fusion works, 5.8× launch win).

---

## 6. Open questions / risks

1. **FP8 weights on NEFF**: HIP matmul is fp8×fp8. NEFF synth matmul is f32 weights
   today; PE `in_dtype=14` (FP8) executes but numerics are unproven (memory 36:
   "fp8 GEMV = blocked-on-plumbing"). Frontend v1 = host-dequant to f32 weights
   (byte cost 4×, but correct). FP8-weight path = separate decode effort.
2. **Numerics divergence**: sorted_projection uses exact int64 fixed-point (2⁻¹⁸);
   NEFF PE uses fp32 accumulation. Results differ at ~1e-6 level. Acceptable (the
   HIP runtime itself has both paths), but the numpy reference for validation must
   model fp32 accumulation, not the fixed-point variant.
3. **Epilogue scale gap**: no emitter does row-broadcast × col-broadcast scale yet.
   Phase 3 blocker for full projection fidelity; foldable partially host-side.
4. **Split-K merge gap**: no multi-input add emitter. Only needed if a shape uses
   split-K; single-partition emit sidesteps it.
5. **M-domain**: emit_matmul_synth device-proven at M 32–64 families; M=1–16 (decode
   GEMV, the lane/sorted modes' target) not synth-supported. Frontend must guard.
6. **Parser brittleness**: regex extraction breaks if kernel signatures change.
   Mitigation: registry check fails loudly on unknown kernels; keep registry in the
   same commit as any .hip change (CI check = run parser on both files).
7. **bf16 I/O**: ops.hip is bf16-in/out; NEFF emitters are f32. Cast at the boundary
   (host) for v1; bf16 PE dtype proven for weights (memory 36) but not as graph I/O.
8. **Template dispatch coverage**: `dispatch_pipeline` has 14 instantiations; the
   parser records geometry but NEFF ignores it. Risk = low (geometry never affects
   the math), but the registry should assert the mode→geometry table matches the
   source table to catch drift.

---

## 7. Recommended first implementation phase

**Phase 1 + Phase 2 together, scoped to projection.hip only:**
kernel registry + parser → `Matmul(M,K,N)` → `emit_matmul_synth` with host-side
weight reconstruct → one device-validated shape (M=64, K=384, N=128) vs numpy.
This proves the whole chain (HIP parse → IR → class-A emit → trn1) with zero new
emitter work, and the epilogue/merge/ops.hip gaps become visible only after it.