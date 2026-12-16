# HIP → NEFF Frontend Design

Status: IMPLEMENTED (Phase 1+2+3+4). Goal: parse `runtime/src/*.hip` → tile IR →
NEFF via the class-A emitters, with no neuronx-cc / jax anywhere in the emit path.
Phase 3b (split-K merge) + Phase 4 (ops.hip primitives) wired + device-validated —
see sections 8-9.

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

| Kernel | Math | NEFF emitter (Phase 4 status) |
|---|---|---|
| `cast_kernel` / `cast_scaled` | `y = bf16(x * scale[i%width])` | **WIRED** `emit_elementwise` (scale folded into w input; bf16 cast = host boundary) |
| `norm_kernel` / `rms_norm` | RMSNorm: `y = x * rsqrt(mean(x²)+eps) * w` | **WIRED** `emit_rmsnorm` (unweighted; w = compose `emit_elementwise`) |
| `norm_quantize_kernel` | RMSNorm + per-row max + FP8 quant + scale out | **unimplemented** (quantize direction) |
| `residual_kernel` / `residual_add` | `state += x` | **WIRED** `emit_residual_add` (op65 DVE ADD 0x8004; output0 separate → RMW ping-pong contract) |
| `residual_scaled_kernel` | `state += bf16(x*scale)` | **WIRED** `emit_residual_add_scaled` (MULT→ADD two-container chain) |
| `silu_kernel` / `silu_multiply` | `y = silu(gate) * up` | **WIRED** `emit_silu` (ACT sigmoid LUT func 5 → DVE MULT chain; device-verified n∈{1024,4096,8192}) |
| `silu_quantize_kernel` | silu + row-max + FP8 quant | **unimplemented** |
| `rope_kernel` / `rope_quantize` | rotate-half sincos + optional quant | **unimplemented** (needs positions input, pow/sincos) |
| `embed_kernel` / `embed` / `select_rows` | row gather by index | **WIRED** `emit_gather` (class A pool-indirect synth, device bit-exact 8/8) |

Plus two host-level ops outside ops.hip, wired in the same phase:
`dequant` → `emit_dequant`, `softmax` → `emit_softmax`.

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
| `silu_kernel` | `Silu(gate,up)` | `emit_silu` | ACT sigmoid LUT func 5 → DVE MULT; device-verified |
| `residual_kernel` | `Add` | `emit_residual_add` | op65 ADD 0x8004, device bit-exact |
| `rope_kernel` | `RoPE` | **gap** | positions input + sincos |
| `embed_kernel` | `Gather` | `emit_gather` | class A, device bit-exact 8/8; frontend-wired |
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
   split-K; single-partition emit sidesteps it. **Partially closed (Phase 3b)**:
   the merge is done host-side (`merge_partials`, device-validated, section 9);
   a device-side merge needs the DVE ADD decode — **now decoded** (op65 ALU
   0x8004, device bit-exact; emitter `tools/neuron_asm/dve_add.hpp`).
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
---

## 8. Phase 4 implementation — ops.hip primitives (done)

`tools/hip_frontend.py` gained an op-level wiring table (`OPS_WIRE`) + plan
builders + a single-step executor, on top of the Phase 1 registry/parser.

### 8.1 Wiring (op kind → class-A emitter)

| op | emitter | domain guard | reference math |
|---|---|---|---|
| `rmsnorm` | `emit_rmsnorm` | `rms_synth.VALIDATED` = (M,128), M 128..512 | `x * rsqrt(mean(x²)+eps)` |
| `scale` (cast) | `emit_elementwise` | n ≤ ~524160 | `scale * x * w` |
| `dequant` | `emit_dequant` | `deq_synth.VALIDATED` | `q.cast(f32) * s[col]` |
| `softmax` | `emit_softmax` | `sf_synth.VALIDATED` (8 shapes) | rowwise softmax |
| `add` (residual) | `emit_residual_add` | `resadd_synth.VALIDATED` (n>128, P≤4095) | `a + b` (op65 ADD 0x8004) |
| `scaled_add` | `emit_residual_add_scaled` | same domain | `a + b*scale[col]` (MULT→ADD chain) |
| `gather` (embed/select_rows) | `emit_gather` | `gather_synth.VALIDATED` (8 (N,K,M) shapes) | `y[M,K] = table[indices[M],:]` |
| `silu` | `emit_silu` | `silu_synth.VALIDATED` = {1024,4096,8192} | `silu(gate)*up` (ACT sigmoid LUT → DVE MULT) |

- `build_op_plan(op, **params)` dispatches to the builder; unimplemented ops
  raise `UnimplementedOpError` naming the emitter work required.
- `execute_op_plan(plan, outdir, name)` emits the NEFF and writes raw inputs
  (per-emitter dtype/layout in `_OP_INPUT_DTYPES`); the driver feeds them to
  neurond/neuronctl and compares `out0` vs the plan's `y_ref`.
- Parser: `extract_ops_hip_ops` maps the 11 ops.hip host wrappers to op kinds;
  `parse_hip_file("ops.hip")` returns them.

### 8.2 Device validation (trn1 i-0adbefb8af607c610, neurond/neuronctl)

| op | shape | latency | maxdiff vs numpy | target |
|---|---|---|---|---|
| rmsnorm | (128,128) eps 1e-6 | 67.0 µs | 7.15e-07 | < 1e-4 ✓ |
| dequant | (128,128) | 67.0 µs | 0.0 (bit-exact) | < 1e-4 ✓ |
| softmax | (128,128) | 66.1 µs | 3.32e-07 | < 1e-4 ✓ |
| resadd (add) | n=1024 | 66.0 µs | 0.0 (bit-exact) | < 1e-4 ✓ |
| resadd_scaled (chain) | n=1024, width=256 | 66.5 µs | 0.0 (bit-exact) | < 1e-4 ✓ |
| silu | n=1024 | 80.8 µs | 7.45e-07 | < 1e-4 ✓ |

silu also device-verified at n=4096 (7.75e-07, 87.4 µs) and n=8192 (7.75e-07,
107.9 µs) — the full `silu_synth.VALIDATED` set. maxdiff = ACT sigmoid LUT
approximation error (~5-7 ulp f32), not a bug; corr ~1.0, std matches exactly.
`hip_frontend_ops_device.sh` runs rmsnorm + dequant + softmax + silu together:
all 4 PASS (silu frontend-wired path confirmed end-to-end).

Driver: `tools/hip_frontend_ops_device.sh` + `tools/resadd_device.sh`. Local
suite: `hip_frontend_test.py` (`test_ops_wiring` + `build_test_ops`).

### 8.3 Unimplemented ops — emitter work each requires

Registered in `OPS_WIRE` with `emitter=None` + a `needs` string (raised by
`build_op_plan`). Priority order from §5 Phase 4:

| op | emitter work required | engine |
|---|---|---|
| `add` (residual) | **IMPLEMENTED** — `emit_residual_add` (op65 ALU 0x8004, device bit-exact n∈{1024,4096,8192}; SUB 0x8005 / MAX 0x8008 / MIN 0x8009 also bit-exact). Emitters `tools/neuron_asm/dve_add.hpp` + `tools/dve_add_synth.py` + `tools/resadd_synth.py`; C++ family `build_add` (container.hpp) + `emit_neff add <n>`. RMW: output0 separate HBM var; state += x feeds input0=state, input1=x, reads output0, then state ← output0 (ping-pong, memory 35). | DVE |
| `scaled_add` | **IMPLEMENTED** — `emit_residual_add_scaled`: two-container chain mul (ew MULT, t = b·s_tiled) → add (op65 ADD, y = a + t), ping-pong via HBM. Checked alternatives: op67 (TENSOR_SCALAR_ARITH) is template-B only (n≤128, no P pass field) → cannot fold scalar at n>128; op65 scalar src1 has no scalar carrier in template A (op10 @224 is template-B only). Per-column scale tiled host-side (`resadd_synth.tile_scale`). | DVE |
| `silu` | **IMPLEMENTED** — `emit_silu` (`tools/silu_synth.py`): ACT sigmoid LUT (func_id 5, `ref_tables/sigmoid`) → DVE MULT(gate,sig) → DVE MULT(silu,up). Chain: gate-DMA → memset(bias=0) → ACT sigmoid → MULT → MULT → out-DMA. The earlier exp→add-1→div plan is DEAD: op65 ALU 0x8007 DIVIDE is a hardware stub (returns 0, divider unit unwired — see AGENTS.md memory 60 stub map). LUT path sidesteps div entirely. Device-verified n∈{1024,4096,8192}. | ACT + DVE |
| `silu_quant` | silu chain + DVE row-max reduce (op66 max) + E4M3 encode (BITVEC op81/83 or ACT LUT) + scale writeback. | DVE + ACT |
| `rmsnorm_quant` | `emit_rmsnorm` + quantize direction: DVE row-max reduce (op66 max) + E4M3 encode + scale writeback. | DVE + ACT |
| `rope` | positions input + angle = pos·θ^(−2d/128): pow via exp/log LUT, sincos via custom ACT tables (or DVE polynomial), rotate-half = 2 DVE muls + add per pair. | SP + ACT + DVE |
| `rope_quant` | rope chain + per-head max reduce + E4M3 encode of q (k stays bf16). | SP + ACT + DVE |
| `gather` (embed/select_rows) | **IMPLEMENTED** — pool-indirect gather (op218/op167 + op83 + op3) via `emit_gather` (class A, device bit-exact 8/8); frontend-wired (`build_gather_plan`). M=256 = distinct code path (guarded out). | Pool + DVE |

### 8.4 Files changed (Phase 4)

- `tools/hip_frontend.py` — `KernelSpec.emitter/needs`, `UnimplementedOpError`,
  `OPS_WIRE` + `wire_op`, `extract_ops_hip_ops`, `build_{rmsnorm,cast,dequant,
  softmax}_plan`, `build_op_plan`, `execute_op_plan`, `EmitPlan.op`.
- `tools/hip_frontend_test.py` — `test_ops_wiring`, `build_test_ops`.
- `tools/hip_frontend_ops_device.sh` — device driver (new).
- `tools/resadd_synth.py` — residual_add/scaled_add emitters + refs + guards (new).
- `tools/resadd_device.sh` — residual device driver (new).
- `tools/neuron_asm/container.hpp` — `ew_assembly` (shared) + `build_add`.
- `tools/neuron_asm/emit_neff.cpp` — `add <n>` family.
- `tools/lift_hip.py` — `emit_residual_add` / `emit_residual_add_scaled` wrappers.
- `docs/hip-frontend-design.md` — this section + §2 status.

---

## 9. Phase 3b implementation — split-K merge (done)

`build_splitk_plan` / `execute_splitk_plan` (committed, Phase 3a) cut K on
`split_width = 512` boundaries into `ceil(K / 512)` partitions, each an
`emit_matmul_synth(M, part_K, N)` step with the epilogue (xs, bs, ws) folded
host-side; `merge_partials()` (new) sums the partition partials — the
`merge_projection` math minus the epilogue (already folded).

### 9.1 Device validation (trn1 i-0adbefb8af607c610, neurond/neuronctl)

Shape M=64, K=1024, N=128 → 2 partitions of 512 (device-proven bucket
64_512_128). Each partition ran as its own container:

| part | M | K | N | latency |
|---|---|---|---|---|
| proj_p0 | 64 | 512 | 128 | 70.2 µs |
| proj_p1 | 64 | 512 | 128 | 70.5 µs |

Sum of the two device partials vs numpy `y_ref`: **maxdiff 9.775e-06**
(target < 1e-4) — PASS. Driver: `tools/hip_frontend_splitk_device.sh`;
local suite: `hip_frontend_test.py` (`build_test_splitk`).

### 9.2 Merge placement decision

Host-side merge chosen: the partials are device-produced, the sum verifies the
split-K contract, and it needs zero new emitter work. A device-side merge
(one graph, S partial inputs → DVE add chain → y) remains blocked on the DVE
ADD decode (op65 arith twin; ALU code next to MUL 0x8006 — probe required,
section 8.3 `add` row). The ping-pong dst-buffer rule (memory 35) applies to
any future add chain.

### 9.3 Files changed (Phase 3b)

- `tools/hip_frontend.py` — `merge_partials()` (first-class host-side merge);
  `execute_splitk_plan` docstring points at it.
- `docs/hip-frontend-design.md` — this section + risk #4 + status line.

## 10. Phase 5 — direct-path decode block on trn1 (done, branch neff-direct)

Goal: one transformer decode block through HIP-frontend emitters -> NEFF ->
nrt with no neuronx-cc, correct vs numpy, timed against the neuronx-cc
build of the same layer.

Block (`tools/direct_block.py`): pre-norm, rms*g1 -> q/k/v -> rope -> sdpa
over a 128-key KV cache -> o-proj -> +x -> rms*g2 -> SwiGLU -> +h1. H=512,
4 q heads / 1 kv head (GQA 4:1), head dim 128 (rotate-half rope, theta 1e6),
I=1024, eps 1e-6. Synthetic weights: per-column E4M3 codes dequantized to f32
on the host (fp8-weight fallback; the native fp8 x fp8 matmul from
`fp8_synth.py` runs on device but returns garbage: zeros/NaN, corr ~0).
Shapes chosen to sit inside device-validated emitter domains: rmsg (128,512),
matmul (64,512,128), ew/add/silu n=8192, sdpa (1,128,128,128).

Runner: `tools/neurond/neffchain.cpp` (box) + `tools/neffchain_run.py`
(local): loads every NEFF once, binds nrt tensor slices, runs the chain
device-resident (no host round trip), then times N repetitions. Optional
`plan/pre.sh` compiles the jax reference with neuronx-cc on the box.

New ops (step 2):
- rope (`tools/rope_synth.py`): rope(x) = x*C + rot(x)*S. rot() is a signed
  column permutation folded into a second copy of the q/k weights (exact);
  C/S are host sincos rows per position. Interface change vs ops.hip:
  rope(x, xr, C, S). Wired: OPS_WIRE rope -> emit_rope, build_rope_plan.
- GEMV M=1..16: zero-pad rows to the matmul synth domain (M=64); pad rows
  stay exactly 0. rmsnorm_quant / silu_quant / rope_quant: still not done
  (block stays f32).

Fused graphs (step 3), all class A, built from the glm_synth instruction
builders (`tools/glm_synth.py`, brought over from branch glm-nocc):
- `qkv_rope_synth.py`: [rope(q)|rope(k)|v] = one graph (x^T transposes,
  k-accumulated P^T tiles, DVE rope in transposed orientation, transposes
  back). 82 us standalone, maxabs 4.9e-07.
- `proj_res_synth.py`: out = xres + a @ W (o-proj + residual).
- `glm_synth.emit` with L=3e38: SwiGLU MLP per F=512 slice.
- DEVICE FINDING: DVE does not interlock read-after-write between its own
  consecutive ops; producers must bump SEM_DVE and consumers wait on it.

Device results (trn1 i-0adbefb8af607c610, 20 iters, same session as the
neuronx-cc build; y = block output vs f64 numpy):

| variant | executes | y maxabs | latency |
|---|---|---|---|
| per-op containers | 71 | 1.76e-06 | 6.80 ms |
| + fused MLP (`--fuse-mlp`) | 38 | 1.58e-06 | 3.46 ms |
| + fused qkv+rope (`--fuse-mlp --fuse-qkv`) | 13 + 2 copies | 1.70e-06 | 1.26 ms |
| + fused o-proj+residual (`--fuse`) | 9 + 2 copies | 1.70e-06 | 0.96 ms |
| neuronx-cc (jax, same layer) | 1 | 2.65e-06 | 0.185 ms |

Per execute ~60 us back-to-back on the same NEFF, ~100-130 us when the NEFF
changes (model switch). The direct path is launch bound; parity needs the
whole block in one graph (rms and sdpa inside the glm-style program:
row reduce, rsqrt, exp/max/sum, reciprocal - not yet built).

## 11. Phase 5b — the whole decode block as ONE graph (done)

`tools/block_synth.py` builds the full block (rms -> qkv+rope -> sdpa ->
o-proj+residual -> rms -> SwiGLU+residual) as one program from the
`tools/nisa.py` builders (glm_synth builders + ACT scale/bias pointer
modes, DVE reduce/reciprocal, Pool rsqrt). Everything is in the transposed
orientation (features on partitions); see the module docstring. Device
probes for every new builder: `tools/nisa_probe.py` (12/12).

Rules learned on device:
- DVE has no read-after-write interlock between its own ops -> `VeChain`
  (every DVE op waits on all previous ones; external waits ride on a
  1-element carrier op). Static regression: `tools/ve_raw_check.py`.
- Never let an engine read a PSUM bank while PE is still writing any region
  of it (PSUM_COLLISION, nrt status 1004, intermittent).
- Issue input DMAs in order of first use (one late small DMA serialized the
  whole program behind 10 MB of weights: 150 -> 121 us).
- RSQRT is real on the Pool engine (ALU 29), a stub on DVE. ACT identity(1)
  ignores the immediate bias, copy(0x80) honours it; the bias pointer works
  in the b[32]=0xAA form.
- Empty cache slots need a mask (exp bias pointer, -3e4).

Same-session comparison (trn1, `tools/direct_block.py` sweep; one-graph
and neuronx-cc numbers are 200 back-to-back executes; multi-NEFF chains
are chain wall time, which includes the model-switch cost):

| variant | launches | y maxabs vs f64 | latency | neuronx-cc (same session) |
|---|---|---|---|---|
| per-op containers | 71 | 1.76e-06 | 6977 us | 136 us |
| + fused MLP | 38 | 1.58e-06 | 3529 us | 117 us |
| + fused qkv+rope | 13 + 2 copies | 1.70e-06 | 1275 us | 117 us |
| + fused o-proj+res | 9 + 2 copies | 1.70e-06 | 979 us | 118 us |
| ONE graph (`--one`) | 1 (+2 cache-row copies, 5 us each) | 1.41e-06 | 115.7 us | 115.8 us |

(The 185 us cc figure quoted in section 10 was measured right after a
model switch; back-to-back cc is ~116 us.)

Second shape (`tools/block_one_device.py large`): H=1024, 8 q heads, 2 kv
heads, S=256 (POS=200, masked), I=1536: one graph 208.3 us vs neuronx-cc
190.8 us, y maxabs 1.39e-06 (cc 2.65e-06).

fp8: `tools/fp8_pe_probe.py` found the native E4M3 PE encoding (single pass,
acc flags 3/1-0-2, LW end = +127 B, fp8 moving operand); bit-exact on a
128x128x4 probe. Not yet used by the block (needs on-device activation
quantization) nor folded back into fp8_synth.py.

## 12. Weight streaming, fp8, and a real layer (done)

`tools/block_stream.py`: the one-graph block with every projection weight
streamed through an SB ring (chunks in PE consumption order, R slots, chunk
i's DMA waits on the PE count that freed slot i-R; Pool stream emitted in
construction order). Options: `fp8` (E4M3 weights + per-column scales,
on-device activation quantization, single-pass fp8 matmul), `gdev` (rms
weights applied on device, so checkpoint codes stay untouched), `attn`/`mlp`
(build one half), `assemble()` for explicit (real) operands.

| shape | path | ours | neuronx-cc (same session) | y error vs f64 (ours / cc) |
|---|---|---|---|---|
| H1024 NQ8 NKV2 S256 I1536 | f32 | 200 us | 187 us | 3.6e-07 / 5.4e-07 |
| H2048 NQ16 NKV8 I6144 (190 MB f32) | f32 | 913 us (32K x4 ring), 1263 us in a later, slower session | 898 / 1131 us | 4.8e-07 / 6.2e-07 |
| H512 / H1024 / H2048 | fp8 | 116 / 143 / 309 us | 110 / 148 / 340 us | rel-L2 3.5 / 3.6 / 3.6 % (both) |
| Devstral layer 0 (H5120 NQ32 NKV8 I32768, real fp8 codes) | fp8, 2 graphs | 356 + 6419 = 6775 us | 2982 us | rel-L2 1.83e-2 (both); logits top-1 equal, top-10 10/10 |
| Devstral layer 0 | f32 | not run (needs > 65536 PE instructions per stream even split in two) | 9523 us | cc 7.8e-07 |

Device rules found on the way (all also in AGENTS.md memory 63):
- trn1 E4M3 is the IEEE-style variant (max 240; 0x78+ = inf/NaN on the PE,
  casts saturate to 0x78 = inf); neuronx-cc rejects float8_e4m3fn on trn1.
- ACT has no read-after-write interlock either (SEM_ACT waits); ACT abs_1p
  returns NaN; a single ACT op with scale pointer + fp8 output writes zeros.
- A DIRECT2D descriptor with 16384 elements (k-blocks x partitions) dies with
  a sequencer BAD_OPCODE; 8192 works (ring chunks capped at 64 k-blocks).
- ~0.1 us per LDWEIGHTS+MATMUL pair: the transposed orientation (one
  128x128 weight block LW per 2 moving columns) makes the real fp8 MLP
  PE-instruction-bound - the reason it is 2.3x slower than cc. Next step:
  activation-stationary projections (moving = weights, 512 columns per MM).

### 12.1 Weights-moving MLP orientation -> the real layer in ONE graph (done)

`Prog.proj_rows` (block_stream `rows=True`, fp8): per k-tile the activation
tile [128 k, M] is the LDWEIGHTS (loaded once) and 512-column runs of the
weight rows stream through as the MATMUL moving operand into [M, 512] PSUM
banks (6 per group), the group is copied to SB and PE-transposed back into
[128, M] tiles so the rest of the program is unchanged. Devstral layer 0 PE
instructions 69286 -> 19127: the whole layer fits one graph.

| | ours | neuronx-cc fp8 | error vs f64 (both) |
|---|---|---|---|
| Devstral L0, one graph, rows | 2373 us | 2987 us | y rel-L2 1.83e-2, logits top-10 10/10 |
| Devstral L0, old 2 graphs | 357 + 6447 us | | same |
| H1024 synthetic fp8 (rows / not) | 152.8 / 142.6 us | 147 us | 3.58e-2 |
| H2048 synthetic fp8 (rows / not) | 338.2 / 309.7 us | 340 us | 3.64e-2 |

At small sizes the per-group copy + transposes cost more than they save;
`rows` pays off once the weight-block count dominates (the real layer).

### 12.2 Orientation auto-select, attention projections, real multi-layer stack (done)

- `rows="auto"` (default): MLP projections with >= 1536 128x128 blocks use the
  weights-moving orientation, q/k/v / o with >= 4096 (crossover sweep:
  768 blocks transposed wins, 2048 rows wins). Same session vs neuronx-cc fp8:
  H1024 142.3 vs 147.5 us, H2048 309.6 vs 340.9 us.
- Devstral L0 with every projection in rows: 2354 us (MLP-only rows 2374 us)
  vs neuronx-cc fp8 2983 us, identical numerics.
- `tools/real_stack.py`: L consecutive real Devstral layers (fp8 checkpoint
  codes), one NEFF for all layers, per-layer weight/KV buffers, the hidden
  row handed on by an on-device copy; vs an f64 reference (causal forward of
  the 128-token context, box-side) and a neuronx-cc stack chained the same way.

| layers | ours per layer | ours stack | cc per layer | cc stack | final logits vs f64 (ours / cc) |
|---|---|---|---|---|---|
| 2 | 2357 us | 4.78 ms | 3004 us | 6.33 ms | rel-L2 3.05e-2 / 2.71e-2, top-10 10/10 / 10/10 |
| 24 | 2358 us | 56.7 ms | 3103 us | 74.6 ms | rel-L2 3.36e-2 / 3.50e-2, top-10 10/10 / 9/10 |
| 28 | 2360 us | 66.2 ms | 3119 us | 87.5 ms | rel-L2 3.42e-2 / 3.02e-2, top-10 10/10 / 9/10 |
| 32 | - | device alloc failed at layer 30 (one NeuronCore's HBM: 28 fp8 layers + both stacks' buffers is the max) | | | |

Projected 40 layers (layers only, one NeuronCore, batch 1, 128 context):
ours 94.3 ms/token = 10.6 tokens/s, neuronx-cc 124.1 ms = 8.1 tokens/s.
(The serving engine runs the same model TP=2 at ~17 tokens/s; this is one core.)

### 12.3 Full Devstral model (all 40 layers) on both NeuronCores (done)

`real_stack.py WORKDIR 40 2`: layers 0-19 on NeuronCore 0, 20-39 on core 1,
serial pipeline (batch 1 has no overlap to gain), one hand-off of the 20 KB
hidden row through host memory (nrt_tensor_copy across cores fails;
hcopy 19 us). Both our stack and the neuronx-cc stack share the same
per-layer fp8 weight buffers (11.2 GB per core). Real full-model logits
(final norm + lm_head on the host) vs an f64 forward of the whole model:

| | per layer | per token (40 layers) | tokens/s | y rel-L2 | logits rel-L2 | top-1 / top-5 / top-10 |
|---|---|---|---|---|---|---|
| ours (one-graph fp8, rows) | 2358 us | 94.6 ms | 10.6 | 5.0e-2 | 8.2e-2 | == / 4/5 / 9/10 |
| neuronx-cc fp8 stack | 3124 us | 125.2 ms | 8.0 | 4.6e-2 | 8.1e-2 | == / 5/5 / 9/10 |

Batch 1, 128-token context, layers only (head/sampling on host, not timed),
measured in-chain (3 iterations), same session. The serving engine gets
~17 tokens/s on the same 2 cores because it is tensor-parallel (each layer
split over both cores: half the weight bytes per core per layer, ~1.2-1.3
ms/layer, a ~2.5 us all-reduce), uses NKI fused attention/MLP kernels with
an fp8 KV cache, and submits layers asynchronously (depth-8 queue) so launch
gaps are hidden. Our pipeline leaves one core idle at every moment; the
next lever is the same TP split (each core streams half the columns of
q/k/v/gate/up and half the rows of o/down, then a 20 KB partial-sum
exchange per projection pair).

### 12.4 Two-core tensor parallel, 40 real layers (done)

`tools/real_tp.py`: rank r = the serving engine's rank-r shards (16 q / 4 kv
heads, gate/up output columns, o/down input rows), own KV heads, replicated
norms. Per layer: attention halves on both cores concurrently (neffchain
`par`), host all-reduce `h1 = A0 + A1 - x` (`hlin`), MLP halves concurrently,
host all-reduce `y = B0 + B1 - h1`. Same prompt and f64 reference as 12.3.

| | per token | tokens/s | per layer |
|---|---|---|---|
| TP=2 (this) | 65.75 ms | 15.2 | 1644 us |
| serial 2-core pipeline (12.3) | 94.6 ms | 10.6 | 2358 us |
| serving engine (TP=2, NKI kernels, async) | ~58.7 ms | ~17 | ~1.2-1.3 ms device + host |

Per-layer breakdown (5 in-chain iterations): attention half 314 us (max of
the two cores), MLP half 1146 us (252 MB fp8 per core = ~220 GB/s, at the
HBM read ceiling), two host exchanges 2 x 47 us = 95 us (2 device reads + 2
writes of a 20 KB row each), remaining ~90 us = host-thread fan-out/join of
the two concurrent launches (2 per layer). Compute 89 %, exchange 6 %,
scheduling 5 %.

Accuracy after 40 layers vs f64: y rel-L2 5.3e-2, logits rel-L2 9.1e-2,
top-1 ==, top-5 4/5, top-10 10/10 (serial pipeline: 5.0e-2 / 8.2e-2, 9/10).

What would close the rest (~7 ms/token to the engine): (1) async submission
(queue the next launches while the host exchange runs) and persistent worker
threads instead of per-group spawn (~90 us/layer); (2) device-side
collectives (nrt collectives / cc_streams NEFFs, the engine's all-reduce is
~2.5 us) instead of the 47 us host exchange; (3) the attention half (314 us)
is launch- and small-op-bound - fusing it with the previous layer's MLP half
is blocked only by the all-reduce between them, so (2) also enables one
graph per core per layer. The exchange is not the bottleneck: the MLP weight
stream is.

### 12.5 Persistent workers, in-graph exchange (done); device collectives (not done)

| 40 real layers, TP=2, batch 1 | per token | tokens/s | per layer |
|---|---|---|---|
| host exchange, thread per launch (12.4) | 65.75 ms | 15.2 | 1644 us |
| host exchange, persistent spinning worker per core | 63.99 ms | 15.6 | 1600 us |
| exchange inside the graphs via host-placement rows (`--combine`) | **60.65 ms** | **16.5** | 1516 us |
| serial 2-core pipeline (12.3) | 94.6 ms | 10.6 | 2358 us |
| serving engine | ~58.7 ms | ~17 | |

`--combine`: each graph writes its row output to an NRT_TENSOR_PLACEMENT_HOST
tensor; the next graphs on both cores DMA both partial rows (and their own
previous state row) into partitions 0..5 of the x region and one
LW(6 rows) x MM([-I; I; I]) per k-tile gives the summed x^T. The host only
queues launches (2 concurrent pairs per layer). Per layer: attention launch
337 us, MLP launch 1176 us (slower core of each pair); the in-graph PCIe
reads cost ~30 us per launch vs 47 us per host exchange. Accuracy after 40
layers vs f64: y rel-L2 6.2e-2, logits rel-L2 7.7e-2, top-1 ==, top-5 4/5,
top-10 9/10 (fp8 noise; the host-exchange run: 5.3e-2 / 9.1e-2 / 10/10).

Cross-core probes: binding a core-0 DEVICE tensor into a core-1 NEFF fails
(`NMGR:dlr_check_tensor_set_on_same_vtpb_v2 Tensor input0 allocated on HBM 0
was passed to a model loaded on lnc 1. That is not supported.`, status 2);
`nrt_tensor_copy` across cores fails (status 2); HOST-placement tensors work
as one core's output and the other's input. One graph per core per layer
(attention + MLP with the all-reduce in the middle) needs a cross-core
barrier inside the stream, i.e. the runtime collectives (P14: cc_streams +
PSEUDO_TRIGGER_COLLECTIVE from the dec1_128 oracle, nrt_load_collectives);
not attempted here - a wrong collective hangs both cores and needs an
instance stop/start. Expected gain: one launch (~60-100 us) per layer =
2.5-4 ms/token, which would pass the engine.
