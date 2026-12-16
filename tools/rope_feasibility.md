# RoPE / rope_quant NEFF lowering — feasibility report

Date: 2026-12-16 · branch `rocm-to-neff` @ e0f01fe · verdict: **lowering NOT clear → no emitter built** (deliverable B).

Task was to decode `rope` + `rope_quant` from `runtime/src/ops.hip`, pick a sin/cos
lowering among (a) custom ACT LUT, (b) DVE polynomial, (c) host-precomputed table + DMA,
and build `tools/rope_synth.py` only if the lowering is clear. It is not: (a) and (b) are
mathematically dead on trn1, and (c) requires an op-interface change plus two unproven
device mechanics. Building it now would be forcing a broken emitter.

---

## 1. Exact op semantics (decoded from ops.hip)

### 1.1 `rope_kernel` — runtime/src/ops.hip:181-192

```cpp
__global__ void rope_kernel(uint16_t *x, const int *positions, int rows, int heads, float theta) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * size_t(heads) * 64)
        return;
    int row = int(i / (size_t(heads) * 64)), d = int(i % 64);
    size_t base = (i / 64) * 128 + size_t(d);
    float angle = float(positions[row]) * powf(theta, -float(2 * d) / 128), s, c;
    sincosf(angle, &s, &c);
    float a = device::bf16(x[base]), b = device::bf16(x[base + 64]);
    x[base] = device::bf16(a * c - b * s);
    x[base + 64] = device::bf16(b * c + a * s);
}
```

Host wrapper `rope()` (ops.hip:302-309): `n = rows*heads*64`, grid `ceil(n/256)`, block 256.

Semantics:
- `x` is `[rows, heads, 128]` bf16, rotated **in place**.
- Per `(row, d)` with `d ∈ [0,64)`: pair `(x[...d], x[...d+64])` = `(a, b)`.
- `angle = positions[row] * theta^(-2d/128)`; `s,c = sincos(angle)`.
- `x[d] = bf16(a*c - b*s)`, `x[d+64] = bf16(b*c + a*s)` — a 2×2 rotation per pair.
- `inv_freq[d] = theta^(-2d/128)` depends only on `d` and the **constant** `theta`
  (call site: `rope_quantize(..., theta=1000000)`, model.cpp:1036/1568). So
  `inv_freq` is a 64-entry compile-time constant vector — `powf` is **not** a runtime
  problem; the host precomputes it. The only runtime-hard math is `sincos(pos * inv_freq)`.

### 1.2 `rope_quantize_kernel` — runtime/src/ops.hip:94-126

```cpp
__global__ void rope_quantize_kernel(uint16_t *q, uint16_t *k, const int *positions, int heads,
                                     int kv_heads, float theta, uint8_t *q8, float *q_scale) {
    const int row = int(blockIdx.x), h = int(blockIdx.y), lane = int(threadIdx.x);
    const bool query = h < heads;
    uint16_t *x = query ? q + (size_t(row) * size_t(heads) + size_t(h)) * 128
                        : k + (size_t(row) * size_t(kv_heads) + size_t(h - heads)) * 128;
    const int d = lane & 63, half = lane >> 6; // lanes 0-63: pair (d, d+64) handled by lane d
    __shared__ float rotated[128];
    __shared__ float red[128];
    if (half == 0) {
        float angle = float(positions[row]) * powf(theta, -float(2 * d) / 128), s, c;
        sincosf(angle, &s, &c);
        const float a = device::bf16(x[d]), b = device::bf16(x[d + 64]);
        rotated[d] = device::bf16(device::bf16(a * c - b * s));
        rotated[d + 64] = device::bf16(device::bf16(b * c + a * s));
    }
    __syncthreads();
    x[lane] = device::bf16(rotated[lane]);
    if (!query)
        return;
    red[lane] = fabsf(rotated[lane]);
    __syncthreads();
    for (int s = 64; s; s /= 2) {
        if (lane < s)
            red[lane] = fmaxf(red[lane], red[lane + s]);
        __syncthreads();
    }
    const float scale = device::scale(red[0]);
    const size_t head_row = size_t(row) * size_t(heads) + size_t(h);
    if (lane == 0)
        q_scale[head_row] = scale;
    q8[head_row * 128 + size_t(lane)] = device::fp8(rotated[lane] / scale);
}
```

Host wrapper `rope_quantize()` (ops.hip:251-261): grid `(rows, heads+kv_heads)`, block 128.

Semantics:
- `h < heads` → query head of `q`; else kv head of `k` (`h-heads`).
- Same rotate-half as `rope_kernel`, but the rotated value is rounded to bf16 **twice**
  (`bf16(bf16(...))`) and written back to `x[lane]` for **both** q and k (line 111 runs
  before the `!query` early-return). So **k stays bf16, rotated in place**; q is also
  written back bf16.
- Query heads additionally: per-head max-abs reduce over the 128 rotated values →
  `scale = device::scale(max)` (`m==0 → 1`, else `max(m/448, 2^-126)`) →
  `q_scale[head_row] = scale`, `q8[head_row*128 + lane] = device::fp8(rotated/scale)`
  (E4M3). `q_scale` is `[rows, heads]` f32; `q8` is `[rows, heads, 128]` u8.
- Net outputs of `rope_quantize`: q bf16 (RMW), k bf16 (RMW), q8 u8, q_scale f32.
  Two in-place buffers + two fresh outputs — the RMW ping-pong contract (memory 35/59:
  output must be a separate HBM var, never alias an input) already makes this heavier
  than plain `rope` before any trig is considered.

### 1.3 Frontend expectation

`tools/hip_frontend.py`:
- `KERNELS["rope_kernel"]` / `KERNELS["rope_quantize_kernel"]` (lines 286-297) registered
  with `needs=` naming exactly this gap: *"positions input + angle = pos * theta^(-2d/128):
  pow via exp/log LUT, sincos via custom ACT tables (or DVE polynomial), rotate-half =
  2 DVE muls + add per pair. Engine: SP + ACT + DVE."*
- `OPS_WIRE["rope"]` / `OPS_WIRE["rope_quant"]` (lines 337-343): `emitter=None` (unimplemented).
- `_OPS_HIP_WRAPPERS` (lines 444-456): `rope → rope`, `rope_quantize → rope_quant`.
- No `build_rope_plan` / `_OP_BUILDERS` entry exists; `build_op_plan("rope")` raises
  `UnimplementedOpError`. So the expected interface today is `rope(x, pos, rows, heads, theta)`
  with `pos` a device input tensor.

---

## 2. The lowering decision reduces to sin/cos

`angle[r,d] = pos_r * inv_freq[d]`, `inv_freq` = 64 host constants. Everything else
(angle build, rotation, and for rope_quant the per-head max + E4M3) is ordinary DVE/ACT
work with proven op codes. The single blocker is producing `sin(angle)`, `cos(angle)` for
`angle` up to `max_pos * 1.0` (inv_freq[0] = 1.0; e.g. pos 131072 → angle ~1.3e5 rad).

---

## 3. Lowering analysis

### (a) Custom ACT LUT — **NOT VIABLE** (math, not schema)

The metadata schema **does** support a new function: `profile_meta_data[]` in
`tools/ref_tables/<set>/<set>.json` carries one entry per named function with a free
`func_id` (the op33 slot), `exp_offset`, `pwl_control_base_pos/neg`, symmetry flags,
`small/large_*_signal_exp_threshold` + `mantissa_threshold`, `lower/upper_bound`.
Proven func_ids: identity=1, leaky_relu=3, tanh=6, sigmoid=5, silu=36
(`silu/silu_and_others.json` `silu_32p.func_id=36`, `sigmoid/sigmoid_and_others.json`).
`act_info.json` `act_func_sets[]` maps set name → `{bkt_bin, ctrl_bin, profile_json, act{...}}`.
So adding a `sincos` set with two func_ids is *schema-legal*.

Why it still cannot express sin/cos:
- `bkt.bin` = N records of 8 f32 `(y0,d0,c2,c3,x0,0,0,0)`, segment
  `y = y0 + d0*dx + c2*dx^2 + c3*dx^3`, `dx = x - x0` (decoded offline vs tanh records,
  `Behemoth-qtip-glm-fp4/tools/act_lut.py:5-7`). It is a **piecewise-linear/cubic
  approximation of a 1-D function over the input domain**, selected by the input's
  **exponent** (`exp_offset`, small/large-signal exp+mantissa thresholds route which
  `pwl_control` region runs). That routing exists for exp-family functions whose output
  magnitude tracks the input exponent (exp/softplus/silu/tanh).
- sin/cos are **periodic and bounded over an unbounded domain**. The exponent of the
  input carries no phase information, so exponent routing cannot pick the right segment;
  a PWL fit over `[-inf, inf]` cannot represent an forever-oscillating function.
- There is **no range-reduction / modulo** capability in the ACT path. The only `MOD`
  is a DVE ALU stub (below). Without `angle mod 2π` the LUT input domain is unbounded.
- The `act_lut.py` probing strategy (clone a set, squash coeffs, tag `y0` to reveal the
  input→record map) confirms the engine is a plain `x → record → y` map with exponent
  routing — no modular arithmetic anywhere in the control words.

Verdict: schema allows a new `func_id`, but the ACT math cannot represent sin/cos for
arbitrary positions. **Dead.** (It would only work for a bounded `angle < 2π`, i.e.
`pos < ~6` for d=0 — useless for real contexts.)

### (b) DVE polynomial — **NOT VIABLE** (no range reduction)

DVE ALU (`op65` field `0x8000 | ALU_OP`, `docs/opcode-enum.md:221-228`):
- Device bit-exact: `0x8004 ADD`, `0x8005 SUB`, `0x8006 MULT`, `0x8008 MAX`, `0x8009 MIN`
  (plus ABSOLUTE_VALUE / BITWISE_NOT / BYPASS per memory 60).
- **Stubs**: `0x8007 DIVIDE` *executes but returns 0* (`docs/opcode-enum.md:226-227`);
  `MOD`, `CRC32`, `RSQRT (0x801D)`, `0x1E/0x1F`, `POW (0x801A)` are stubs (memory 60:
  RSQRT = pure copy of src0, DIVIDE = zero). `DIVIDE`/`MOD`/`RSQRT`/`POW` all unwired.
- The 171-op enum (`tools/opcode-enum.json`) has **no** `FLOOR`/`TRUNC`/`ROUND`/
  `FLOAT_TO_INT`. The only conversion is `CAST` ("Cast / dtype convert"), which is
  **not** in the `oracle_used` set (never device-validated in this repo) and would still
  leave two problems:
  1. Range reduction `r = angle - 2π*trunc(angle/2π)` needs `trunc` (CAST f32→i32) and a
     `2π*qi` MULT. For large `angle` (~1.3e5) `f32` has ~7 digits → `2π*qi` absolute error
     ~`1.3e5 * 2^-23 ≈ 0.016 rad` **before** the polynomial even runs — a ~0.9° phase
     error, significant for RoPE attention scores.
  2. A sin polynomial over a full period still needs **quadrant logic** (which quarter of
     `2π` the reduced angle is in), i.e. the integer quotient again — same stub wall.

Verdict: no division/modulo/floor on DVE → no range reduction → no polynomial sin/cos.
**Dead.**

### (c) Host-precomputed table + DMA — **viable in principle, but interface change + 2 unproven mechanics**

Host computes `cos/sin` (and `inv_freq`), DMAs them into SB, DVE applies the rotation.
This sidesteps (a)/(b) entirely. But it is **not** a drop-in for `rope(x, pos)`:

1. **Interface change.** `pos` is runtime data; the device cannot turn it into a trig
   table without (a)/(b). So the op must take the tables as inputs:
   `rope_apply(cos_tab, sin_tab, ...)` instead of `rope(x, pos, ...)`. The task itself
   flags this: *"changes the op interface (extra input tensor)."*

2. **The rotation is pairwise, elementwise DVE cannot do it directly.**
   `y[d] = x[d]*c - x[d+64]*s` and `y[d+64] = x[d+64]*c + x[d]*s` — each output needs
   **two different input elements** (`x[d]` and `x[d+64]`). Proven DVE ops (`op65`) are
   contiguous elementwise `dst[i] = src0[i] ALU src1[i]`; they cannot combine
   `src0[i]` with `src0[i+64]`. Tiling `c`/`s` over both halves does **not** help:
   `y[d] = x[d]*c[d] - x[d]*s[d]` is wrong (second term must use `x[d+64]`).
   The minimum device lowering therefore needs the pair halves **aligned across two
   input tensors**: host splits `x → x_lo[.., 0:64]`, `x_hi[.., 64:128]` (contiguous),
   then 5 proven DVE ops:
   ```
   t1 = x_lo * c      (MULT)
   t2 = x_hi * s      (MULT)
   y_lo = t1 - t2     (SUB)
   t3 = x_hi * c      (MULT)
   t4 = x_lo * s      (MULT)
   y_hi = t3 + t4     (ADD)
   ```
   All five are device-proven op codes (MULT/ADD/SUB, memory 59/60). This part is clear.

3. **Two unproven output mechanics remain:**
   - **Multi-output.** `y_lo`/`y_hi` are two tensors. A 2-output NEFF wrapper *loads and
     executes* (memory 30: "MULTI-OUTPUT WRAPPER SOLVED ... With 2-output heads runtime
     builds full tensor set (load+execute OK)"), but its **numerics were wrong** for the
     `rms_g` 2-chain case. A simple 2-output elementwise is more likely correct, but it
     is **unverified for this structure** and cannot be device-checked here (no device
     commands allowed).
   - **Single interleaved `output0 [rows,heads,128]`.** To get one interleaved output the
     two DVE writers must hit `dst` offsets `0` and `+64*4` within each head row, or the
     pool DMA must permute — both need **strided DVE writes / DMA permute**, which are not
     in the proven set (`op65` patterns here are contiguous; `DMA_TRANSPOSE`/
     `DMA_GATHER_TRANSPOSE` geometry is undecoded).

So (c) is buildable **only after** deciding the output contract and verifying the
2-output (or strided-write) mechanics on device. That is decode/verify work, not a
clear lowering.

---

## 4. Recommendation

Do **not** ship a `rope_synth.py` now. Two honest paths:

**Path 1 — device op via (c), `rope_apply` (recommended if rope must run on-device).**
New op `rope_apply(x_lo, x_hi, c_t, s_t) → (y_lo, y_hi)`, 5 DVE ops, host does trig +
half-split. Before building:
1. Verify a minimal **2-output** elementwise container gives correct numerics on trn1
   (the one unknown; memory 30 proves load+execute, not numerics for a fresh structure).
2. Decide output contract: 2 outputs (`y_lo`, `y_hi`, caller re-interleaves) vs single
   interleaved `output0` (needs strided DVE write or DMA permute decode).
3. Confirm the runtime accepts the interface change (`pos` → precomputed `cos/sin` +
   host half-split). Note `docs/neuron-fused.md` / `neuron-layer-opt.md` already list
   "RoPE rows" as a **host** chunk — if the goal is just to get rope off the critical
   device path, computing it host-side may be the simplest correct answer.

**Path 2 — keep rope host-side.** The runtime already computes RoPE rows on the host
(per-layer host breakdown). If on-device rope is not a hard requirement, this needs no
NEFF work at all.

`rope_quant` is strictly harder than `rope` (2 RMW buffers + 2 fresh outputs + E4M3), so
it inherits whatever rope decision is made, plus the RMW ping-pong contract. The E4M3
quant sub-piece (per-head max + `device::scale` + encode) is separable and matches the
`rmsnorm_quant`/`silu_quant` "quantize direction" already specced in `hip_frontend.py`
(`quantize_rows`, `encode_e4m3`, `quantization_scale` at hip_frontend.py:76-160) — that
piece can be built independently of the trig question if wanted.

---

## 5. Open questions (must decide before wiring + device verification)

1. **Output contract for `rope_apply`:** 2 outputs (`y_lo`,`y_hi`) or single interleaved
   `output0`? (Determines whether strided-DVE/DMA-permute decode is needed.)
2. **2-output numerics:** verify a trivial 2-output elementwise container on trn1 before
   committing to the multi-output design.
3. **Interface acceptance:** does the runtime/frontend accept `rope_apply(cos,sin,...)`
   with host-computed trig + host half-split, or must `pos` stay a device input?
4. **`rope_quant` RMW:** q and k are rotated **in place** in the HIP kernel. On device,
   in-place = separate output var + host copy/swap (memory 35/59). Confirm the runtime
   can bind q/k as both input and output (buffer swap) for the quant path.
5. **Precision target:** HIP does `bf16(bf16(a*c - b*s))` (double rounding) for
   rope_quant and single `bf16(...)` for rope. Decide whether the NEFF path must match
   the bf16 rounding exactly or f32-with-final-cast is acceptable (affects y_ref tolerance).
6. **theta / inv_freq:** confirm `theta` is fixed per model (call sites use 1e6) so
   `inv_freq` can be a baked constant; if theta is ever runtime-variable, the host must
   recompute the table per execute.

---

## 6. Evidence index

| Claim | Source |
|---|---|
| rope_kernel semantics | `runtime/src/ops.hip:181-192` |
| rope_quantize_kernel semantics | `runtime/src/ops.hip:94-126` |
| host wrappers / launch geometry | `runtime/src/ops.hip:251-261, 302-309` |
| theta=1e6 call sites | `runtime/src/model.cpp:1036, 1568` |
| frontend rope gap + needs | `tools/hip_frontend.py:286-297, 337-343, 444-456` |
| E4M3 quant math | `tools/hip_frontend.py:76-160` |
| ALU enum + DIVIDE stub | `docs/opcode-enum.md:221-228` |
| 171-op enum, no floor/trunc | `tools/opcode-enum.json` |
| ACT bkt/ctrl/profile schema | `tools/ref_tables/sigmoid/sigmoid_and_others.json`, `silu/silu_and_others.json`, `sigmoid/act_info.json` |
| ACT LUT construction + probing | `Behemoth-qtip-glm-fp4/tools/act_lut.py:1-159` |
| silu emitter pattern (to follow) | `tools/silu_synth.py` |
| DIVIDE/RSQRT/MOD/POW stubs, ALU map | AGENTS.md memory 60 |
| 2-output load+execute, rms_g numerics wrong | AGENTS.md memory 30 |
| RMW ping-pong contract | AGENTS.md memory 35/59 |
| design-doc rope gap | `docs/hip-frontend-design.md` |

---

## 7. `git status --short`

```
$ git status --short
?? tools/rope_feasibility.md
?? tools/silu_quant_synth.py
```

- `tools/rope_feasibility.md` — this task's only deliverable (new file).
- `tools/silu_quant_synth.py` — **NOT created by this task.** It targets a different op
  (`silu_quant`), is untracked, and was absent at task start (tree clean, first
  `git status --short` empty). Left untouched — not committed, not deleted. Flagged for
  the user to disposition.

No existing tracked file edited. No device commands run.