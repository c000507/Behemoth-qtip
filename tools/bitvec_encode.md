# bitvec_encode — FP8-E4M3 quantize ENCODE, isolated device spec

Status: **spec + probe written, NOT yet device-run.** This is the encode tail of
the Stage Q sketch in `tools/rmsnorm_quant_synth.py:35-57` (Q4..Q15), lifted out
into a standalone 1-input / 1-output container so the bit-level chain can be
validated on trn1 without the rmsnorm/divide front half.

Input contract: `v` = the **pre-divided** row (f32, `y1/scale` already computed
upstream). The probe starts at `|v|`. Output: `q` = one u8 E4M3 code per element,
written as one u32 per element (host reads `.view(np.uint8)[0::4]`).

Companion probe: `tools/bv_encode_probe.py` (emits `probe.neff` + `IN0.bin` +
numpy refs, `--selftest` runs numpy-only).

---

## The chain — 12 DVE ops (1 memset + 11 arith/bitvec)

Symbolic addresses (each a private SB buffer, ping-pong, memory-35 chain-race
fix). `n=256`, `P=n/128=2`; layout from `SCRATCH0=0x4000`, 4n bytes/slot.

| addr | buf | produced by | meaning |
|------|-----|-------------|---------|
| `v`   | input | pool DMA in | pre-divided f32 row |
| `au`  | `|v|` | op65 ABS | sign-cleared bits |
| `e`   | `au>>23` | op83 SHR | f32 exponent field |
| `t2`  | `au>>20` | op83 SHR | exp+top-3 mantissa |
| `m3`  | `t2&7` | op83 AND | **RZ** mantissa (3 bits) |
| `e2`  | `e-120` | op65 SUBTRACT_INT | rebias 127→7 |
| `s0`  | `v>>31` | op83 SHR | sign bit |
| `b1`  | `s0<<7` | op83 SHL | sign in bit7 |
| `b2`  | `e2<<3` | op83 SHL | exp in bits 3..6 |
| `b3`  | `b1|b2` | op65 BITWISE_OR | sign+exp |
| `q32` | `b3|m3` | op65 BITWISE_OR | + mantissa |
| `q`   | `q32&0xFF` | op83 AND | final u8 code |
| `c120`| 120 | op73 MEMSET | rebias constant |

Op sequence (DVE stream order; only the first op waits the input DMA, only the
last carries the completion update — `bv_addr_probe.py` head wiring):

```
op73  memset  c120 = 120                       (value u16@42, count=1)      [G3]
op65  ABS     au  = |v|          wait (8,GE16) ALU 0x8019                    [V]
op83  SHR     e   = au >> 23                                         op0 3   [V]
op83  SHR     t2  = au >> 20                                         op0 3   [V]
op83  AND     m3  = t2 & 7                                          op0 10   [V]
op65  SUB_INT e2  = e - 120      src1=c120 num=1 (broadcast) ALU 0x80C6     [O] G1
op83  SHR     s0  = v >> 31                                         op0 3   [V]
op83  SHL     b1  = s0 << 7                                          op0 16  [V]
op83  SHL     b2  = e2 << 3                                          op0 16  [V]
op65  OR      b3  = b1 | b2                          ALU 0x800B               [O] G2
op65  OR      q32 = b3 | m3                           ALU 0x800B               [O] G2
op83  AND     q   = q32 & 0xFF      upd (6,19)                        op0 10  [V]
```

`[V]` = device-verified. `[O]` = OPEN, best guess, needs device iteration.

---

## op83 layout — corrected (single 64B instruction, u32 addr)

The `bv_synth` / `rmsnorm_quant_synth` "op83 = 32B head + op8 32B carrier, u16
addresses" parse is a **misparse** (`tools/bitvec_isa_decode.md` Q4). op83
(`TENSOR_SCALAR_BITVEC_OP`, `0x53`) is **one** 64-byte instruction
(`v2.NEURON_ISA_TPB_S3D3_TS_STRUCT`), device-proved by `tools/bv_addr_probe.py`
(op83 SHR at `0x14820` → `in>>4` exact on trn1):

| off | size | field |
|-----|------|-------|
| 0 | 1 | opcode `0x53` |
| 1 | 1 | word_len `16` |
| 4 / 5 | 1+1 | wait mode / wait idx |
| 6 / 7 | 1+1 | update mode / update idx |
| 8 | 4 | events_semaphore_value |
| 12 | 1 | accumulator_cmd = 0 |
| **16** | **4** | **src_mem_pattern_start_addr (u32)** |
| 19 | 1 | src addr_reg_marker = 0 (immediate) |
| 32 / 33 | 1+1 | in_dtype / out_dtype (`8` = INT32) |
| 34 | 1 | num_active_channels |
| 36 | 1 | **op0** (`3`=SHR, `10`=AND, `16`=SHL) |
| **40** | **4** | **imm0_imm_bitvec_uint32** (shift / mask) |
| **48** | **4** | **dst_mem_pattern_start_addr (u32)** |
| 51 | 1 | dst addr_reg_marker = 0 (immediate) |

Each `*_mem_pattern` is 16B: `addr u32 @+0`, `step i16 @+4`, `fill u16 @+6/@+8`,
`num u16 @+10`, `u16=1 @+12/@+14`. The address is a full u32 (marker = top byte,
`0` = immediate), so scratch above `0xFFFF` is directly addressable — **no
mod-2^16 wrap** (the `rmsnorm_quant_synth._addr` wrap was the bug, not a hardware
limit). `bv_encode_probe.op83` writes this layout; `num` defaults to `n` and
`nch` to `128` (the `bv_addr_probe` device-validated values; the dec8s_x oracle
uses `nch=8`/`num=1` as the first fallback knobs).

---

## Q1 — exact op sequence, and why it differs from the rmsnorm sketch

The rmsnorm sketch (`rmsnorm_quant_synth.py:44-57`) and this probe agree on the
arithmetic but diverge on **three** ops. Each divergence is a deliberate choice
to trade one open risk for another:

| step | rmsnorm sketch | this probe | why |
|------|----------------|------------|-----|
| sign-clear → `au` | Q5/Q6 `SHL 9`+`SHR 9` | op65 `ABS 0x8019` | sketch is **buggy** (see below) |
| rebias `e-120` | Q10 op67 TENSOR_SCALAR | op65 `SUBTRACT_INT 0x80C6` | op67 scalar-imm ALU code unknown (`rmsnorm:87`) |
| pack `b1\|b2`, `b3\|m3` | Q13/Q14 op81 OR | op65 `BITWISE_OR 0x800B` | op81 src1 = B-reg, staging unknown (`rmsnorm:54`) |

**SHL9/SHR9 sketch bug (`rmsnorm_quant_synth.py:45-46`).** The sketch computes
`au = (v << 9) >> 9` to "clear the sign". `v << 9` shifts bits 31..23 out (sign
**and** all 8 exponent bits); the following logical `>> 9` refills with zeros, so
`au = v & 0x7FFFFF` — mantissa only, exponent destroyed → `e` always 0. Correct
sign-clear is `v & 0x7FFFFFFF` (drop bit31 only). The probe uses device-proven
op65 `ABSOLUTE_VALUE 0x8019` (`dve_add_synth.py` ALU map, bit pattern =
`v & 0x7FFFFFFF`) instead. If the SHL9/SHR9 form is ever wanted it must be
`SHL 1`+`SHR 1` (logical), not 9.

**Pack must be bitwise OR, not f32 ADD.** `b1`,`b2`,`m3` are small integers held
as f32 bit patterns; an f32 ADD of small ints lands in the denormal range and
corrupts the fields. The fields are disjoint bit ranges, so bitwise OR is the
correct combiner. op65 `BITWISE_OR 0x800B` keeps both operands in SB (no B-reg
staging); op81 OR is device-proven but its src1 is a B-register staged by pool
desc1 (`bv_synth.py:14-16`), whose scratch→B-reg path is undecoded. Probe picks
op65 OR (simpler wiring, unprobed ALU) over op81 OR (proven ALU, unknown
staging). Device run decides which risk is real.

---

## Q2 — numpy reference (encode-only)

Two references ship in the probe; both are encode-only (input = pre-divided row):

- **`encode_ref` (RNE target)** — mirrors `hip_frontend.encode_e4m3`
  (`hip_frontend.py:100`) / `numeric.hpp`: round-to-nearest-even, saturate finite
  overflow + inf to ±`E4M3_MAX=448` (`hip_frontend.py:72`), NaN keeps sign,
  subnormals down to `2^-9`. Cross-checked in `--selftest`: **maxdiff 0** vs
  `hip_frontend.encode_e4m3` and vs `rmsnorm_quant_synth._e4m3_encode_scalar`.
- **`encode_rz` (device model)** — bit-trick replica of the emitted chain
  (op83 SHR/SHL/AND + op65 ABS/SUBTRACT_INT/BITWISE_OR), including exponent-field
  wraparound for `|v| < 2^-6` and **no** subnormal/saturation/rounding handling.
  This is what the device should actually produce.

`--selftest` prints the first 32 codes side-by-side (RNE vs RZ) and the
RZ-vs-RNE mismatch count. Expected divergence classes (all confirmed):

| class | example | RNE | RZ | cause |
|-------|---------|-----|-----|-------|
| zero | `0.0` | `0x00` | `0x40` | `e2 = 0-120` wraps |
| subnormal | `2^-7` | `0x04` | `0x00` | no subnormal path |
| saturation | `500.0` | `0x7e` | `0x7f` | no clamp to 448 |
| rounding | `0.1` | `0x1d` | `0x1c` | RZ truncates |
| denormal in | `1e-30` | `0x00` | `0x1a` | exp-field garbage |
| inf/NaN | `inf` | `0x7e` | `0x38` | chain has no NaN/inf path |

RZ max relative error `2^-3` vs RNE `2^-4` — both inside the fp8 quantization
approximation budget, so RZ is an acceptable first device target.

---

## Q3 — proven vs unproven

| op | ALU/mode | status | evidence |
|----|----------|--------|----------|
| op65 `ABSOLUTE_VALUE` | `0x8019` | **[V]** | `dve_add_synth.py` ALU map (device-probed trn1 2026-12-16) |
| op83 SHR/SHL/AND | op0 3/16/10 @36 | **[V]** | corrected single-64B u32 layout (`bitvec_isa_decode.md`); SHR device-proved trn1 2026-12-16 (`bv_addr_probe.py`, addr `0x14820` → `in>>4` exact) |
| op83 AND final + upd | upd u16@6 = `(6<<8)\|19` | **[V]** | one final completion update; `bv_addr_probe.py` head wiring |
| op65 `SUBTRACT_INT` | `0x80C6` | **[O]** G1 | enum known (`dve_add_synth.py:111`), never exercised |
| op65 `BITWISE_OR` | `0x800B` | **[O]** G2 | enum known (`dve_add_synth.py:106`); op65 OR not probed (op81 OR is) |
| op73 MEMSET value | `@42 u16` | **[O]** G3 | `silu_synth.memset` (device-proven) writes only 0; value field is rmsnorm-sketch |
| op65 src1 broadcast | `num=1` | **[O]** G1 | period-1 scalar fan-out assumed (part of the rebias step) |
| DVE→DVE chaining | stream order | **[O]** G5 | no per-op semaphores; ping-pong dst only |

op65 ALU behavior caveats (`dve_add_synth.py`): `0x8007 DIVIDE` and `0x801D
RSQRT` are **stubs** (divide→0, rsqrt→copy src0) — irrelevant here (no divide in
the encode tail) but the reason the rebias uses SUBTRACT_INT, not a divide.

---

## Q4 — RNE upgrade path + open gaps

**RNE upgrade.** RZ truncates; RNE needs `mant + 0x7FFFF + ((mant>>20)&1)` before
the `>>20`. That requires op65 `ADD_INT 0x80C4` (`dve_add_synth.py:109`, enum
known, **never exercised on device**) plus a carry path into the exponent. The
upgrade is a documented follow-up, not this probe. Until ADD_INT is device-proven,
the chain stays RZ.

**Open gaps (flagged, not resolved offline):**

- **G1** op65 `SUBTRACT_INT 0x80C6` (rebias `e-120`), incl. the src1 `num=1`
  (period-1) scalar-broadcast assumption that fans the single 120 across all n
  lanes. Fallback: op67 TENSOR_SCALAR_ARITH (unit verified in rmsg) but its
  scalar-imm SUB ALU code is unknown (`rmsnorm_quant_synth.py:87`).
- **G2** op65 `BITWISE_OR 0x800B` (pack). Fallback: op81 OR (device-proven ALU)
  but src1 B-reg staging unknown (`bv_synth.py:14-16`).
- **G3** op73 MEMSET value field `@42` for the 120 constant. `silu_synth.memset`
  (device-proven) has **no** value field (writes 0); the rmsnorm `_op73` value
  field is a sketch. Zero-extend-to-int32 assumed.
- **G4** op83 address width — **RESOLVED 2026-12-16.** The corrected single-64B
  u32 layout addresses scratch above `0xFFFF` directly; `bv_addr_probe.py` ran
  op83 SHR at `0x14820` on trn1 and got `in>>4` back exactly. No mod-2^16 wrap
  needed; the u16 parse in `bv_synth` / `rmsnorm_quant_synth._addr` was a
  misparse (`bitvec_isa_decode.md` Q4). At n=256 the layout ends `0x7400`, well
  inside the 24-bit immediate range.
- **G5** DVE→DVE chaining relies on stream order + ping-pong dst buffers; no
  per-op semaphores. If the DVE is not strictly in-order, intermediate ops can
  read stale buffers.
- **op65 requires n>128.** `dve_add_synth.py:135` raises for `n<=128` (that range
  uses op67 template B). The probe therefore runs **n=256 (P=2)**, not n=128.
  op65 is device-proven only at n>128 (`silu_synth.VALIDATED = {1024,4096,8192}`).
- **ACT container.** Encode needs no activation, so `Activation0.bin` is a
  prologue-only passthrough, but `activation_function_sets=["exp_and_others"]` +
  the bundled `exp_and_others`/`default_*` tables are shipped (matches the proven
  ew shape; `lift_hip.emit_elementwise` always sets the set). **Open:** whether
  `nrt_load` accepts a prologue-only ACT for a graph with zero ACT ops.

---

## Probe usage

```
python3 tools/bv_encode_probe.py [outdir]        # emit probe.neff + IN0.bin + refs
python3 tools/bv_encode_probe.py --selftest      # numpy-only, print expected codes
python3 tools/bv_encode_probe.py --compare dev/out0.bin   # device out vs refs
```

Container: 1 input (`input0`) + 1 output (`output0`), `DGETable0 list=[1,2]`,
pool `hbm(0)`→`v` (sem 8, +16), `q`→`hbm(1)` (sem 12, waits sem 6). Device run
(orchestrator, **not** run here):

```
neuronctl run probe.neff IN0.bin --out dev
```

Output convention: `output0` = `q`, one u32/elem (4n bytes); host reads
`.view(np.uint8)[0::4]` to recover the u8 code. `--compare` masks the low byte
and reports `dev_vs_rne`, `dev_vs_rz`, `rz_vs_rne` mismatch counts.