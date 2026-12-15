# Weight dequantization investigation (trn1)

Status: investigation complete. Verdict measured on device: **fp8 native = GO,
sub-8-bit software dequant = NO-GO**. The real serving layer already runs the GO
path (native fp8xfp8 PE matmul), so dequantization is *free on the hot path* —
dedicated dequant kernels only matter for the three cold paths listed below.

All numbers measured on trn1 (i-0adbefb8af607c610, libnrt 2.33.10, neuronx-cc
2.26 oracles) unless noted. Sources: AGENTS.md memories 30, 33-36, 39-43;
docs/neuron-quant-feasibility.md; docs/neuron-unpacking-research.md;
neuron/PERF_NOTES.md.

## 1. What "weight dequant" means in this context

Two distinct things share the name:

1. **Dequant as a kernel** — `y = q.cast(f32) * s[None, :]`: packed weights
   `q` (uint8/int8/fp8, shape [M,K]) cast to compute dtype and multiplied by a
   per-column f32 scale `s` [K]. This is what `emit_dequant` synthesizes and
   what a quantized checkpoint needs before any f32/bf16 consumer.
2. **Dequant as a cost** — the bytes and engine cycles spent turning packed
   weights into consumable operands on every forward pass. On trn1 weight
   streaming is **byte-bound** (halving weight bytes ≈ halves latency at every
   M), so dequant cost = extra bytes moved + decode ops paid per weight, per
   step.

The key finding of this investigation: on the serving hot path neither exists.
The PE matmul consumes fp8 weights **directly** (`in_dtype` byte @+32 of the
64B LW/MM instrs; FP8_EXP4 = 14), activations are row-scaled into E4M3 in-graph,
the dot accumulates in f32, and the output is rescaled by `act_scale * w_scale`.
No dequant instruction is emitted or needed. Measured on the real dec1_128
layer: PE0.bin in_dtype histogram = 5578 LW + 5754 MM with FP8_EXP4(14).

Dequant kernels therefore only matter for:

- **Isolated cast-form GEMV** — fp8 weights cast to f32/bf16 in-graph before a
  non-native matmul (the fp8_linear / retarget-pipeline form).
- **KV cache** — fp8 K/V storage needs dequant on the read side (long-context
  attention).
- **Sub-8-bit formats** — NVFP4 (E2M1 + E4M3 block scale) and QTIP (2-bit
  trellis) have no native PE dtype; they need a decode stage.

## 2. Current dequant implementation status

| piece | file | status |
|---|---|---|
| Python synthesizer | `tools/deq_synth.py` | M128 family, class A (own synthesis) |
| C++ port | `tools/neuron_asm/deq.hpp` | byte-exact port of the above |
| Container emitter | `tools/lift_hip.py:emit_dequant` | M=128, K in 64..256 mult 64; guarded otherwise |
| Oracles | `tools/oracle_sg00/dequant128` (128x128), `dq128x256` (128x256), `deq64x256` (64x256) | frozen reference bytes |

**M128 family — device-proven.** Synthesis = template-clone of the dequant128
oracle streams + u16 field patches parameterized by (M, K):

- DVE: `u16@272 = -K`, `@282 = @298 = @314 = K`
- POOL: `@164 = @188 = @292 = @304 = @316 = 4K`, `@168 = -5K`,
  `@216 = @228 = @252 = K`, `@248 = M`, `@232 = -K`
- PE0: `@272 = -5K`, `@282 = @314 = K` (PE0 differs from DVE!)
- SP0/ACT: shape-invariant.

Byte-exact vs the dequant128 (128,128) and dq128x256 (128,256) oracles and a
fresh 128x192 compile (K-interpolation). **Device: 128x{128,192,256} bit-exact,
maxdiff = 0.** Container notes: uint8 `dltype` in neff.json, DGETable list
[2,1,3], input order in0 = q / in1 = s, and `activation_function_sets = []`
(shipping an exp_and_others set with the dequant oracle's empty ACT json breaks
`nrt_load`).

**M64 family — NOT covered.** The deq64x256 oracle has a different stream
structure per K: PE 640/320/1280 B at K128/192/256, ACT 512 B, DVE 128 B,
Pool 320 B, its own def.json queue layout, and embedded DVE tables (the M128
dequant oracle ships none). It is per-K buckets, not a (M,K) formula — guarded
out of `emit_dequant` (`ValueError` for M != 128). The oracle is frozen at
`tools/oracle_sg00/deq64x256/` as the ground truth for a future synth.

## 3. Performance analysis (measured, device)

### 3.1 Dedicated dequant/gather opcodes: dead

| opcode | result |
|---|---|
| op123 TENSOR_DEQUANTIZE | **DEAD.** Never emitted by any compiler oracle. Hand-built 64B instrs per `v3.S3D3_TENS_DEQUANT` (fmt 1-4, dtypes fp32/i8/u8/f16, group 0/8, step 1/0xFFF0, dst@44/@48) return `execute failed: 1004` (NRT_EXEC_COMPLETED_WITH_ERR) in **all** placements: DVE, POOL (between descs), ACT, PE. Corroborating: the DVE hwdecode table (`default_opcode_table.bin`) has no 0x7b entry (it has 0x68 = 104). |
| op104 GATHER (bare) | **DEAD.** DVE/ACT = 1004. POOL placement completes clean but y is all-zeros (tolerated/skipped, no numerics). The compiler never emits bare op104; it lowers gathers to pool indirect DMA (op218/op167) + op83 index math + op3 PE_REG_WRITE — the proven usable path. |

Conclusion: there is no hardware dequant instruction to lean on. Dequant must
be built from DVE bitvec ops + ACT LUT passes + PE dtype consumption.

### 3.2 Engine rates (the decode wall)

Required rates at the 220 GB/s one-direction DMA plateau: fp32 = 55 G values/s,
fp8 = 220 G values/s, NVFP4 (2 values/byte) = 440 G values/s.

| engine / path | measured rate | vs need |
|---|---|---|
| DVE BITVEC (resident, fixed n) | 57-70 G elem-ops/s, falls with P | — |
| DVE BITVEC (sustained, natural P) | 102 G/s @n=1M, 128 G/s @131k, asymptote ~171 G/s | — |
| DVE rate law | `t_op ≈ 60 ns + 0.75 ns × P`, independent of n | — |
| ACT LUT (exp marginal) | ~121 G/s (2 µs fixed + 8.3 ns/elem) | 7x faster than the old 17 G/s fear, still short |
| GpSimd/Xtensa gather | 4-5 G weights/s/core | hopeless for bulk |

Decode arithmetic per format:

- **NVFP4**: unpack = 2 DVE passes (AND 15 | SHR 4) + scale-mul = 3 passes →
  171/3 = **57 G values/s vs 440 needed = 13% of plateau. NO-GO.**
- **fp8 via DVE/ACT**: values need no unpack, but the 256-entry LUT pass is
  121 G/s and the DVE scale-mul pass 171 G/s; pipelined still ≤ ~121-171 Gv/s
  vs 220 needed. **NO-GO via DVE/ACT.**
- **QTIP**: ~1 DVE op/value (window extract) + ACT lookup + Hadamard epilogue
  ≈ 3 DVE ops/value → ~57 G values/s vs ~390 demanded at 4.5 bits/weight.
  **NO-GO.**

### 3.3 PE-native paths (the GO doors)

- **bf16/f16 weights: GO, bit-exact.** Both-operand bf16 32x128x128 compiler
  container = maxdiff 0.0 vs torch bf16. GEMV weight streaming (200-iter):

  | shape | fp32 µs | bf16 µs | speedup |
  |---|---|---|---|
  | M1 4096² | 405.7 | 208.2 | 1.95x |
  | M4 4096² | 363.7 | 221.0 | 1.65x |
  | M8 4096² | 356.1 | 215.9 | 1.65x |
  | M1 12288² | 2778.4 | 1300.2 | 2.14x |
  | M4 12288² | 2553.8 | 1294.7 | 1.97x |
  | M8 12288² | 2558.4 | 1300.2 | 1.97x |

  Weight streaming is byte-bound: the compiler already streams at 190-243 GB/s
  marginal at every shape (at the DMA plateau), so the **2x bf16 byte win = the
  entire available streaming win**. No 5x emitter headroom exists.

- **fp8 native (in_dtype = 14): EXECUTES, numerics open.** A fully-patched fp8
  container loads and runs — the opcode-level dtype is accepted at execute — but
  numerics are garbage (maxdiff ~46). Blocked on 16-bit/8-bit staging geometry
  (see §5).

- **Real layer = native fp8xfp8: the winner.** Isolated forms (ms/layer, 8B,
  1 core): bf16 dense 2.06, int8+cast 4.78, fp8-cast-to-bf16 3.96, **fp8xfp8
  native 1.84**. Isolated fp8 matvec is *slower* than the cast form (32768x5120:
  native 1430 µs vs cast 1341 µs) — the real layer's deep tiling is what makes
  native fp8 win (210 GB/s effective = 80-92% of the one-direction read
  ceiling). The layer is bus-bound, not dequant-bound.

- **Cast-form dequant exposure**: isolated fp8 matvec 1065 µs vs bf16 1378 µs =
  1.29x, not 2x; ~220 µs = the in-graph dequant cast materializing 4x f32
  through SB. Scale-fold is negative (1063 = 1065): **the cast is the cost, not
  the scale mul.** Split-stream matvec S=1..8 all flat (1337-1339 µs) — the
  matvec is dequant-bound, not DMA-bound.

## 4. Bottlenecks identified

In order of impact:

1. **Per-weight decode cost paid every step** (the DVE op-per-value wall). Any
   software decode scales with weights/step, so it only amortizes with many
   tokens per step.
2. **SB traffic**: the cast form expands 1 B → 4 B through SB, which is what
   makes isolated fp8 dequant-bound rather than DMA-bound.
3. **Descriptor-chain serialization**: the GEMV ring = ~1-2 effective streams
   (228 vs the 250-265 GB/s multi-stream ceiling); fixable by ≥8 independent
   streams with ≥4-8 MB runs.
4. **Small-chunk DMA regime**: <128 KB/dir = 1-105 GB/s; N=128 weight rows
   (512 B) = 133-139 GB/s = 60% of plateau.

The real layer already hides #1-#4: 210 GB/s effective, bus-bound. The remaining
levers are not dequantization — they are batch amortization (68 µs/row
marginal), not streaming all weights per token (spec decoding: 22.5 t/s
measured), and fp8 K/V at long context.

## 5. Plan for improving weight dequantization

Ranked by expected value:

1. **Do nothing on the hot path.** The serving layer is already native
   fp8xfp8 at 80-92% of the read ceiling. Any dequant work here is negative
   value.
2. **fp8 staging geometry decode** (the one remaining quant door, ~1-2 h probe
   session). Goal: make `in_dtype = 14` numerically correct so an isolated fp8
   GEMV reaches ~2x instead of 1.29x. Two open pieces:
   - B-phase w-pattern stride/num fields for 1 B/elem (the 16-bit staging law
     generalizes: LW head@16 = `0x4000 + (M-1)*elem`, steps scale `/elem`;
     fp8 needs the 1 B variant).
   - A loader-legal identity in an 8-bit pipeline: the npy reader accepts
     `<f4`/`<V2` but rejects `<u8`/`<V1`, so craft V2-npy bytes that the 1 B
     read pattern sees as an fp8 eye.
3. **M64 dequant synth** (completeness, not perf). Derive per-K buckets from
   the frozen deq64x256 oracle so `emit_dequant` covers M=64. Low value for
   serving (decode uses M=1 buckets), useful for the emitter matrix.
4. **NVFP4 endpoint** (only if the PE path fails). Decode `bkt.bin` format →
   craft a 16-entry E2M1 ACT LUT → decode-only container bit-exact vs the
   glm53 host decode. ACT runs at 121 G/s < 220 needed, so this is a
   correctness endpoint, not a throughput win.
5. **Ping-pong dst buffers** for long DVE chains — correctness prerequisite
   for any multi-pass BITVEC decode (adjacent ops writing then reading the same
   dst buffer race; observed y = 2x).

## 6. Code changes needed

- `tools/deq_synth.py` / `tools/neuron_asm/deq.hpp`: extend to the M64 family
  (per-K buckets from deq64x256) if item 3 above is picked up. No change
  needed for the M128 path — it is device-proven.
- `tools/lift_hip.py:emit_dequant`: lift the M != 128 guard once M64 synth
  lands.
- fp8 staging: new probe emitters for the B-phase w-pattern (1 B/elem strides)
  and an 8-bit-pipeline identity npy — net-new, gated on the probe session.
- No change to the serving path: it already consumes fp8 natively.

## 7. Verdict

| path | verdict | evidence |
|---|---|---|
| fp8 native (PE in_dtype 14) | **GO** | real layer = native fp8xfp8, 210 GB/s effective, 80-92% of ceiling; opcode accepted on device |
| bf16/f16 PE weights | **GO** | bit-exact, 1.65-2.14x vs f32, byte-bound law |
| fp8 via DVE/ACT decode | NO-GO | 121-171 Gv/s vs 220 needed |
| NVFP4 via DVE decode | NO-GO | 57 Gv/s vs 440 needed (13%) |
| QTIP via DVE/ACT | NO-GO | ~3 DVE ops/value, 57 vs ~390 |
| op123 TENSOR_DEQUANTIZE | dead | 1004 in all placements, no hwdecode entry |
| op104 GATHER (bare) | dead | 1004 / all-zeros |

**fp8 native = GO. Sub-8-bit software dequant = NO-GO.** Dequant is free on the
serving hot path because the PE eats fp8 directly; the only work worth doing is
the fp8 staging geometry decode (isolated-fp8 2x) and, for completeness, the M64
dequant synth.

## 8. Open doors

1. **fp8 staging geometry decode** — 16-bit/8-bit LW+MM probe session; the one
   remaining quant door. bf16/f16 proven bit-exact; fp8 = opcode accepted,
   numerics open.
2. **M64 deq synth** — per-K buckets from the frozen deq64x256 oracle; completes
   the emitter matrix.
3. **NVFP4 endpoint** — bkt.bin format decode → 16-entry E2M1 ACT LUT; worth it
   only if the PE path fails (ACT 121 G/s < 220 needed).

Secondary (deferred): PE WEIGHT_MASK (4) / WEIGHT_SHIFT (5) probe — the only
unexplored native-unpack primitives, fields TBD in isa-fields.json; GPSIMD/Xtensa
glue for complex dequant addressing (not bulk math).

## References

- `docs/neuron-quant-feasibility.md` — ISA capability map, DVE/ACT rate laws,
  go/no-go arithmetic (the reference doc).
- `docs/neuron-unpacking-research.md` — custom-unpack synthesis, native-path
  performance, bottleneck ranking.
- `neuron/PERF_NOTES.md` — decode layer table, QTIP NKI kernel, GEMV tables,
  DMA wall.
- AGENTS.md memories 30 (dequant synth + M64 guard), 33-36 (BITVEC decode,
  quant verdict, PE-native 16-bit), 39-43 (fp8 matvec, real-layer native fp8).
- `tools/deq_synth.py`, `tools/neuron_asm/deq.hpp`, `tools/lift_hip.py`
  (`emit_dequant`), `tools/oracle_sg00/{dequant128,dq128x256,deq64x256}`.