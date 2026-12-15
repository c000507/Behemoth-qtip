# Bitpacking formats on Neuron (trn1/inf2): investigation summary

Status: synthesis of device-measured work (AGENTS.md memories 33-36, 39-43;
docs/neuron-quant-feasibility.md, docs/neuron-unpacking-research.md,
neuron/PERF_NOTES.md). All numbers measured on trn1 unless noted.

Question: which bitpacking formats (int8, fp8, int4, ...) can Neuron consume
without paying a software unpack cost, and what does each cost per layer?

Short answer: **fp8 = GO** (PE-native, the real serving layer already runs
fp8xfp8). **bf16/f16 = GO** (native, 2x byte win, bit-exact). **int8 =
storage only** (no native matmul path beats the cast cost). **int4/NVFP4/
QTIP = NO-GO on-device** (every software decode path measured 3-8x too slow
for weight streaming). The only open door for sub-8-bit is a PE-native packed
dtype (fp8 in_dtype=14), which the real layer already uses.

## 1. Supported formats

The PE matmul (op1 LDWEIGHTS / op2 MATMUL) takes an `in_dtype` byte at +32 of
the 64B instruction. The PE consumes 8-bit/16-bit weights DIRECTLY from SB —
no unpack instruction exists or is needed on this path.

### DTYPE enum (DWARF-extracted, tools/neff-isa-fields.json)

| value | dtype | PE-native weight streaming |
|---|---|---|
| 2  | INT8      | opcode exists; no measured native matmul win — storage only |
| 3  | UINT8     | same as INT8 |
| 6  | BFLOAT16  | GO — bit-exact, 2x byte win |
| 7  | FP16      | GO — f16-level numerics |
| 10 | FP32      | baseline (2x bytes of bf16) |
| 13 | FP8_EXP3  | untested variant |
| 14 | FP8_EXP4  | GO — the real layer's format (E4M3) |
| 15 | FP8_EXP5  | untested variant |

Format support summary:

- **bf16/f16 (16-bit)**: native. Both-operand bf16 = bit-exact vs torch
  (maxdiff 0.0). Weight streaming is byte-bound: halving bytes = ~2x latency
  win at every M.
- **FP8 E4M3 (FP8_EXP4=14)**: native. The real serving layer (dec1_128) IS
  native fp8xfp8: PE0.bin in_dtype histogram = 5578 LW + 5754 MM with
  FP8_EXP4(14); activations row-scaled into E4M3 in-graph, f32 accumulate,
  output x act_scale x w_scale. Trn1 runs FP8 at the BF16 rate (no double
  rate): 128 weight elements/cycle at 1.4 GHz = ~180 GB/s per core operand
  rate.
- **int8 (INT8=2 / UINT8=3)**: dtype accepted by the enum, but no native
  int8 matmul path measured — the only int8 form tested (int8 + row scale,
  cast in graph) is 2.3x SLOWER than bf16 because the cast dominates.
  int8 is useful as a storage format (host-side), not a compute format.
- **int4 / NVFP4 / QTIP (sub-8-bit)**: no native PE support. No packed
  sub-8-bit dtype exists in the DTYPE enum. Every on-device decode path
  measured is far too slow for weight streaming (section 3).

## 2. Performance analysis

### Per-format performance (8B model, 1 core, ms/layer)

| format | ms/layer | vs bf16 | note |
|---|---|---|---|
| bf16 dense | 2.06 | 1.00x | 437 MB, native |
| FP8 x FP8 native matmul | 1.84 | 0.89x | 253 MB, the winner |
| FP8 E4M3, cast to bf16 in graph | 3.96 | 1.92x | cast dominates |
| int8 + row scale, cast in graph | 4.78 | 2.32x | cast dominates |
| FP8/NVFP4 packed, table-lookup decode in XLA | 56 | 27x | software decode |
| FP8/NVFP4 packed, bit-arithmetic decode in XLA | 100 | 49x | software decode |
| QTIP (host-expanded to E4M3 at load) | 0.99 | 0.48x | TP=2, shipping path |

Key measurements:

- **fp8xfp8 native = 1.84 ms/layer vs bf16 = 2.06 ms/layer.** The fp8 byte
  savings are real when the PE consumes fp8 directly (no dequant cast).
- **Isolated fp8 matvec does NOT transfer**: 32768x5120 = 1430us (122 GB/s),
  5120x32768 = 1239us (142 GB/s) — slower than the cast form (1341us) in
  isolation. The real layer's deep tiling (58.6KB PE tiles vs 8.1KB
  standalone) is what makes native fp8 win (210 GB/s effective).
- **Cast forms lose**: fp8 cast-to-bf16 = 3.96, int8 cast = 4.78. The cast
  materializes 4x f32 through SB; scale-fold is negative (1063 = 1065us) —
  the cast is the cost, not the scale mul.
- **GEMV weight streaming is byte-bound** (compiler containers, 200-iter):
  M1/4/8 x 4096^2: f32 406/364/356us vs bf16 208/221/216us (1.65-1.95x);
  12288^2: f32 2778/2554/2558 vs bf16 1300/1295/1300 (1.97-2.14x). The
  compiler already streams at 190-243 GB/s marginal at every shape = at the
  DMA plateau. The 2x bf16 byte win = the entire streaming win.

### Sub-8-bit decode demand vs supply

At the 220 GB/s DMA plateau, the value rate demanded scales inversely with
bytes per value:

| density | values/s needed at 220 GB/s |
|---|---|
| fp32 (4B) | 55 G values/s |
| fp8 (1B) | 220 G values/s |
| NVFP4 (0.5B) | 440 G values/s |
| QTIP (~0.25B + scales) | ~390-440 G values/s |

Measured decode supply (section 3): DVE 57-171 G elem-ops/s, ACT 121 G/s,
GpSimd gather 4-5 G weights/s. Every sub-8-bit software path is 3-8x short.
**Sub-8-bit = measured NO-GO for decode.**

## 3. Unpacking overhead analysis

### The wall

- DMA plateau: 210-228 GB/s one-direction read (geometry-independent);
  multi-stream ceiling 260-265 GB/s (knee at 8-16 independent streams).
- Any unpack path must sustain 220 G values/s (fp8) or 440 G values/s
  (NVFP4). Measured engine rates fall far short.

### Measured decode engine rates

| engine | rate | verdict |
|---|---|---|
| DVE BITVEC (op81/83 family) | 57-171 G elem-ops/s (rate law: t_op ~= 60ns + 0.75ns*P) | 3-8x short |
| ACT LUT (op35 + bkt.bin) | ~121 G elem/s (2us fixed + 8.3ns/elem) | short |
| GpSimd/Xtensa gather | 4-5 G weights/s/core | 40-100x short |

Per-format decode cost:

- **NVFP4**: unpack = 2 DVE passes (AND 15 | SHR 4) + scale-mul = 3 passes
  -> 171/3 = 57 G values/s vs 440 needed = **13% of plateau. NO-GO.**
- **QTIP**: ~3 DVE ops/value (window extract + LUT + Hadamard epilogue)
  -> ~57 G values/s vs ~390 demanded. **NO-GO.** (GpSimd fused decode
  measured: 5.2 G weights/s/core, gather-dominated — 896 GATHER instrs =
  17.95ms of 20.6ms active.)
- **fp8 via DVE/ACT**: values need no unpack, but the 256-entry ACT LUT
  (121 G/s) + DVE scale-mul (171 G/s) both run below the 220 G values/s
  needed. **NO-GO via DVE/ACT; GO only via PE in_dtype=14** (skips decode
  entirely).
- **int8 via DVE/ACT**: same arithmetic as fp8 — the cast pass is the cost.
  No native int8 matmul measured. **Storage only.**

### Dead dedicated unpack opcodes

- **op123 TENSOR_DEQUANTIZE**: exists in ISA (v3.S3D3_TENS_DEQUANT), NEVER
  emitted by any compiler oracle; hand-built instructions return
  `execute failed: 1004` (NRT_EXEC_COMPLETED_WITH_ERR) in ALL placements
  (DVE/POOL/ACT/PE) and all field variants. DVE hwdecode table has no 0x7b
  entry. **DEAD on trn1.**
- **op104 GATHER (bare)**: DVE/ACT = 1004; POOL placement completes clean but
  y all-zeros. Compiler lowers gathers to pool indirect DMA (op218/op167) +
  op83 index math + op3 PE_REG_WRITE — the proven usable path.
- **PE WEIGHT_MASK (4) / WEIGHT_SHIFT (5)**: opcodes exist in the DWARF enum;
  fields TBD, never probed on device. The only unexplored native-unpack
  candidates.

### Chain gotchas (device-proven)

- Adjacent DVE ops writing then reading the SAME dst buffer race
  ([shr x->Y][shl Y->Y] yields y=2x at all P). Ping-pong dst buffers = the
  fix for bit-exact long chains (open).
- upd = (idx<<8)|mode; swapped = runs-but-wrong-sem-class (silent bad
  numerics). upd = 0 on LAST DVE op = y-out never drains = status 5 timeout.

## 4. Direct NEFF emission possibilities

The project goal is direct NEFF emission (bypassing neuronx-cc). Bitpacking
relevant emission paths, ranked:

1. **PE-native packed dtype (THE winning approach, already shipping).**
   Emit LW/MM with in_dtype = FP8_EXP4 (14) or BFLOAT16 (6) directly; the PE
   consumes packed weights from SB with no unpack. The real layer already
   does this (native fp8xfp8). bf16/f16 proven bit-exact; fp8 opcode accepted
   and executing (numerics open — see open doors).
2. **DVE BITVEC decode chains (op81/op83).** Device-proven bit-exact
   (a&b, a|b, a^b, a<<4, a>>4, a&15 all exact on trn1). Field layouts decoded
   (op81: src0 addr u16@12, ALU u16@14, 0x800A=AND 0x800B=OR 0x800C=XOR;
   op83: mode u16@36, 3=SHR 10=AND 16=SHL, imm u16@40). Usable for
   decode-only containers and glue, but the rate wall (57-171 G/s) rules it
   out for weight streaming.
3. **ACT LUT path (op35 ACTIVATION_TABLE_LOAD + act_info.json sets +
   bkt.bin).** 16-entry E2M1 LUT (NVFP4) or 1024-entry bf16x2 LUT (QTIP) fit
   the table machinery. Rate 121 G/s < 220 needed — only worth it if the PE
   path fails. bkt.bin format decode = open work item.
4. **Host-side expansion at load (shipping).** cpp/qtip_expand.cpp: QTIP
   trellis -> E4M3 row-scaled shards at load (~6s/layer, 3min for 32 layers).
   Resident cost 1B/weight (QTIP 0.25B) = the price of running QTIP at FP8
   decode speed (0.99ms/layer TP=2). neuron/repack_compressed_tensors.py
   --fp8: NVFP4 -> row-scaled E4M3 offline at repack. This is the correct
   answer for sub-8-bit checkpoints: pack on disk, expand on host, stream fp8.

## 5. Verdict

| format | verdict | reason |
|---|---|---|
| bf16/f16 | **GO** | native, bit-exact, 2x byte win (measured) |
| FP8 E4M3 | **GO** | native PE matmul, 1.84 ms/layer, real layer uses it |
| int8 | **storage only** | no native matmul win; cast form 2.3x slower than bf16 |
| int4 | **NO-GO** | no native support, no decode path fast enough |
| NVFP4 | **NO-GO on-device** | DVE decode 57 Gv/s = 13% of plateau; host-expand to fp8 instead |
| QTIP | **NO-GO on-device** | ~3 DVE ops/value; host-expand to E4M3 (shipping, 0.99ms/layer TP=2) |

1. neuron-cc's approach = don't unpack (PE-native fp8/bf16) — already at the
   DMA/read ceiling (210 GB/s effective = 80-92% of the one-direction read
   ceiling).
2. Every software unpack path measured is 3-8x too slow (DVE 57-171, ACT 121,
   GpSimd 4-5 G values/s vs 220-440 needed).
3. Sub-8-bit checkpoints should be expanded host-side at load/repack time to
   fp8 (the shipping path), not decoded on-device.

## 6. Open doors (ranked)

1. **fp8 staging geometry decode** (16-bit LW/desc staging probe session,
   ~1-2h): the one remaining quant door for hand-emitted fp8 containers.
   fp8 in_dtype=14 EXECUTES (loads+runs, no hard reject) but numerics are
   garbage (maxdiff ~46; unchanged by identity-bytes + A-MM stride fixes).
   Gated on: B-phase w-pattern 1B/elem strides + a loader-legal identity in
   an 8-bit pipeline (craft V2-npy bytes read as fp8 eye via 1B pattern).
   bf16/f16 already PROVEN bit-exact through this path.
2. **PE WEIGHT_MASK (4) / WEIGHT_SHIFT (5) probe**: the only unexplored
   native unpack primitives. Fields TBD in isa-fields.json (DWARF-extracted).
   A PE path that consumes <8-bit packed weights natively would make NVFP4's
   4x byte win real.
3. bkt.bin format decode -> custom ACT LUT (16-entry E2M1 for NVFP4): only
   worth it if the PE path fails (ACT 121 G/s < 220 needed).
4. Ping-pong dst buffers for long DVE chains (correctness prerequisite for
   any multi-pass BITVEC decode).

### What would change the verdict

- A PE path that consumes <8-bit packed weights natively (WEIGHT_MASK/SHIFT
  or a hidden fp4 mode) — would make NVFP4's 4x byte win real.
- inf2: same ISA family, same verdict expected; the 16-bit staging decode
  would carry over. Not separately measured.

## References

- docs/neuron-quant-feasibility.md — full feasibility analysis (ISA capability
  map, DVE/ACT rates, go/no-go arithmetic, PE-native 16-bit measurements)
- docs/neuron-unpacking-research.md — custom unpacking strategies, native-path
  performance table, open doors
- docs/neff-isa.md — instruction format, opcode enum, DTYPE enum
- docs/neff-isa-v2-fields.md — v2 struct byte layouts (encoding spec)
- neuron/PERF_NOTES.md — all perf numbers (decode layer table, GEMV tables,
  DMA wall)
- QTIP_QUANT_REPORT.md — QTIP quantization report
- tools/neff-isa-fields.json — 4389 DWARF-extracted ISA fields (DTYPE enum,
  WEIGHT_MASK/SHIFT)
- tools/bv_pscale.py, tools/bv_synth.py — DVE BITVEC rate-law microbenches
- cpp/qtip_expand.cpp — host load-time QTIP -> E4M3 expansion (shipping)
- neuron/repack_compressed_tensors.py — NVFP4/FP8 checkpoint repack (shipping)
- AGENTS.md memories 33-36 (BITVEC decode + quant verdict + PE-native 16-bit),
  39-43 (fp8 matvec, real-layer native fp8)