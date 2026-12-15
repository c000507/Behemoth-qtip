# Custom unpacking strategies for Neuron (trn1/inf2): research summary

Status: research synthesis of prior device-measured work (AGENTS.md memories 33-36, 39-43,
docs/neuron-quant-feasibility.md, neuron/PERF_NOTES.md). All numbers measured on trn1
unless noted. Question: can a custom unpacker beat neuron-cc's approach?
Short answer: neuron-cc's approach (PE-native packed dtypes, no unpack) is already at the
hardware ceiling; every software unpack path measured is 3-8x too slow; the only open door
is PE-native fp8 staging plumbing, which the real layer already uses.

## 1. Neuron's native unpacking

### What "native" means on trn1
- PE matmul (op1 LDWEIGHTS / op2 MATMUL) takes `in_dtype` byte @+32 of the 64B instr:
  FP32=10, BFLOAT16=6, FP16=7, FP8_EXP3=13, FP8_EXP4=14, FP8_EXP5=15, INT8=2, UINT8=3.
  The PE consumes 8-bit/16-bit weights DIRECTLY from SB - no unpack instruction exists
  or is needed on this path.
- Trn1 runs FP8 at the BF16 rate (no double rate): 128 weight elements/cycle at 1.4 GHz
  = ~180 GB/s per core operand rate. Halving weight bytes = ~2x latency at every M
  (weight streaming is byte-bound; measured GEMV table below).
- The real serving layer (dec1_128) IS native fp8xfp8: PE0.bin in_dtype histogram =
  5578 LW + 5754 MM with FP8_EXP4(14), activations row-scaled into E4M3 in-graph,
  f32 accumulate, output x act_scale x w_scale. (AGENTS.md 43.)

### Dedicated unpack/dequant opcodes: mostly dead
- op123 TENSOR_DEQUANTIZE: exists in ISA (v3.S3D3_TENS_DEQUANT), NEVER emitted by any
  compiler oracle, and hand-built instructions return `execute failed: 1004`
  (NRT_EXEC_COMPLETED_WITH_ERR) in ALL placements (DVE/POOL/ACT/PE) and all field
  variants (fmt 1-4, dtypes, groups, steps). Corroborating: DVE hwdecode table
  (default_opcode_table.bin) has no 0x7b entry. DEAD on trn1.
- op104 GATHER (bare): DVE/ACT = 1004; POOL placement completes clean but y all-zeros
  (tolerated/skipped, no numerics). Compiler lowers gathers to pool indirect DMA
  (op218/op167) + op83 index math + op3 PE_REG_WRITE - the proven usable path.
- PE WEIGHT_MASK (4) / WEIGHT_SHIFT (5): probed on device 2026-12-16 — HANG at
  execute (30s timeout); absent from the global decode CAM (PE family in CAM =
  1,2,3,6,7 only); sunda hwdecode stubbed. NOT implemented in trn1 hardware.
  Full report: docs/weight-mask-shift-probe.md.

### Native-path performance (measured)
| form | ms/layer (8B, 1 core) | note |
|---|---|---|
| bf16 dense | 2.06 | 437 MB |
| int8 + row scale, cast in graph | 4.78 | cast dominates |
| FP8 E4M3, cast to bf16 in graph | 3.96 | cast dominates |
| FP8 x FP8 native matmul | 1.84 | 253 MB, the winner |
| FP8/NVFP4 packed, table-lookup decode in XLA | 56 | |
| FP8/NVFP4 packed, bit-arithmetic decode in XLA | 100 | |

Isolated fp8 matvec (retarget pipeline, 168 MB w): 32768x5120 = 1430us (122 GB/s),
5120x32768 = 1239us (142 GB/s) - SLOWER than the cast form (1341us) in isolation;
the real layer's deep tiling is what makes native fp8 win (210 GB/s effective).

## 2. Custom unpacking strategies (all measured, all NO-GO for streaming)

### DVE BITVEC ops (the custom-unpack primitive)
- Family: op81 TENSOR_TENSOR_BITVEC (AND/OR/XOR), op83 TENSOR_SCALAR_BITVEC
  (SHR/AND/SHL), plus 82/84/94/95/113/125/136/158. Device-proven bit-exact
  (compiler-oracle graphs a&b, a|b, a^b, a<<4, a>>4, a&15 all exact on trn1).
- Field layouts decoded: op81 src0 addr u16@12, ALU u16@14 (0x800A=AND 0x800B=OR
  0x800C=XOR), src1 @32, dst @48. op83 tensor @12, mode u16@36 (3=SHR 10=AND 16=SHL),
  imm u16@40. op8 = scalar-operand carrier (same 64B fetch pair).
- Rate law (R-amplified resident sweep, tools/bv_pscale.py): per-op time INDEPENDENT
  of n, linear in P (channels): t_op ~= 60ns + 0.75ns*P. Sustained at natural P:
  102 G elem-ops/s @n=1M, 128 @131k, asymptote ~171 G/s.
- NVFP4 decode = 2 DVE passes (AND 15 | SHR 4) + scale-mul = 3 passes ->
  171/3 = 57 G values/s vs 440 G values/s needed at the 220 GB/s plateau = 13%. NO-GO.
- QTIP = ~3 DVE ops/value -> ~57 G values/s vs ~390 demanded. NO-GO.
- Chain gotcha: adjacent DVE ops writing then reading the SAME dst buffer race
  (y=2x observed); ping-pong dst buffers = the fix (open).

### ACT engine LUT path
- Rate: ~121 G exp/s marginal (2us fixed + 8.3ns/elem) - 7x faster than the early
  17 G/s softmax-based fear, but still below fp8 (220) and NVFP4 (440) needs.
- 16-entry E2M1 LUT (NVFP4) or 1024-entry bf16x2 LUT (QTIP) fit the table machinery
  (op35 ACTIVATION_TABLE_LOAD + act_info.json sets + bkt.bin). bkt.bin format decode
  = open work item.
- As a pipeline stage after DVE unpack the min rate still binds at DVE 57-70 Gv/s.

### GpSimd/Xtensa custom ops (the GPSIMD path)
- 8x Xtensa Q7 cores per device; aws-neuronx-gpsimd-customop-lib = full toolchain +
  custom_op.h API (neuron_hbm_allocate, neuron_memcpy DMA, dataram alloc).
- QTIP NKI kernel measurement: GpSimd gather dominates - 896 GATHER instrs = 17.95ms
  of 20.6ms active; ~3.4 cycles/lookup/core; 1024-entry bf16x2 table.
  Result: 5.2 G weights/s/core (T=1), 3.9 (T=128, 0.24ms/token).
- Vector/GPSIMD ceiling for bit-unpack + lookup: ~4-5 G weights/s per core.
  An 8B model (7.5 G weights) = ~1.6 s/token/core if every weight decoded each step.
  Decode is paid per weight -> only amortizes with many tokens per step.
- Verdict (AGENTS.md 27): viable but defer - Q7 = scalar-ish cores, for glue (moe
  routing, top-k, complex dequant addressing), not bulk math.

### Binary-codec custom unpack (the one working custom unpacker)
- neuron/binary_codec_nki.py: 2-bpw binary coefficients, 64 weights/group, shared
  128x64 BF16 decoder. Unpack = 8x (bitwise_and + right_shift) in SBUF -> bf16 signs,
  one nc_transpose, then d.T @ bt reconstructs [64,128] weights, then matmul with x.
  No gather, no expanded weight matrix in HBM.
- Works (simulator + device bench harness exists: tests/bench_binary_nki.py), but it
  is a research format: unpack ops scale with weights/step, so it inherits the same
  per-weight decode cost wall.

## 3. Unpacking overhead analysis

### The wall
- DMA plateau: 210-228 GB/s one-direction read (geometry-independent, measured with
  read-only probes: jnp.sum marginal 220 GB/s, GEMV M1 pure read 228 GB/s);
  multi-stream ceiling 260-265 GB/s (knee at 8-16 independent streams).
- At 220 GB/s: fp32 = 55 G values/s, fp8 = 220, NVFP4 = 440. Any unpack path must
  sustain those rates. Measured engine rates: DVE 57-171 G elem-ops/s, ACT 121 G/s,
  GpSimd gather 4-5 G weights/s. Every software path is 3-8x short.
- fp8 dequant exposure: isolated fp8 matvec 1065us vs bf16 1378us = 1.29x not 2x;
  ~220us = the in-graph dequant cast materializing 4x f32 through SB. Scale-fold
  negative (1063 = 1065): the cast is the cost, not the scale mul.
- Split-stream matvec: S=1..8 all flat (1337-1339us), S=16 8% worse - the matvec is
  DEQUANT-bound, not DMA-bound (AGENTS.md 42).

### Bottlenecks, in order
1. Per-weight decode cost paid every step (DVE op-per-value wall).
2. SB traffic: dequant expands 1B -> 4B through SB (the cast form).
3. Descriptor-chain serialization: the GEMV ring = ~1-2 effective streams (228 vs
   250-264 ceiling); fixable by >=8 independent streams with >=4-8MB runs.
4. Small-chunk DMA regime: <128KB/dir = 1-105 GB/s; N=128 weight rows (512B) =
   133-139 GB/s = 60% of plateau.

### Can the overhead be reduced?
- Not below the per-weight decode wall via DVE/ACT/GpSimd (measured).
- The real layer already hides it: 210 GB/s effective = 80-92% of the one-direction
  read ceiling; the layer is BUS-BOUND, not unpack-bound (AGENTS.md 43-45).
- Remaining levers are not unpacking: batch amortization (68us/row marginal),
  not streaming all weights per token (spec decoding: 22.5 t/s measured),
  fp8 K/V at long context.

## 4. Alternative approaches

### Avoid unpacking entirely (THE winning approach, already shipping)
- PE-native packed dtype: in_dtype FP8_EXP4 skips decode entirely. The real layer
  = native fp8xfp8 (AGENTS.md 43). bf16/f16 weight streaming = GO, bit-exact, 1.65-2.14x
  vs f32 (byte-bound law).
- GEMV table (compiler containers, 200-iter): M1/4/8 x 4096^2: f32 406/364/356us vs
  bf16 208/221/216us; 12288^2: f32 2778/2554/2558 vs bf16 1300/1295/1300 (1.97-2.14x).
- fp8 status: opcode accepted (in_dtype=14 loads+runs) but numerics garbage
  (maxdiff ~46) - blocked on 16-bit LW/desc staging geometry decode (B-phase w-pattern
  1B/elem strides + identity-dtype wall: npy reader rejects <u8/<V1).

### Fuse unpacking with computation
- Fused decode+matmul NKI (qtip_nki.py): decode tile into SBUF, feed Tensor Engine,
  dense matrix never exists in HBM. 5.2 G weights/s/core. Decoding to HBM costs the
  same as fusing -> fusion saves the scratch traffic + a launch, not the decode.
- Multi-op fusion is the proven 5.8x lever (7 ops separate = 449.9us vs 77.3us fused)
  - it kills the launch floor, not the decode cost.

### Different data layouts to reduce unpacking
- Host-side expansion at load (cpp/qtip_expand.cpp): QTIP trellis -> E4M3 row-scaled
  shards at load (~6s/layer, 3min for 32 layers). Resident cost 1B/weight (QTIP 0.25B)
  = the price of running QTIP at FP8 decode speed (0.99ms/layer TP=2). SHIPPING.
- repack_compressed_tensors.py --fp8: NVFP4 -> row-scaled E4M3 offline at repack.
- Transposed FP8 (WT=1): [in,out] storage, contraction axis contiguous = -21%
  ms/token (38.0 -> 30.0), layers 25.0 -> 17.5ms.
- Tiled layout (nki_mlp.mlp_fp8_tiled): 4KB contiguous partition rows = 255 GB/s
  (vs 205 untiled).
- QTIP aligned re-pack at pack time: 2B/weight = same as fp8 - QTIP's win shrinks
  to precision unless unpacked on-chip.
- AQLM/sorted layouts: NO-GO (random 8B gathers + popcount chains + u64 atomics;
  pool descs are strided patterns, not gathers).

## 5. Existing implementations in repo

| file | what | status |
|---|---|---|
| neuron/binary_codec.py | 2-bpw binary codec format + numpy encode/fit | research format |
| neuron/binary_codec_nki.py | NKI decoder: SBUF bit-unpack + transpose + matmul | works, not wired to serving |
| neuron/tests/bench_binary_nki.py | compile/trace/device bench for the above | harness exists |
| neuron/qtip_nki.py | QTIP trellis decode fused with matmul (GpSimd gather) | device-verified 1e-7 vs C++ ref |
| cpp/qtip_expand.cpp | host load-time QTIP -> E4M3 expansion | SHIPPING (default path) |
| neuron/repack_compressed_tensors.py | NVFP4/FP8 checkpoint repack (--fp8 = offline expand) | SHIPPING |
| tools/bv_pscale.py | DVE BITVEC P-scaling microbench | measurement tool |
| tools/bv_synth.py | resident BITVEC chain synthesizer | measurement tool |
| docs/neuron-quant-feasibility.md | full feasibility analysis (431 lines) | the reference doc |
| neuron/PERF_NOTES.md | all perf numbers | the reference doc |

## 6. Verdict + open doors

### Verdict
Custom unpacking CANNOT beat neuron-cc's approach on trn1 for weight streaming:
1. neuron-cc's approach = don't unpack (PE-native fp8/bf16) - already at the
   DMA/read ceiling (210 GB/s effective = 80-92%).
2. Every software unpack path measured is 3-8x too slow (DVE 57-171, ACT 121,
   GpSimd 4-5 G values/s vs 220-440 needed).
3. The only remaining custom-unpack door = PE-native fp8 staging plumbing
   (in_dtype=14 numerics fix), which would make fp8 GEMV ~2x instead of 1.29x -
   but the real layer already gets the native-fp8 benefit through its tiling.

### Open doors (ranked)
1. 16-bit PE staging geometry decode (fp8/bf16 LW+MM probe session, ~1-2h):
   the one remaining quant door. bf16/f16 PROVEN bit-exact; fp8 = opcode accepted,
   numerics open. Gated on: B-phase w-pattern 1B/elem strides + loader-legal
   identity in an 8-bit pipeline.
2. ~~PE WEIGHT_MASK (4) / WEIGHT_SHIFT (5) probe~~ CLOSED 2026-12-16: hang at
   execute, absent from decode CAM, not implemented on trn1. See
   docs/weight-mask-shift-probe.md.
3. bkt.bin format decode -> custom ACT LUT (16-entry E2M1 for NVFP4): only worth
   it if the PE path fails (ACT 121 G/s < 220 needed).
4. GPSIMD/Xtensa custom ops for glue-level dequant addressing (deferred, AGENTS.md 27).
5. Ping-pong dst buffers for long DVE chains (correctness prerequisite for any
   multi-pass BITVEC decode).

### What would change the verdict
- A PE path that consumes <8-bit packed weights natively (a hidden fp4 mode —
  WEIGHT_MASK/SHIFT ruled out on trn1, docs/weight-mask-shift-probe.md) - would
  make NVFP4's 4x byte win real.
- inf2: same ISA family, same verdict expected; the 16-bit staging decode would
  carry over. Not separately measured.

## References
- docs/neuron-quant-feasibility.md - ISA capability map, DVE/ACT rates, go/no-go arithmetic
- neuron/PERF_NOTES.md - decode layer table, QTIP NKI kernel, GEMV tables, DMA wall
- AGENTS.md memories 33-36 (BITVEC decode + quant verdict + PE-native 16-bit),
  39-43 (fp8 matvec, real-layer native fp8), 55 (cheap wins)
- tools/bv_pscale.py, tools/bv_synth.py - rate-law microbenches
- neuron/qtip_nki.py, neuron/binary_codec_nki.py - custom unpack implementations
- cpp/qtip_expand.cpp, neuron/repack_compressed_tensors.py - host-side expansion (shipping)