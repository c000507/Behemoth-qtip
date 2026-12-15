# neuron-cc inefficiencies and the direct NEFF emission case

Investigation summary: what the neuronx-cc compilation pipeline leaves on the table
(measured on trn1/inf2, libnrt 2.33.10, neuronx-cc 2.26/2.28), what direct NEFF
emission (this repo's LLVM→NEFF compiler path) enables instead, and the workarounds
that stay inside the compiler. Cross-references: `docs/neuron-native-research.md`
(§3 limitations, §4 emission), `docs/neuron-hbm-bandwidth.md` (DMA ceiling),
`docs/neuron-pe-bound.md` (fp8/dequant), `docs/neuron-reap-launches.md` (launch
floor in production), `docs/neuron-build-pinning.md` (version drift).

## 1. The neuron-cc pipeline

```
frontend lower                neuronx-cc compile              runtime
torch_neuronx.trace /    →    StableHLO → NEFF v2-v4     →   libnrt
jax plugin eager lower         (fixed tiling, fixed          nrt_load /
                               scheduling, own act LUTs)    nrt_execute
```

- Frontend: StableHLO in, NEFF out. No user scheduling, no custom SB allocation,
  no user semaphore wiring. Engine overlap is the compiler's choice.
- Tiling: fixed heuristics, locked per compile. Not trace-controllable (shape/
  layout/split variants all measured dead).
- Act LUTs: compiler ships its own exp_and_others bkt/ctrl tables; custom function
  sets require crafting bkt.bin + act_info entries by hand.
- Loader quirks it papers over: def.json order-sensitivity, identity npy dtype
  whitelist, digest B (source unknown), act table completeness (truncated bkt =
  all-NaN).
- num_queues not user-sweepable: semaphore wiring tied to the 16-sem qPoolDynamic
  set; shrinking queues = exec timeout.

## 2. Inefficiency table (measured)

| # | Inefficiency | Measured | Evidence |
|---|---|---|---|
| 1 | **Launch floor** | 56 µs per `nrt_execute`, independent of graph content. 7 single-op containers = 449.9 µs vs 77.3 µs fused = **5.8x** | neuron-native-research §3.2; production: ~0.3 ms per NEFF-switch inside `nrt_execute` (neuron-reap-launches) |
| 2 | **Serialized DMA** | compiler GEMV ring = ~1-2 effective streams = **228 GB/s** vs **260-265 GB/s** multi-stream ceiling. Gap = descriptor-chain serialization | neuron-hbm-bandwidth: read-only plateau ~267-272 GB/s at N≥8-16 streams |
| 3 | **Small-chunk DMA** | 512B rows (N=128 weights) = **133-139 GB/s** vs 220+ plateau. Chunk size set by tensor row geometry; compiler can't repack | neuron-native-research §3.2 |
| 4 | **fp8 dequant exposure** | isolated fp8 matvec only **1.29-1.35x** vs bf16 (not 2x). Dequant cast materializes f32 through SB, eats byte savings; ~220 µs gap = in-graph dequant pass not fully hidden | neuron-pe-bound.md |
| 5 | **PE tile size context-locked** | standalone matmul = 8.1-8.2KB tiles; layer-context = 58.6KB. Locked per compile, not trace-controllable | neuron-native-research §3.1 |
| 6 | **Flags do nothing** | `--optlevel 1/3`, `--model-type transformer` (regression +0.096ms), `--enable-saturate-infinity` — all < 0.03ms keep-bar or worse on DMA-bound layers | neuron-native-research §3.2 |
| 7 | **u16 semaphore wrap** | elementwise synth correct only P = ceil(n/128) ≤ ~4095 (P*16 > 65535 wraps) | neuron-native-research §4.3 |
| 8 | **4MB/desc cap** | u16 bytes-per-channel overflows at n > 2M elem AND DMA_MAX_DESC_COUNT_PER_PACKET(64) × 64KiB = 4MB. 8MB probe = hard fault 101 | neuron-native-research §4.3 |
| 9 | **Version drift** | neuronx-cc 2.26 vs 2.28 on build box; libnrt 2.33.10 (trn1 box) vs 2.35.30 (local). Buckets record compiler version; mismatch = WARNING | neuron-build-pinning.md |
| 10 | **Mixed-dtype wall** | identity npy dtype whitelist (<f4/<V2 OK, <u8/<V1 rejected); fp8 16-bit staging geometry unresolved (B-phase w-pattern 1B/elem strides + identity-dtype wall) | neuron-unpacking-research.md |
| 11 | **Compile time** | 40-90s per shape (jax plugin eager lower + neuronx-cc) | neuron-native-research §3.2 |
| 12 | **No cross-graph opt** | each container compiled in isolation; no fusion across containers, no shared scheduling; engine overlap is compiler's choice | neuron-native-research §3.1 |

Notes on #1: in production (Ornith REAP20), the ~46 ms decode step is NOT host
work between launches (all host gaps + input writes + logits read = 0.2 ms/step).
It is inside each synchronous `nrt_execute`: sub-block NEFF costs 0.47-0.58 ms in
the engine vs 0.18-0.28 ms back-to-back. ~0.3 ms per launch = NEFF-switch +
completion round trip. 80 launches = ~23 ms of the 45 ms step.

Notes on #2: bf16 M=1 matvec is DMA-bound at 192-228 GB/s = the DMA serial ceiling
(224-266). The 179 GB/s figure is the PE *operand* consumption rate (128 elem/cycle
× 1.4 GHz), not the fp8 bottleneck.

## 3. Direct NEFF emission advantages

Full chain proven on trn1 (device-verified): NEFF container ↔ ISA decode ↔ ISA
encode ↔ emit ↔ execute. Byte-exact round-trip of all 6144 MATMUL instrs in ffn1
PE0.bin. Synthetic NEFF from scratch passes nrt_load and executes with correct
numerics.

| Advantage | What it buys | Evidence |
|---|---|---|
| **Arbitrary fusion DAGs** | any op chain composed at emit time, no recompilation. Kills the 56 µs/op launch floor | fused transformer block: 7 ops ONE graph, 5.57e-06, 77.3 µs vs 449.9 µs separate = **5.8x** |
| **Custom DMA geometry** | 260-265 GB/s vs compiler's 190-243. ≥8 independent streams with ≥4-8MB runs | neuron-hbm-bandwidth |
| **Byte-level control** | own SB allocation (loud overlap throw), own ring/semaphore wiring, custom act LUTs (bkt.bin + act_info + op35) | neuron-native-research §4.2 |
| **No bucket padding** | no per-shape-bucket compile; arbitrary M/K/N in validated families (27/27 PE+Pool+ACT byte-exact vs oracles) | neuron-native-research §4.1 |
| **Deterministic** | byte-exact ISA encode; reproducible containers; no compiler-version-dependent codegen | tools/neff_isa.py round-trip |
| **Custom scheduling** | own DMA/PE overlap, own semaphore contract (sem_increment=16, waits GE 16 decoded) | docs/neff-format.md |
| **Native 16-bit PE weights** | bf16/f16 PE in_dtype both-operands = 2x byte win, bit-exact | neuron-native-research §4.4 |
| **Smaller containers** | no compiler act-LUT bloat, no bucket duplication; only what the graph needs | repo emitter output |

Validated emitter families (all class A = no neuronx-cc in emit path):
matmul (arbitrary M/K/N in validated families), elementwise (arbitrary n,
bit-exact), rmsnorm (M,K ∈ {(128,128),(256,128)}; fused rms+g single graph),
softmax (DVE reduce + ACT exp LUT, 1.6e-06), dequant (bit-exact), sdpa
(single graph, 8.5e-06..1.2e-06), fused transformer block (5.8x).

## 4. Specific inefficiency examples

### 4.1 Launch floor (56 µs)

Every `nrt_execute` pays ~56 µs regardless of content. N separate containers each
pay it. Production proof: 80 launches/step × ~0.3 ms NEFF-switch cost = ~23 ms of
a 45 ms decode step. Fix within compiler: 20-layer segment NEFFs → 81 launches →
3 per token, 22.1 → 49.8 tok/s (2.25x, 1 stream). Fix via emission: fuse the whole
decode segment into one graph, floor paid once.

### 4.2 Serialized DMA (228 vs 260-265 GB/s)

Compiler GEMV weight-stream ring = ~1-2 effective streams. Descriptor-chain
serialization. Multi-stream probe: read-only plateau ~267-272 GB/s at N≥8-16
streams, 8-16 MB slices; copy 1r+1w ~332 GB/s at N=16-64, 4 MB slices. The gap is
pure geometry — emission controls stream count and slice size directly.

### 4.3 Small-chunk DMA (133-139 GB/s)

512B rows (N=128 weights) fall off the 220+ GB/s plateau. Chunk size is set by
tensor row geometry; the compiler cannot repack weights. Emission can repack at
emit time or choose DMA geometry that avoids small rows.

### 4.4 fp8 dequant exposure

Isolated fp8 matvec = 1.29-1.33x vs bf16, not 2x. The dequant cast materializes
f32 through SB (read fp8 + scale, write f32 = HBM→HBM copy at ~198 GB/s payload),
and the pass is not fully hidden behind DMA. Real layers already do native
fp8xfp8 PE matmuls when the graph is fp8 (compiler does this right there) — the
exposure is in the dequant-before-PE path.

### 4.5 PE tile size context-locked

Standalone matmul compiles to 8.1-8.2KB tiles; the same matmul inside a layer
context gets 58.6KB tiles. Locked per compile, not trace-controllable. Emission
picks tile size per graph.

## 5. Workaround strategies (stay inside neuron-cc)

| Strategy | What it fixes | Measured |
|---|---|---|
| **Fusion** (fuse ops into one graph) | launch floor | 5.8x on 7-op block; dominant small-size win |
| **Segment NEFFs** (20-layer decode segments) | launch floor in production | 81 → 3 launches/token, 22.1 → 49.8 tok/s (2.25x), token-identical |
| **Multi-stream DMA** (≥8 independent streams, 4-8MB slices) | serialized DMA | 228 → 260-265 GB/s ceiling |
| **Weight re-packing** (offline, at trace time) | small-chunk DMA | avoids 512B-row regime; compiler itself can't repack |
| **Native fp8 graphs** (fp8xfp8 PE matmuls) | fp8 dequant exposure | compiler does this correctly when graph is fp8 |
| **`OMP_WAIT_POLICY=PASSIVE`** | host-side spin delay | 49.8 → 59.6 tok/s (1 stream), env only |
| **Version pinning** (neuron-build-pinning) | version drift | bucket records compiler version; WARNING on mismatch |

What does NOT work: compiler flags (`--optlevel`, `--model-type transformer`,
`--enable-saturate-infinity`) — all < 0.03ms keep-bar or worse on DMA-bound layers.

## 6. Risks of direct emission

Hard-won constraints (neuron-native-research §4.3):

- **Semaphore u16 wrap**: elementwise synth correct only P = ceil(n/128) ≤ ~4095
  (P*16 > 65535 wraps). Fix = per-pass re-arm decode.
- **4 MB/dir per pseudo-desc**: u16 bytes-per-channel overflows at n > 2M elem;
  8MB probe = hard fault 101.
- **Act tables must ship complete**: truncated bkt = all-NaN.
- **def.json order-sensitive**: pop+re-add identity var = load fail 2.
- **Identity npy dtype whitelist**: <f4/<V2 OK, <u8/<V1 rejected.
- **Synth families**: validated M/K/N buckets only; M mult of 16; guarded shapes
  (32_640_256 multi-round w staging, 64_512_384 degenerate compiler oracle).
- **fp8 16-bit staging geometry**: unresolved (B-phase w-pattern 1B/elem strides +
  identity-dtype wall). The one remaining quant door.
- **Digest B**: source unknown; optional for nrt_load path (digest A only loads).
- **Multi-output tensor sets**: heads = FULL list + node_row_ptr = nnodes+1 then
  final = nnodes+nouts. Solved but rms_g 2-output decode parked.
- **DVE chain race**: adjacent DVE ops writing then reading SAME dst buffer race;
  ping-pong dst buffers = fix for long chains.
- **Box gotchas**: nrt_load flaky-first-run (retry 3x mandatory); stale-container
  trap (re-emit after any byte patch); /tmp wiped on stop/start.
- **Version skew**: trn1 libnrt 2.33.10 vs local 2.35.30 — emitted containers must
  load on the runtime that will execute them.
- **No AWS support**: direct NEFF is reverse-engineered (docs/neff-format.md,
  docs/neff-isa.md, docs/neff-isa-v2-fields.md). Runtime updates can break the
  container contract; the compiler path is the supported one.

## 7. What neuron-cc does well (don't fight it)

- Weight streaming already at/near DMA plateau (190-243 GB/s marginal at every
  shape tested). No 5x emitter headroom at small shapes — the 2x bf16 byte win
  and fusion are the levers, not streaming efficiency.
- Native fp8xfp8 lowering for fp8 graphs.
- Correct act LUT sets, correct def.json wiring, digest handling.

## 8. References

- `docs/neuron-native-research.md` — §3 limitations, §4 emission, §5 refs
- `docs/neuron-hbm-bandwidth.md` — DMA ceiling, stream/slice geometry
- `docs/neuron-pe-bound.md` — fp8/dequant, 179 GB/s PE operand rate
- `docs/neuron-reap-launches.md` — production launch floor, segment NEFFs
- `docs/neuron-build-pinning.md` — version drift, bucket version records
- `docs/neff-format.md` — container spec (header, tar, def.json, DMA JSON)
- `docs/neff-isa.md` / `docs/neff-isa-v2-fields.md` — instruction format, v2 struct layouts
- `tools/neff_isa.py` — ISA encoder (byte-exact round-trip proof)
- `tools/neff_unpack.py` / `tools/neff_emit.py` — container unpack/rebuild
- AWS: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/compiler/index.html