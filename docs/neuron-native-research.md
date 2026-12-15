# AWS Neuron native capabilities + NEFF research (trn1 / inf2)

Research summary for direct-NEFF-emission project. Sources: AWS Neuron docs
(NeuronCore-v2 / Trainium / Inferentia2 / neuronx-cc pages), plus this repo's
device-verified reverse engineering (AGENTS.md memories 1-55, docs/neff-*.md,
docs/neuron-roofline.md, docs/neuron-quant-feasibility.md). All "measured"
claims below were verified on trn1 (i-0adbefb8af607c610, libnrt 2.33.10)
unless marked otherwise.

Target chips: trn1 (Trainium) and inf2 (Inferentia2) both use **NeuronCore-v2**
(codename "sunda" in toolchain). Same ISA, same NEFF v2 format. Differences are
instance-level only (trn1: 16 chips/instance, NeuronLink-v2 training scale-out;
inf2: up to 12 chips/instance, inference-optimized).

---

## 1. Neuron native capabilities

### 1.1 Chip / NeuronCore geometry

Per chip (Trainium or Inferentia2): **2 NeuronCores**, 32 GiB HBM @ 820 GiB/s,
1 TB/s DMA with inline compression. Per chip: 380 INT8 TOPS, 190 FP16/BF16/
cFP8/TF32 TFLOPS, 47.5 FP32 TFLOPS.

Per NeuronCore-v2 — heterogeneous, 5 engines + on-chip SRAM (compiler-managed):

| Engine | Geometry (DWARF-verified) | Freq | Role |
|---|---|---|---|
| PE (Tensor) | 128x128 systolic array, 64 regs, 4 shape regs | 2800 MHz | matmul only |
| DVE (Vector) | 128 channels | 1120 MHz | elementwise / reduce / bitvec |
| SP (Scalar) | scalar pipeline | — | control flow, scalar math, DMA descs |
| ACT (Activation) | 128 channels, 8 tables | 1400 MHz | LUT machine (exp/sigmoid/tanh/gelu/rsqrt) |
| Pool (DMA) | 16 engines/TPB, 32B width, 16 queues | 850 MHz | HBM<->SB transfers, pseudo-descs |
| GPSIMD | 8x Xtensa Q7, 512-bit | — | custom C ops (separate toolchain) |

Buffers: SB (state buffer, 128 partitions), PSUM (128 partitions x 32768,
16 banks x 1024). Semaphores: 256 (u32, max -1). Events: 256. Notification
queues: 10.

### 1.2 PE data types (native, DTYPE enum verified from DWARF)

INT8=2, UINT8=3, INT16=4, UINT16=5, BFLOAT16=6, FP16=7, INT32=8, UINT32=9,
FP32=10, FP32R=11, INT64=12, FP8_EXP3=13, FP8_EXP4=14, FP8_EXP5=15, UINT64=1.

PE matmul is mixed-precision: inputs cFP8/FP16/BF16/TF32/FP32/INT8, outputs
FP32/INT32. The `in_dtype` byte sits at @+32 of the 64B LDWEIGHTS(op1)/MATMUL(op2)
instructions. LW/MM also carry `quant_offset` (u16 @36), `fp32_mode` (@33),
`perf_opt` (@35) — hardware quantization hooks.

Device-measured dtype status:
- **fp32**: baseline, exact.
- **bf16 / f16 both-operands: WORKS, bit-exact** vs torch (maxdiff 0.0).
  Weight-streaming GEMV: 1.65-2.14x faster than fp32 (byte-bound: halve bytes
  = halve latency). Uniform-dtype pipeline law: in_dtype = dtype of data in
  SB/PSUM at that pipeline point; mixed (x f32 x w bf16) = NaN on device.
- **fp8 (FP8_EXP4=14): opcode accepted, executes, numerics OPEN** (maxdiff ~46;
  blocked on 16-bit LW/desc staging geometry + loader-legal 8-bit identity npy).
- **int8**: enum exists; not device-tested in this repo.
- **NVFP4 / QTIP via DVE/ACT software decode: NO-GO (measured)** — DVE bitvec
  ceiling 57-171 G elem-ops/s vs 440 G values/s needed at 220 GB/s plateau.
  Only GO door = PE-native packed dtype (fp8 in_dtype skips decode).

### 1.3 PE operations

PE (Tensor Engine) is matmul-only: LDWEIGHTS (op1) + MATMUL (op2) pairs,
PSUM accumulate modes (SINGLE/MULTI_START/MID/END), WEIGHT_MASK (op4) /
WEIGHT_SHIFT (op5) — op4/op5 probed 2026-12-16: NOT implemented on trn1
(hang, absent from decode CAM; docs/weight-mask-shift-probe.md). Everything
else lives in other engines:

- **DVE**: TENSOR_TENSOR_ARITH (65), REDUCE_ARITH (66), SCALAR_ARITH (67),
  MEMSET (73), STREAM_TRANSPOSE (107), COPY_PREDICATED (114),
  TENSOR_SCALAR_SELECT (152), BITVEC family (81/82/83/84/94/95/113/125/136/158:
  AND/OR/XOR/SHL/SHR — device-proven bit-exact), GATHER (104, bare = dead,
  pool-indirect path works).
- **ACT**: ACTIVATE (33) + ACTIVATION_TABLE_LOAD (35) + TENSOR_LOAD (170) +
  LOAD_POOL_ARGUMENT (122). Pure LUT machine; custom function sets craftable
  via bkt.bin/ctrl.bin + act_info.json. Measured ~121 G exp/s marginal.
- **Pool**: PSEUDO_DMA_DIRECT2D (212) descs = the staging machinery; DMA
  descriptors are JSON compiled at load, not machine code.
- **SP**: scalar control flow (BR/CMP/ES/NO/OM/RS), event/semaphore notify
  (160), PSEUDO_TENSOR_STORE (204), PSEUDO_DMATRIGGER (193).
- **GPSIMD**: custom C ops via aws-neuronx-gpsimd-customop-lib (Xtensa Q7
  toolchain bundled). Sanctioned custom-kernel path.

Device-proven dead on trn1: TENSOR_DEQUANTIZE (123) = exec error 1004 on all
placements; bare GATHER (104) = tolerated/skipped, no numerics.

---

## 2. NEFF instruction set overview

### 2.1 Container

`NEFF := 1024B header | gzip(tar)`. Header: version=2 @0, payload offset @8,
size @0x10, digest count @0xA8, MD5-A (word-swapped) @0xAC, MD5-B @0xCC
(source unknown, optional for nrt_load), name @0xDC.

Tar members: info.json, neff.json (TVM graph), kelf-0.json, sg00/def.json
(loader script: vars, dma_queue, semaphores, engine pointers, fp8_conversion_config,
runtime_semaphore_count), sg00/tensor_map.json, per-engine streams
(PE0/DVE0/Activation0/Pool0/SP0 .bin + .json), sg00/act_info.json + LUT tables,
DMA descriptor JSON arrays, debug protobufs.

### 2.2 Instructions

- 32 bytes each; engines fetch 64B lines (INST_NBYTES=64, 16 words).
- Header: `u8 opcode; u8 inst_word_len (16); u8 debug_cmd; u8 debug_hint`.
- Event block @4-11 (all instrs): wait_mode, wait_idx, update_mode, update_idx,
  semaphore_value u32. WAIT_MODE enum: NONE=0, SEM_EQ/LT/LE/GT/GE_IMM=1-5,
  EVT_SET=6, EVT_SET_THEN_CLEAR=7, REG variants +128. UPDATE_MODE: SEM_INC/DEC/
  ADD_IMM/SUB_IMM _READ/_COMPLETE, EVT_SET/CLR, etc.
- Operands via mem patterns: src/dst = addr u32 + step/num/flags (16B elem stride).
- ~180 opcodes in NEURON_ISA_TPB_OPCODE enum (DWARF-extracted). v2-only opcodes
  not in common enum: 8, 10, 128, 212.
- Common prologue: op177 BRANCH_PREFETCH_HINT (all engines). No HALT — stops at
  stream end. Runtime appends exec preamble at nrt_execute.

Key opcodes (observed in compiled trn1 graphs):

| op | name | engine | role |
|---|---|---|---|
| 1 | LDWEIGHTS (S3_LW) | PE | weight load, in_dtype, quant_offset |
| 2 | MATMUL (S3D3_MM) | PE | systolic matmul, PSUM accumulate |
| 10 | op10 companion | PE/DVE | ring select, dst pattern carrier |
| 33 | ACTIVATE | ACT | LUT pass |
| 35 | ACTIVATION_TABLE_LOAD | ACT | loads bkt/ctrl table files |
| 65/66/67 | TENSOR_TENSOR / REDUCE / SCALAR ARITH | DVE | elementwise |
| 73 | MEMSET | DVE | |
| 81/83 | BITVEC TT / TS | DVE | AND/OR/XOR/SHL/SHR |
| 107 | STREAM_TRANSPOSE | DVE | |
| 114 | COPY_PREDICATED | DVE | |
| 122 | LOAD_POOL_ARGUMENT | ACT | f32/int pool args |
| 152 | TENSOR_SCALAR_SELECT | DVE | |
| 160 | EVENT_SEMAPHORE | CTRL | sem wait/update |
| 170 | TENSOR_LOAD | ACT | |
| 177 | BRANCH_PREFETCH_HINT | all | prologue |
| 193 | PSEUDO_DMATRIGGER | SP | |
| 204 | PSEUDO_TENSOR_STORE | SP/CTRL | epilogue |
| 212 | PSEUDO_DMA_DIRECT2D | Pool | DMA descriptors (64B) |

### 2.3 Data type + quantization fields

- in_dtype / out_dtype bytes on LW/MM/TS/AC/BN structs (v2 field map:
  docs/neff-isa-v2-fields.md, 46 structs, 4389 fields machine-extracted).
- LW/MM: quant_offset u16 @36, fp32_mode @33, perf_opt @35.
- Pool desc dtype markers: rel62 pair (0x0a0a f32 / 0x0606 bf16 / 0x0e0e fp8).
- def.json: var sizes = bytes; fp8_conversion_config; identity npy descr
  whitelist <f4/<V2 (u8/V1 rejected by loader).

### 2.4 Quantization formats supported natively

- fp8 E4M3/E5M2: PE in_dtype accepts (14/15); real Devstral layer = native
  fp8xfp8 PE matmuls (in_dtype histogram: 5578 LW + 5754 MM = FP8_EXP4).
- bf16/f16: PE native, bit-exact, 2x byte win.
- int8: enum + 380 TOPS spec; not device-tested here.
- NVFP4/QTIP/AQLM: NO native support; software decode NO-GO (measured).
  NVFP4 would need PE packed-dtype path (fp8 plumbing first).

---

## 3. neuron-cc limitations analysis

neuronx-cc = the only current Neuron compiler (StableHLO frontend, NEFF v2-v4
backends). What it enforces / misses, from device measurements:

### 3.1 Structural constraints it imposes

- **Fixed pipeline**: StableHLO in, NEFF out. No user scheduling, no custom
  SB allocation, no user semaphore wiring. Engine overlap is compiler's choice.
- **Fixed tiling heuristics**: PE tile size locked per compile (standalone
  matmul = 8.1-8.2KB tiles; layer-context = 58.6KB). Not trace-controllable
  (measured: shape/layout/split variants all dead).
- **Fixed act LUT sets**: ships its own exp_and_others bkt/ctrl tables;
  custom function sets require crafting bkt.bin + act_info entries.
- **Loader quirks it papers over**: def.json order-sensitivity, identity npy
  dtype whitelist, digest B (source unknown), act table completeness
  (truncated bkt = all-NaN).
- **num_queues not user-sweepable**: semaphore wiring tied to the 16-sem
  qPoolDynamic set; shrinking queues = exec timeout.

### 3.2 Performance it leaves on the table (measured)

- **Launch floor**: 56 µs per nrt_execute, independent of graph content.
  N separate containers each pay it: 7 single-op containers = 449.9 µs vs
  77.3 µs fused (5.8x). Fusion across ops in ONE graph = dominant small-size win.
- **Serialized weight-stream ring**: compiler GEMV ring = ~1-2 effective
  streams (228 GB/s) vs 260-265 GB/s multi-stream DMA ceiling. The gap =
  descriptor-chain serialization, fixable with >=8 independent streams.
- **Small-chunk DMA regime**: 512B rows (N=128 weights) = 133-139 GB/s vs
  220+ plateau. Chunk size set by tensor row geometry; compiler can't repack.
- **fp8 dequant exposure**: isolated fp8 matvec only 1.29-1.35x vs bf16
  (dequant cast materializes f32 through SB, eats byte savings). Real layers
  already native fp8xfp8 (compiler does this right when the graph is fp8).
- **Compiler flags = no wins** on DMA-bound layers: --optlevel 1/3,
  --model-type transformer (regression +0.096ms), --enable-saturate-infinity
  — all < 0.03ms keep-bar or worse.
- **Compile cost**: 40-90s per shape (jax plugin eager lower + neuronx-cc).
- **M1-8 GEMV**: compiler-only family (our synth starts at M32; M mult of 16
  compiles, M48 proven).

### 3.3 What neuron-cc does well (don't fight it)

- Weight streaming already at/near DMA plateau (190-243 GB/s marginal at every
  shape tested). No 5x emitter headroom at small shapes — the 2x bf16 byte win
  and fusion are the levers, not streaming efficiency.
- Native fp8xfp8 lowering for fp8 graphs (the real Devstral layer proves it).
- Correct act LUT sets, correct def.json wiring, digest handling.

---

## 4. Direct NEFF emission possibilities

### 4.1 What's proven (all on trn1, device-verified)

Full chain works: NEFF container <-> ISA decode <-> ISA encode <-> emit <-> execute.

- Byte-exact round-trip of all 6144 MATMUL instrs in ffn1 PE0.bin.
- Synthetic NEFF from scratch (own header/tar/neff.json/def.json/DGE + streams)
  passes nrt_load and executes with correct numerics.
- Emitters (all class A = no neuronx-cc in emit path, no_cc_check A=10 B=0 C=0):
  - matmul: arbitrary M/K/N in validated families (27/27 PE+Pool+ACT byte-exact
    vs oracles; device PASS incl out-of-bucket synth).
  - elementwise: arbitrary n, bit-exact (DVE mul + ACT scale).
  - rmsnorm: validated (M,K) = {(128,128),(256,128)}; fused rms+g single graph.
  - softmax: DVE reduce max/sum + ACT exp LUT, 1.6e-06.
  - dequant: bit-exact (uint8 cast + f32 broadcast).
  - sdpa: softmax(q@k^T*scale)@v single graph, 8.5e-06..1.2e-06.
  - fused transformer block: 7 ops ONE graph, 5.57e-06, 77.3 µs vs 449.9 µs
    separate = 5.8x. THE perf thesis validated end-to-end.
- C++20 stage: header-only assembler (tools/neuron_asm/, 95 generated structs),
  port gate 54/54 byte-exact, neurond persistent daemon (fault-isolated child).

### 4.2 What direct emission enables that neuron-cc can't

- **Arbitrary fusion DAGs without recompilation**: host-side graph builder on
  top of the gen primitive; any op chain composed at emit time. Kills the
  56 µs/op launch floor.
- **Custom SB allocation + semaphore scheduling**: our own allocator (loud
  overlap throw), our own ring/wiring.
- **Multi-stream DMA geometry**: 260-265 GB/s vs compiler's 190-243 (the
  descriptor-chain serialization gap). >=8 independent streams with >=4-8MB runs.
- **Custom act LUTs**: craft bkt.bin + act_info set entry + op35 (format decode
  pending, but the path exists).
- **bf16 weight streaming**: 2x, bit-exact (synth bf16 path; compiler already
  does this for fp8 graphs, but we control it).
- **fp8 in_dtype**: opcode accepted; gated on 16-bit LW/desc staging geometry
  decode (the one remaining quant door).
- **GPSIMD custom ops**: separate sanctioned path for scalar-ish glue (moe
  routing, top-k, complex dequant addressing).

### 4.3 Constraints (hard-won)

- **Semaphore u16 wrap**: elementwise synth correct only P = ceil(n/128) <= ~4095
  (P*16 > 65535 wraps). Fix = per-pass re-arm decode.
- **4 MB/dir per pseudo-desc**: u16 bytes-per-channel overflows at n > 2M elem
  AND DMA_MAX_DESC_COUNT_PER_PACKET(64) x 64KiB = 4MB. 8MB probe = hard fault 101.
- **Act tables must ship complete** (truncated bkt = all-NaN).
- **def.json order-sensitive** (pop+re-add identity var = load fail 2).
- **Identity npy dtype whitelist**: <f4/<V2 OK, <u8/<V1 rejected.
- **Synth families**: validated M/K/N buckets only; M mult of 16; guarded shapes
  (32_640_256 multi-round w staging, 64_512_384 degenerate compiler oracle).
- **fp8 16-bit staging geometry**: unresolved (B-phase w-pattern 1B/elem strides
  + identity-dtype wall).
- **Digest B**: source unknown; optional for nrt_load path (digest A only loads).
- **Multi-output tensor sets**: heads = FULL list (one head entry per output) +
  node_row_ptr = nnodes+1 then final = nnodes+nouts. Solved but rms_g 2-output
  decode parked.
- **DVE chain race**: adjacent DVE ops writing then reading SAME dst buffer race;
  ping-pong dst buffers = fix for long chains.
- **Box gotchas**: nrt_load flaky-first-run (retry 3x mandatory); stale-container
  trap (re-emit after any byte patch); /tmp wiped on stop/start.

### 4.4 The go/no-go landscape (measured)

| Format | Path | Verdict |
|---|---|---|
| fp32 | baseline | works, exact |
| bf16/f16 | PE in_dtype both-operands | GO (2x, bit-exact) |
| fp8 E4M3 | PE in_dtype=14 | opcode accepted, numerics OPEN (16-bit staging decode) |
| NVFP4 | DVE/ACT software decode | NO-GO (57 Gv/s vs 440 needed) |
| NVFP4 | PE packed dtype | only GO door, gated on fp8 plumbing |
| QTIP | DVE/ACT | NO-GO (~3 ops/value) |
| AQLM/sorted | gathers+popcount | NO-GO |
| int8 | PE in_dtype | enum exists, untested |

---

## 5. Documentation / code references

### AWS official docs
- NeuronCore-v2 architecture: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/neuron-core-v2.html
- Trainium (trn1): https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/trainium.html
- Inferentia2 (inf2): https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/inferentia2.html
- neuronx-cc compiler: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/compiler/index.html
- Compiler artifacts (NEFF/IR dumps): https://awsdocs-neuron.readthedocs-hosted.com/en/latest/compiler/about-compiler-artifacts.html
- MXFP8 MatMul deep dive (Trn2/3, for context): https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/mxfp-matmul.html

### Repo docs (device-verified)
- docs/neff-format.md — container spec (header, tar, def.json, DMA JSON)
- docs/neff-isa.md — instruction format, opcode enum, DTYPE/WAIT/UPDATE enums, geometry consts
- docs/neff-isa-v2-fields.md — 46 v2 struct byte layouts (THE encoding spec)
- docs/neff-isa-sp.md — 64 SP scalar builder byte layouts
- docs/neuron-roofline.md — launch floor, DMA plateau, weight streaming, dtypes
- docs/neuron-quant-feasibility.md — NVFP4/QTIP/fp8 go/no-go arithmetic (measured)
- docs/neuron-cheap-wins.md — compiler flag sweep, fp8 head
- AGENTS.md — memories 1-55 (full session history, all device findings)

### Repo tools
- tools/neff_unpack.py / neff_emit.py — container unpack/rebuild
- tools/neff_isa.py — ISA encoder (byte-exact MATMUL round-trip)
- tools/mm_synth.py, act_synth.py, ew_synth.py, rms_synth.py, deq_synth.py,
  sdpa_synth.py — the synthesizers
- tools/lift_hip.py — HIP kernel lifting (gen oracle path, offline reference only)
- tools/no_cc_check.py — class A/B/C enforcement (A=10 B=0 C=0)
- tools/neuron_asm/ — C++20 assembler (isa_structs.hpp generated, mm.hpp port,
  neff_writer.hpp container writer, port_gate.cpp 54/54)
- tools/neurond/ — persistent C++ libnrt daemon + neuronctl client
- tools/isa_fields.py, dwarf_extract.py, dwarf_resolve.py — DWARF extraction
- tools/neff-isa-fields.json — 4389 fields, 46 v2 structs (machine-readable)

### External artifacts
- aws-neuronx-tools deb (neuron-dbg + libndbg.so DWARF) = ISA source
- aws-neuronx-runtime-lib (libnrt.so unstripped, 48.7k syms) = real decoder +
  encd_* NEFF builders (410 fns)
- aws-neuronx-gpsimd-customop-lib = Xtensa Q7 toolchain + custom_op.h API
- s3://912935854432-neuron-build/ — oracles, probes, harnesses (box pull-only)