# What direct NEFF emission buys us that neuronx-cc cannot

Research note, 2026-12-17, branch `neff-tricks` (off `neff-direct` 1c7f7e4).
Read-only study: nothing here was run on a device. Every number is quoted
from a repo doc or AGENTS.md memory (cited as `M<n>` for AGENTS.md memory n,
or by file name); anything marked **estimate** is arithmetic on those numbers
and has not been measured.

Scope: LLM decode and prefill on NeuronCore-v2 (trn1 / inf2), now that we
write the PE/ACT/DVE/Pool/SP instruction streams, DMA descriptors, semaphore
wiring, tables and def.json ourselves (`tools/block_stream.py`,
`tools/nisa.py`, `tools/neurond/neffchain.cpp`).

## 0. Where we stand, and what bounds a token

Measured on trn1.2xlarge (hip-frontend-design.md sections 11-12, M61-63):

| item | ours (direct) | neuronx-cc | source |
|---|---|---|---|
| small decode block, one graph | 115.7 us | 115.8 us | design 11 |
| Devstral L0, fp8, one graph (weights-moving) | 2354-2373 us | 2983-2987 us | design 12.1-12.2 |
| 28 real layers chained, one core | 2360 us/layer | 3119 us/layer | design 12.2 |
| 40 layers, 2 cores, serial pipeline | 94.6 ms/token | 125.2 ms/token | design 12.3 |
| serving engine (TP=2, NKI kernels, async) | - | 58.2-58.7 ms/token | M51, M54 |

Three facts decide the priorities below.

1. **Decode is HBM-read-bound.** A full Devstral layer is 2 x 277.9 MB of fp8
   weights (M54). 556 MB in 2.358 ms is 236 GB/s, against a one-direction read
   ceiling of 258-272 GB/s per core (neuron-hbm-bandwidth.md section 2; the
   engine's own layer runs at 211 GB/s, M54, with DMA active 1.08 ms at
   258 GB/s, neuron-attention-fusion.md). There is at most ~10-13 % left in
   the stream itself. Everything else has to come from (a) using more cores,
   (b) reading fewer bytes per token, or (c) removing time when the DMA is
   idle (launch gaps, attention half, host round trips).
2. **Launch and exchange overhead is small for one big layer and large for
   everything else.** 56-70 us per `nrt_execute` back to back, 100-130 us when
   the NEFF changes (design 10), ~120 us residue per execute in the engine
   (neuron-token-loop.md), +0.2-0.3 ms per launch when NEFFs alternate on a
   core and ~0.2 ms for the first collective in a launch on 32 cores
   (neuron-qwen397.md 8.2-8.6). On the 397B MoE stage, 0.285 ms of 0.36 ms is
   launch + all-reduce (neuron-qwen397.md 8.7); on Ornith 23 ms of a 45 ms
   step was launches (neuron-reap-launches.md).
3. **Prefill is PE-bound, not HBM-bound.** The compiler path reaches 48 TFLOPS
   per core, about half of the 95 peak; MLP 64, attention at 1024 pages 13
   (neuron-nki-fusion.md 1a, 1c, 2e).

## 1. Ranked summary

Gain is for the workload named; effort is engineer-days for someone who knows
`block_stream.py`. "Proven" means device-verified in this repo.

| # | trick | workload | expected gain | proven today | effort | section |
|---|---|---|---|---|---|---|
| 1 | TP split with the exchange inside the graph (our own collective NEFF) | Devstral decode, 2 cores | 94.6 -> ~48-52 ms/token (estimate) | serial pipeline, host `hlin`; collective structs decoded only | 4-8 d | 7.1 |
| 2 | Multi-layer / whole-model graph with cross-layer weight prefetch | all decode | Devstral -3 to -7 ms/token; MoE models much more (launch is 80 % of a 397B MoE stage) | one layer per graph; 65,536 limit untested | 3-6 d unrolled, +5-10 d looped | 2.1-2.3 |
| 3 | Index-driven expert dispatch: dedupe, exact slot count, true EP | 397B / Ornith / Inkling, batch decode | removes the slot cliffs (0.33 -> 2.9 ms per block) and the 10.R provisioning; 1.3-2x batch tok/s (estimate) | row gather by index, 8 shapes, host indices | 8-12 d | 6.1 |
| 4 | KV layout we choose: pre-transposed, fp8, page-gathered | long context (8k-64k) | removes most of the per-group cost that adds +10-20 ms/token on the 397B at 32-64k | PE transpose of the cache per token today | 4-6 d | 3.4, 4.3 |
| 5 | One NEFF for every position, length and batch (instant emit, data-driven position, runtime-patched immediates) | serving, all models | no compile (hours -> seconds), 1 NEFF instead of 54-96 resident, HBM back for context | emit in seconds; POS baked in today | 3-5 d | 8.1-8.3 |
| 6 | Multi-stream ring at the read ceiling | decode | <= 9-13 % per layer (236 -> 258-270 GB/s) | ring works, stream count not swept | 2-3 d | 3.1 |
| 7 | On-device token loop: embed gather, fp8 head, argmax, next-token feed | decode | -3 to -5 ms/token Devstral (host residue ~4 ms + head) | embed gather; ehs one-call under the compiler | 6-10 d | 5.3 |
| 8 | Recurrent state with explicit semaphores (gated DeltaNet), state in SBUF | Ornith, 397B (45 of 60 layers) | removes the 2x "bound slot" penalty at 8 rows and the non-finite race | hazard understood; no emitter | 6-10 d | 6.3 |
| 9 | Prefill with our tiling and orientation choice, exact lengths | prefill | up to 1.3-1.5x toward the 64 TFLOPS the MLP already reaches (estimate) | orientation choice worth 2.9x on decode; M=2 only | 10-15 d | 2.5, 8.2 |
| 10 | Bit-exact, batch-invariant numerics by construction | speculative decode, caching, tests | makes verify rows exact (0/13 -> 13/13 identical in neuron-reap-mtp.md needed pinning) | fixed k order per graph; not tested across M | 2-3 d | 9.1 |

Lower-value or capability-only items (custom ACT tables, fused epilogues,
profiling hooks, SBUF-resident constants) are in sections 5 and 9. Things that
look attractive but are blocked by the hardware are in section 10.

## 2. Graph structure: fewer launches, persistent kernels

### 2.1 Several layers per graph, unrolled

- **What.** Emit N layers as one program: one launch, one set of prologues,
  the hidden row stays in SBUF/PSUM between layers (no 20 KB output DMA + copy
  + input DMA), and the weight ring never drains between layers.
- **Why neuronx-cc cannot.** It can fuse, but fusing makes it worse: Devstral
  fused N=2/N=4 ran ~1.6x slower per layer (M48, M54 A5), the fp8-KV form is
  capped near 31 layers by the "62-alias wall" (neuron-fused.md), and seg40
  OOMs the compiler at 30 GB (neuron-reap-launches.md 2.1). NKI kernels are
  opaque scheduling units, so prefetch across kernels is impossible
  (neuron-nki-fusion.md 1b, 3b).
- **Gain.** Per layer we save the launch (56-70 us back to back, ~120 us
  residue per execute in the engine, neuron-token-loop.md), the tail drain
  and the refill of the ring. The engine shows the hole as "DMA idle ~0.21
  ms/layer = 8.6 ms/token" (neuron-nki-fusion.md 1b). Not all of it is
  recoverable: weights can only run ahead of the PE by what SBUF holds
  (24 MiB in total, ~8 MiB free in the engine's layer, i.e. 0.03-0.09 ms of
  streaming, same section). Estimate: 80-180 us per layer, i.e. 3-7 ms/token
  on Devstral, and a larger share once the layer is TP-halved to ~1.2 ms. For
  MoE models the launch is most of the stage time (fact 2), so
  the gain there is what 20-layer segments already bought the compiler path
  (397B 82.0 -> 24.5 ms, neuron-qwen397.md 8.3-8.8) without its compile and
  memory cost.
- **Proven / unproven.** One real layer per graph is proven. Devstral L0 is
  19,127 PE instructions in the weights-moving orientation (design 12.1), so
  3 full layers (or ~6 TP-half layers) fit under 65,536. `emit()` refuses more
  than 65,536 instructions per stream, but that is our own assert ("untested
  above", M63); the event wait value is a u32 (`glm_synth._head`), so nothing
  we know of sets a hard limit.
- **Risk.** Unknown limits: instruction-stream size, number of IO tensors per
  NEFF (13 inputs per layer today), DGE table length, HBM scratch per NEFF.
- **Effort.** 3-6 days (block_stream already has `assemble()` and per-part
  builds; needs layer-indexed input naming and SB region reuse).
- **First experiment (P1).** Emit the small block (H512) repeated N = 2, 4,
  8, 16 times in one graph with distinct weight inputs and compare time per
  layer with the 115.7 us single graph; then pad a PE stream past 65,536
  instructions with repeated tiny matmuls to see whether the limit is real.
  Kill criterion: per-layer time does not drop below ~60 us, or load fails
  above 65,536.

### 2.2 Loops: one layer body, 40 iterations

- **What.** The ISA has scalar control flow on every engine stream:
  COMPARE_BRANCH (169) with compare-register and immediate forms, MOVE (167),
  ALU_OP (168), register-indirect TENSOR_LOAD/STORE, 64 address registers,
  register forms of every memory-pattern start address (`addr_reg` fields in
  the v2 structs), register forms of semaphore waits (WAIT_MODE + 128), and
  PSEUDO_FUNCTION_BEGIN/CALL/RETURN with an `args_table_var_id`
  (docs/neff-isa-sp.md, docs/neff-isa.md, tools/neff-isa-fields.json). A layer
  body whose weight addresses come from registers, with a counter and a
  backward branch, serves all layers from ~19k instructions.
- **Why neuronx-cc cannot.** It lowers static graphs; its only data-dependent
  addressing is the gather path, and loops are unrolled (the gated DeltaNet
  prefill "token loop unrolled", neuron-qwen35-moe.md 13.2).
- **Gain.** Same run-time gain as 2.1 at whole-model scale, with a NEFF of a
  few MB that does not grow with depth, and it is the prerequisite for the
  on-device token loop (5.3).
- **Proven / unproven.** Byte layouts of 64 SP builders are decoded, none has
  been executed by us. MOVE (167) and PE_REG_WRITE (3) do run on device inside
  the compiler's gather lowering (`tools/gather_synth.py`), which is the only
  evidence that register writes work in Pool/DVE/PE streams. The compiler's
  GEMV weight ring is itself a loop: a circular list of 66 descriptors run ~8
  times per execute with an auto-advancing HBM address (docs/neff-opt.md).
- **Risk.** High. Semaphore counters are cumulative, so a loop body needs
  either register waits or a semaphore reset per iteration
  (EVENT_SEMAPHORE_RANGE_CLEAR 176, `add_sema_clear`); the five engines must
  loop in step.
- **Effort.** 5-10 days after 2.1.
- **First experiment (P2).** DVE-only graph: `y += x` executed 4 times by a
  counter register and a backward COMPARE_BRANCH; expect y = 4x. Then the same
  with the source address taken from an address register bumped each
  iteration. Kill criterion: 1004 / hang in every encoding of the branch.

### 2.3 Per-layer weight pointers without per-layer launches

Three ways to make one program read a different layer's weights, in order of
risk:

1. **Offsets into one HBM variable.** A descriptor names an HBM var through
   the DGE table plus a byte offset (docs/neff-format.md). Concatenate each
   weight kind over all layers into one tensor and the per-layer pointer is an
   immediate (unrolled) or a register (looped). Unknown: maximum tensor size
   (a core has 16 GB; 28 Devstral layers fit, 32 do not, design 12.2).
2. **Auto-advancing descriptors.** The dynamic queue re-executes its
   descriptor set per cycle with the hardware advancing the HBM offset
   (docs/neff-opt.md, docs/neff-format.md "qPoolDynamic RE-EXECUTES the desc
   set per cycle"). A ring written once streams the whole model.
3. **Args-table swap.** `add_args_table_swap` and PSEUDO_FUNCTION_CALL with
   `args_table_var_id` look like the runtime's own mechanism for calling one
   function with different tensor bindings. Undecoded beyond field names.

First experiment (P3): two "layers" of a 128x128 matmul whose weights are the
two halves of one input tensor, selected by descriptor offset; then the same
with the offset auto-advanced by the dynamic queue.

### 2.4 Persistent kernel across launches

SBUF contents survive between executes and even between NEFFs: the stale ACT
scale that drifted per boot but was bit-stable within a boot (M17), and the
gated-DeltaNet race that reads "stale on-chip bytes left by the previous
NEFF" (neuron-reap-nonfinite.md). We can use that on purpose: identity, ones,
selector and rotate-half matrices (64 KB each), norm gains and the RoPE row
can be staged once and skipped afterwards, which removes ~5 small input DMAs
at 3-5 us each (M38) per launch. Worth ~15-25 us on a 116 us block, nothing on
a 2.4 ms layer; relevant only to small models and MoE stages. Risk: another
NEFF on the same core overwrites the region. Probe (P4): graph A writes a
pattern to SBUF, graph B (no staging) reads it back, with and without a third
NEFF executed in between.

### 2.5 Tile size and orientation are ours

The compiler locks the PE tile per compile and context (8.1 KB tiles
standalone, 58.6 KB in a layer, "not controllable from the trace", M44), which
is why standalone matmuls cap at 130-142 GB/s. We choose per projection:
the weights-moving orientation took Devstral L0 from 6.78 ms to 2.37 ms
(69,286 -> 19,127 PE instructions, design 12.1) and `rows="auto"` picks by a
measured crossover. This is already banked; the remaining use is prefill
(section 8.2), where the same choice decides how close the PE gets to its
peak.

## 3. DMA

### 3.1 Multi-stream ring at the read ceiling

- **What.** Run the weight ring as 8-16 independent streams of 4-16 MB runs on
  separate queues/semaphores instead of one serialized chain.
- **Why neuronx-cc cannot.** Its ring is "~1-2 effective streams" (228 GB/s,
  M41); `num_queues` cannot be changed from outside (exec timeout, M38); split
  weight inputs S=1..8 changed nothing (M42).
- **Gain.** Read-only plateau 267-272 GB/s at N >= 8-16 streams
  (neuron-hbm-bandwidth.md 2) vs our 236 GB/s effective: at most 2358 -> ~2060
  us per layer (13 %); realistically 5-9 % because part of the gap is the
  attention half and the tail.
- **Proven / unproven.** Ring with R slots and per-slot semaphores is proven
  (`block_stream.Ring`, sems < 24). The stream-count sweep on a real layer has
  not been done; we do not know how many streams the current ring really has.
- **Risk.** Low. Constraints: a DIRECT2D descriptor may move at most 8192
  elements (16384 dies with BAD_OPCODE, M63), 4 MB per pseudo-descriptor (M38).
- **Effort.** 2-3 days.
- **First experiment (P5).** `neuron-profile ... summary-json` on the current
  Devstral L0 graph to get DMA active time and rate (the tool already works on
  our NEFFs, M62), then sweep ring slots 2/4/8/16 and chunk size at fixed
  layer. Kill criterion: DMA already active > 95 % of the layer at >= 255 GB/s.

### 3.2 Cross-layer prefetch and issue order

Inside a multi-layer graph the ring keeps streaming layer l+1 while layer l
runs its attention and epilogue. The compiler leaves the DMA idle during the
attention half ("ZERO DMA during the attention half", M52) and cannot prefetch
across NKI kernels. We already saw how much ordering matters: one late small
DMA serialized the program behind 10 MB of weights, 150 -> 121 us (M62). Gain
is counted in 2.1 and is bounded by SBUF: the ring can hold at most 24 MiB
ahead of the PE (~0.09 ms at 258 GB/s), so prefetch hides a launch-sized gap,
not a whole attention phase. It needs no extra mechanism beyond putting the
next layer's first R chunks in the Pool stream before the current layer's
tail.

### 3.3 Descriptor-driven gathers

The proven gather is the compiler's own lowering, re-synthesised: pool
indirect DMA (PSEUDO_EXTENSION 218 + MOVE 167) with DVE index math (op83) and
PE_REG_WRITE (op3), bit-exact for 8 (N, K, M) shapes with M <= 128 rows
(`tools/gather_synth.py`, design 8.1). Bare GATHER (104) is dead (M35). The
ISA also has DMA_INDIRECT1D with index bound registers and
PSEUDO_DMA_MEMCPY_FULL_IND (v2 structs present, never executed by us).

What it enables, all as "indices in SBUF decide what the DMA reads":

- expert weights by router index (6.1);
- KV pages by block index (4.3);
- embedding row by token id (proven as `emit_gather`; needed by 5.3);
- n-gram / prompt-lookup draft tables on device: a table of next-token ids
  indexed by a hash of the last tokens. Capability only; the drafter costs
  little on the host today.

Open point for every one of these: the proven shapes take indices from a host
input. Indices produced on device (argmax, top-k) feeding the same path is the
natural next probe (P6): gather with the index tensor produced by a DVE op in
the same graph.

### 3.4 Layout done at write time instead of on the PE

The block transposes the K cache with PE identity matmuls every token
(`block_synth.py` docstring), and the compiler path transposes every [out,in]
fp8 tile on chip with no flag to stop it (neuron-reap-decode-profile.md 3).
Because we own the HBM layout, the new k row can be written as a column of a
[D, S] cache, so K^T tiles load straight into LDWEIGHTS. At S=128 this saves
16 LW/MM pairs (~0.1 us each, M63): nothing. At 16k context it is ~2000 pairs
per layer, ~0.2 ms/layer, ~8 ms/token (estimate), which is the same order as
the engine's measured attention growth of 0.21 -> 0.48 ms/layer from 32 to
1024 pages, attributed to "nc_transposes + scores + PV + quant" (M52). The
same freedom applies to weights: the HBM layout can be the PE consumption
order, so every ring chunk is one contiguous run.

DMA_TRANSPOSE (189) exists with a v2 struct and could transpose in flight;
unproven and not needed if the layout is right at write time.

### 3.5 Reading above 270 GB/s

Not available for weights. The bus reaches 332-355 GB/s only when a write runs
beside the read (neuron-hbm-bandwidth.md 3, 10), and decode has almost nothing
to write. See section 10.

## 4. Quantisation

### 4.1 fp8 weights (done) and the 240 limit

Native fp8 x fp8 on the PE works in our emitter: single pass, accumulate flags
3 / 1-0-2, moving operand must be fp8, device E4M3 is the IEEE-style variant
with maximum 240 (codes >= 0x78 are inf/NaN), so OCP codes are re-encoded
(M62, M63). The compiler needs an HLO patch to get there (F8E4M3FN is rejected
on trn1, M39). Trn1 runs fp8 at the bf16 rate, so the gain is bytes only.

Remaining use of control: per-column scales chosen so that no code reaches
0x78, and saturation handled at emit time with an assert
(`block_stream.assemble`). No further speed here.

### 4.2 Sub-8-bit weights: capacity, not speed

Verdict from measurements (docs/weight-dequant-investigation.md,
docs/bitpacking-formats.md): at 220 GB/s NVFP4 needs 440 G values/s; DVE
bitvec gives 57 (3 passes), ACT 121, GpSimd 4-5. WEIGHT_MASK/WEIGHT_SHIFT hang
(docs/weight-mask-shift-probe.md), TENSOR_DEQUANTIZE returns 1004, and the MX
structs (LDWEIGHTS_MX, MATMUL_MX, QUANTIZE_MX) exist only in the v4 field maps,
not v2. So E2M1 / NVFP4 / MXFP4 cannot beat fp8 on trn1.

What direct control adds is one new option the earlier verdict did not cost:
**decode on several engines at once into fp8 codes**, not into f32. A byte
holding two E2M1 nibbles goes through two ACT passes with two 256-entry tables
(high nibble -> fp8 code, low nibble -> fp8 code) at ~121 G elements/s per
pass, with DVE shift/mask (57-171 G/s) and the Pool engine taking a share in
parallel; the PE then consumes fp8 as today. Estimate: 100-200 G values/s
total, i.e. somewhat below the 236 G values/s we get from fp8 directly. So it
is slower per token, but it halves resident weight bytes: the 397B needs
12.0 GiB of 16 per core in fp8 (neuron-qwen397.md 3), which is what limits its
context to 64k and made the 54-NEFF set fail to load.

- Unproven: integer-indexed ACT tables (tables are piecewise cubics routed by
  input exponent, `tools/rope_feasibility.md`; u8 -> f32 cast then a 256
  segment table should work), ACT writing fp8 directly (the ACT cast to fp8 is
  proven, M63), block scales (NVFP4's per-16 E4M3 scale needs a re-quantise,
  which is not exact).
- Effort 8-12 days. Do it only if HBM capacity, not speed, is the problem.
- First experiment (P7): 256-entry identity-style table, u8 in, fp8 out,
  bit-exact against a host table; then measure the two-pass rate at 4 MB.

### 4.3 KV cache in fp8, pre-quantised

The engine's KV is fp8 (91.1 MB per layer per rank, M45); ours is f32. Bytes
per layer at context S are NKV x S x 128 x 2 x element size: at 16k context
131 MB in f32 vs 33 MB in fp8, against 556 MB of weights, i.e. 24 % vs 6 %
extra read per layer. With the uniform-dtype law (both PE operands fp8, M36,
M62) the query is quantised on device, which the block already does for
activations. Gain: ~18 % of layer time at 16k context (estimate), none at
128. Effort 3-4 days on top of 3.4. First experiment (P8): scores with an fp8
K tile and an fp8 q, compared with the f32 path for logit top-10 agreement.

### 4.4 Activation quantisation fused into the norm

Today: DVE abs/max, PE transpose for the cross-partition max, ones-matmul
broadcast, ACT scale, then a second ACT pass for the cast, because scale
pointer + fp8 output in one ACT op writes zeros (M63). ACTIVATE_QUANTIZE (34,
struct S3D3_AQ with `dequant_scale_value`) may do it in one pass; never
probed. Worth tens of microseconds per layer at most. Probe only if a profile
shows the quant chain on the critical path.

## 5. Tables, epilogues, sampling, token loop

### 5.1 Custom ACT tables

The table format is known: records of 8 f32 (y0, d0, c2, c3, x0) forming a
piecewise cubic, plus a control table, selected by func_id from
`profile_meta_data` (M60, `tools/rope_feasibility.md` 3a). We already ship
three compiler sets (exp_and_others, sigmoid_and_others, silu_and_others).
The compiler fixes which set a graph gets.

- Useful now: silu as one ACT pass (func 36) instead of tanh + two DVE ops;
  exact-erf gelu; a table for `exp(x - c)` with the range we need so softmax
  can drop the max subtraction safely (the block's softmax requires
  |scores| < ~80 today).
- Speed: negligible on a DMA-bound layer (ACT runs ~121 G elements/s, M35).
  The value is fewer DVE ops, and DVE is fully serialized by the RAW rule
  (section 9.3), so each removed DVE op shortens a serial chain.
- Not possible: periodic functions. There is no range reduction, so sin/cos
  for RoPE cannot be a table over position (`tools/rope_feasibility.md`).
  RoPE stays as host rows or, better, a precomputed [positions, 2D] table in
  HBM read by index (3.3), which is what the token loop needs.
- Unproven: any table we authored ourselves. Truncated tables give all-NaN
  (M8), so the control table must be right.
- First experiment (P9): author a table for `x -> 2x + 1` and one for tanh
  from scratch, load by a new func_id, compare with the shipped tanh.
  Effort 2-3 days.

### 5.2 Fused epilogues

Already used: residual folded into the projection accumulate, rms gain folded
into weights or applied on device, q pre-scaled by 1/sqrt(D), the new v row's
term added through an ACT per-partition scale pointer (`block_synth.py`).
Next candidates, each a few microseconds: final norm + head scale in the head
graph, logit bias / temperature as the ACT immediate, repetition penalty as a
gathered bias row.

### 5.3 On-device token loop

- **What.** token id -> embedding gather -> 40 layers -> final norm -> fp8
  head -> argmax (or top-k) -> next token id fed back to the embedding gather,
  without returning to the host; the host reads ids in blocks.
- **Why neuronx-cc cannot.** `torch.max` lowered to a serial scalar-engine
  argmax that made the head 3.4 -> ~11 ms and the token 8 ms slower
  (neuron-head-argmax.md, M53); the whole-token fused graph was never built
  and the fp8-KV form cannot exceed ~31 layers (neuron-fused.md); position,
  page tables and RoPE rows are host inputs.
- **Gain.** The engine's token is ~48-52 ms layers, ~3.4 ms head, ~4 ms
  host/launch (neuron-token-loop.md). An fp8 head is 1.815 ms (M55), the jax
  one-call embed+head+argmax is 2.39 ms (M48). Estimate: -3 to -5 ms/token
  (5-8 %), plus immunity to host jitter (`OMP_WAIT_POLICY`, `cpu_dma_latency`
  each cost 2-4x when wrong, neuron-reap-launches.md, neuron-qwen397.md 8.2).
- **Pieces.** Embedding gather: proven. fp8 head: same projection code as the
  MLP. Argmax: DVE reduce-max is proven; the index needs either an
  equality-compare + IOTA (126) + reduce, or MAX8 / FIND_INDEX8 (108 / 110),
  or TOP_K (89), all unprobed. Feed-back: device-produced index into the
  gather DMA (P6). Loop: 2.2, or unrolled for a few tokens.
- **Sampling.** Greedy and top-k candidates on device are enough: return k
  (value, index) pairs and let the host sample, since reading back logits is
  0.2 ms and host sampling ~0.5 ms (M53). RAND / RNG opcodes exist (77, 118,
  226) but are unprobed and would make results depend on device state.
- **Risk.** Medium for head + argmax in one graph, high for the full loop.
- **Effort.** 6-10 days for embed + head + argmax as part of the layer graph;
  the loop depends on 2.2.
- **First experiment (P10).** [1, 131072] logits row (as [1024, 128]) ->
  argmax index on device by reduce-max + compare + iota, checked against
  numpy for ties; time it against the 0.7 ms of host work it removes.

### 5.4 Speculative-decode verify rows

Verify k drafted tokens in one weight pass. The engine already gets 17.2 ->
22.5-25 tok/s this way (M51, neuron-small-wins.md) with a dedicated 8-row
kernel whose premium is 7.8-15.2 ms per step (neuron-verify-kernel.md). What
direct emission changes:

- exact row counts instead of buckets (R=3 pads to 4, 5-7 to 8), emitted in
  seconds, so the verify width follows the drafter's confidence;
- rows that are bit-identical to the single-row graph (9.1), so acceptance is
  not lost to rounding ("different Q compiles round differently: 0/13
  identical unpinned", neuron-reap-mtp.md);
- no second resident NEFF family (the full Q=2..4 verify set did not load for
  lack of HBM, neuron-reap-mtp.md).

Our block is M=2 with one real row today, so this is emitter work first:
generalise M (3-5 days), then measure the per-row premium against the
engine's 68 us/row/layer (M39). Probe (P11): M = 2, 4, 8 real rows on the
H1024 block, time per added row.

## 6. Sparse attention, MoE, recurrences

### 6.1 MoE: route on device, read only what was routed

- **What the compiler path does.** Router matmul, softmax, top-k and
  `index_select` of expert slices into a static slot count min(k.T, E); every
  rank runs the same NEFF (neuron-qwen35-moe.md 2-3). Consequences, all
  measured: 10.R slots provisioned though 8 rows use only ~65-70 distinct
  experts; slot cliffs 0.325 ms at 40 slots, 0.46 at 60-80, 0.72-0.79 at
  100-120, 2.8-2.9 at 140-160 where the gather turns into a static scan
  reading 570 MB per block (neuron-qwen397-batch.md 2, 5, 7); gathered stream
  at 166 GB/s instead of 250+; `torch.topk` returns garbage at 4/8 rows and
  the workaround costs 0.13 ms/block; expert parallelism rejected because a
  static graph must provision all 10 experts on every core (1.502 vs 0.333 ms
  per launch, neuron-qwen397.md 8.7).
- **What we can do.**
  1. Top-k on the router scores with our own DVE chain (k rounds of
     reduce-max + mask, k = 8-10), or TOP_K (89) if it turns out to exist.
  2. Dedupe: the union of selected experts across rows is one index list;
     stream each distinct expert once and apply it to the rows that chose it
     (rows as the PE moving operand, per-row gate as an ACT scale pointer).
  3. Stream the selected expert slices with index-driven DMA into the same
     ring the dense layers use, in PE consumption order, at ring rate rather
     than the 166 GB/s software-dynamic path.
  4. True EP on 32 cores: an expert lives on one core, the core whose
     expert was not selected skips the stream (predicated by a semaphore or a
     zero-length descriptor), and the all-reduce carries the partial sums.
- **Gain.** Batch decode on the 397B is floored at 33-38 ms per 8-row step and
  187 tok/s at 8 streams ("300 not reachable", neuron-qwen397-batch.md 5, 9,
  10). Removing 10.R provisioning and the cliffs is worth an estimated 1.3-2x
  on batch throughput; at R=1 the MoE stage is launch-bound and the gain comes
  from 2.1 instead.
- **Proven / unproven.** Only the row-gather primitive (M <= 128 rows, host
  indices, ~5 us per row under the compiler). Expert slices are MBs, not rows;
  data-dependent descriptor counts are new; predicated skips are new
  (COPY_PREDICATED 114 and TENSOR_SCALAR_SELECT 152 are named in the ISA,
  unprobed by us).
- **Risk.** High; it is the least proven item with the largest payoff for the
  one workload that has to stay on trn1 (the 397B).
- **Effort.** 8-12 days for a single-core routed MoE block; EP after 7.x.
- **First experiment (P12).** 16 experts of [512, 1024] fp8 in one HBM
  tensor, an index list of 4 from a host input, gather the 4 slices into the
  ring and run gate/up/down for one row; compare with the dense reference and
  measure GB/s of the gathered stream. Then repeat with the index list
  produced by an on-device top-k (P6).

### 6.2 Sparse / block-selected attention and KV page gather

Nothing has been measured for sparse attention on Neuron (no doc covers QSA
or sparse MLA; MATMUL_SPARSE op7 is in the decode table but unprobed,
docs/weight-mask-shift-probe.md 4.5). The mechanism we would use is the same
as 6.1: an indexer scores blocks (a small matmul + top-k), and the selected
KV pages are gathered by index, so attention cost follows the selected count
instead of the context. The engine's paged KV already gathers pages at ~0.16
us per page (M45) through an NKI kernel with a host page table; ours would
take the page list from the device. Gain is model-dependent; for a dense
model the comparable number is the long-context growth quoted in 3.4. Park
until a model that needs it is on the roadmap; P6 and P12 cover the
primitive.

### 6.3 Gated DeltaNet and other recurrences

- **Compiler path.** The state update uses a runtime-indexed DMA on
  `kstate[slot]` that reads stale SBUF bytes from the previous NEFF; the only
  fixes are strict ordering (1.9x slower) or a bound slot, and the bound
  8-row NEFF is 2x slower (neuron-reap-nonfinite.md, neuron-reap-perf.md).
  Prefill unrolls the token loop: 8.0 ms per Q=256 layer against a ~0.25 ms
  roof, 1.11 ms after chunking + bound slot (neuron-qwen35-moe.md 13.2-13.3).
- **Direct.** The race is exactly the class of hazard we now handle with
  explicit semaphore waits (section 9.3): the state read waits on the state
  write's completion, per slot, with no global ordering. The state (one
  matrix per value head) can stay in SBUF across the rows of a step and, by
  2.4, across launches, with one DMA write-back per step for persistence.
  For prefill the recurrence over a chunk is a chain of PE rank-1 updates
  that we can schedule back to back; TENSOR_CUMULATIVE_ARITH (78) and
  TENSOR_TENSOR_SCAN_ARITH (229) are named in the ISA and unprobed.
- **Gain.** Removes the 2x penalty on multi-row gdn layers (45 of the 397B's
  60 layers) and the non-finite starts (7 of 8 with `gdn_1_1_32`). Prefill:
  up to 4x on gdn layers if the chain reaches the roof (estimate).
- **Effort.** 6-10 days for a decode gdn block. First experiment (P13): one
  gdn head, state in SBUF, 8 rows updating 8 different slots in one graph,
  20,000 iterations compared bitwise with the host (the compiler form showed
  7-8 differing iterations in 20,000).

### 6.4 Hyper-connection mixes

Inkling carries a [T, 7, 2304] residual with per-visit control
(neuron-inkling.md 2). A mix of n streams with a small matrix is one PE
matmul with the mix matrix as the stationary operand, or n-1 DVE
scale-and-add ops folded into the residual accumulate we already do in
`proj_res_synth.py`. No new capability needed; cost is a few microseconds per
visit once it shares the layer's graph.

## 7. Multi-core

### 7.1 Tensor parallel with the exchange in the graph

- **Today.** `real_tp.py` (work in progress on `neff-direct`): attention half
  and MLP half per core, two host all-reduces per layer (`hlin`), i.e. 4
  launches + 2 host exchanges per layer, and the two halves alternate on each
  core, which is the expensive kind of launch (100-130 us, design 10).
  Estimate for that form: 40 x (2 x ~0.6 ms compute + ~0.25-0.33 ms of
  launches and host exchange) = 56-62 ms/token, about engine parity.
- **Target.** One launch per layer (or per N layers) per core with the
  all-reduce issued from inside the stream. The runtime's collective costs
  2.5-3.1 us for 8K-32K bf16 on 2 ranks (nccom-test, M55; 4.9-6.2 us device
  and 10-14 us effective in the Ornith profile; the Devstral stage profile
  reports 44 us in-graph, 3.5 ms/token, neuron-nki-fusion.md 1b), 10.2 us on
  32 cores (neuron-qwen397.md 5). Estimate: 40 x ~1.18 ms (278 MB at our 236
  GB/s) + 80 all-reduces (0.2-3.5 ms) + head = 48-52 ms/token vs the engine's
  58.2-58.7, and vs our 94.6 today.
- **What it needs.** PSEUDO_TRIGGER_COLLECTIVE / COLLECTIVE2 / ALL_REDUCE
  instructions (field maps extracted, M27), the `cc_streams` section of
  def.json (we always write `num_streams: 0`), `nrt_load_collectives` with
  `NEURON_RT_ROOT_COMM_ID` and both cores visible (M39). The compiler's
  `dec1_128` NEFF is a working oracle for all of it.
- **Why neuronx-cc cannot do better than it does.** It has collectives, but
  not inside NKI kernels ("no collectives in NKI kernels", so the all-reduce
  splits the attention chain, neuron-attention-fusion.md), and its explicit
  async API is not usable with collectives (`nrta_cc_*` "work-in-progress",
  neuron-token-loop.md).
- **Risk.** Medium: the format is copyable from an oracle, but a wrong
  collective hangs both cores and needs an instance stop/start (M49).
- **Effort.** 4-8 days.
- **First experiment (P14).** Two-rank graph that all-reduces a 20 KB f32 row
  and nothing else, built from our container with the `cc_streams` block
  copied from `dec1_128`; check the sum, time 1 and 8 all-reduces per launch.

### 7.2 Other ways to move 20 KB between two cores

| path | status | cost |
|---|---|---|
| `nrt_tensor_copy` across cores | fails, status 2 (M63) | - |
| host read + write (`hcopy`) | works | 19 us per 20 KB row |
| host tensor bound as core 0's output and core 1's input | untested | removes two calls, still PCIe |
| one device tensor bound into NEFFs on both cores of a chip | untested | would be zero-copy if the runtime allows it; both cores sit on the same 32 GiB of HBM |
| runtime collectives | works under the compiler | 2.5-44 us (see 7.1) |
| our own exchange: shared HBM word + SP spin on a flag, or PSEUDO_CORE_BARRIER / PSEUDO_SYNC_BARRIER | structs named only | unknown |
| SB2SB_COLLECTIVE (191), DMA_REMOTE_COPY_* (249/250), PSEUDO_SEND_RECV (203) | names / structs only | unknown |

First experiment (P15), ten minutes: allocate a tensor on core 0, bind it as
an input of a NEFF loaded on core 1, execute. If it works, a TP exchange is
two DMA writes and two reads with the host only sequencing launches.

Semaphores are per core as far as we know; nothing in the repo shows a
semaphore visible from two cores, so cross-core synchronisation without the
runtime's collectives is unproven end to end.

### 7.3 Pipelining across layers

Layers 0-19 on core 0 and 20-39 on core 1 is what we run now (94.6 ms/token).
It gives no latency gain at batch 1 but it does give throughput: two streams
in flight keep both cores busy, for ~21 tok/s aggregate at 94.6 ms each
(estimate), with no exchange at all and one 19 us hand-off. TP gives the same
aggregate with half the latency, so TP wins for interactive use; the pipeline
is the simpler fallback and the natural layout when a model does not fit TP
(it needs only its own layers' weights per core).

### 7.4 32 cores (trn1.32xlarge) and 24 cores (inf2.48xlarge)

- The 397B runs TP=32 / ETP=32 today: 15.6 ms/token short context, 25.7 /
  30.1 / 36.0 ms at 8k / 32k / 64k, 218 tok/s at 16 streams, 12.0 of 16 GiB
  per core used by weights (neuron-qwen397.md, neuron-qwen397-batch.md).
- A launch containing a collective costs ~0.2 ms once and 15-30 us per extra
  all-reduce; a launch without one 0.086 ms; alternating NEFFs +0.2-0.3 ms
  (neuron-qwen397.md 8.2, 8.6). With 120 all-reduces per token, the levers
  are fewer launches (2.1), fewer exchanges, and smaller exchanges.
- Things we can choose that a static SPMD graph cannot: asymmetric ranks
  (only the cores that own a selected expert work, 6.1), exchanges only where
  the math needs them, and per-core NEFFs that differ.
- inf2.48xlarge (12 chips, 24 cores): same NeuronCore-v2; no plan or
  measurement in the repo, and collectives across inf2 chips are untested.
  Treat as a later port of whatever works on 32 cores.

## 8. Compile and deploy

### 8.1 No compile, small NEFFs

Compiler path: 9-31 s for a typical bucket, 130-300 s for 20-layer segments at
~15 GB RAM, 41 min for a Q=512 gdn bucket, ~2 h for a full WT set, seg40 OOM
(neuron-reap-launches.md, neuron-qwen35-moe.md 14); 96 bucket directories of
220 MB; NEFF bytes not reproducible between builds; results change with the
compiler version (2.26 vs 2.28 table sets, M30). Ours: a Python emit per
shape, byte-reproducible, no version drift, and the C++ assembler exists for
the simple families (`tools/neuron_asm/`). The emit time of the Devstral
layer has not been recorded; measure it (expected seconds).

HBM matters more than disk: scratch is the maximum over loaded NEFFs and each
NEFF adds code and DMA rings (Inkling's rings went 1320 -> 114 MiB,
neuron-inkling.md 13.1); the 397B's 54-NEFF set and Ornith's Q=2..4 verify set
failed to load for lack of HBM. One NEFF serving every case returns that
memory to KV, i.e. to context length.

### 8.2 One NEFF for every position and length

- **Position.** `Cfg.POS` is baked into the program today (the new token's
  k column is inserted at slot POS by a 1-element ACT copy). Keys are stored
  after RoPE, so attention does not depend on which slot holds which token.
  Insert the new token at a fixed slot (the last one), mask empty slots (the
  mask is already an input), and let the cache writer choose the destination
  offset per token (`nrt_tensor_copy` into a slice, 5 us, design 11). One
  NEFF then serves every position below the capacity S. No patching needed.
- **Context capacity.** S in steps of 128 is a loop count over cache tiles.
  Either one NEFF per capacity step emitted on demand, or (with 2.2) a
  register loop bound.
- **Prefill length and batch rows.** Exact Q and R instead of bucket ladders
  (R=3 -> 4, 5-7 -> 8; P < 128 uses a different attention lowering, M52). Pad rows cost PE time in prefill and their values
  are not even reproducible (neuron-qwen35-moe.md 13.5).
- **Gain.** Deploy simplicity, plus the padding waste in prefill (up to 2x at
  the worst bucket edge, ~25 % on average for a power-of-two ladder:
  estimate).
- **First experiment (P16).** Same NEFF, cache rows permuted and the new
  token in the fixed last slot, at 3 different true positions; outputs must
  match the position-specialised graphs bit for bit.

### 8.3 Runtime patching of immediates

The pattern already exists as byte patches at emit time (eps as an f32
immediate, scale as an inline f32, n as u16 fields, M17, M29). To patch a
loaded model we would need either a re-load (0.05 s for a generic NEFF, M50)
or values delivered as data: a 1-element input tensor used through ACT
bias/scale pointers (proven pointer modes, M62), LOAD_POOL_ARGUMENT (122,
used by the rms oracle), or address registers written from a loaded tensor
(TENSOR_LOAD into a register, unproven). Preference: make everything that
changes per token data (position, lengths, masks, slot indices), and emit a
new NEFF only when a tile count changes.

### 8.4 trn1 vs inf2 vs trn2

- **inf2.** Same NeuronCore-v2 ("sunda") and NEFF v2. Our emitters have
  already run on an inf2 box: the softmax and dequant device results in M56
  and M57 are from i-0d217868b7e820b00, which docs/opcode-enum.md calls the
  inf2 box (docs/neuron-hbm-bandwidth.md was measured on an inf2.xlarge). The
  fused block and
  the ring have not been run there. Expect it to carry over; collectives
  across inf2 chips are the unknown.
- **trn2.** Different core generation: the runtime carries three ext-ISA core
  types (13, 21, 29, guessed as sunda / cayman / mariana, AGENTS.md "What is
  solved") and the field maps have v3 and v4 struct families with different
  layouts (DMA_GATHER_XPOSE and TENSOR_DEQUANT are v3, the MX weight/matmul/
  quantise structs v4). The emitter writes v2 structs and `target: "sunda"`.
  Porting means regenerating `isa_structs.hpp` for v3, new oracles, new SBUF /
  PSUM geometry, and re-deriving every device rule in section 9.3. It is a
  new backend sharing the planner, not a flag. The gdn race was not seen on
  trn2 and hardware descriptor generation (`hwdge`) is trn2-only
  (neuron-reap-nonfinite.md, neuron-reviewer-experiments.md), so some of our
  workarounds would be unnecessary there. No trn2 measurement exists in the
  repo.

## 9. Correctness and robustness

### 9.1 Deterministic, batch-invariant numerics

We fix the accumulation order (k-tile order of every PE chain, the reduce
order, the table) in the emitter, so a row's result does not depend on the
batch size, the bucket or the compiler build. The compiler path cannot
promise that: different Q compiles round differently (0/13 identical unpinned,
13/13 pinned, neuron-reap-mtp.md), prefix-cache exactness needs chunk-grid
alignment because prefill arithmetic depends on the partition
(neuron-reap-prefix-cache.md), padding rows are not reproducible. Consequence:
exact speculative verify, exact prefix caches at any split, and tests that
compare bytes.

Not yet shown: that our own graphs are bitwise equal across M and across the
two orientations (`rows` changes the accumulation grouping). First experiment
(P17): same row at M = 2, 4, 8 and in different row slots, compare output
bytes; then force one orientation per projection across all shapes if they
differ. Effort 2-3 days.

### 9.2 Profiling hooks

- `neuron-profile` works on our NEFFs and its summary JSON gives DMA / PE /
  ACT active time (M62); the instruction trace timings are reconstructed, not
  measured, so do not gap-account from them (M55).
- Hooks we can embed: a 1-element DMA to a debug output at stage boundaries
  (a progress beacon that tells which stage a hang reached), spare semaphores
  incremented at stage ends, NOTIFY (166) / custom notify into the 10
  notification queues (builders decoded in docs/neff-isa-sp.md, unexecuted),
  and the `debug_cmd` / `debug_hint` header bytes.
- A static checker already exists for one rule (`tools/ve_raw_check.py`);
  extend it to the PSUM and ACT rules below so that hazards are caught before
  a device run.

### 9.3 Device rules found so far (all cost a debugging session)

| rule | symptom when broken | source |
|---|---|---|
| DVE has no read-after-write interlock between its own ops; chain through SEM_DVE | wrong values (y = 2x) | M35, M61, M62 |
| ACT has no read-after-write interlock either; use SEM_ACT waits | wrong values | M63 |
| no engine may read a PSUM bank while the PE writes any region of it | status 1004 PSUM_COLLISION, intermittent | M62 |
| issue input DMAs in order of first use; the Pool stream is in-order | whole program serialized (150 -> 121 us when fixed) | M62 |
| semaphore update word is (idx << 8) \| mode; last DVE op must carry an update | silent wrong numerics; status 5 timeout | M34 |
| counters that are u16 fields wrap (P.16 > 65535) | wrong results above n ~ 524k | M33 |
| DIRECT2D descriptor <= 8192 elements; <= 4 MB per pseudo-descriptor | sequencer BAD_OPCODE; hard fault 101 | M63, M38 |
| E4M3 codes >= 0x78 are inf/NaN on the PE; casts saturate to 0x78 | inf/NaN | M63 |
| fp8 matmul: single pass, moving operand fp8; both operands one dtype | zeros / NaN | M36, M62 |
| ACT scale pointer + fp8 output in one op; ACT abs_1p; ACT identity with an immediate bias | zeros; NaN; bias ignored | M62, M63 |
| DVE DIVIDE, RSQRT, MOD, POW are stubs; RSQRT is real on the Pool engine | zeros or copy of the source | M60, M62 |
| SBUF is not cleared between executes or NEFFs | stale reads; per-boot scale drift | M17, neuron-reap-nonfinite.md |
| def.json key and var order is significant; identity npy must be `<f4` / `<V2`; ACT tables must be complete | load fail 2; all-NaN | M36, M8 |
| a faulted program leaves the core unusable for the process | every later request fails 101 | M38 |
| LDWEIGHTS with one row is degenerate | - (worked around with a zero pad row) | block_synth.py |

## 10. Attractive but blocked

| idea | why it is blocked | evidence |
|---|---|---|
| 4-bit weights (NVFP4 / MXFP4 / E2M1, QTIP) decoded at stream rate | decode supply 57-171 G values/s vs 440 needed; no packed PE dtype in the v2 ISA; MX structs are v4 only | docs/weight-dequant-investigation.md 3; tools/neff-isa-fields.json |
| PE-side unpack with WEIGHT_MASK / WEIGHT_SHIFT | hang, absent from the decode table, no struct | docs/weight-mask-shift-probe.md |
| TENSOR_DEQUANTIZE, bare GATHER | 1004 in every placement; zeros | M35 |
| reading weights faster than ~270 GB/s per core | read-only plateau independent of stream count and slice size; 332-355 needs a concurrent write | docs/neuron-hbm-bandwidth.md 2-3, 10 |
| double rate for fp8 on the PE | trn1 runs fp8 at the bf16 rate (128 elements/cycle) | docs/bitpacking-formats.md 1 |
| int8 matmul as a win | cast form is 2.3x slower than bf16; no native path measured | docs/bitpacking-formats.md 2 |
| more than 28 fp8 Devstral layers on one core | 16 GiB HBM per core; allocation fails at layer 30 | design 12.2 |
| device-to-device copy across cores | `nrt_tensor_copy` status 2 | M63 |
| RoPE sin/cos from an ACT table over position | tables have no range reduction; DVE has no divide / mod / floor | tools/rope_feasibility.md 3-4 |
| division or rsqrt on DVE | hardware stubs | M60 |
| mixed-precision matmul (f32 activations x fp8 weights) | NaN / zeros; uniform-dtype law | M36, M62 |
| changing the DMA queue count | exec timeout; semaphore wiring tied to the 16-semaphore dynamic set | M38 |
| GpSimd (Xtensa) cores for bulk decode or gathers | 4-5 G weights/s per core | docs/bitpacking-formats.md 3 |
| explicit async execute with collectives | `nrta_cc_*` marked work in progress | neuron-token-loop.md |
| prefetching a whole layer's weights during idle phases | SBUF is 24 MiB; ~8 MiB free in the engine's layer | neuron-nki-fusion.md 1b |

## 11. Proposed probes (none run; all fit a trn1.2xlarge)

In suggested order. Each is a `nisa_probe.py`-style graph or a small variant
of an existing emitter, run through `neffchain`.

| id | probe | decides | size |
|---|---|---|---|
| P14 | two-rank all-reduce of a 20 KB row from our own container | 7.1 (TP exchange in graph) | 1-2 d |
| P15 | bind a core-0 tensor into a core-1 NEFF | 7.2 zero-copy exchange | 0.5 h |
| P1 | N small blocks in one graph; stream > 65,536 instructions | 2.1 and the limit | 1 d |
| P5 | profile + ring slot / chunk sweep on Devstral L0 | 3.1 | 1 d |
| P16 | fixed-slot insertion, permuted cache, 3 positions | 8.2 | 0.5 d |
| P17 | bitwise equality across M and row slot | 9.1 | 0.5 d |
| P6 | gather with indices produced on device | 3.3, 5.3, 6.1, 6.2 | 1 d |
| P12 | gather 4 of 16 expert slices into the ring, one routed MoE row | 6.1 | 3 d |
| P2 | 4-iteration DVE loop with COMPARE_BRANCH and an address register | 2.2 | 2 d |
| P3 | two layers' weights as offsets of one tensor; auto-advance | 2.3 | 1 d |
| P10 | argmax over 131,072 logits on device | 5.3 | 1 d |
| P8 | fp8 K tile x fp8 q scores vs f32 | 4.3 | 1 d |
| P11 | per-row premium at M = 2, 4, 8 | 5.4 | after M generalisation |
| P13 | gdn state in SBUF, 8 slots, 20,000 iterations bitwise | 6.3 | 3 d |
| P9 | self-authored ACT table | 5.1 | 1 d |
| P4 | SBUF persistence across executes and NEFFs | 2.4 | 0.5 d |
| P7 | 256-entry u8 -> fp8 table, two-pass rate | 4.2 (capacity only) | 2 d |

## 12. Contradictions in the source docs to keep in mind

- The read "wall" is quoted as 210-228, 240, 258, 260-265 and 267-272 GB/s in
  different docs; the last is the newest and was measured on inf2
  (neuron-hbm-bandwidth.md). The "395" figure is read + write of a copy.
- The cost of an in-graph all-reduce on 2 cores ranges from 2.5 us (nccom-test)
  to 44 us (neuron-nki-fusion.md); P14 should settle it for our container.
- docs/neuron-native-research.md and docs/neuron-quant-feasibility.md still
  say native fp8 numerics are open; M62-M63 and design 11-12 supersede them.
- docs/neff-isa.md names opcode 177 BRANCH_PREFETCH_HINT and 204
  PSEUDO_TENSOR_STORE; the libnrt 2.33.10 enum says 177 SET_ORDERING_MODE, 204
  PSEUDO_BRANCH_LABEL, 205 PSEUDO_TENSOR_STORE (docs/opcode-enum.md).
- Engine per-layer figures of 0.95 and 1.133 ms are retracted (M54); the
  device time is 1.2-1.3 ms per TP layer.
