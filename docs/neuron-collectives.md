# Runtime collectives in directly emitted NEFFs

How a neuronx-cc NEFF carries an all-reduce, how the runtime loads and runs
it, and what our own container writer has to emit to get the same thing with
no compiler in the path. Everything here was measured on the trn1.2xlarge
(i-0adbefb8af607c610, libnrt 2.33.10, aws-neuronx-collectives 2.33.10, both
NeuronCores of one chip). Probe P14 of `docs/neuron-direct-tricks.md` (branch
neff-tricks).

## 1. The oracle

The dec1_128 layer NEFF named in AGENTS.md is no longer on disk (only
dec8s/dec16/dec32 bucket graphs remain under `~/`, 100 MB+ each), so the oracles
were traced fresh with the compiler on the box (11-31 KB each, kept in
`tools/oracle_cc/`, script `tools/cc_oracle_trace.py`, neuronx-cc
2.26.6360.0 via `torch_neuronx.trace` with `XLA_ALWAYS_ALLREDUCE=1`; without
it torch_xla drops the collective, neuron/PERF_NOTES.md):

| NEFF | graph (x [1, 5120], replica group {0, 1}) |
|---|---|
| ar1_f32 / ar1_bf16 | y = all_reduce(x) |
| ar8_f32 | 8 x (x = all_reduce(x) * 0.5) |
| arc_f32 | y = all_reduce(2x + 1) * 3 |

All four run through `neffchain` (new `ccload` directive) on both cores and
return the f32 sum bit-exactly on both ranks.

## 2. What a collective NEFF contains (diff against a plain NEFF)

Container, `kelf-0.json`, `info.json`, `neff.json`: unchanged
(`num_tpb 1`; nothing in the container marks the NEFF as a collective one).
All differences are in `sg00/def.json` and the Pool stream:

| def.json key | plain NEFF | collective NEFF |
|---|---|---|
| `cc_streams` | `{"num_streams": 0}` | `{"num_streams": 1}` |
| `replica_groups` | absent | `[[[0, 1]]]` (list of group sets; key sits between `pool_instr` and `runtime_event_count`, keys are alphabetical) |
| `var` | input / output / file / SB / dge-table | plus `type: "virtual"` vars: `{"backing_variable_off", "fabric_path": "main", "ops": [], "size", "type": "virtual", "var_id"}` |
| `dma_queue` | qPoolDynamic sems 8..23 (ours) | the compiler moves qPoolDynamic to sems 24..39 (and data queues to 40.., 56..) and uses 8..15 as collective completion semaphores; not required (section 4) |
| `#rank_world_size`, `runtime_semaphore_count` (3), `runtime_event_count` (12) | same | same |

`virtual` vars are not in the DGE table (`DGETable0.list` = inputs and
outputs only) and are not bound by the caller: the runtime allocates one
collective scratch region per model and each virtual var is a window at
`backing_variable_off` (the compiler alternates two windows, 0 and
round_up(size, 4096): 0 / 20480 for 20 KB f32, 0 / 12288 for 10 KB bf16).
The collective reads and writes only virtual vars; inputs and outputs are
copied in and out by ordinary DMAs.

### 2.1 Instructions (all on the Pool queue, `owner: pool`)

ar1_f32 `Pool0.bin` (64-byte slots):

```
000 177 prefetch hint                          (prologue)
040 204 branch label                           (prologue)
080 212 PSEUDO_DMA_DIRECT2D  input0 (DGE 0) -> var3 (virtual, off 0), 20480 B, queue sem 24 (+16)
0c0 217 PSEUDO_TRIGGER_COLLECTIVE2  wait sem24 >= 16, update sem 8 (+1 on completion)
100 218 PSEUDO_EXTENSION            (TRIGGER_COLLECTIVE2_EXT: dst etc.)
140 212 PSEUDO_DMA_DIRECT2D  wait sem8 >= 1; var4 (virtual, off 20480) -> output0 (DGE 1), sem 25
180 164 NOP                  wait sem25 >= 16
```

PSEUDO_TRIGGER_COLLECTIVE2 (opcode 217, 64 B, field map
`common.NEURON_ISA_TPB_PSEUDO_TRIGGER_COLLECTIVE2_STRUCT`):

| bytes | field | ar1 value |
|---|---|---|
| 0-3 | header: opcode 0xd9, word_len 16 | |
| 4-11 | events: wait mode 5 (>=) / wait sem / update mode 0x13 (increment) / update sem / u32 wait value | wait sem24 >= 16, upd sem 8 |
| 12 | op | 4 (add) |
| 13 | dtype | 0x0a f32, 0x06 bf16 |
| 14 | ctype | 1 (all-reduce) |
| 15 | cc_dim | 0 |
| 16-23 | src0 address | (0x10 << 56) \| (var_id << 32) \| byte offset |
| 24-39 | src0 access pattern, u32 x 4 | 1, 1, num_elem (5120), 1 |
| 40-63 | src1 | 0 (unused for all-reduce) |

PSEUDO_EXTENSION (opcode 218) is the
`v2.NEURON_ISA_TPB_PSEUDO_TRIGGER_COLLECTIVE2_EXT_STRUCT`: byte 1
instr_chaining, 2-3 group_id, 4-5 channel_id, 6-7 stream_id, 8-15 dst
address (same encoding), 16-31 dst pattern (1, 1, num_elem, 1), 32+
cc_buf_* / max_block_size / prepare_op_id, all zero in every oracle (one
group, channel 0, stream 0).

The address marker 0x10 is the generic var-relative form: `var 0` is the SB
(`state-buffer`, var_id 0), which is why our existing `sbuf(addr)` =
`0x10 << 56 | addr` works; a virtual var is the same marker with its var id in
bits 32..55. DMA_DIRECT2D accepts the same addresses, so SB <-> virtual DMAs
are plain `glm_synth.dma()` calls.

The compiler issues the collective from the Pool queue and synchronises with
semaphores only: the trigger waits on the producer DMA's queue semaphore, its
completion increments the update semaphore by 1, and every consumer (a DMA, a
DMA trigger 193, a compute op on another engine) waits `>= 1` on it. In ar8
each of the 8 collectives has its own semaphore (8..15) and its own pair of
virtual vars; the `*0.5` between them is done by DMA (`op: "fma"`, `scale` in
`Pool0.json`), not by an engine.

### 2.2 Runtime side

- Load: `nrt_load_collectives(neff, size, start_nc = rank, nc_count = -1,
  g_device_id = rank, g_device_count = 2, &model)` on every rank,
  concurrently (the global communicator forms when all ranks join), with
  `NEURON_RT_ROOT_COMM_ID=127.0.0.1:62128` and `NEURON_RT_VISIBLE_CORES=0-1`
  set before `nrt_init`. Plain `nrt_load` of a collective NEFF fails status 2
  ("Global communicator not created", AGENTS.md). Load 11-26 ms per NEFF per
  rank. Several collective NEFFs per core all load (status 0), but only one per
  process computes reliably (section 4).
- Execute: `nrt_execute` on both ranks concurrently (neffchain `par`
  workers); a rank that executes alone would wait in the collective.
- The aws-ofi-nccl "Failed to initialize rdma protocol / is EFA enabled?"
  warnings on load are harmless on a single chip.
- libnrt symbols: `enc_setup_global_comm`, `enc_parse_replica_groups`,
  `enc_init_replica_groups`, `enc_op_list::validate_and_merge_ccops`,
  `register_hbm_mr`; env knobs include `NEURON_RT_DISABLE_EXECUTION_BARRIER`,
  `NEURON_RT_ENABLE_HW_EXECUTION_BARRIER`, `NEURON_RT_CC_ALG_TYPES`,
  `NEURON_RT_CC_CHUNK_SIZE`, `NEURON_RT_CC_CHANNEL_BUFFER_N`,
  `NEURON_RT_DBG_CC_*`.

## 3. Our emitter

- `tools/qkv_rope_synth.container(..., cc={"vvars": [(name, off, size)],
  "groups": [[0, 1]]}, qsems=(8, 24))`: virtual vars get the var ids right
  after the outputs (identity file and DGE table shift up), `cc_streams` =
  1, `replica_groups` added. Default (cc=None) output is unchanged.
- `tools/cc_synth.py`: `allreduce(src, dst, nelem, upd, wait)` = the
  217 + 218 pair, `vaddr(var_id, off)`, `emit_allreduce` (input -> virtual ->
  N collectives -> output) and `emit_copy` (same graph without a collective,
  the launch baseline); `VARIANTS` lists every probe.
- `tools/block_stream.py build(..., tp_cc=True)`: one whole TP layer per core.
  The o-proj partial Po^T and the down-proj partial dn^T (SB, [128, KT*M]
  f32, 40 KB with the pad row) go SB -> virtual (DMA queue 22), all-reduce
  (completion sems 40, 41), virtual -> SB (queue 23); the residual adds read
  the sums. Virtual var ids start after the 22 inputs and 2 outputs.
- `tools/neurond/neffchain.cpp`: `ccload N` (following steps' NEFFs load with
  `nrt_load_collectives`, all ranks concurrently, env set before nrt_init),
  `env NAME VALUE`.
- `tools/cc_probe.py`: the P14 probes; `tools/real_tp.py WORKDIR 40 --cc`: the
  40-layer Devstral run.

## 4. Rules found on the device

| rule | evidence |
|---|---|
| Our own container, our own semaphore layout works: DMA queues stay on 8..23 / 24..39, collective completion sems 40+ | `ours`, `b8`, `b64`, `tpcc`: exact |
| The compiler's layout (queues 24.., cc sem 8) also works from our writer (Pool stream byte-identical to the oracle) | `replica`: exact |
| Within one NEFF, any number of collectives can be chained: ping-pong over two virtual vars with one counting semaphore (`ours8`, `ours64`), one semaphore per collective (`s8`), or a fresh var pair per collective as the compiler does (`b8`, `b64`, `sb8`) - all exact when the NEFF is the only collective NEFF in the process | isolation runs, one NEFF per process |
| **Only one collective NEFF per core per process is reliable.** With two or more of our collective NEFFs loaded (all loads succeed, status 0), a later one can silently return the earlier one's result (exactly: `ours` after `b8` returns b8's 128 x sum; `b8` after `ours` returns 1 x sum; `replica` after `rp8` or `rb8` wrong; `rb8` after `replica` wrong; `rb8` third after `rp8`, `replica` exact). 8 of 12 mixed loads were wrong, depending on order. It is not the semaphore layout (the compiler's sems 8.. / queues 24.. fail the same way). The three compiler oracles happened to coexist. Most likely the runtime keeps one collective op list or scratch per global communicator and indexes it across models (`enc_op_list::validate_and_merge_ccops`); not pinned down. The TP layer runs one collective NEFF per core, so it is unaffected; a second collective graph type (e.g. a head or prefill graph) needs this solved first, or must be folded into the same NEFF | `cc_probe.py` mixed runs, section 5 |
| A completion semaphore counts: one semaphore for k collectives with waits >= 1, 2, ... k works | `b8`, `b64` |
| The collective's operands must be `virtual` vars; it is fed and drained by ordinary DMAs (SB or HBM) | all |
| f32 sum of 2 ranks is bit-exact (= IEEE a + b), both ranks bit-identical | all, `tpcc` RANKS_IDENTICAL |

Not tried: pointing the collective directly at input/output vars (`direct`
variant exists, not run: the compiler never does it, and a malformed
collective can wedge both cores); bf16 from our writer; more than 2 ranks.

## 5. Measurements

Two ranks, 5120 f32 (20 KB) unless noted, neffchain `par` on both cores,
1000 iterations, one NEFF per plan (no model switch):

| graph | launch pair (avg / min) | note |
|---|---|---|
| no collective (input -> output DMA) | 69.8 / 60.9 us | plain launch baseline |
| 1 all-reduce | 153.5 / 119.0 us | + DMA in / out |
| 1 all-reduce, `NEURON_RT_DISABLE_EXECUTION_BARRIER=1` | 130.6 / 119.7 us | removes jitter, not the floor |
| 1 all-reduce, `NEURON_RT_ENABLE_HW_EXECUTION_BARRIER=1` | 131.3 / 116.1 us | same |
| 8 all-reduces | 183.0 / 149.2 us | |
| 64 all-reduces | 368.0 / 345.2 us | |

- **One all-reduce of 20 KB f32 inside a graph: 3.3 us** ((368.0 - 183.0) /
  56 avg; 3.5 us from the minima), vs 2.5-3.1 us in nccom-test (AGENTS.md
  M55) - our host-memory exchange was 30-47 us.
- **A launch of a collective NEFF costs ~60 us more than a plain launch**
  (119 vs 61 us floor for the same tiny graph). This is fixed per launch, so
  one collective NEFF per layer pays it once; it is the main cost of the
  in-graph all-reduce, not the all-reduce itself.

Devstral (40 real fp8 layers, TP=2, the engine's shards, batch 1, 128-token
context, same prompt and f64 reference as real_tp.py), one graph per core per
layer with both all-reduces inside:

| | per token | tokens/s | per layer |
|---|---|---|---|
| **one graph per core per layer, 2 in-graph all-reduces (`real_tp.py --cc`)** | **51.57 ms** | **19.4** | 1289 us |
| 2 graphs per layer, exchange via host-placement rows (`--combine`, design 12.5) | 60.65 ms | 16.5 | 1516 us |
| serial 2-core pipeline (design 12.3) | 94.6 ms | 10.6 | 2358 us |
| serving engine (neuronx-cc + NKI, TP=2, async) | ~58.7 ms | ~17 | |

20 in-chain iterations, min 51.43 ms; every layer launch pair 1285-1298 us
(avg), 1265-1282 us (min). Accuracy after 40 layers vs the f64 full-model
reference (same prompt as `real_tp.py`): y rel-L2 5.88e-2, logits rel-L2
8.43e-2 (maxabs 0.45), top-1 ==, top-5 5/5, top-10 9/10 (the `--combine` run:
6.2e-2 / 7.7e-2, 4/5, 9/10; fp8 noise). Rank 0 and rank 1 outputs are
bit-identical. L = 1: 1287 us, y rel-L2 1.77e-2, top-10 10/10.

The saving vs `--combine` (227 us/layer, 9.1 ms/token) is larger than the
estimate (2.5-4 ms): the second launch per layer, both PCIe reads of host
rows (~30 us each) and the NEFF alternation between the attention and MLP
graphs all go away, for 2 x ~3.5 us of all-reduce plus 4 small DMAs plus the
~60 us collective launch premium. The per-layer time (1289 us) is now within
a few percent of the MLP-half weight stream (1146-1176 us measured alone)
plus the attention half's device time.

## 6. What next

- Several layers per graph: the collective launch premium (~60 us) and the
  launch itself are paid per graph; the PE stream of one TP layer is ~10k
  instructions, so 4-6 layers fit the 65,536-instruction stream limit
  (2.1 in neuron-direct-tricks.md).
- 40 KB instead of 20 KB per all-reduce: the pad row (M = 2) is all-reduced
  too; a strided DMA of row 0 only, or a row-orientation copy, halves it
  (saves ~1 us per all-reduce, minor).
- More ranks (trn1.32xlarge, inf2.48xlarge): `replica_groups` and
  `g_device_count` are the only rank-count inputs we write; untested.
