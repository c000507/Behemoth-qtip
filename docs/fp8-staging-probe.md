# fp8 staging probe — compiler vs synth geometry

Status: DMA STAGING DECODED (local byte analysis of dec1_128 Pool0.bin, 2026-12-16).
Instruction deltas + op212 field layout + fp8-vs-fp32 geometry diff + packing all
resolved from the compiler stream. Synth spec now concrete (see bottom). Device
oracle for a known fp8 shape still the only remaining validation gate.

## Source
dec1_128 = real serving layer, native fp8×fp8 (works, 210 GB/s effective).
PE0.bin: 11904 units, opcodes {177:1, 204:1, 160:26, 1:5850, 2:6026}.
LW in_dtype hist {10:240, 14:5578, 6:24, 3:8}; MM {10:240, 14:5754, 6:24, 3:8}.
fp8 weights = input tensors: [5120,512], [20480,4096]×3, [5561,2,4,16,128] (float8e4).

## Instruction deltas (fp32 → fp8), companion half @ unit off 32

| field | off | fp32 | fp8 | note |
|---|---|---|---|---|
| in_dtype | 32 | 10 | 14 | FP32 → FP8_EXP4 |
| b1 | 33 | LW{1,2} MM{2,3} | 0 | ring indicator DISABLED for fp8 |
| u6 | 38-39 | 0x8028 | 0x8080 | family-dep, NOT dtype — synth already has U6W=0x8080 (mm_synth.py:208) |

b1=0 for ALL fp8 LW+MM (verified over full stream). fp32 uses b1∈{1,2,3}
(dual-ring PSUM mechanism). fp8 disables the PE-side dual-ring PSUM pipeline
(DMA staging is still ring-buffered — see "b1 = 0 implication" below).

Pool0 DMA desc end marker: fp32 descs `0a0a`, fp8 descs `0e0e` (last 2 bytes).
**CONFIRMED = in_dtype/out_dtype bytes @62/@63** (DTYPE enum: FP32=10=0x0a,
FP8_EXP4=14=0x0e). Not a transfer-type tag — the descriptor literally carries the
element dtype in its last two bytes.

## op212 PSEUDO_DMA_DIRECT2D field layout (64B desc, decoded)

Source: tools/neff-isa-fields.json (v2.NEURON_ISA_TPB_PSEUDO_DMA_DIRECT2D, 183
fields) cross-checked against tools/mm_synth.py `_desc`/`d1_fields` (fp32 oracle
ground truth) and dec1_128 Pool0.bin bytes. Offsets are byte offsets in the 64B
desc. `off=-28`/`-8` entries in the JSON are broken union members; real layout
below.

| off | size | field | role (decoded) |
|---|---|---|---|
| 0 | 1 | header_opcode | 0xd4 = 212 |
| 1 | 1 | header_inst_word_len | 16 |
| 2/3 | 1 | debug_cmd / debug_hint | 0 |
| 4 | 1 | events_wait_mode | 0 (no wait) or 5 (GE) |
| 5 | 1 | events_wait_idx | semaphore idx |
| 6 | 1 | events_update_mode | 0 or 19 |
| 7 | 1 | events_update_idx | semaphore idx |
| 8 | 4 | events_semaphore_value | GE wait value (u32) |
| 12 | 1 | dma_configs | 0 |
| 13 | 1 | semaphore | assigned sem (u16@12 = sem<<8) |
| 14 | 1 | sem_increment | 16 |
| 15 | 1 | dge_op | 0 (plain) / 1 (DGE) |
| 16 | 4 | src_start_addr_addr_var_offset | HBM byte offset (src_off) |
| 20 | 2 | src var_id_lo | DGE-table index |
| 22/23 | 1 | var_id_hi / marker | marker 0x20=HBM var (DGE), 0x10=scratch |
| 24 | 2 | **src row size (bytes)** | = N × elem_size (see diff below) |
| 26 | 2 | (src hi) | |
| 28 | 2 | src step | 1 |
| 32 | 2 | **rows-per-desc / K-class param** | 128 for both fp8+fp32 weight descs |
| 34 | 2 | | 1 |
| 36 | 2 | src elem/row size | mirrors @24 |
| 38/39 | 1 | src/dst bound_reg | |
| 40 | 4 | **dst_start_addr offset** | SB scratch / W-region ring slot addr |
| 44 | 2 | dst var_id_lo | |
| 46/47 | 1 | var_id_hi / marker | 0x10=scratch, 0x20=HBM |
| 48 | 2 | dst row/bound | 0x40000 on weight descs |
| 52 | 2 | dst step | 1 |
| 56 | 2 | mirrors @32 | |
| 60 | 2 | dst elem/row size | mirrors @36 |
| 62 | 1 | **in_dtype** | end-marker low byte |
| 63 | 1 | **out_dtype** | end-marker high byte |

## fp8 vs fp32 weight-desc diff (the staging geometry answer)

Compared fp8 weight descs (dec1_128 src_var 17/18/19) vs fp32 weight desc
(mm_synth D1_FIELDS, e.g. (128,128,128)). Same logical role (stage a w tile).

| field | fp32 (mm oracle) | fp8 (dec1_128) | meaning |
|---|---|---|---|
| @62/63 end marker | 0a0a (FP32) | 0e0e (FP8_EXP4) | dtype tag |
| @24 row size | 512 = 4·N (N=128) | 4096 = 1·N (N=4096) | **N × elem_size** |
| @36 | 512 | 4096 | mirrors @24 |
| @60 | x_size | 4096 | mirrors @36 |
| @32 rows/desc | 128 | 128 | same (K=128 class) |
| @28/@52 step | 1 | 1 | same |
| @48 | 0 | 0x40000 | dst bound |

**The single dtype-dependent geometry field is the row-size (@24/@36/@60) =
N × elem_size.** fp32 = 4N, bf16 = 2N, fp8 = N. Everything else (rows-per-desc,
step=1, sem_increment=16) is dtype-invariant. The DMA moves elem_size bytes per
element; no re-packing in the descriptor.

Caveat: @32 = 128 (rows/desc) holds for dec1_128 and the fp32 K=128 class. For
K>128 the fp32 oracle uses a different K-class layout (mm_synth `d1_fields`:
@32 = AS = K//128, fields rearranged @24↔@28) — dtype-invariant within a class,
but the class itself shifts field roles. dec1_128 fp8 weights are K=20480 and use
the simple 128-rows/desc layout, so the fp8 path is the clean one.

## fp8 weight staging in dec1_128 (correlation)

- fp8 weights = input15/17/19 = [20480,4096] float8e4 = 83,886,080 B each.
- Staged by **src_var 17/18/19** (DGE var_id 16/18/20), **160 descs each**.
- src_off stride = 0x80000 = 512KB, uniform; 160 × 512KB = 83,886,080 B = the
  exact weight. Each desc = one 128-row × 4096-col K-chunk (128·4096·1B = 512KB).
- @24 = 4096 = N·1B (row bytes), @32 = 128 (rows) → chunk = @32·@24 = 512KB. ✓
- dst_off = W-region ring slots (0x18000–0x2ec00), 41 unique slots shared by all
  three weights, reused across the 160 descs. dst_off < 0x80000 (pseudo/slot addr;
  real SB write location is a runtime translation, cf. "dst pseudo addr" notes).
- fp8 LW reads W-region src addrs 0x18000–0x2fxxx (task examples 0x1827f, 0x18a7f,
  0x2d47f all present) = same region the descs stage into. Correlation confirmed.

## Packing geometry

- fp8 = 1 byte/elem on the wire. DMA is a straight byte copy (src_off→dst_off);
  **no DMA-side packing**. The 4-per-32b-reg packing is a PE register-file
  concern: 4 contiguous fp8 bytes = one 32-bit operand, interpreted via
  in_dtype=14 (FP8_EXP4) on the LW/MM.
- Desc "spacing" difference fp8 vs fp32 = purely the row-size field (N vs 4N).
  Chunk = rows(128) × row-bytes. fp8 chunk for N=4096 = 512KB; an fp32 N=4096
  weight would be 4× that per row.
- LW num (@26): fp8 W-region LW num=32, fp32 W-LW num=128/64 — but these come from
  different graphs/tilings, not a clean weight-vs-weight pair; not used as packing
  evidence.

## b1 = 0 implication

b1 (byte 33 of LW/MM) = ring indicator. fp32 uses b1∈{1,2,3} = the dual-ring PSUM
producer-consumer mechanism (qPoolDynamic ring select, op10 byte10). fp8 has b1=0
on ALL LW+MM → **fp8 matmul does not use the dual-ring PSUM pipeline**; it runs a
single accumulation stream. The DMA staging is still ring-buffered (41 slots), but
the PE-side consumption is single-stream. Synth must emit b1=0 and skip the ring
select / PSUM drain wiring for fp8.

## What synth must change (now specified)
1. `_lw`/`_mm`: companion o[0] = in_dtype (10→14), o[1] = b1 (1/2/3 → 0 for fp8).
2. DMA descriptor row-size field (@24/@36/@60) = N × elem_size: fp8 → N (1B/elem),
   fp32 → 4N. rows-per-desc (@32) stays 128; step stays 1; sem_increment stays 16.
3. End marker @62/@63 = in_dtype/out_dtype = 0x0e0e for fp8.
4. b1=0 → single-stream staging: drop dual-ring PSUM / ring-select wiring for fp8;
   DMA ring slots still used for weight staging.
5. Weight staging chunking: 128-row K-chunks, src_off stride = 128·N·elem_size.

## Remaining work (validation only — decode is done)
- [ ] Generate compiler fp8 oracle for known shape (M=64 K=384 N=128) on trn1
      via HLO-retarget path (tools_patch_fp8_hlo.py) → byte-diff vs synth.
- [ ] Device-verify fp8 synth (maxdiff < 1e-4).
- [ ] (optional) pin exact dst pseudo-addr → SB translation for the W-region ring.

## Notes / caveats
- dec1x is a complex real layer (M=1 decode, 40-layer serving graph); its descs
  differ structurally from the M=32-64 mm oracles, so field ROLES were decoded via
  the mm_synth fp32 ground truth + DTYPE enum, then matched to dec1_128 bytes.
- src_var→input-tensor mapping inferred from DGE table + row-size (var 17/18/19 →
  the three [20480,4096] weights); var_id↔input index offset not independently
  confirmed.
- dt=8 (0x0808, INT32) and dt=1 (0x0100, UINT64) descs in dec1_128 = control/index
  tensors (input2/3/4), not weights.