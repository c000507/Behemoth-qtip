# fp8 staging probe — compiler vs synth geometry

Status: PARTIAL. Instruction-level deltas found from compiler dec1_128 stream
(`/tmp/opencode/dec1x/sg00/`, local). DMA staging decode = remaining work.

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
(dual-ring PSUM mechanism). fp8 does not use rings → different staging path.

Pool0 DMA desc end marker: fp32 descs `0a0a`, fp8 descs `0e0e` (last 2 bytes).
Likely dtype/transfer-type tag — needs field-level decode to confirm.

## What synth must change
1. `_lw`/`_mm`: companion o[0] = in_dtype (10→14), o[1] = b1 (ring→0 for fp8).
2. DMA descriptor: stage weights as 1B/elem (not 4B). Desc spacing + step/num
   for 8-bit packing (4-per-32b-reg, cf. 2-per-32b-reg for 16-bit).
3. b1=0 implication: fp8 likely uses single-stream (not dual-ring) weight
   staging. Ring count / PSUM drain may differ.

## Remaining work (blocked items)
- [ ] Decode Pool0 op212 DMA desc field layout (DIRECT2D, 183-field struct) for
      fp8 vs fp32: src/dst addr, step, num, spacing.
- [ ] Correlate DMA dst addr ↔ LW src addr (fp8 LW src = 0x18xxx W-region).
- [ ] Determine 8-bit weight packing (4-per-32b-reg?) + desc spacing.
- [ ] Generate compiler fp8 oracle for known shape (M=64 K=384 N=128) on trn1
      via HLO-retarget path (tools_patch_fp8_hlo.py) → byte-diff vs synth.
- [ ] Device-verify fp8 synth (maxdiff < 1e-4).

## Why blocked
- Agent returned empty 4× on this task (flaky, not technical dead-end).
- dec1x is a complex real layer (M=1 decode); structure differs from our
  M=32-64 mm oracles → can't directly copy, need field-level decode.
- inf2 stopped (per user); trn1 running but fp8 oracle gen needs full neuron/
  tree synced to box (box has cpp+runtime only at /home/ubuntu/work/b18/repo).