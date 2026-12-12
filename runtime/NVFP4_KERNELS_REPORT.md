# NVFP4 kernels for the Qwen4-35B-A3B routed experts

Hardware: .229, 2 x R9700 (gfx1201, hipconfig 7.16.26385), TP2. Branch `nvfp4-q4` off `main` d861d13.
Build: `cmake -S runtime -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBEHEMOTH_ROCM=ON
-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm`
(scratch `/mnt/nvme/behemoth_nvfp4`). All GPU runs under `flock /mnt/nvme/glmq/gpu.lock`, `NMOE_NO_GRAPH=1`.
The box was shared (load average 35-45 from a quantisation job) during every measurement.

## Audit

Question: does the runtime have NVFP4 kernels, and do they cover Qwen 4?

| where | state before this branch |
|---|---|
| `runtime/src/qwen_batch.hip` (dense linears) | **present**: `q_w4_repack` (tile16 layout), `q_w4a8_small` / `q_w4a8_big` (v2: e4m3-prescaled weights), `q_w4a8_small_exact` / `q_w4a8_big_exact`, bf16 and gate-up epilogues. E2M1 widened to e4m3 with `v_perm_b32`, fp8 WMMA, fp32 accumulate |
| `runtime/src/qwen_model.cpp` | **present**: `load_fp4` / `fuse_fp4`, mixed fp8/fp4 linears, `QWEN_NVFP4_SIDE` sweep mode, selftest. Used by the Qwen3.8-27B dense layers |
| `runtime/src/qtip.cpp` | **present**: `load_nvfp4_linear` (adaptive QTIP/NVFP4 checkpoints) |
| `src/nvfp4.{hpp,cpp}`, `src/nvfp4_gpu.hip`, `tests/test_nvfp4.cpp` | **present**: host codec + quantiser-side GEMV |
| `runtime/tools/qwen_nvfp4_{quant,gptq,plan}.py`, `qwen_nvfp4_sweep.cpp` | **present** |
| `runtime/src/qwen4_moe.hip`, `qwen4_gemm.hip`, `qwen4_hc.hip`, `qwen4_ple.hip`, `qwen4_sparse.hip`, `qwen4_stage.inc`, `runtime/qwen4/qwen4_pack.cpp` | **missing**: no `fp4` / `e2m1` / `nvfp4` anywhere. `Q4Experts`, `q4_gateup_*`, `q4_down_*` and `pack_experts` were FP8 only (e4m3 + 128x128 f32 block scales) |

Branches: `qwen27-nvfp4` (dab6506) and `qwen27-nvfp4-kernels` (e9a55be) have **0 commits not in `main`**: both are merged, nothing
to cherry-pick. `glm-fp4` is the unrelated Neuron line. The served tree `/mnt/nvme/q4/src_tree` is byte-identical to branch
`qwen4-moe` (ee11369) for the files compared and has the same gap. (`behemoth-qtip-qwen35`, branch `qwen35`, is a stale tree
without any of this.)

So: dense NVFP4 kernels existed and are reused untouched; what Qwen 4 needed was the grouped routed-expert GEMMs, the expert
packer and the loader hook. That is what this branch adds.

## Format

Verified against `nmoe-tp/tools/nvfp4_ref.py`, `runtime/tools/qwen_nvfp4_quant.py` and the finished checkpoint
`/mnt/nvme/models/Qwen4-35B-A3B-NVFP4` (written by `qwen4_nvfp4_quant.py --families experts --scale-mode mse` while this work ran):

- value = `e2m1(nibble) * e4m3(weight_scale) * global` (global is a multiplier, `amax / (448 * 6)`).
- nibbles: `[m][n/2]` U8, element `2i` in the **low** nibble of byte `i`; levels `{0, .5, 1, 1.5, 2, 3, 4, 6}`, bit 3 = sign.
- block scales: `[m][n/16]` F8_E4M3, one per 16 consecutive columns (K) of a row. No padding (n % 16 == 0).
- one F32 scalar per matrix.

| naming | packed | block scale | global |
|---|---|---|---|
| Behemoth (the Qwen4 and Qwen3.8-27B checkpoints) | `<mod>.weight_packed` U8 | `<mod>.weight_scale` | `<mod>.weight_global_scale` |
| modelopt / nmoe (`nvfp4_ref.py`) | `<mod>.weight` U8 | `<mod>.weight_scale` | `<mod>.weight_scale_2` (`.input_scale` ignored) |

Qwen4 checkpoint: experts `model.language_model.layers.L.mlp.experts.E.{gate,up,down}_proj` of the 40 trunk layers are NVFP4
(gate / up `[512][1024]` + `[512][128]`, down `[2048][256]` + `[2048][32]`); the MTP layer's experts, the shared expert, the
n-gram table and everything else keep their FP8 / bf16 tensors; `quantization_config.quant_method` stays `fp8`.

The two reference dequantisations differ in association only: Behemoth `(level * scale) * global`, `nvfp4_ref.py`
`level * (scale * global)`; at most 1 fp32 ulp apart. `q4n_dequant` implements both and is bit-exact against both.

## Kernels (`runtime/src/qwen4_moe_nvfp4.hip`)

gfx1201 has no FP4 matrix instruction, so the weights are dequantised in registers / LDS and multiplied by
`v_wmma_f32_16x16x16_fp8_fp8`: every e2m1 value is an exact e4m3 value (`v_perm_b32` LUT, two instructions per 8 weights).
Activations stay what the FP8 path uses (per token x 128 columns e4m3, `q_act_quant`): W4A8.

One WMMA covers exactly one 16-column scale window (lane half `hh` holds columns `8hh..8hh+7` of the window for both operands),
so the window scale multiplies the fp32 WMMA result. D lane `(c, hh)` holds rows `8hh..8hh+7` of token `c`; the device scale
layout stores those 8 scales contiguously, so a lane gets them with one 8-byte load.

Device layouts ("q4n", same byte count as the checkpoint; made on the host by `q4::nvfp4_repack_*`):

- nibbles `[rows][K/2]`: row `r`, K block `kb`, lane half `hh`, window `q` -> 4 bytes at `r*(K/2) + kb*64 + hh*32 + q*4`; byte
  `j` = column `kb*128 + 16q + 8hh + j` (low nibble) and column `+4` (high nibble). A lane loads its 32 B per K block with two
  16-byte loads.
- scales `[rows/16][K/128][2][8][8]`: 16-row tile, K block, `hh`, window, row-in-half.
- `sgu [E][2]` (gate, up), `sd [E]` f32 global scales.

| function | shape | what it does |
|---|---|---|
| `q4n_gateup_small` | decode, tiles of 16 / 32 / 64 rows | grid `(Il/16, tiles)`, 8 waves split the 16 K blocks; per window 2 WMMA (gate, up) + fp32 window rescale; epilogue `bf16(silu(bf16 g) * bf16 u)` |
| `q4n_down_small`, `q4n_down_small_fq` | decode | 128 features per block, whole K per wave; `_fq` quantises the tile's bf16 `h` rows in LDS first (as the FP8 kernel) |
| `q4n_gateup_big`, `q4n_down_big` | prefill, 128-row tiles | 128 features x 128 tokens per block through LDS. The staging thread of a (row, window) widens 8 B of nibbles to 16 e4m3 bytes. **exact**: window scales staged as f32, one WMMA per window + rescale. **prescaled** (`QWEN4_NVFP4_PRE=1`): weights staged as `e4m3(code * scale / 8)` (the "v2" rule of `q_w4a8_big`), FP8 main loop |
| `q4n_dequant` | any `[rows % 16][n % 128]` | f32 dequantisation (tests) |

A launch handles NVFP4 routed tiles and the FP8 shared-expert tiles together: a block branches once on its tile's expert. The
FP8 branch is a copy of the `qwen4_moe.hip` arithmetic, so the shared-expert rows are bit-identical to the FP8 kernels.

Selection: `Q4Experts::fmt` (`Q4_FMT_FP8` default, `Q4_FMT_NVFP4`). `q4_gateup_*` / `q4_down_*` dispatch on it, so
`q4_moe_forward`, the fused router, `Q4MoeRaw` and the exchange kernels are unchanged. The FP8 kernels are untouched (one
`if (r.fmt == ...) return q4n_...;` line in each host launcher).

Dense decode GEMV / small-batch GEMM and the dense prefill GEMM with NVFP4 weights already exist (`q_w4a8_*`); they are measured
below and not duplicated.

## Loader (`runtime/qwen4/qwen4_pack.{hpp,cpp}`, `runtime/src/qwen4_stage.inc`)

- `q4::expert_format(ck, layer, mtp)`: looks at expert 0's `gate_proj`; NVFP4 (either naming) / FP8 / throws
  `unsupported routed expert format: ... is <dtype> [shape]` for anything else.
- `q4::pack_experts_nvfp4`: per layer and TP rank, one blob (nibbles, scales, global scales in q4n layouts). Checks dtype and shape
  of every tensor, rejects NaN / negative e4m3 scales and non-finite / non-positive global scales, same TP slicing as FP8 (gate / up
  rows, down columns; 16-column windows and 16-row tiles stay whole because the shard is a multiple of 128).
- `load_q4` picks the format **per layer** (the real checkpoint mixes NVFP4 trunk layers with the FP8 MTP layer) and prints
  `qwen4: routed experts are NVFP4 (first: layer N)`. No flag needed; an FP8 checkpoint takes the old path.
- Memory per layer and rank (TP2): 216 MiB instead of 384 MiB -> 6.6 GiB less per GPU over 40 layers. Model load 34 s vs 40 s.

## Tests

`runtime/tests/qwen4_nvfp4_tests.cpp` (ctest `qwen4_nvfp4`, label gpu), reference dumps from
`runtime/tools/qwen4_nvfp4_ref_dump.py --nvfp4-ref nmoe-tp/tools/nvfp4_ref.py` (imports the reference module and calls its
`dequant` / `rtn`). Final run: **all passed** (46 s, one card).

| test | result |
|---|---|
| GPU dequant vs host decode of the natural layout, both multiplication orders: 512x2048, 2048x512, 16x128, 48x384 (3 K blocks), 752x1152, TP2 row / column shards, K = 384 column slice | bit-exact, 0 mismatches |
| edge values: scale 448 (0x7e), 416, 256, zero scale, min / max subnormal, min normal, all-zero rows (+0 and -0 codes), rows of +-6 with scale 448; every code x every one of the 127 valid scale bytes | bit-exact |
| GPU dequant vs **`nvfp4_ref.py` dequant**: 3 matrices quantised by `nvfp4_ref.rtn` (zero row, zero windows, an outlier that saturates a block scale), 9 real Qwen4 expert matrices (layer 0, experts 0 / 7 / 200), 2 Qwen3.8-27B slices (layer 41 `down_proj` 2048x2048, `gate_proj` 512x5120) | bit-exact, 14 / 14 |
| `pack_experts_nvfp4`, TP1 + TP2 ranks 0 / 1, GPU dequant of the packed blob vs the checkpoint tensors: mini checkpoint in Behemoth naming (4 real experts), mini checkpoint in modelopt naming (`nvfp4_ref.rtn`), **real checkpoint** layers 3 and 17 (256 experts, 44 M values each) | 0 mismatches |
| grouped GEMMs vs a double reference from the same quantised operands: Il 256 / 512 / 384, T = 1, 5, 16, 17, 32, 33, 64 (small, fused and unfused down quantisation), T = 40, 300, 1500 (big exact and prescaled; prescaled reference uses `round_e4m3(code * scale / 8) * 8`), edge-value weights | 60 cases; down: every value within 1% (max err / max ref 1e-10 .. 2e-3), gate-up: every value inside the bf16-rounding range of the reference |
| shared-expert rows of every case vs the FP8 kernels on the same plan | bit-identical |
| `q4_moe_forward` with NVFP4 experts vs the manual pipeline | bit-identical |
| tokens 0..7 for T = 8 / 24 / 48 (16 / 32 / 64-row tiles) | bit-identical |
| `qwen4_kernel_tests` (existing FP8 suite) on this branch | all passed |

Tolerance note: the GEMM tests are not bit-exact against the double reference (fp32 accumulation order, bf16 output rounding);
the dequantisation is. An earlier version of the gate-up check flagged 1-3 values per case; they were test artefacts (fp32
cancellation with the 448-scale edge rows amplified by `silu` of a negative gate), not kernel errors: the check now bounds the
pre-activation error by `|g| / 128 + 4e-6 * sum|terms|`.

End to end (real checkpoints, both cards, TP2, `qwen_eval`, `long0.i32`, 4262 tokens):

| | FP8 | NVFP4 exact | NVFP4 prescaled prefill |
|---|---:|---:|---:|
| prefill ppl (`--chunk 2048 --ppl`) | 3.1971 | 3.2292 (+1.0%) | 3.2523 (+1.7%) |
| decode ppl, top-64 (`--serve-ppl 16 1500 1`) | 4.5318 | 4.7182 (+4.1%) | - |

One text, one run each: enough to show the path is correct (no garbage, loss close to FP8), not a quality evaluation.

## Benchmarks

`qwen4_nvfp4_bench --il 256 --layers 8 --iters 200`, one card, weights cycled over 6 (dense) / 8 (MoE) copies so they are read
from DRAM. GB/s = weight bytes read / time (NVFP4 counts 0.5625 B per weight; card bandwidth ~640 GB/s).

Dense decode GEMV / small-batch GEMM (existing `q_w8a8_small` vs `q_w4a8_small`):

| m x n | rows | FP8 ms | GB/s | NVFP4 v2 ms | GB/s | speed vs FP8 | NVFP4 exact ms | GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048x8192 | 1 | 0.0405 | 414 | 0.0142 | 663 | 2.85x | 0.0208 | 454 |
| 2048x8192 | 16 | 0.0424 | 396 | 0.0148 | 636 | 2.85x | 0.0213 | 443 |
| 2048x8192 | 64 | 0.0709 | 237 | 0.0340 | 277 | 2.08x | 0.0528 | 179 |
| 8192x2048 | 1 | 0.0402 | 417 | 0.0115 | 818 | 3.48x | 0.0166 | 568 |
| 8192x2048 | 64 | 0.0774 | 217 | 0.0280 | 337 | 2.76x | 0.0407 | 232 |
| 768x2048 | 1 | 0.0085 | 184 | 0.0100 | 88 | 0.85x | 0.0103 | 86 |
| 2048x768 | 1 | 0.0077 | 205 | 0.0099 | 89 | 0.77x | 0.0096 | 92 |
| 512x2048 | 1 | 0.0081 | 129 | 0.0094 | 63 | 0.87x | 0.0100 | 59 |
| 2048x512 | 1 | 0.0069 | 151 | 0.0092 | 64 | 0.75x | 0.0095 | 62 |
| 2048x512 | 64 | 0.0093 | 113 | 0.0103 | 57 | 0.90x | 0.0119 | 49 |

Large matrices: NVFP4 is 2.1-3.5x faster than FP8. That is more than the byte ratio (1.78x): the FP8 small kernel reaches only
~415 GB/s at these shapes, which was not investigated. The 818 GB/s figure is above the nominal DRAM rate; probably part of the
6 x 9 MB set stays in cache, so read it as "at the limit", not as a bandwidth measurement. Matrices of 1-1.5 MB (single-expert sized)
are launch-latency-bound at 7-10 us: NVFP4 is 13-25% **slower** there, the dequantisation is extra work with no bytes to save.

Qwen4 MoE layer (256 routed experts, Il 256 = TP2 shard, FP8 shared expert, uniform random routing, whole `q4_moe_forward`):

| T | format | layer ms | tok/s | gate-up ms | down ms | GB/s | speed vs FP8 | distinct experts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | fp8 | 0.0778 | 12847 | 0.0158 | 0.0081 | 592 | 1.00x | 8 |
| 1 | nvfp4 | 0.0681 | 14675 | 0.0131 | 0.0073 | 424 | 1.14x | 8 |
| 8 | fp8 | 0.2198 | 36393 | 0.1160 | 0.0564 | 557 | 1.00x | 60 |
| 8 | nvfp4 | 0.1481 | 54032 | 0.0675 | 0.0344 | 537 | 1.48x | 60 |
| 16 | fp8 | 0.3288 | 48666 | 0.1733 | 0.0867 | 575 | 1.00x | 94 |
| 16 | nvfp4 | 0.2175 | 73578 | 0.1004 | 0.0536 | 550 | 1.51x | 94 |
| 32 | fp8 | 0.4961 | 64506 | 0.2895 | 0.1530 | 594 | 1.00x | 166 |
| 32 | nvfp4 | 0.3270 | 97871 | 0.1749 | 0.0978 | 544 | 1.52x | 166 |
| 64 | fp8 | 0.6700 | 95516 | 0.3842 | 0.1995 | 590 | 1.00x | 218 |
| 64 | nvfp4 | 0.6317 | 101317 | 0.3766 | 0.1895 | 344 | 1.06x | 218 |
| 1024 | fp8 | 1.1308 | 905521 | 0.5123 | 0.4405 | 424 | 1.00x | 256 |
| 1024 | nvfp4 exact | 1.7122 | 598077 | 1.0041 | 0.5383 | 148 | 0.66x | 256 |
| 1024 | nvfp4 prescaled | 0.9835 | 1041197 | 0.4897 | 0.3406 | 275 | 1.15x | 256 |
| 4096 | fp8 | 2.1321 | 1921091 | 0.6356 | 0.9185 | 260 | 1.00x | 256 |
| 4096 | nvfp4 exact | 3.2276 | 1269039 | 1.5727 | 1.0670 | 86 | 0.66x | 256 |
| 4096 | nvfp4 prescaled | 2.1918 | 1868807 | 0.7632 | 0.8427 | 142 | 0.97x | 256 |

(The `layer ms` of the prescaled rows is the same launch sequence issued by hand, without the fused route + plan launch.)

- Decode, 8-32 sequences: the expert GEMMs are bandwidth-bound in both formats (540-590 GB/s) and NVFP4 moves 0.5625 of the
  bytes: the layer is 1.5x faster.
- 64-row tiles: the exact kernel becomes compute-bound (344 GB/s): parity with FP8.
- Prefill, exact: **compute-bound and 0.66x of FP8**. One WMMA per window plus 8 `fmaf` per accumulator per window is twice the
  arithmetic of the FP8 loop. Prescaled prefill is at FP8 parity (0.97-1.15x) and costs +0.7% perplexity on the one text measured.

End to end (TP2, real checkpoints):

| `qwen_eval` | FP8 | NVFP4 | |
|---|---:|---:|---|
| decode B 1, ctx 1024 (tok/s per seq) | 152.2 | 155.7 | +2% |
| decode B 4 (aggregate tok/s) | 431.6 | 473.8 | +10% |
| decode B 16 (aggregate tok/s) | 1017.9 | 1194.0 | +17% |
| prefill 4096 tokens, chunk 2048 (tok/s, runs 2-3) | 8502 / 8455 | 7618 / 7621 (exact, -10%) | 8471 / 8310 prescaled (-1%) |

Decode with the full env stack of `tests/qwen4_bench/run.sh` (`QWEN4_AR_FUSED ... QWEN4_QKVZ_BA`) and `QBENCH_DISTINCT=64`,
40 steps; prefill with the default stack. Single runs on a loaded box.

## Integration notes

- Serving an NVFP4 checkpoint needs nothing but a `qwen_worker` built from this branch and `--model
  /mnt/nvme/models/Qwen4-35B-A3B-NVFP4`; `qwen_eval` runs it end to end (above). **Not done here**: the served `q4_worker` binary
  and `/mnt/nvme/q4/src_tree` were not touched, and no server was started.
- The served tree is `qwen4-moe` (ee11369); this branch is off `main` (d861d13 = `qwen4-moe` + `qwen4-speed`). `qwen4-round2`
  (12 commits ahead of `main`) changes `qwen4_moe.hip` (ROWINV) and `qwen4_prefill.inc`; merging should only touch the five
  launcher lines.
- `QWEN4_NVFP4_PRE=1` selects the prescaled prefill kernels (default exact). Decode is always exact.
- `tools/qwen4_loader_check` / `q4::expected_tensors` still describe the FP8 checkpoint only and will report the NVFP4 expert
  tensors as unclaimed / missing; `load_q4` does not depend on that list for experts.

## What is missing

- `Q4_GU16` (16 K-split waves for single-tile decode gate-up) has no NVFP4 variant: with NVFP4 experts the 8-wave kernel runs.
- Round-2 work on `qwen4-round2` (`QWEN4_ROWINV` 16-wave gate-up for mt 2 / 4, `QWEN4_PF_PIPE`) is not ported.
- Exact prefill is slower than FP8. Options not tried: a 64-row-tile variant of the prescaled kernel for decode B 33-64, bf16
  WMMA with the product `code * scale` formed exactly at staging (fits bf16; needs smaller LDS tiles).
- Quality: only one 4262-token text. The +4% decode-path perplexity (1500 predictions) against +1% on the prefill path has not
  been explained; it may be noise of the short sample. KLD against FP8 over the `qwen4_bench` data set has not been run.
- Non-expert Qwen4 linears (DeltaNet / QSA projections, lm_head, shared expert) have no NVFP4 path in `qwen4_gemm.hip`; the
  checkpoint keeps them bf16, so nothing needs it today.
- No negative loader tests (wrong dtype / shape / NaN scale) in the suite; the checks exist in `pack_experts_nvfp4`.
- CUDA side (`runtime/tools/cuda*.cpp`) untouched.
