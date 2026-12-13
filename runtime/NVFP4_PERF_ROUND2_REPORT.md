# Qwen4-35B-A3B NVFP4 kernels, round 2: prefill speed, batch invariance, decode

Branch `nvfp4-perf` off `nvfp4-q4` 37d0c21. Box: .229, **card 0 only**, TP1, R9700 (gfx1201). Build: `/mnt/nvme/nvfp4_perf/build_cur`
(cmake Release, `-DCMAKE_HIP_ARCHITECTURES=gfx1201`, same flags as the parity build). Baseline: the same commit 37d0c21 built
the same way in `/mnt/nvme/nvfp4_perf/build_base`. Every GPU run held `/mnt/nvme/glmq/gpu0.lock`, `HIP_VISIBLE_DEVICES=0`,
`NMOE_NO_GRAPH=1`, production env stack of the parity report (`QWEN4_AR_FUSED ... QWEN4_QKVZ_BA`). Card 1 / :8031 not touched.

Commits:

| commit | what |
|---|---|
| 6874f1c | prefill: register-direct NVFP4 expert GEMM (`q4n_mid_kernel`), 16/32/64/128-row prefill tiles, every prefill pass on the prefill arithmetic (`q4_moe_forward` path 3) |
| b1ff029 | decode: 16-wave gate|up for single-tile passes (T <= 8), bit-identical to the 8-wave kernel |
| b30d727 | decode: fused router uses the router-GEMM arithmetic (`QWEN4_ROUTER_INV`, default on) |

## Results (one card, TP1, `qwen_eval` kbench, median of 3 [min-max])

### Prefill (tok/s, warm run of each size, chunk 2048)

| tokens | base exact | **new exact** | change | base prescaled | **new prescaled** | change |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 6104 [6048-6372] | **7373** [7314-7461] | **+20.8 %** | 6092 [6076-6214] | **7579** [7528-7734] | **+24.4 %** |
| 2048 | 6772 [6700-6787] | **8128** [8082-8230] | **+20.0 %** | 8228 [8142-8350] | **8615** [8408-8695] | +4.7 % |
| 8192 | 6348 [6305-6447] | **7506** [7434-7541] | **+18.2 %** | 7587 [7545-7651] | **7845** [7753-7921] | +3.4 % |
| 32768 | 6191 [6146-6304] | **7295** [7163-7303] | **+17.8 %** | 7363 [7349-7441] | **7599** [7531-7674] | +3.2 % |

Single runs at the decision-workload sizes (exact / prescaled): 128 tokens 2736 -> 2992 / 2723 -> 3033; 1300 tokens 6257 -> 8379
(+34 %) / 7996 -> 8155.

- **Exact prefill is now at the speed of the old prescaled prefill** (-0.9 to -1.2 % at 2k-32k, +21 % at 512), i.e. at FP8 parity by the
  parity report's yardstick (prescaled = FP8 speed). It is 4-6 % behind the new prescaled kernel.
- Prescaled did not regress; it gained 3-5 % at >= 2k and 24 % at 512.
- The baseline ran prompts < 1024 tokens through the decode kernels (64-row tiles, compute-bound in exact mode); now every prefill
  pass uses the prefill kernels, which is where the 512 / 1300-token gains come from (the game's uncached prompt processing).

### Decode (aggregate tok/s, no MTP, `QBENCH_DISTINCT=64`, prose context)

| | B1 | B4 | B8 | B16 | B16 ctx 8k |
|---|---:|---:|---:|---:|---:|
| base | 117.1 [115.7-117.7] | 338.8 [338.2-338.9] | 557.2 [556.5-560.4] | 860.3 [858.5-862.4] | 843.9 [827.6-846.1] |
| new | 117.9 [117.4-118.3] | 338.5 [337.5-341.7] | 561.4 [559.3-565.3] | 859.6 [858.9-864.1] | 868.2 [868.1-873.0] |
| change | +0.7 % | 0 | +0.8 % | 0 | +2.9 % |

Decode is unchanged within noise. That is the honest result for goal 1: see "Why decode did not move".

### Batch invariance

| probe | base | new |
|---|---|---|
| `qwen_eval --batch-test 16 long0 --batch-test-gen 48` (packed prefill + batched decode vs alone, exact) | 0/16 identical | **16/16** |
| same, prescaled (`QWEN4_NVFP4_PRE=1`) | - | **16/16** |
| `--packcheck 4 300` (4 identical prompts in one pass vs one prefilled alone): max cand logit diff | 0.3935 | **0** |
| `--rowcheck 16 300` distinct rows, batched decode vs alone | 0 mismatches | 0 mismatches |
| `--mtp-test 16 long0` (MTP k=1, batched vs plain greedy, 64 tokens) | - (11/16 before the router fix) | **16/16** |
| server probe (parity `det` task: 64 GSM8K greedy at concurrency 16 vs 5, MTP k=1, 16 slots), exact | **31/64** (parity report: 33/64) | **62/64** |
| server probe, prescaled (the served config) | **31/64** | **62/64** |

No speed cost: the invariant kernels are the fast ones (prefill) or bit-identical rewrites (decode), so nothing needed an opt-in flag.
`QWEN4_MOE_PATH=0` (old switch at 1024 tokens) and `QWEN4_ROUTER_INV=0` restore the old behaviour.

## What was wrong, and the fixes

### 1. Batch dependence of the NVFP4 model had two causes, neither "tile size in the decode GEMMs"

Bisected with `qwen_eval --rowcheck / --packcheck / --batch-test / --mtp-test` on the base binary:

- **Batched decode was already invariant** (rowcheck B16 distinct rows: 0 mismatches). The decode kernels (16/32/64-row tiles) have one
  arithmetic per token; the parity report's guess (tile size) was not the cause.
- **Cause A, prefill (NVFP4-specific in effect):** `q4_moe_forward` ran passes of < 1024 tokens (`Q4_MOE_BIG_MIN`) through the decode
  kernels (8-wave K split, tree sum) and >= 1024 through the prefill kernels (sequential K blocks). The server packs several prompts into
  one pass, so a prompt's pass size, and with it the arithmetic of every expert GEMM of its prefill, depended on the other requests.
  packcheck: same prompt alone (300 rows, decode kernels) vs packed 4x (1200 rows, prefill kernels) -> logits differ by up to 0.39.
  With prescaled prefill this is worse: the two kernel families even use different weights (exact vs e4m3-prescaled).
  **Fix:** prefill passes call `q4_moe_forward(..., path 3)`: for NVFP4 every prefill pass runs the prefill arithmetic whatever its size
  (FP8: unchanged, path 3 = auto). The prefill kernels' per-token arithmetic does not depend on the tile size or tile contents, so packing
  no longer matters. This needed the prefill kernels to be fast at small passes, which is item 2.
- **Cause B, router (model-independent):** the fused router (`QWEN4_MOE_FUSE`, T <= 16) summed 16 K-split partials, the router GEMM used
  for T > 16 sums 4 chains of 512 columns. bf16 router logits, and sometimes the selected experts, of a token changed when a decode pass
  grew past 16 rows, which batched MTP verify passes do at 9-16 sequences (T = B x 2). mtp-test 16: 11/16 batched MTP == plain; with
  `QWEN4_MOE_PATH=2` (fully row-invariant MoE) still 12/16; with the fused router off 16/16. **Fix:** the fused kernel now runs the router
  GEMM's arithmetic (4 waves x 512-column WMMA chains, same 2-level tree), bit-identical logits (new test), mtp-test 16/16. This changes
  FP8 decode bits as well (same code path), not their quality.
- **Remaining 2/64 in the server probe:** both texts diverge at the first token, i.e. in prefill. While other sequences decode, the
  worker cuts prompts at `--decode-prefill-cost` budget points (`tools/qwen_worker.cpp` ~l.1085), i.e. at positions that depend on the
  traffic, and an unaligned cut restarts the DeltaNet chunk recurrence off its 64-row grid; `docs/QWEN4_STATUS.md` already records that
  unaligned cold splits are not bit-identical to an unsplit prefill (FP8 too). Not an expert-GEMM issue; the fix would be cutting
  prompts at multiples of 64 rows in the scheduler (not done: server code, outside this task).

### 2. Prefill expert GEMM: register-direct kernel (`q4n_mid_kernel`)

Profile of a 2048-token exact prefill (rocprofv3, base): the NVFP4 gate|up was 26 % and down 13 % of GPU time; exact gate|up took 2.1x
the prescaled one. Microbenchmark (`qwen4_nvfp4_bench --il 512`, uniform routing, per layer, gate|up + down ms):

| T | base exact (LDS kernel 128 rows, or decode kernel 64 rows below 1024) | new exact (register-direct, 32 rows) | base prescaled | new prescaled | FP8 |
|---:|---:|---:|---:|---:|---:|
| 512 | 1.49 (decode kernel) | **1.05** | (same decode kernel) | 1.05 | 1.53 |
| 1024 | 2.94 | **1.16** | 1.51 | 1.07 | 1.67 |
| 2048 | 3.19 | **1.74** | 1.79 | 1.54 | 1.97 |
| 4096 | 4.74 | **3.08** | 2.67 | 2.49 | 2.51 |

Findings that led there:
- Chunk 2048 gives ~64 routed rows per expert, so the 128-row prefill tiles were half padding. 64-row tiles alone: exact 2048 3.19 -> 2.54 ms.
- The LDS kernel spills (exact gate|up 256 VGPRs + 19 spills, down 13) and stages every weight through 4-byte global loads + LDS; at
  <= 32 tokens per tile the staging dominates.
- The decode kernels' structure (each lane loads and widens exactly its WMMA A fragment, no LDS) works for prefill too once each wave owns
  16 features for the whole K (sequential K blocks, the next K block's weights in flight): that is the prefill arithmetic, bit-identical
  to the LDS kernel (tested for 16/32/64/128-row tiles, exact and prescaled), and 1.8x faster in exact mode at 2048. It reaches ~450 GB/s
  of weight bytes at T 128-1024.
- Tile choice (`q4n_big_tm`): 32 rows from >= 1 routed row per expert, 16 below; `QWEN4_NVFP4_TM` / `QWEN4_NVFP4_MID` override (64/128
  rows fall back to the LDS kernel). The register-direct kernel with 64-row tiles spills and is slower.

### 3. Decode

Per-step profile (base, B1 8.6 ms): NVFP4 gate|up ~27 us + down ~12 us per layer = ~1.6 ms (18 %); at B16 gate|up + down ~7 ms of 18.6 ms,
already at ~600-700 GB/s, i.e. at the bandwidth roofline. The rest of the step is attention / DeltaNet / HC / exchange kernels and ~3 us
launch gaps per kernel (no graphs on .229). What was tried:

| idea | result |
|---|---|
| 16-wave K split for single-tile gate|up (the FP8 `Q4_GU16` idea), bit-identical to the 8-wave kernel (reduction rebuilds the 8-wave partials) | kept for T <= 8 (`QWEN4_NVFP4_GU16`): layer -2.5 % at T 1, -1.3 % at T 4, +0.5 % at T 16. End to end within noise |
| canonical K order in the decode gate|up (per-K-block partials in LDS, sequential chain) so decode == prefill arithmetic | correct (bit-identical to prefill kernels), but gate|up +5 % at T 8-16 (32 KB LDS, 256 VGPRs): rejected, not needed for invariance |
| MT 4 decode tiles in two passes (register pressure) | the compiler hoists the second pass: 166 spills, slower: rejected |
| `__launch_bounds__` min blocks / `amdgpu_waves_per_eu` to cap VGPRs | no effect or spills: rejected |
| fusing gate|up + down into one launch (saves 40 launches/step, overlaps down weight loads) | not done: needs cross-block waiting (per-tile counters, in-order dispatch assumption); estimated 1-3 % at B1 |

Why decode did not move: the expert GEMMs are near the bandwidth roofline at B8-B16 and close to the latency floor at B1; the remaining
B1 time is in non-NVFP4 kernels and launch gaps (the persistent-kernel item of `docs/QWEN4_STATUS.md`).

## Correctness

- `qwen4_nvfp4_tests` (full, without the serving env): **all passed**, including the new invariance test (69 runs per Il: tokens 0..7
  bit-identical for T 8 .. 1100 across decode tiles 16/32/64, prefill tiles 16/32/64/128 register-direct and LDS, exact and prescaled,
  `q4_moe_forward` paths 0-3), 8- vs 16-wave gate|up bit-identical, fused router == router GEMM. `qwen4_kernel_tests` (FP8): all passed.
  (With `Q4_GU16=1` in the environment the FP8 twin of the shared-expert check runs the 16-wave FP8 kernel and the old shared-row check
  fails; run the tests without the serving env, as before.)
- Logits vs the baseline binary (prefill path, `QWEN_DUMP_TOP`, exact, 67,537 positions, 11 files): files whose prefill passes are all full
  2048-row chunks are **bit-identical** (wiki_a8k, code_py8k, prose_pp32k: ppl 6.9101 / 1.9782 / 1.7878 both). Files with a tail pass
  < 1024 rows change (the tail now runs the prefill arithmetic instead of the decode kernels): top-1 agreement 0.910-0.998, max |dlogit|
  2.7-13.4 (agent transcripts; the parity report's same-weights TP1-vs-TP2 floor is top-1 0.87-0.93 on long prose), ppl per file
  -2.7 % .. +0.6 % with both signs, pooled **+0.04 %** (3.1756 -> 3.1770). Baseline ppl numbers match the parity agent's TP1 runs.
- Prescaled vs baseline prescaled (6 files, 21,119 positions): wiki_a8k bit-identical (all passes full chunks); others top-1 0.966-0.998,
  ppl -1.5 % .. +0.03 %, pooled -0.23 % (6.4081 -> 6.3935: the tail passes are now prescaled instead of exact decode-kernel numerics,
  measured as noise-level here; the parity report found prescaled = exact within +0.23 % [-0.12, +0.59]).
- Decode arithmetic is unchanged except the router fix (bit-identical rewrite of GU16).

## How to deploy (not done)

Binary: `/mnt/nvme/nvfp4_perf/build_cur/qwen_worker` (source `/mnt/nvme/nvfp4_perf/src`, branch `nvfp4-perf`). No new flags needed:
- exact prefill is now as fast as the old prescaled one; keep `QWEN4_NVFP4_PRE=1` for the extra 3-5 % or drop it for exact numerics.
- defaults: prefill passes on the prefill kernels (`QWEN4_MOE_PATH` unset), `QWEN4_ROUTER_INV` on, `QWEN4_NVFP4_GU16=8`.
- rollback switches: `QWEN4_MOE_PATH=0` (old 1024-token switch), `QWEN4_ROUTER_INV=0`, `QWEN4_NVFP4_GU16=0`, `QWEN4_NVFP4_MID=0` (LDS kernel only).

## What is left

- Server probe 62/64: prompt cuts at traffic-dependent, non-64-aligned positions (scheduler; align cuts to 64 rows).
- Decode: launch gaps / persistent layer kernel; a fused gate|up + down launch is the NVFP4-local piece (1-3 % at B1 estimated).
- MT 4 decode tiles (T 33-64, B > 16 or MTP k >= 2) still run at ~350 GB/s in exact mode; not used by the current serving config.
- The LDS prefill kernel is now only reachable by override; it could be deleted after a soak.
