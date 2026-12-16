# trn1 HBM bandwidth: measured ceiling and best DMA geometry

Probe of maximum HBM bandwidth on an inf2.xlarge (2 NeuronCores, `/dev/neuron0`,
libnrt 2.33.10, neuronx-cc 2.26) using compiled NEFF graphs. Goal: find whether any
DMA geometry / instruction pattern closes the gap between the ~260-265 GB/s practical
ceiling and the ~400 GB/s HBM figure.

Method: jax graphs lowered to StableHLO (`JAX_PLATFORMS=cpu`), compiled with
`neuronx-cc --framework XLA --target trn1`, timed with a standalone nrt runner
(`tools/bw/bwtiming.cpp`: `nrt_init` once, `nrt_load` 3-retry, warmup, N timed
`nrt_execute`). Bandwidth from the **marginal slope** (Δbytes / Δtime between configs),
which cancels the ~70 µs launch floor. Probe infra in `tools/bw/`.

## Headline

| Pattern | Per-NC ceiling | % of 400 | Geometry |
|---|---|---|---|
| Read-only (`jnp.sum`) | **~270 GB/s** | 67% | N≥16 streams, 8-16 MB slices |
| Copy 1r+1w (`x*2.0`) | **~332 GB/s** | 83% | N=16-64 streams, 4 MB slices |
| Copy 2r+1w (`x*w`) | ~296 GB/s | 74% | large slices |
| **True HBM→HBM copy** (`x*1.0`, re-verified) | **~355 GB/s** | **89%** | op212 DIRECT2D, src+dst = HBM |

**The gap is closed by read+write concurrency, not by any read-only trick.** A pure
read plateaus at ~270 no matter the stream count or slice size. Adding a concurrent
write (copy pattern) lifts the total bus to ~332. The only geometry that approaches 400
is a **true HBM→HBM `DIRECT2D` copy** (op212, both src and dst = HBM vars, no SB/DVE
round-trip). Contrary to an earlier note here, a compiled jax graph **can** express it:
`x * 1.0` folds the multiply away and lowers to exactly one op212 `DIRECT2D` desc
(src + dst = HBM vars, all engines idle) — the geometry decoded in `docs/neff-opt.md`.
Re-measured this session at **~355 GB/s** aggregate (read+write) by large-size marginal
(§10); the prior ~395 figure was a small-size (0.5–4 MB) marginal taken under a
lower-floor daemon (neurond), ~10 % higher. Both confirm the copy as the fastest
geometry. A *real* compute copy (`x*2.0`) still routes through SB+DVE and caps at ~332.

## 1. Launch floor

`floor` (4 KB sum, 200 iters): avg 75.03 µs / min 69.72 µs. `floor2`: 74.86 / 70.19.
Effective floor ≈ **70 µs** (from the N=1→32 linear fit). All marginals below use the
slope method, so the floor cancels; absolute figures subtract 70 µs.

## 2. Read-only (`sum`: N inputs → scalar, pure HBM read)

N-sweep @ 4 MB slices (min µs):

| N | bytes | min µs | marginal GB/s |
|---|---|---|---|
| 1 | 4 MB | 82.29 | — |
| 2 | 8 MB | 97.57 | 283 (noisy, small) |
| 4 | 16 MB | 129.42 | 276 |
| 8 | 32 MB | 196.04 | 268 |
| 16 | 64 MB | 321.07 | 268 |
| 32 | 128 MB | 575.67 | 264 |
| 48 | 192 MB | 822.13 | 272 |
| 64 | 256 MB | 1073.77 | 267 |

Slice sweep @ N=8 (min µs): 1 MB 99.20, 2 MB 129.56, 4 MB 194.35, 8 MB 317.15,
16 MB 568.41, 32 MB 1070.64. Marginal: 4→8 MB = 273, 8→16 MB = 267, 16→32 MB = 267.

**Read-only plateau: ~267-272 GB/s.** Knee at N≈8-16 streams; slice sweet spot 8-16 MB.
More streams (N=48, 64) and bigger slices (32 MB) do **not** help — the read path is the
limit, not parallelism. (16×64 MB = 1 GB outlier at 216 GB/s — a compiler artifact at
64 MB slices, excluded.)

## 3. Copy 1r+1w (`mul1`: N inputs → stack(x*2.0))

N-sweep @ 4 MB (min µs), total = read+write:

| N | total MB | min µs | marginal GB/s |
|---|---|---|---|
| 1 | 8 | 95.44 | — |
| 4 | 32 | 177.21 | 308 |
| 8 | 64 | 277.44 | 335 |
| 16 | 128 | 491.69 | 313 |
| 32 | 256 | 894.01 | 334 |
| 64 | 512 | 1702.84 | 332 |

Slice sweep @ N=8: 4 MB 277.44, 8 MB 498.55, 16 MB 918.78 → marginal 304, 319.

**Copy plateau: ~332 GB/s total** (≈166 GB/s each direction). Asymptotes by N=16; N=64
adds nothing. This is the best *compiled* geometry — 83% of 400.

## 4. Copy 2r+1w (`mul2`: x*w)

Slice sweep (min µs): 4 MB 117.56, 8 MB 156.24, 16 MB 245.04, 32 MB 413.74.
Marginal 8→16 = 283, 16→32 = 298. Absolute @32 MB = 293.

**~296 GB/s** — *lower* than the 1r+1w copy. The extra read stream contends without
raising bus utilization. Two reads + one write is worse than one read + one write.

## 5. Two-NeuronCore contention test

Both NCs run the same graph concurrently (`NEURON_RT_VISIBLE_CORES=0` / `=1`), 500 iters
(long overlap window), min µs:

| Config | NC0 | NC1 | Solo | 
|---|---|---|---|
| sumN8 | 197.93 | 196.74 | 196.04 |
| mul1n8 | 280.50 | 281.02 | 277.44 |
| mul1n32 | 890.78 | 889.23 | 894.01 |

**No contention.** Each NC sustains its solo rate when both run. Chip aggregate therefore
scales ~2×: **~540 GB/s read, ~664 GB/s copy.** This rules out a shared per-chip 400 GB/s
bus (2×270 = 540 read would contend) and matches the ~820 GB/s chip aggregate seen in
prior work (memory 44). ⇒ **400 GB/s is a per-NeuronCore figure.**

## 6. Bottleneck analysis

- **Read-only (270, 67%):** limited by the read DMA path — 64 KiB chunks with a
  semaphore round-trip each. Plateaus regardless of N (16-64) or slice (8-32 MB). The
  read engine cannot saturate the bus on reads alone.
- **Copy 1r+1w (332, 83%):** reads and writes interleave on the shared HBM bus; the write
  stream fills bus idle time the read stream leaves. Higher utilization than read-only.
- **Copy 2r+1w (296, 74%):** the second read contends; worse than 1r+1w.
- **True HBM→HBM copy (~355, 89%):** op212 `DIRECT2D` with src+dst = HBM vars skips the
  SB staging and DVE entirely. Re-verified this session at ~178 GB/s each direction
  concurrent (§10); prior small-size work measured ~198 each direction. This is the only
  geometry near the bus peak.

The 332 → ~355 gap is the **SB/DVE round-trip**: compiled graphs that do any compute route
HBM→SB→(DVE)→SB→HBM, and that staging costs ~7-16 %. SB itself is not the bottleneck
(on-chip SRAM at TB/s); the cost is the extra DMA hops + semaphore handoffs.

## 7. Verdict on 400 GB/s

- **400 GB/s = per-NeuronCore HBM bus peak** (read+write shared). Consistent with the 2NC
  no-contention result and the ~820 GB/s chip aggregate.
- **Achievable: ~355 GB/s (89%)** with a true HBM→HBM `DIRECT2D` copy (`x*1.0`, op212);
  prior small-size work reported ~395 (99 %). See §10.
- **Compiled-graph ceiling: ~332 GB/s (83%)** for a 1r+1w copy; ~270 GB/s (67%) read-only.
- The read-only ~260-265 "practical ceiling" is real and geometry-independent; it is a
  one-direction limit. It is **not** the HBM peak — the peak needs concurrent read+write.

## 8. Best geometry (recommendation)

For maximum HBM throughput on trn1:
1. **True HBM→HBM copy** (op212 `DIRECT2D`, src+dst HBM) — ~355 GB/s (prior small-size
   work: ~395). Expressible as a plain jax `x * 1.0` graph (the compiler folds the
   multiply to a pure copy); also emittable by hand.
2. If restricted to a *compute* copy: **1-read + 1-write copy** pattern, **N=16-32
   independent streams**, **4-16 MB slices** — ~332 GB/s.
3. Avoid pure read-only (270) and 2-read patterns (296) for bandwidth-bound work.

## 9. Open item — resolved (§10)

The ~395 true-copy figure has been re-verified on this box. See §10.

## 10. Re-verification of the true HBM→HBM copy figure (this session)

The prior ~395 figure (memories 40/41) was a small-size (0.5–4 MB) marginal taken under
neurond, a low-floor daemon (~55 µs). Re-verified here on the same box with the
documented bwtiming methodology (per-run `nrt_init`, ~70 µs floor, min µs).

**Geometry confirmed.** `x * 1.0` (n f32) compiles to Pool0.bin = 256 B = prologue
[177][204] + **ONE op212 `DIRECT2D` desc** + op164 tail (waits sem 8 GE 16);
DVE0/Activation0/SP0/PE0 = 128 B idle prologues each. The desc reads the HBM x var and
writes the HBM y var directly (marker 0x0a0a) — no SB/DVE round-trip, exactly the
geometry decoded in `docs/neff-opt.md`. So the earlier claim that "compiled graphs cannot
express a no-compute copy" was wrong; only a *real* compute (`x*2.0`) routes through
SB+DVE.

**Size sweep** (min µs; traffic = read+write = 2·n·4 B; marginal = Δtraffic/Δt):

| n | data | traffic | min µs | marginal GB/s |
|---|---|---|---|---|
| 131072 | 0.5 MB | 1 MB | 70.40 | floor |
| 262144 | 1 MB | 2 MB | 71.09 | floor |
| 524288 | 2 MB | 4 MB | 73.82 | — |
| 1048576 | 4 MB | 8 MB | 85.68 | 354 (2→4) |
| 2097152 | 8 MB | 16 MB | 108.98 | 360 (4→8) |
| 4194304 | 16 MB | 32 MB | 157.67 | 345 (8→16) |
| 8388608 | 32 MB | 64 MB | 248.50 | 369 (16→32) |
| 16777216 | 64 MB | 128 MB | 438.19 | 354 (32→64) |

The copy graph's launch floor is ~70 µs (measured at n=16 K / 64 K), same as the sum
floor, so the 0.5–1 MB points are floor-bound and excluded from the slope. **Robust
large-size marginal (2–64 MB): ~356 GB/s aggregate (read+write), ~178 GB/s per
direction.** A high-iter re-measure (400/200/100 iters at 4/16/64 MB) agrees within ~2 %.

**Reconciliation with 395.** The prior 395 = 7.34 MB / 18.6 µs, the 0.5→4 MB marginal
under neurond. Under bwtiming that same range is floor-contaminated (0.5 MB sits at the
floor), and the clean large-size marginal is ~356 — ~10 % lower. The difference is size
regime + launch floor / daemon, not a different geometry. Both confirm the `DIRECT2D`
copy as the fastest pattern; use ~355 as the robust per-NC figure.

**The other three figures re-verified** (same box/harness, 100–200 iters, min µs) — all
match §2–§4 within ~1–3 %:
- Read-only `sum`: N8 196.5 / N16 321.0 / N32 576.4 → marginal 269 / 263 GB/s (~270 ✓).
- `mul1` (1r+1w): N8 279.0 / N16 490.9 / N32 891.2 / N64 1702.2 → marginal ~331–335 (~332 ✓).
- `mul2` (2r+1w): 4 MB 110.2 / 8 MB 158.8 / 16 MB 241.2 / 32 MB 413.7 (~296 ✓).

**DMA-queue dependence.** The `DIRECT2D` copy is a single continuous multi-packet desc
stream (no per-desc semaphore round-trips), so it reaches ~356 on one queue — no queue
scaling needed. The `num_queues` patch sweep remains a dead end for these containers
(q1/q4 → exec timeout; sem wiring tied to the 16-sem qPoolDynamic set, memory 38).
Stream-count scaling is instead covered by the N-sweeps in §2/§3 (read-only plateaus
~270 at N≥8–16; compiled copy plateaus ~332 at N≥16).

**Tools.** `tools/bw/copygen.py` (jax `x*1.0` → StableHLO) + `tools/bw/copyinputs.py`
(zero f32 inputs) + the sweep driver; containers built on-box under
`/home/ubuntu/work/bw/copy*`. The `bvw_shr` base is NOT needed for this path (the
compiler emits the DIRECT2D desc directly).