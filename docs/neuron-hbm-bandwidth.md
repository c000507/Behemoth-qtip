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
| **True HBM→HBM copy** (prior work) | **~395 GB/s** | **99%** | op212 DIRECT2D, src+dst = HBM |

**The gap is closed by read+write concurrency, not by any read-only trick.** A pure
read plateaus at ~270 no matter the stream count or slice size. Adding a concurrent
write (copy pattern) lifts the total bus to ~332. The only geometry that approaches 400
is a **true HBM→HBM `DIRECT2D` copy** (op212, both src and dst = HBM vars, no SB/DVE
round-trip), measured at ~395 GB/s in prior work (AGENTS.md memories 40/41). Compiled
jax graphs cannot express a no-compute copy (the compiler folds identity / routes
through SB+DVE), so they cap at ~332.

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
- **True HBM→HBM copy (395, 99%):** op212 `DIRECT2D` with src+dst = HBM vars skips the
  SB staging and DVE entirely. Prior work measured ~198 GB/s each direction concurrent =
  bus-saturating. This is the only geometry at the bus peak.

The 332 → 395 gap is the **SB/DVE round-trip**: compiled graphs that do any compute route
HBM→SB→(DVE)→SB→HBM, and that staging costs ~16%. SB itself is not the bottleneck (on-chip
SRAM at TB/s); the cost is the extra DMA hops + semaphore handoffs.

## 7. Verdict on 400 GB/s

- **400 GB/s = per-NeuronCore HBM bus peak** (read+write shared). Consistent with the 2NC
  no-contention result and the ~820 GB/s chip aggregate.
- **Achievable: ~395 GB/s (99%)** with a true HBM→HBM `DIRECT2D` copy (custom NEFF, op212).
- **Compiled-graph ceiling: ~332 GB/s (83%)** for a 1r+1w copy; ~270 GB/s (67%) read-only.
- The read-only ~260-265 "practical ceiling" is real and geometry-independent; it is a
  one-direction limit. It is **not** the HBM peak — the peak needs concurrent read+write.

## 8. Best geometry (recommendation)

For maximum HBM throughput on trn1:
1. **True HBM→HBM copy** (op212 `DIRECT2D`, src+dst HBM) — ~395 GB/s. Requires custom
   NEFF emission; not expressible as a compute-free jax graph.
2. If restricted to compiled graphs: **1-read + 1-write copy** pattern, **N=16-32
   independent streams**, **4-16 MB slices** — ~332 GB/s.
3. Avoid pure read-only (270) and 2-read patterns (296) for bandwidth-bound work.

## 9. Open item

The ~395 true-copy figure is from prior work (memories 40/41), **not re-verified on this
box this session**. Re-verifying it needs the `bvw_shr` base container (currently missing)
reconstructed, then `tools/dma_probe.py` extended to emit an HBM→HBM (not HBM→SB→HBM)
`DIRECT2D` desc. Assessed as unlikely to beat ~332 by more than the SB-hop saving, but it
is the one untested geometry that could confirm ~395.