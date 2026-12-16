# Softmax ACT pass semantics

Decodes the meaning of each ACT-engine pass in the softmax lowering, the
P-scaling law, and the field formulas behind `tools/sf_synth.py`'s empirical
patch tables. Ground truth = the frozen compiler oracles in
`tools/oracle_sg00/softmax*` (neuronx-cc output, device-verified on trn1).
`sf_synth.py` reproduces all oracle ACT streams byte-exact; this doc explains
*why* each byte is what it is. Every formula below was re-checked against the
raw oracle bytes for all 10 softmax oracles (see §10).

Reference shapes (M = rows, K = cols, P = row-passes):

| oracle | M | K | P | ACT bytes | passes |
|--------|---|---|---|-----------|--------|
| softmax128    | 128 | 128 | 1 | 320 | 2 |
| softmax64x128  | 64  | 128 | 1 | 320 | 2 |
| softmax32x128  | 32  | 128 | 1 | 320 | 2 |
| softmax256x128 | 256 | 128 | 2 | 512 | 5 |
| softmax384x128 | 384 | 128 | 3 | 640 | 7 |

## 1. The computation and the engines

`y = softmax(x, -1)`, `x [M,K] f32`. Per row: `y = exp(x - max) / sum(exp(x - max))`.

Three engines cooperate (no PE):

- **DVE** (`DVE0.bin`, 384 B, fixed for all P): `op66` max-reduce → `op67`
  row-prepare (`x - max`) → `op66` sum-reduce → `op72` RECIPROCAL (`1/s`).
- **ACT** (`Activation0.bin`, the subject of this doc): the exp LUT passes and
  the final normalize (`exp * (1/s)`).
- **Pool** (`Pool0.bin`, 320 B, fixed): staging descriptors.

The DVE produces `max`, `t = x - max`, `s = sum(exp(t))`, `r = 1/s`. The ACT
consumes `t` (via the exp LUT) and `r` (to normalize). The semaphore waits in
each ACT pass (`op33@4`) order the two engines: exp passes gate off the DVE
row-prepare, div passes gate off the DVE reciprocal.

## 2. ACT stream structure

```
ACT = prologue (3 units, 192 B) + N pass-units (64 B each)
    = [op177][pad][op204][pad][op35][pad]  +  N * [op33][op170]
```

- `op177` SET_ORDERING_MODE, `op204` PSEUDO_BRANCH_LABEL, `op35`
  ACTIVATION_TABLE_LOAD (loads the `exp_and_others` LUT set). Prologue is a
  constant across all shapes.
- Each **pass-unit** = `op33` ACTIVATE (32 B) + `op170` TENSOR_LOAD (32 B).

Field offsets within a 64 B unit (u16 unless noted):

| field | opcode | offset | width | meaning |
|-------|--------|--------|-------|---------|
| `wait`   | op33 | @4  | u16 | `(sem_idx<<8)|mode` semaphore wait |
| `const`  | op33 | @6  | u16 | completion marker (0x413 on group-final passes) |
| `phase`  | op33 | @8  | u16 | pass phase id |
| `src`    | op33 | @16 | u32 | input address |
| `n`      | op33 | @26 | u16 | element count |
| `sel`    | op170| @2  | u16 | mode selector (pass-role tag) |
| `a`      | op170| @4  | u32 | scalar (f32) **or** address (u32), role-dependent |
| `b`      | op170| @16 | u32 | destination address |
| `n`      | op170| @26 | u16 | element count |

## 3. Pass taxonomy

Every pass is one of three roles, tagged unambiguously by `op170_sel` +
`op170_a`:

| role | `op170_sel` | `op170_a` | `n` (op33 & op170) | count |
|------|-------------|-----------|--------------------|-------|
| **setup** | `0x8000 \| (M//P)` | f32 **-1.0** (`0xbf800000`) | `P` | 1 (only P>=2) |
| **exp**   | `0x780 - 0x20*max(0,(128-M)//32)` | f32 **1.0** (`0x3f800000`) | `K` | P |
| **div**   | `0x8000 \| (M//P)` | u32 **sum address** | `K` | P |

For P=2 the five passes, in stream order:

```
pass0 = A (setup)   pass1,pass2 = B,C (exp)   pass3,pass4 = D,E (div)
```

For P=3: `A (setup) | B,C,D (exp) | E,F,G (div)`.

**P=1 has no setup pass.** Its two passes are `exp` then `div`. The setup pass
exists only to initialize multi-partition state; with a single partition there
is nothing to initialize.

Note `n` is role-dependent: the setup pass counts **partitions** (`n = P`),
while exp/div count **elements per row** (`n = K`). (For K=128 oracles `K` and
`M//P` coincide at 128, which is why an early read mistook it for `M//P`; the
K=256/384 oracles disambiguate — `n = K`.)

### Role signatures (decoded, all oracles)

- **setup** — `sel=0x8080` (base), `a=-1.0`, `n=P`. Reads adjacent to the
  max-reduce result, writes a per-partition state slot. `phase=2`, `wait=0x605`,
  `const=0x413`.
- **exp** — `sel=0x780` family, `a=1.0` (the LUT input scale). `src` = the
  `(x-max)` tile at a negative offset (§5). Writes the exp output to a PSUM
  window. First exp: `phase=1`, `wait=0x405`. Later exp: `phase=0`, `wait=0x0`.
- **div** — `sel=0x8080` family, `a` = the partition's sum/reciprocal address.
  `src` = the corresponding exp output. Writes final `y`. First div:
  `phase=4`, `wait=0x605`. Later div: `phase=0`, `wait=0x0`.

## 4. P-scaling law

```
P          = max(1, ceil(M/128))         # 128 rows per pass
passes     = 2P + [P >= 2]              # P=1 -> 2, P=2 -> 5, P=3 -> 7
ACT_bytes  = 192 + 64 * passes
```

`[P>=2]` is the setup pass. This is exactly the byte counts above (320 / 512 /
640). The DVE stream is length-invariant (384 B); only the ACT stream grows with
P, and the Pool `@200` field tracks `min(P+1, 3)`.

## 5. Field formulas

Let `i = 0..P-1` index the exp passes (i=0 first) and the div passes (i=0
first). All PSUM windows scale with **K** (not M) for softmax.

### P >= 2

**exp pass i:**
- `n` = `K` (both op33 and op170).
- `op33_src` low u16 = `-4K*(P-i)`; high u16 = `0x2` (region marker carried by
  the frozen template). So exp inputs are the `(x-max)` tiles at
  `-8K, -4K` (P=2) / `-12K, -8K, -4K` (P=3).
- `op170_b` (dst) = `0x4000 + 0x18*(P-1) + 4K*i`.

**div pass i:**
- `n` = `K`.
- `op33_src` = the exp output of the same partition = `0x4000 + 0x18*(P-1) + 4K*i`
  (verified: P=2 div2 `src=0x4218` = exp2 `dst`).
- `op170_a` (sum/reciprocal addr) = `0x4000 + 4K*P + 0x20*(P-1) + 4*i`
  (consecutive u32s, one per partition: P=2 `0x4420,0x4424`; P=3
  `0x4640,0x4644,0x4648`).
- `op170_b` (dst, final y) = `0x4000 + 4K*P + 0x28*(P-1) + 4K*i`.

**setup pass:**
- `n` = `P`.
- `op33_src` = `0x4000 + 0x8*(P-1)`; `op170_b` (dst) = `0x4000 + 0x10*(P-1)`.
- `op170_a` = f32 -1.0.

The `0x8 / 0x10 / 0x18 / 0x20 / 0x28 * (P-1)` sub-offsets separate the
setup / exp / sum / div regions within the `4K*P` block.

### P = 1 (no setup pass)

- **exp**: `n=K`; `op33_src` low u16 = `-4K` (high u16 `0x2`); `op170_b` =
  `0x4010`.
- **div**: `n=K`; `op170_sel` = `0x8000 + M`; `op170_a` = `0x4000 + 4K + 0x18`;
  `op170_b` = `0x4000 + 4K + 0x20`; `op33_src` = exp `dst` (`0x4010`).

### Verification against `sf_synth.py` patch tables

`_ACT_P2_K` (sf_synth.py:186) and `_ACT_P3_K` (sf_synth.py:207) patch exactly
the K-dependent u16s above. Spot checks (P=2, K=128):

| offset | patch | field | decoded value |
|--------|-------|-------|---------------|
| @272 | `-8K`  | exp1 `op33_src` lo | `0x2fc00` ✓ |
| @336 | `-4K`  | exp2 `op33_src` lo | `0x2fe00` ✓ |
| @368 | `0x4000+4K+0x18` | exp2 `op170_b` | `0x4218` ✓ |
| @420 | `0x4000+8K+0x20` | div1 `op170_a` | `0x4420` ✓ |
| @432 | `0x4000+8K+0x28` | div1 `op170_b` | `0x4428` ✓ |
| @464 | `0x4000+4K+0x18` | div2 `op33_src` | `0x4218` ✓ |
| @484 | `0x4000+8K+0x24` | div2 `op170_a` | `0x4424` ✓ |
| @496 | `0x4000+12K+0x28`| div2 `op170_b` | `0x4628` ✓ |

Every patch maps to a pass field and matches the oracle dump. The remaining
patched u16s are the `=K` element counts (`@282/@314/@346/@378/@410/@442/@474/
@506`) and the P=3 `@262/@326 = 0x0413 if K>=256 else 0` completion markers.

## 6. phase / wait / const pattern

| pass | `phase` | `wait` | `const` |
|------|---------|--------|---------|
| setup | 2 | `0x605` | `0x413` |
| exp i=0 | 1 | `0x405` | `0x0` |
| exp i>0 | 0 | `0x0` | `0x0` (last exp: `0x413`) |
| div i=0 | 4 | `0x605` | `0x0` |
| div i>0 | 0 | `0x0` | `0x0` (last div: `0x413`) |

`wait = (sem<<8)|mode`: setup and first-div wait on sem 6 (mode 5), first-exp
on sem 4 (mode 5); the rest are fire-and-forget. `const=0x413` marks the
group-final pass (the one that signals completion into the next engine stage).

## 7. Small / tiny regime (M <= 64 / M <= 32)

Same ACT structure as P=1 (2 passes: exp + div); only field **values** differ.
Selectors and `n` follow the same laws; the PSUM windows relocate.

- **exp `sel`** = `0x780 - 0x20*max(0,(128-M)//32)`: M=128→`0x780`, M=96→
  `0x760`, M=64→`0x740`, M=32→`0x720`. (Shrinks the LUT input range for small M.)
- **div `sel`** = `0x8000 + M//P` = `0x8000 + M` (P=1): M=128→`0x8080`,
  M=64→`0x8040`, M=32→`0x8020`.
- **PSUM windows** (sf_synth.py:260-284):
  - base: exp `dst=0x4010`, div `a=0x4000+4K+0x18`, div `b=0x4000+4K+0x20`.
  - **small** (M<=64): windows collapse to `0x4000 / 0x4008 / 0x4010`; the
    adjacent u16 carries `4M` (exp `dst=0x4000`, div `a=0x4008`, div
    `b=0x4010`, high u16 = `4M`).
  - **tiny** (M<=32): windows use `-4K`-based values (exp `dst` low u16
    `-4K`, div `a` low u16 `-4K+8`, div `b` low u16 `-4K`); adjacent u16 carries
    constants `8M+2 / 12M+2 / 2` instead of `4M`.

Only M=64 is oracle-validated for small; M=96 keeps the base layout (threshold
hypothesis `4M <= 256`, unprobed at the M=32 boundary). Tiny (M=32) is
oracle-validated (`softmax32x128`, `softmax32x256`).

## 8. Open question: the setup pass `-1.0`

The setup pass's `op170_a = -1.0` (f32) with `n = P` is the one field whose
*meaning* is not pinned by bytes alone. Established facts:

- It exists only for P>=2; absent for P=1.
- `n = P` (partition count), not `K`.
- Reads `0x4000+0x8*(P-1)` (adjacent to the max-reduce result at `0x4000`),
  writes `0x4000+0x10*(P-1)` — a slot the div passes do **not** read (div reads
  the DVE-written sums at `0x4000+4K*P+...`).

Hypotheses (unresolved without device probing):
1. Initializes per-partition accumulator state for the multi-partition exp/div
   pipeline; `-1.0` is a seed/scale constant.
2. Prepares a negative-max broadcast so exp inputs can be formed as
   `x + (-max)`.
3. A reciprocal-refinement seed (unlikely — DVE `op72` already does `1/s`).

The div-pass sum addresses (`op170_a`) are written by the DVE sum-reduce, not
by the setup pass, so the setup pass is not staging the sums. Best current
reading: **partition-state initialization**, with `-1.0` as a fixed seed.
Confirming this needs a device perturbation probe (patch `op170_a` on the
setup pass, observe y), same method as the PSUM-map decode (AGENTS.md #18).

## 9. Cleaner-formula note (no behavior change)

`sf_synth.py` currently emits P>=2 ACT from **frozen templates** (`_ACT_P2`,
`_ACT_P3` = the M=256 / M=384 oracle bytes) plus K-dependent u16 patch tables
(`_ACT_P2_K` sf_synth.py:186, `_ACT_P3_K` sf_synth.py:207). The decoded
semantics show the pass stream is fully regular:

- pass count = `2P + [P>=2]`;
- every field is a formula in `(M, K, P)` (§5);
- the only template-carried constants are the region-marker high u16 (`0x2`),
  the prologue, and the f32 seeds (`1.0`, `-1.0`).

A single parametric generator (`for role, i in passes: emit_unit(role, i, M, K, P)`)
would replace both frozen templates and both patch tables, and would generalize
to arbitrary P without a new oracle per P. **Not done here** — `sf_synth.py` is
byte-exact and device-green on its VALIDATED set; refactoring it is out of
scope for this decode. Recorded as the natural next step if P>3 shapes or
non-oracle M values are ever needed.

## 10. Verification

All formulas in §5/§7 were re-checked against the raw oracle bytes for the 10
softmax oracles (M∈{32,64,96,128,256,384}, K∈{128,256,384}): pass count,
selectors, `n`, `src`/`a`/`b` addresses, and the div-reads-exp-output
dependency all match. The only deviations from the P>=2 / base-P=1 formulas are
the small/tiny PSUM windows (§7), which match the sf_synth patch values exactly
(e.g. small div `a` u32 = `(4M<<16) | 0x4008`).

## 11. Cross-references

- `tools/sf_synth.py` — the byte-exact emitter (field map in its docstring).
- `tools/oracle_sg00/softmax*` — frozen ground-truth oracles.
- `docs/neff-isa.md` — opcode enum (op33/op170/op66/op67/op72/op35/op177/op204).
- `tools/decode_rms.md` — the rms ACT chain (shares the op170 `0x8080` selector
  and the op33/op170 unit layout; rms uses op122 LOAD_POOL_ARGUMENT, softmax
  does not).
- AGENTS.md #56 — softmax emitter generalization history; #18 — PSUM-map probe
  method.