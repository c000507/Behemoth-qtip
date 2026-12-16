# SDPA N1/N2 tiling laws

PE0 matmul-tiling laws for `y = softmax(q @ k^T * scale) @ v` on trn1,
decoded from the frozen oracles in `tools/oracle_sg00/sdpa_*` and
implemented in `tools/sdpa_synth.py` (`n1_groups()`, `n2_pairs()`).

The laws give the number of PE0 matmul pairs for any (h, M, S, d).
Verified against the frozen oracles in `tools/oracle_sg00/sdpa_*`
(PE0.bin pair counts parsed): every oracle with a local PE0.bin matches
the laws (29 of 32; 3 legacy oracles lack a local PE0.bin, their counts
come from the original decode). The former 200x150 "B doubled"
limitation is closed (section 7): the B-phase orientation factor F is
now fully ruled by `M > S` (mh>=2) / `M != S` (mh==sh==1), confirmed on
7 oracles frozen for this closure.

## 1. What N1 and N2 are

The PE0 engine stream for SDPA has the layout:

```
PE0: [177][204][160] + N1 x (op1, op2) + [160] + N2 x (op1, op2)
```

- Instructions are 64B (`word_len` = 16 u32 words).
- `op1` = LDWEIGHTS, `op2` = MATMUL. One "pair" = one (LDWEIGHTS,
  MATMUL) sequence.
- `[160]` = EV (event/wait) slots. `177`/`204` = stream prologue.
- The first N1 pairs compute **q @ k^T** (scores).
- The second N2 pairs compute **p @ v** (attention output), where p is
  the softmax result.

`effM = h * M` (heads fold into the M dimension). `d` (head dim) affects
NEITHER N1 nor N2: d=32/64/128 are identical at M=128, S=128 (three
oracles, same N1=8, N2=2). `d` only enters the I-group LW `lw_num`
(= d) and the DMA/scratch geometry, not the pair counts.

Segmentation note: some streams carry a 3rd EV(160) slot (e.g.
128x192, 192x192, 200x150). N1 = MM pairs between EV#1 and EV#2;
N2 = MM pairs after EV#2, summed across all following segments. (The
old "phase = evs-1" rule undercounted N2 for streams with >2 EV
slots.)

## 2. Variables

| symbol | meaning |
|---|---|
| h | number of heads |
| M | query sequence length |
| S | key sequence length |
| d | head dim (does not affect N1/N2) |
| effM | h * M |
| mh | ceil(M / 128) — M tiles of 128 |
| sh | ceil(S / 128) — S tiles of 128 |
| F | B-phase orientation factor (rule below) |
| mp | M % 128 != 0 (M partial tile) |
| sp | S % 128 != 0 (S partial tile) |

The PE matmul array is 128x128, hence the 128-tile granularity.

## 3. The N2 law (p @ v)

```
N2 = 2 * h * ceil(M/128) * ceil(S/128)
   = 2 * h * mh * sh
```

For h=1 this is the verified form `2 * ceil(effM/128) * ceil(S/128)`.
Each (M-tile, S-tile) output tile of p @ v costs 2 matmul pairs
(LDWEIGHTS + MATMUL). Verified on all 25 oracles.

## 4. The N1 law (q @ k^T)

```
N1 = 2 * h * (mh + sh + min(mh, sh) + mh * sh * F)
```

with the orientation factor F:

```
F = 2   if mh == sh == 1 and M != S
F = 2   if M > S
F = 1   otherwise
```

F=2 means the B-phase is emitted in BOTH orientations (q@k^T and k@q^T),
so B = 2*mh*sh; F=1 means a single orientation, B = mh*sh.

- **mh == sh == 1** (one tile per dim): F=2 iff the tile is non-square
  (M != S). A single non-square tile needs both orientations. Square
  tiles (64x64, 128x128) stay F=1. An earlier "XOR single-partial"
  phrasing was refuted by 100x50 (both partial, M != S -> F=2); the
  correct rule is M != S.
- **otherwise** (mh >= 2 in at least one dim): F=2 iff M > S. This
  subsumes the old "mh > sh" (ceil is monotonic, so mh > sh => M > S)
  and adds mh == sh >= 2, where Mrem - Srem = M - S, so M > S is
  equivalent to Mrem > Srem there. M <= S stays F=1.

N1 is non-monotonic in effM: (64,128) -> 10 but (128,128) -> 8. The
dip at 128 is the mh==sh==1 square case (F=1); the non-square cases
pay F=2.

### Block decomposition

N1 counts groups; each group = 2 MM pairs, so `N1 = 2 * (I + W + B)`:

| group | count | MM A pattern | LW source |
|---|---|---|---|
| I | h * (mh + sh) | identity (0x2fe00), lw_num = d | input/q region |
| W | h * min(mh, sh) | Wspec (0x4000 / 0x4200 family), lw_num = 128 | weight region |
| B | h * mh * sh * F | identity (0x2fe00), lw_num = 128 | weight/k region |

- I-group: identity-tile matmuls staging q against k tiles.
- W-group ("Wspec"): the weight-speculation matmuls.
- B-phase: the main score matmuls, one per (M-tile, S-tile) pair,
  doubled (F=2) when the geometry requires two orientations.

Each distinct MM dst appears exactly x2 (the pair structure), so
`N1 = 2 * sum(distinct dst)`. Observed dsts are PSUM addresses
(base 0x02000000, tile stride 0x200).

## 5. The M-partial branch

When M is a single partial tile but S spans multiple tiles
(`mh == 1`, `M % 128 != 0`, `sh >= 2`), the base formula undercounts:
it predicts 6 groups / N1=12 for 64x256; the oracle shows 9 groups /
N1=18. Refinement:

```
W -> h * sh              (W tracks sh, not min(mh, sh))
I unchanged             (h * (mh + sh), base formula)
B -> 2 * h * mh * sh * F (B doubles)
```

N1 total unchanged by the correction: base N1 = 2h(mh + 3sh + mh*sh*F)
vs corrected N1 = 2h(mh + 2sh + 2*mh*sh*F); equal iff mh*F = 1, which
always holds in this branch (mh = 1, and F = 1 since M < S is forced).

CONFIRMED 2026-12 on three oracles, all matching the branch exactly:

| shape | mh | sh | I | W | B | N1 (formula = oracle) |
|---|---|---|---|---|---|---|
| 64x256 | 1 | 2 | 3 | 2 | 4 | 18 |
| 64x384 | 1 | 3 | 4 | 3 | 6 | 26 |
| 96x256 | 1 | 2 | 3 | 2 | 4 | 18 |

Oracles: `sdpa_1_64_256_64`, `sdpa_1_64_384_64`, `sdpa_1_96_256_64`.
Byte-level (re-decoded 2026-12, raw PE0.bin authoritative): blocks stay
contiguous I -> W -> B, no interleaving. The I block keeps the base count
mh + sh but splits its LW source across two regions: sh groups stage q
from 0x18xxx (dst 0x800/0xa00/..., u6 = 0x4080) and one M-tail group
reads the 0x2fxxx identity region (dst 0x00000, lw_num = M, u6 = 0x4040).
The extra groups that lift N1 from 12 to 18 are NOT extra I groups: they
are in B, which emits two sub-families of sh groups each:
B1 (lw_num = M, MM 128x128, dst stride 0x200, u6 = 0x4080) and
B2 (lw_num = 128, MM MxM, dst stride 4M, u6 = 0x8040). The earlier
"I gains sh extra identity-staging groups" phrasing mis-assigned these
sh B groups to I; W = sh was already correct.

## 6. Oracle examples

All frozen oracles (original 25 + 7 closure oracles from section 7),
observed pair counts (from PE0.bin) vs the laws. N2 column: observed =
formula on every row.

| oracle (h, M, S, d) | mh | sh | F | I | W | B | N1 obs | N1 law | N2 obs | N2 law |
|---|---|---|---|---|---|---|---|---|---|---|
| 1, 32, 128, 64 | 1 | 1 | 2 | 2 | 1 | 2 | 10 | 10 | 2 | 2 |
| 1, 64, 64, 64 | 1 | 1 | 1 | 2 | 1 | 1 | 8 | 8 | 2 | 2 |
| 1, 64, 128, 64 | 1 | 1 | 2 | 2 | 1 | 2 | 10 | 10 | 2 | 2 |
| 1, 64, 256, 64 | 1 | 2 | 1 | 3 | 2* | 4* | 18 | 18 | 4 | 4 |
| 1, 64, 384, 64 | 1 | 3 | 1 | 4 | 3* | 6* | 26 | 26 | 6 | 6 |
| 1, 96, 128, 64 | 1 | 1 | 2 | 2 | 1 | 2 | 10 | 10 | 2 | 2 |
| 1, 96, 256, 64 | 1 | 2 | 1 | 3 | 2* | 4* | 18 | 18 | 4 | 4 |
| 1, 100, 50, 64 | 1 | 1 | 2 | 2 | 1 | 2 | 10 | 10 | 2 | 2 |
| 1, 128, 64, 64 | 1 | 1 | 2 | 2 | 1 | 2 | 10 | 10 | 2 | 2 |
| 1, 128, 128, 32 | 1 | 1 | 1 | 2 | 1 | 1 | 8 | 8 | 2 | 2 |
| 1, 128, 128, 64 | 1 | 1 | 1 | 2 | 1 | 1 | 8 | 8 | 2 | 2 |
| 1, 128, 128, 128 | 1 | 1 | 1 | 2 | 1 | 1 | 8 | 8 | 2 | 2 |
| 1, 128, 192, 64 | 1 | 2 | 1 | 3 | 1 | 2 | 12 | 12 | 4 | 4 |
| 1, 128, 256, 64 | 1 | 2 | 1 | 3 | 1 | 2 | 12 | 12 | 4 | 4 |
| 1, 128, 384, 64 | 1 | 3 | 1 | 4 | 1 | 3 | 16 | 16 | 6 | 6 |
| 1, 136, 150, 64 | 2 | 2 | 1 | 4 | 2 | 4 | 20 | 20 | 8 | 8 |
| 1, 150, 200, 64 | 2 | 2 | 1 | 4 | 2 | 4 | 20 | 20 | 8 | 8 |
| 1, 192, 128, 64 | 2 | 1 | 2 | 3 | 1 | 4 | 16 | 16 | 4 | 4 |
| 1, 192, 192, 64 | 2 | 2 | 1 | 4 | 2 | 4 | 20 | 20 | 8 | 8 |
| 1, 200, 150, 64 | 2 | 2 | 2 | 4 | 2 | 8 | 28 | 28 | 8 | 8 |
| 1, 200, 192, 64 | 2 | 2 | 2 | 4 | 2 | 8 | 28 | 28 | 8 | 8 |
| 1, 200, 200, 64 | 2 | 2 | 1 | 4 | 2 | 4 | 20 | 20 | 8 | 8 |
| 1, 250, 200, 64 | 2 | 2 | 2 | 4 | 2 | 8 | 28 | 28 | 8 | 8 |
| 1, 256, 64, 64 | 2 | 1 | 2 | 3 | 1 | 4 | 16 | 16 | 4 | 4 |
| 1, 256, 128, 64 | 2 | 1 | 2 | 3 | 1 | 4 | 16 | 16 | 4 | 4 |
| 1, 256, 200, 64 | 2 | 2 | 2 | 4 | 2 | 8 | 28 | 28 | 8 | 8 |
| 1, 256, 256, 64 | 2 | 2 | 1 | 4 | 2 | 4 | 20 | 20 | 8 | 8 |
| 1, 256, 384, 64 | 2 | 3 | 1 | 5 | 2 | 6 | 26 | 26 | 12 | 12 |
| 1, 320, 256, 64 | 3 | 2 | 2 | 5 | 2 | 12 | 38 | 38 | 12 | 12 |
| 1, 384, 128, 64 | 3 | 1 | 2 | 4 | 1 | 6 | 22 | 22 | 6 | 6 |
| 1, 384, 256, 64 | 3 | 2 | 2 | 5 | 2 | 12 | 38 | 38 | 12 | 12 |
| 2, 128, 128, 64 | 1 | 1 | 1 | 4 | 2 | 2 | 16 | 16 | 4 | 4 |

\* M-partial branch (section 5): W = h*sh, B = 2*h*mh*sh*F; I unchanged.

The 16 distinct (effM, S) data points the N1 law was derived from:

```
(32,128)=10   (64,128)=10   (96,128)=10   (128,128)=8
(192,128)=16  (256,128)=16  (128,64)=10   (128,192)=12
(128,256)=12  (384,128)=22  (128,384)=16  (192,192)=20
(256,256)=20  (256,384)=26  (384,256)=38  (320,256)=38
```

Head folding: h=2, M=128 -> effM=256 gives the same N1 as (256,128)
with h=1 (16), and N2 = 2*2*1*1 = 4.

## 7. The 200x150 B-doubling (closed 2026-12)

**200x150 (both-partial, mh==sh==2).** M=200 (mh=2, remainder 72),
S=150 (sh=2, remainder 22). The base formula gave B = mh*sh*F = 4
(N1=20); the oracle shows B = 8 = 2*mh*sh (N1=28): the B-phase doubles
to 2 orientations (q@k^T AND k@q^T). The rule is closed: for mh>=2 the
B-phase doubles iff **M > S** (section 4). Eight oracles confirm
it (all h=1, d=64, compiled on-box, PE0 parsed):

| shape | Mrem | Srem | M vs S | B | N1 |
|---|---|---|---|---|---|
| 200x150 | 72 | 22 | > | 8 | 28 |
| 200x192 | 72 | 64 | > | 8 | 28 |
| 250x200 | 122 | 72 | > | 8 | 28 |
| 256x200 | 128 | 72 | > | 8 | 28 |
| 192x192 | 64 | 64 | = | 4 | 20 |
| 200x200 | 72 | 72 | = | 4 | 20 |
| 136x150 | 8 | 22 | < | 4 | 20 |
| 150x200 | 22 | 72 | < | 4 | 20 |

The doubling is an extra transposed B-orientation (rows in {128,Srem},
cols in {128,Mrem}) alongside the base q@k^T grid (rows in {128,Mrem},
cols in {128,Srem}); for M==S the two coincide and collapse to one.
256x200 shows M need not be partial (Mrem=128 = full tile) — M > S
alone triggers it. The mh==sh==1 branch (M != S) is confirmed by 100x50
(both partial, M != S -> B=2), which refutes the old XOR-partial rule.

### Other open items (not N1/N2 counts):
- Region law (DVE0 PSUM scratch base) is verified for the first
  region (`base = 0x42 + (M*S)//4096`) but the second-region delta
  (sum-reduce/normalize, delta in {0,2,4}) is not closed.
- The I/W/B group split is a counting model: in the M-partial branch
  the physical stream order is contiguous I-then-W-then-B (re-decoded
  2026-12 from raw PE0.bin); the earlier "extra identity-staging groups
  ahead of the W group" reading mis-assigned sh B groups to I.
  `N1 = 2*(I+W+B)` holds exactly.

## 8. Status in tools/sdpa_synth.py

- `n1_groups(h, M, S)` / `n2_pairs(h, M, S)` implement the laws above
  (F rule: M!=S for mh==sh==1, else M>S; M-partial branch).
- `VALIDATED` = {(1,128,128,64), (1,64,128,64), (1,256,128,64),
  (1,128,256,64), (1,128,128,32), (1,128,128,128), (2,128,128,64)} —
  the shapes whose full stream synthesis is byte-exact vs oracles.
  The synth functions are still template-clone (oracle byte copy);
  the N1/N2 laws are the structural model, not yet a full generator
  (mm_synth integration pending).
- Class-A status of the other engines: SP0 constant; DVE0/Pool0
  size-constant (template + field patch, region law verified);
  PE0/ACT0 structure varies with (h, M, S).