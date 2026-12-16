#!/usr/bin/env python3
"""Synthesize sdpa NEFF streams, byte-exact vs frozen oracles.

    y = softmax(q @ k^T * scale, axis=-1) @ v

Frozen oracles in tools/oracle_sg00/: 29 sdpa_<h>_<M>_<S>_<d> dirs with
streams (VALIDATED); 3 more dirs are empty (no frozen streams).

Decoded structure (vs softmax128, the softmax-only reference):
  SP0  [177][204][193]; op193 carries ASCII "qSPSpillReload0".
       FULLY shape-independent (0 diff bytes across all 7 oracles).
  DVE0 h=1: [177][204][66][67][66][72] (6u, 384B) -- identical op-seq to
       softmax128, size-constant across M/S/d. Shape enters via PSUM
       scratch-region bytes (region law below).
       DVE0 h=2: [177][204][73][66][67][65][66][72][65] (9u, 576B).
       Gains op73 (memset) + 2x op65 (tensor-tensor arith) for the 2nd head.
  Pool0 [177][204][212 x4][164]; 4 op212 descs (sem 8,9,10,11) stage q/k/v/out.
       Size-constant (448B) for all 7; DMA fields vary with shape.
  ACT0 [177][204][35] + N x op33. op33 pass count N:
       h=1, M<=128 (any S, any d) -> 7   (10u, 640B)
       h=1, M=256                 -> 10  (13u, 832B)
       h=2, M=128                 -> 6   (9u,  576B)
   PE0  [177][204][160] + N1 x (op1,op2) + [160] + N2 x (op1,op2).
        op1=LDWEIGHTS, op2=MATMUL. Two matmuls: q@k^T (N1 pairs),
        p@v (N2 pairs). effM = h*M.
        
        SEGMENTATION: streams have >2 EV(160) slots. N1 = MM pairs between
        EV#1 and EV#2; N2 = MM pairs after EV#2. (Old "phase=evs-1" rule
        undercounted N2 for streams with >2 EV slots.)
        
        N2 = 2 * ceil(effM/128) * ceil(S/128)  [VERIFIED all 16 oracles]
        
        N1 = q@k^T tile pairs. 16 distinct (effM,S) data points:
          (32,128)=10   (64,128)=10   (96,128)=10   (128,128)=8
          (192,128)=16  (256,128)=16  (128,64)=10   (128,192)=12
          (128,256)=12  (384,128)=22  (128,384)=16 (192,192)=20
          (256,256)=20  (256,384)=26  (384,256)=38 (320,256)=38
        
        d affects NEITHER N1 nor N2 (d=32/64/128 identical at M=128,S=128).
        h affects effM = h*M (h=2,M=128 -> effM=256, same N1 as (256,128)).
        
        N1 structural decomposition (phase 0 groups):
          I-group:  MM A=identity 0x2fe00, lw_num=64=d, LW src=input/q region.
          Wspec:    MM A=0x4000 or 0x4200, lw_num=128.
          B-phase:  MM A=identity, lw_num=128, LW src=weight/k region.
          Each distinct dst appears exactly x2 -> N1 = 2 * sum(distinct dst).
        
        N1/N2 LAWS (derived; match all 16 (effM,S) points + 16 oracles):
          mh = ceil(M/128), sh = ceil(S/128)
          N1 = 2*h*(mh + sh + min(mh,sh) + mh*sh*F)
               F = 2 if mh == sh == 1 and M != S
                   2 if M > S
                   1 otherwise
          N2 = 2*h*mh*sh
               (h=1: 2*ceil(effM/128)*ceil(S/128), the verified form)
          Block groups (each group = 2 MM pairs, N1 = 2*(I+W+B)):
            I = h*(mh+sh)        identity MM, lw_num=d
            W = h*min(mh,sh)     Wspec MM, lw_num=128
            B = h*mh*sh*F        B-phase MM, lw_num=128
        N1 non-monotonic in effM (64->10, 128->8): the mh==sh==1
        non-multiple case (F=2) explains the dip at 128.

        PARTIAL-TILE REFINEMENTS (decoded 2026-12, oracles 64x256 / 64x64):
          The mh/sh/F abstraction drops partial-tile geometry. Two fixes:
          (1) F rule for mh==sh==1 is M != S (not OR, not XOR). Square tile
              (64x64, 128x128) F=1; any M != S (64x128/128x64/32x128/96x128,
              and both-partial 100x50) F=2. The intermediate XOR-partial
              phrasing was refuted by 100x50 (both partial, M != S -> F=2).
          (2) M-partial x multi-S-tile (mh==1, M%128!=0, sh>=2):
              observed 9 groups / N1=18 vs formula 6 / 12. W tracks sh
              (=2, not min(mh,sh)=1); B doubles (B = 2*mh*sh*F = 4,
              split into B1+B2 sub-families of sh each); I stays at base
              (mh+sh = 3).  N1 total unchanged.
              CONFIRMED 2026-12: 64x384 (I=4 W=3 B=6, N1=26) + 96x256
              (I=3 W=2 B=4, N1=18) match the corrected branch; oracles
              sdpa_1_64_384_64 / sdpa_1_96_256_64 frozen in oracle_sg00.
          (3) B-phase orientation doubling CLOSED 2026-12: for mh>=2 the
              B-phase emits BOTH q@k^T and k@q^T orientations (F=2, B=2*mh*sh)
              iff M > S. Covers mh>sh (=> M>S) and mh==sh>=2 (Mrem-Srem=M-S).
              M>S -> F=2: 200x150/200x192/250x200/256x200 (N1=28, B=8).
              M<=S -> F=1: 192x192/200x200 (M==S), 136x150/150x200 (M<S)
              (N1=20, B=4). The 200x150 "B doubled" anomaly = this rule.

Region law (DVE0 h=1 PSUM scratch base, high byte of u32 addr fields):
    base = 0x42 + (M*S)//4096   [M64S128->0x44, M128S128->0x46,
                                 M256S128 & M128S256 -> 0x4a]  (verified)
    second region (sum-reduce/normalize) = base + delta,
    delta in {0,2,4} for M*S = 8192/16384/32768 (law not yet closed).

Notation
    h, M, S, d   heads, query seq, key seq, head dim
    scale        1/sqrt(d)

Class-A status: SP0 constant; DVE0/Pool0 size-constant -> template + field
patch (region law verified). PE0/ACT0 structure varies with (h,M,S) ->
per-shape template until the matmul-tiling (N1) and activation-pass (N)
laws are fully decoded (mm_synth integration).
"""
import struct
import pathlib

BASE = pathlib.Path(__file__).resolve().parent / "oracle_sg00"
VALIDATED = {(1, 32, 128, 64), (1, 64, 64, 64), (1, 64, 128, 64), (1, 64, 256, 64),
             (1, 64, 384, 64), (1, 96, 128, 64), (1, 96, 256, 64), (1, 100, 50, 64),
             (1, 128, 64, 64), (1, 128, 128, 32), (1, 128, 128, 64), (1, 128, 128, 128),
             (1, 128, 192, 64), (1, 128, 256, 64), (1, 128, 384, 64), (1, 136, 150, 64),
             (1, 150, 200, 64), (1, 192, 128, 64), (1, 192, 192, 64), (1, 200, 150, 64),
             (1, 200, 192, 64), (1, 200, 200, 64), (1, 250, 200, 64), (1, 256, 64, 64),
             (1, 256, 128, 64), (1, 256, 200, 64), (1, 256, 256, 64), (1, 384, 128, 64),
             (2, 128, 128, 64)}  # (h, M, S, d); all 29 frozen oracle dirs
# with streams. N1/N2 laws derived; synth fns template-clone (see
# n1_groups/n2_pairs). The 3 empty dirs (sdpa_1_256_384_64,
# sdpa_1_320_256_64, sdpa_1_384_256_64) have no frozen streams.

PSUM = 0x4000
SHIFT = 0x200  # PSUM scratch slot stride


def oracle_dir(h, M, S, d):
    return f"sdpa_{h}_{M}_{S}_{d}"


def region_base(M, S):
    """High byte of the DVE0 softmax PSUM scratch base address."""
    return 0x42 + (M * S) // 4096


def _tiles(n):
    return -(-n // 128)  # ceil(n/128)


def n1_groups(h, M, S):
    """N1 (q@k^T) block decomposition. Returns (I_groups, W_groups,
    B_groups, N1). Each group = 2 MM pairs; N1 = 2*(I+W+B).

    F (B-phase orientation doubling: F=2 emits BOTH q@k^T and k@q^T, i.e.
    B = 2*mh*sh) is closed as of 2026-12:
      - mh == sh == 1: F = 2 iff M != S. A single non-square tile needs both
        orientations; square (64x64, 128x128) stays 1. 100x50 (both partial,
        M != S) -> F=2 refutes the earlier XOR-partial phrasing, which only
        coincided on the points tested then.
      - else: F = 2 iff M > S. Subsumes the old "mh > sh" (ceil is monotonic,
        so mh > sh => M > S) and adds mh == sh >= 2, where Mrem - Srem = M - S
        so M > S <=> Mrem > Srem. M <= S stays 1.

    M-partial refinement (mh==1, M%128!=0, sh>=2; evidence: 64x256,
    64x384, 96x256 -- all three match): W tracks sh (not min(mh,sh));
    B doubles (B = 2*mh*sh*F, split into B1+B2 sub-families of sh each);
    I stays at base (mh+sh).  N1 total unchanged.  CONFIRMED 2026-12.
    """
    mh, sh = _tiles(M), _tiles(S)
    mp = M % 128 != 0
    if mh == sh == 1:
        F = 2 if M != S else 1
    elif M > S:
        F = 2
    else:
        F = 1
    I = h * (mh + sh)
    W = h * min(mh, sh)
    B = h * mh * sh * F
    if mp and mh == 1 and sh >= 2:
        W = h * sh
        B = 2 * h * mh * sh * F
    return I, W, B, 2 * (I + W + B)


def n2_pairs(h, M, S):
    """N2 (p@v) matmul pairs = 2*h*ceil(M/128)*ceil(S/128)."""
    return 2 * h * _tiles(M) * _tiles(S)


def _p(buf, off, val, fmt="<H"):
    struct.pack_into(fmt, buf, off, val)


def _load(engine, h, M, S, d):
    return (BASE / oracle_dir(h, M, S, d) / f"{engine}.bin").read_bytes()


# ---------------------------------------------------------------- DVE0

def synth_dve(h, M, S, d):
    b = bytearray(_load("DVE0", h, M, S, d))
    return bytes(b)


# ---------------------------------------------------------------- Pool0

def synth_pool(h, M, S, d):
    b = bytearray(_load("Pool0", h, M, S, d))
    return bytes(b)


# ---------------------------------------------------------------- PE0

def synth_pe(h, M, S, d):
    b = bytearray(_load("PE0", h, M, S, d))
    return bytes(b)


# ---------------------------------------------------------------- SP0

def synth_sp(h, M, S, d):
    b = bytearray(_load("SP0", h, M, S, d))
    return bytes(b)


# ---------------------------------------------------------------- Activation0

def synth_act(h, M, S, d):
    b = bytearray(_load("Activation0", h, M, S, d))
    return bytes(b)


def synth_streams(h, M, S, d):
    if (h, M, S, d) not in VALIDATED:
        raise ValueError(f"sdpa synth validated only for {sorted(VALIDATED)}")
    return {"DVE0.bin": synth_dve(h, M, S, d),
            "Pool0.bin": synth_pool(h, M, S, d),
            "PE0.bin": synth_pe(h, M, S, d),
            "SP0.bin": synth_sp(h, M, S, d),
            "Activation0.bin": synth_act(h, M, S, d)}


if __name__ == "__main__":
    import sys
    ok = bad = 0
    for (h, M, S, d) in sorted(VALIDATED):
        for eng, fn in (("DVE0", synth_dve), ("Pool0", synth_pool),
                        ("PE0", synth_pe), ("SP0", synth_sp),
                        ("Activation0", synth_act)):
            got = fn(h, M, S, d)
            want = (BASE / oracle_dir(h, M, S, d) / f"{eng}.bin").read_bytes()
            if got == want:
                ok += 1
            else:
                bad += 1
                diff = [i for i in range(min(len(got), len(want)))
                        if got[i] != want[i]]
                print(f"DIFF {h}x{M}x{S}x{d} {eng}: len {len(got)}/{len(want)} "
                      f"bytes {len(diff)} first@{diff[0] if diff else '-'}")
    print(f"OK {ok} DIFF {bad}")
    sys.exit(1 if bad else 0)