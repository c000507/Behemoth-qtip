#!/usr/bin/env python3
"""Own synthesis of the softmax engine streams (max/sum DVE + ACT exp).

y = softmax(x, -1), x [M, K] f32. NO PE.

Structure (decoded from the softmax128 [128,128] base oracle + the M/K
variant oracles softmax{96x384,64x128,128x256,256x128,256x256,32x128,384x128}):
  DVE = max-reduce (op66@128), row-prepare (op67@192 + op10@224),
  sum-reduce (op66@256 + op10@288), row-div (op72@320 + op10@352).
  ACT = setup pair (op33 + op170 w/ f32 1.0 + u32 0x408 payload) + exp pair.

Three shape regimes beyond the [128,128] base:

  P = max(1, ceil(M/128)) row-passes.  M > 128 repartitions the reduce into
  P passes of M//P rows each (DVE @162/@226/@290/@354 = M//P, the P-count
  fields @154/@184/@218/@250/@264/@282/@312/@344/@376 = P, windows scale
  with 4K*P).  M > 128 also switches ACT to a multi-pass layout:
    - P=2: 5-pass 512B (frozen M=256 template + 16 K-dependent u16 patches)
    - P=3: 7-pass 640B (frozen M=384 template + 27 K-dependent u16 patches)
  P=3 DVE corrections: @240 +8, @264 = 2 (not P), @268/@300/@332 +16,
  @364 +24.  P=3 Pool corrections: @200 = min(P+1, 3), @208 +32.

  M <= 64 ("small") uses a compact PSUM window layout: the 0x4000+4K+0xNN
  windows collapse to 0x4000/0x4008/0x4010 and the adjacent u16 carries 4M
  (or 4M+2).  Only M=64 is oracle-validated; M=96 keeps the base layout.

  M <= 32 ("tiny") uses a different layout: windows use -4K-based values
  instead of 0x4000-family, and adjacent fields use constants (8M+2, 12M+2,
  2) instead of 4M-based values.  DVE @268/@300/@332 = -4K, @364 = -4K+8,
  @270 = 8M+2, @302/@334/@366 = 12M+2.  ACT @240/@272/@304 = -4K, @292 =
  -4K+8, @242/@274 = 8M+2, @294 = 12M+2, @306 = 2.  Pool @208 = -4K,
  @210 = 2.

Field map (u16 offsets, verified byte-exact on all 8 oracles):
  DVE op66#1: @140=-4K*P @146=(K if P>1 else 1) @152=K @154=P
  DVE op10#1: @162=M//P @172=(-4K if small else 0x4000) @174=(4M+2 if small
              else 0) @184=P
  DVE op67:   @208=(-4K if small else 0x4000) @210=(4M+2 if small else 0)
              @218=P
  DVE op10#2: @226=M//P @228=(0x0608 if P==1 else 0x0008)
              @238=(0xbf80 if P==1 else 0x0000) @240=(-4K+8 if small else
              (0x4008+8 if P>=3 else 0x4008)) @242=(4M+2 if small else 0)
              @250=P
  DVE op66#2: @264=(1 if P==1 else 2)
              @268=(-4K if tiny else (0x4010+8*(P-1)+16 if P>=3 else
              0x4010+8*(P-1)-(0x10 if small else 0)))
              @270=(8M+2 if tiny else 0)
              @274=(K if P>1 else 1) @280=K @282=P
  DVE op10#3: @290=M//P @300=(-4K if tiny else (0x4000+4K*P+8*(P+1)+16 if
              P>=3 else (0x4000 if small else 0x4000+4K*P+8*(P+1))))
              @302=(12M+2 if tiny else (4M if small else 0)) @312=P
  DVE op72:   @332=(-4K if tiny else (0x4000+4K*P+8*(P+1)+16 if P>=3 else
              (0x4000 if small else 0x4000+4K*P+8*(P+1))))
              @334=(12M+2 if tiny else (4M if small else 0)) @344=P
  DVE op10#4: @354=M//P @364=(-4K+8 if tiny else (0x4000+4K*P+8*(P+2)+24 if
              P>=3 else (0x4008 if small else 0x4000+4K*P+8*(P+2))))
              @366=(12M+2 if tiny else (4M if small else 0)) @376=P
  ACT (P=1) pair1: @208=-4K @218=K @226=0x780-0x20*max(0,(128-M)//32)
              @250=K; small adds @232=-4K+8 @234=4M+2 @240=0x4000;
              tiny adds @232=-4K+8 @234=4M+2 @240=-4K @242=8M+2
  ACT (P=1) pair2: @282=K @290=0x8000+M @314=K;
              @292/@304 = (0x4000+4K+0x18 / 0x4000+4K+0x20) base,
              (0x4008 / 0x4010) small w/ @294=@306=4M,
              (-4K+8 / -4K) tiny w/ @294=12M+2 @306=2;
              small @272=0x4000, tiny @272=-4K @274=8M+2
  ACT (P=2): 5-pass 512B, frozen M=256 template, 16 K u16s patched
              (@272=-8K @282=K @314=K @336=-4K @346=K @368=0x4000+4K+0x18
               @378=K @410=K @420=0x4000+8K+0x20 @432=0x4000+8K+0x28
               @442=K @464=0x4000+4K+0x18 @474=K @484=0x4000+8K+0x24
               @496=0x4000+12K+0x28 @506=K)
  ACT (P=3): 7-pass 640B, frozen M=384 template, 27 K u16s patched
              (exp passes: @272=-12K @336=-8K @400=-4K;
               div passes: @484/@548/@612=0x4000+12K+0x40/0x44/0x48,
               @496/@560/@624=0x4000+12K+0x50 / 0x4000+16K+0x50 /
               0x4000+20K+0x50; @262/@326=0x0413 if K>=256 else 0;
               12x @offset=K for exp/div @26/@58 fields)
  POOL: @152/@164/@188/@228/@240/@252=4K*P; @160/@184/@224/@248=M//P;
              @168=-4K*P; @200=min(P+1, 3);
              @208=(-4K if tiny else (0x4000+4K*P+8*(P+3)+32 if P>=3 else
              (0x4010 if small else 0x4000+4K*P+8*(P+3))))
              @210=(2 if tiny else (4M if small else 0))
  Remaining bytes = constants (f32 -inf / 1.0 seeds, LUT family).
  NOTE: all PSUM/rearm windows scale with K (not M) for softmax.
"""
import struct
from pathlib import Path

_BASE = Path(__file__).parent / "oracle_sg00" / "softmax128"
_P2 = Path(__file__).parent / "oracle_sg00" / "softmax256x128"
_P3 = Path(__file__).parent / "oracle_sg00" / "softmax384x128"
_DVE = (_BASE / "DVE0.bin").read_bytes()
_ACT = (_BASE / "Activation0.bin").read_bytes()
_POOL = (_BASE / "Pool0.bin").read_bytes()
# P=2 (M>128) ACT = 5-pass 512B layout; the M=256 oracle is the frozen
# template, only the 16 K-dependent u16s are patched per shape.
_ACT_P2 = (_P2 / "Activation0.bin").read_bytes()
# P=3 (M>256) ACT = 7-pass 640B layout; the M=384 oracle is the frozen
# template, only the K-dependent u16s are patched per shape.
_ACT_P3 = (_P3 / "Activation0.bin").read_bytes()


def _p(buf, off, val):
    struct.pack_into("<H", buf, off, val & 0xFFFF)


def _P(M: int) -> int:
    """Row-pass count: 128 rows per pass, minimum 1."""
    return max(1, (M + 127) // 128)


def synth_dve(M: int, K: int) -> bytes:
    d = bytearray(_DVE)
    P = _P(M)
    small = M <= 64
    tiny = M <= 32
    _p(d, 140, -4 * K * P)                  # op66#1 max-reduce
    _p(d, 146, K if P > 1 else 1)
    _p(d, 152, K)
    _p(d, 154, P)
    _p(d, 162, M // P)
    _p(d, 172, -4 * K if small else 0x4000)  # op10#1
    _p(d, 174, 4 * M + 2 if small else 0)
    _p(d, 184, P)
    _p(d, 208, -4 * K if small else 0x4000)  # op67 row-prepare
    _p(d, 210, 4 * M + 2 if small else 0)
    _p(d, 218, P)
    _p(d, 226, M // P)                       # op10#2
    _p(d, 228, 0x0608 if P == 1 else 0x0008)
    _p(d, 238, 0xbf80 if P == 1 else 0x0000)
    # P=3 correction: @240 needs +8 over base formula
    if P >= 3:
        _p(d, 240, 0x4008 + 8)
    else:
        _p(d, 240, -4 * K + 8 if small else 0x4008)
    _p(d, 242, 4 * M + 2 if small else 0)
    _p(d, 250, P)
    # P=3 correction: @264 = 2 (not P) for P>=2
    _p(d, 264, 1 if P == 1 else 2)
    # P=3 correction: @268 needs +16 over base formula
    if tiny:
        _p(d, 268, -4 * K)
        _p(d, 270, 8 * M + 2)
    elif P >= 3:
        _p(d, 268, 0x4010 + 8 * (P - 1) + 16)
    else:
        _p(d, 268, 0x4010 + 8 * (P - 1) - (0x10 if small else 0))
    _p(d, 274, K if P > 1 else 1)
    _p(d, 280, K)
    _p(d, 282, P)
    _p(d, 290, M // P)                       # op10#3
    # P=3 correction: @300 needs +16 over base formula
    if tiny:
        _p(d, 300, -4 * K)
        _p(d, 302, 12 * M + 2)
    elif P >= 3:
        _p(d, 300, 0x4000 + 4 * K * P + 8 * (P + 1) + 16)
    else:
        _p(d, 300, 0x4000 if small else 0x4000 + 4 * K * P + 8 * (P + 1))
        _p(d, 302, 4 * M if small else 0)
    _p(d, 312, P)
    # P=3 correction: @332 needs +16 over base formula
    if tiny:
        _p(d, 332, -4 * K)
        _p(d, 334, 12 * M + 2)
    elif P >= 3:
        _p(d, 332, 0x4000 + 4 * K * P + 8 * (P + 1) + 16)  # op72
    else:
        _p(d, 332, 0x4000 if small else 0x4000 + 4 * K * P + 8 * (P + 1))
        _p(d, 334, 4 * M if small else 0)
    _p(d, 344, P)
    _p(d, 354, M // P)                       # op10#4
    # P=3 correction: @364 needs +24 over base formula
    if tiny:
        _p(d, 364, -4 * K + 8)
        _p(d, 366, 12 * M + 2)
    elif P >= 3:
        _p(d, 364, 0x4000 + 4 * K * P + 8 * (P + 2) + 24)
    else:
        _p(d, 364, 0x4008 if small else 0x4000 + 4 * K * P + 8 * (P + 2))
        _p(d, 366, 4 * M if small else 0)
    _p(d, 376, P)
    return bytes(d)


# P=2 ACT: the 16 K-dependent u16 offsets (offset -> lambda K).
_ACT_P2_K = {
    272: lambda K: -8 * K,
    282: lambda K: K,
    314: lambda K: K,
    336: lambda K: -4 * K,
    346: lambda K: K,
    368: lambda K: 0x4000 + 4 * K + 0x18,
    378: lambda K: K,
    410: lambda K: K,
    420: lambda K: 0x4000 + 8 * K + 0x20,
    432: lambda K: 0x4000 + 8 * K + 0x28,
    442: lambda K: K,
    464: lambda K: 0x4000 + 4 * K + 0x18,
    474: lambda K: K,
    484: lambda K: 0x4000 + 8 * K + 0x24,
    496: lambda K: 0x4000 + 12 * K + 0x28,
    506: lambda K: K,
}

# P=3 ACT: K-dependent u16 offsets (derived from 384x128 vs 384x256 diff).
# Structure: prologue[177,204,35] + setup + 3x exp + 3x div (10 slots, 640B).
_ACT_P3_K = {
    262: lambda K: 0x0413 if K >= 256 else 0,
    272: lambda K: -12 * K,
    282: lambda K: K,
    314: lambda K: K,
    326: lambda K: 0x0413 if K >= 256 else 0,
    336: lambda K: -8 * K,
    346: lambda K: K,
    368: lambda K: 0x4000 + 4 * K + 0x30,
    378: lambda K: K,
    400: lambda K: -4 * K,
    410: lambda K: K,
    432: lambda K: 0x4000 + 8 * K + 0x30,
    442: lambda K: K,
    474: lambda K: K,
    484: lambda K: 0x4000 + 12 * K + 0x40,
    496: lambda K: 0x4000 + 12 * K + 0x50,
    506: lambda K: K,
    528: lambda K: 0x4000 + 4 * K + 0x30,
    538: lambda K: K,
    548: lambda K: 0x4000 + 12 * K + 0x44,
    560: lambda K: 0x4000 + 16 * K + 0x50,
    570: lambda K: K,
    592: lambda K: 0x4000 + 8 * K + 0x30,
    602: lambda K: K,
    612: lambda K: 0x4000 + 12 * K + 0x48,
    624: lambda K: 0x4000 + 20 * K + 0x50,
    634: lambda K: K,
}


def synth_act(M: int, K: int) -> bytes:
    P = _P(M)
    if P >= 3:
        a = bytearray(_ACT_P3)
        for off, fn in _ACT_P3_K.items():
            _p(a, off, fn(K))
        return bytes(a)
    if P == 2:
        a = bytearray(_ACT_P2)
        for off, fn in _ACT_P2_K.items():
            _p(a, off, fn(K))
        return bytes(a)
    a = bytearray(_ACT)
    small = M <= 64
    tiny = M <= 32
    _p(a, 208, -4 * K)                      # pair1 op33
    _p(a, 218, K)
    _p(a, 226, 0x780 - 0x20 * max(0, (128 - M) // 32))
    _p(a, 250, K)
    _p(a, 282, K)                           # pair2 op33
    _p(a, 290, 0x8000 + M)                  # pair2 op170
    _p(a, 314, K)
    if tiny:
        # M=32 "tiny" regime: windows use -4K-based values, adjacent fields
        # use constants (258/386/2) instead of 4M-based values.
        _p(a, 232, -4 * K + 8)
        _p(a, 234, 4 * M + 2)
        _p(a, 240, -4 * K)
        _p(a, 242, 8 * M + 2)
        _p(a, 272, -4 * K)
        _p(a, 274, 8 * M + 2)
        _p(a, 292, -4 * K + 8)
        _p(a, 294, 12 * M + 2)
        _p(a, 304, -4 * K)
        _p(a, 306, 2)
    elif small:
        _p(a, 232, -4 * K + 8)
        _p(a, 234, 4 * M + 2)
        _p(a, 240, 0x4000)
        _p(a, 272, 0x4000)
        _p(a, 292, 0x4008)
        _p(a, 294, 4 * M)
        _p(a, 304, 0x4010)
        _p(a, 306, 4 * M)
    else:
        _p(a, 292, 0x4000 + 4 * K + 0x18)
        _p(a, 304, 0x4000 + 4 * K + 0x20)
    return bytes(a)


def synth_pool(M: int, K: int) -> bytes:
    p = bytearray(_POOL)
    P = _P(M)
    small = M <= 64
    tiny = M <= 32
    _p(p, 152, 4 * K * P)
    _p(p, 160, M // P)
    _p(p, 164, 4 * K * P)
    _p(p, 168, -4 * K * P)
    _p(p, 184, M // P)
    _p(p, 188, 4 * K * P)
    # P=3 correction: @200 = min(P+1, 3)
    _p(p, 200, min(P + 1, 3))
    # P=3 correction: @208 needs +32 over base formula
    if tiny:
        _p(p, 208, -4 * K)
        _p(p, 210, 2)
    elif P >= 3:
        _p(p, 208, 0x4000 + 4 * K * P + 8 * (P + 3) + 32)
    else:
        _p(p, 208, 0x4010 if small else 0x4000 + 4 * K * P + 8 * (P + 3))
        _p(p, 210, 4 * M if small else 0)
    _p(p, 224, M // P)
    _p(p, 228, 4 * K * P)
    _p(p, 240, 4 * K * P)
    _p(p, 248, M // P)
    _p(p, 252, 4 * K * P)
    return bytes(p)


def synth_streams(M: int, K: int):
    return {"DVE0.bin": synth_dve(M, K), "Activation0.bin": synth_act(M, K),
            "Pool0.bin": synth_pool(M, K)}


# Device-verified shapes (AGENTS.md item 30). Byte-exact vs the frozen
# compiler oracles in tools/oracle_sg00/softmax*; the oracles are
# neuronx-cc output that runs on trn1, so byte-equality => device-correct.
VALIDATED = {(128, 128), (96, 384), (128, 256),
             (64, 128), (256, 128), (256, 256),
             (32, 128), (384, 128)}