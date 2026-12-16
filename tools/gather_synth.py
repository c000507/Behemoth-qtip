#!/usr/bin/env python3
"""Own synthesis of the row-gather (embed / select_rows) engine streams.

y[M, K] = table[indices[M], :], table [N, K] f32, indices [M] int32.

jnp.take lowers to the pool-indirect gather path (memory 34): 3x op212
PSEUDO_DMA_DIRECT2D staging descs + op160/op65/op167(MOVE)/op218
(PSEUDO_EXTENSION)/op164 in Pool; DVE does op73 memset + op67/op70/op232 +
op160 + op83 index-math + op3. PE0/SP0/Activation0 are shape-invariant.

Cloned from the gather256x128x64 [N=256, K=128, M=64] oracle. The shape
dependence splits into three independent groups (byte-diff proven):

  N fields:  DVE u32@168 = N;  DVE f32@488 = N-1;  POOL u32@352 = N-1
  K fields:  DVE u16@664/696/730/762 = K;  POOL u32@408 = u16@420 =
             u16@444 = 4K;  POOL u32@460 = N*K*4;  POOL u16@549 = @561 =
             K//64;  POOL u16@573 = 0x0a00 | (K//64)
  M fields:  DVE u8@162/226/290/354/418/482/610/674/738 = M;
             POOL u16@160/184/416/440/544/568 = M;  POOL u16@271 =
             0xf800 | M;  plus the SB-allocator artifacts below.

  SB-allocator artifacts (depend on M ONLY; K/N diffs exclude them). The
  compiler's scratch allocator places the gather control/descriptor block at
  a step-function base A(M) = {16,32:0x4018, 64:0x4020, 96,128:0x4028}; the
  packed descriptor words and SB-address low bytes track it. Not a closed
  formula -> per-M lookup table (the clean M family):
    DVE u32@432 = @592 = PACK_A[M];  u32@684 = @752 = PACK_B[M]
    DVE @496 = @616 = A(M) lo;  @499 = @619 = hi;  @624 = @720 = (A+8) lo
    DVE @652 = (A+0x10) lo
    POOL u16@424 = A(M)+0x10;  u32@528 = desc2 packed

M=256 lowers to a DISTINCT third code path (DVE 832B / Pool 768B, longer
streams, different descriptor packing) - guarded out; needs its own oracle.

VALIDATED = the 8 byte-exact shapes below (device-green set is a subset).
"""
import struct
from pathlib import Path

_BASE = Path(__file__).parent / "oracle_sg00" / "gather256x128x64"
_DVE = (_BASE / "DVE0.bin").read_bytes()
_POOL = (_BASE / "Pool0.bin").read_bytes()
_ACT = (_BASE / "Activation0.bin").read_bytes()
_PE = (_BASE / "PE0.bin").read_bytes()
_SP = (_BASE / "SP0.bin").read_bytes()

# --- per-M SB-allocator artifact lookup (clean M family) ---
_PACK_A = {16: 0x00804018, 32: 0x00804018, 64: 0x01004018,
           96: 0x00004020, 128: 0x00004020}          # DVE @432/@592
_PACK_B = {16: 0x00804020, 32: 0x00804020, 64: 0x01004028,
           96: 0x00004238, 128: 0x00004238}          # DVE @684/@752
_A_LO   = {16: 0x18, 32: 0x18, 64: 0x20, 96: 0x28, 128: 0x28}   # A(M) lo
_A_HI   = {16: 0x01, 32: 0x01, 64: 0x00, 96: 0x00, 128: 0x00}
_A8_LO  = {16: 0x20, 32: 0x20, 64: 0x28, 96: 0x30, 128: 0x30}   # (A+8) lo
_A10_LO = {16: 0x28, 32: 0x28, 64: 0x30, 96: 0x38, 128: 0x38}   # (A+0x10) lo
_A10    = {16: 0x4028, 32: 0x4028, 64: 0x4030, 96: 0x4038, 128: 0x4038}
_D2     = {16: 0x00804020, 32: 0x00804020, 64: 0x01004028,
           96: 0x00004238, 128: 0x00004238}          # POOL desc2 packed

_CLEAN_M = (16, 32, 64, 96, 128)


def _pu16(b, o, v):
    struct.pack_into("<H", b, o, v & 0xFFFF)


def _pu32(b, o, v):
    struct.pack_into("<I", b, o, v & 0xFFFFFFFF)


def _pf32(b, o, v):
    struct.pack_into("<f", b, o, v)


def synth_streams(N: int, K: int, M: int):
    """Clone the gather256x128x64 base + patch N/K/M fields."""
    if M not in _CLEAN_M:
        raise ValueError(
            f"gather synth: clean-M family M in {_CLEAN_M}; got M={M} "
            "(M=256 is a distinct code path, needs its own oracle)")
    if K <= 0 or K % 64 or N <= 0:
        raise ValueError(f"gather synth: N,K must be positive, K mult 64; "
                         f"got N={N} K={K}")
    d = bytearray(_DVE)
    p = bytearray(_POOL)

    # --- N ---
    _pu32(d, 168, N)
    _pf32(d, 488, float(N - 1))
    _pu32(p, 352, N - 1)
    # --- K ---
    for o in (664, 696, 730, 762):
        _pu16(d, o, K)
    _pu32(p, 408, 4 * K)
    _pu16(p, 420, 4 * K)
    _pu16(p, 444, 4 * K)
    _pu32(p, 460, N * K * 4)
    _pu16(p, 549, K // 64)
    _pu16(p, 561, K // 64)
    _pu16(p, 573, 0x0A00 | (K // 64))
    # --- M scalars ---
    for o in (162, 226, 290, 354, 418, 482, 610, 674, 738):
        d[o] = M & 0xFF
    for o in (160, 184, 416, 440, 544, 568):
        _pu16(p, o, M)
    _pu16(p, 271, 0xF800 | (M & 0xFF))
    # --- M SB-allocator artifacts ---
    _pu32(d, 432, _PACK_A[M]); _pu32(d, 592, _PACK_A[M])
    _pu32(d, 684, _PACK_B[M]); _pu32(d, 752, _PACK_B[M])
    d[496] = _A_LO[M]; d[499] = _A_HI[M]
    d[616] = _A_LO[M]; d[619] = _A_HI[M]
    d[624] = _A8_LO[M]; d[652] = _A10_LO[M]; d[720] = _A8_LO[M]
    _pu16(p, 424, _A10[M]); _pu32(p, 528, _D2[M])

    return {"DVE0.bin": bytes(d), "Pool0.bin": bytes(p),
            "Activation0.bin": bytes(_ACT), "PE0.bin": bytes(_PE),
            "SP0.bin": bytes(_SP)}


# (N, K, M) byte-exact vs the frozen oracles; device-green subset noted.
VALIDATED = {(256, 128, 16), (256, 128, 32), (256, 128, 64),
             (256, 128, 96), (256, 128, 128), (256, 256, 64),
             (512, 128, 64), (512, 256, 64)}


def validated(N: int, K: int, M: int) -> bool:
    return (N, K, M) in VALIDATED