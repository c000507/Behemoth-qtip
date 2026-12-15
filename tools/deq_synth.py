#!/usr/bin/env python3
"""Own synthesis of the dequant engine streams (PE cast + DVE s-broadcast).

y = q.cast(f32) * s[None, :], q uint8 [M, K], s f32 [K].

TWO FAMILIES, separated by an oracle byte-diff:

M128 family (dequant128 [128,128] template; K from dq128x256 [128,256] diff,
M from deq64x192 [64,192] diff; ACT/SP invariant):
  K fields:
    DVE:  u16@272 = -K, u16@282 = K, u16@298 = K, u16@314 = K
    POOL: @164 = @188 = @292 = @304 = @316 = 4K; @168 = -5K;
          @216 = @228 = @252 = K; @232 = -K
    PE0:  u16@272 = -5K, u16@282 = K, u16@314 = K (PE0 differs from DVE!)
  M fields (K-independent; no-op at M=128, the template already holds them):
    DVE:  u16@270 = M*256 + 6
    POOL: @224 = @248 = @288 = @312 = M
    PE0:  @208 = 0x4000 + 4*(M-1); @218 = M; @230 = @294 = M*256 + 1
  Byte-exact vs dequant128 (128,128), dq128x256 (128,256), deq64x192 (64,192).

M64 K128/K256: the COMPILER lowers these two shapes into a distinct
identity/spill-reload structure (frozen buckets tools/oracle_sg00/
deq64x{128,256}, reference only). Our emitter synthesizes the M128-family
structure for them too - the formula is shape-generic and M64 K192 (also
compiler M128-family) proves the structure at M=64.

VALIDATED = {(128,128), (128,192), (128,256), (64,128), (64,192), (64,256)}.
Device: M128 128x{128,192,256} BIT-EXACT (prior); M64 64x{128,192,256}
BIT-EXACT via the M128-family synthesis (2026-12-16).
"""
import struct
from pathlib import Path

_BASE = Path(__file__).parent / "oracle_sg00" / "dequant128"
_DVE = (_BASE / "DVE0.bin").read_bytes()
_ACT = (_BASE / "Activation0.bin").read_bytes()
_POOL = (_BASE / "Pool0.bin").read_bytes()
_PE = (_BASE / "PE0.bin").read_bytes()
_SP = (_BASE / "SP0.bin").read_bytes()


def _p(buf, off, val):
    struct.pack_into("<H", buf, off, val & 0xFFFF)


def _m128_family(M: int, K: int):
    """M128-family streams: dequant128 template + K patches + M patches.

    M patches are no-ops at M=128 (template already carries them).
    """
    d = bytearray(_DVE)
    p = bytearray(_POOL)
    e = bytearray(_PE)
    # --- K fields ---
    _p(d, 272, -K)
    _p(d, 282, K)
    _p(d, 298, K)
    _p(d, 314, K)
    for off in (164, 188, 292, 304, 316):
        _p(p, off, 4 * K)
    _p(p, 168, -5 * K)
    _p(p, 216, K)
    _p(p, 228, K)
    _p(p, 232, -K)
    _p(p, 252, K)
    _p(e, 272, -5 * K)
    _p(e, 282, K)
    _p(e, 314, K)
    # --- M fields (K-independent) ---
    _p(d, 270, M * 256 + 6)
    for off in (224, 248, 288, 312):
        _p(p, off, M)
    _p(e, 208, 0x4000 + 4 * (M - 1))
    _p(e, 218, M)
    _p(e, 230, M * 256 + 1)
    _p(e, 294, M * 256 + 1)
    return {"DVE0.bin": bytes(d), "Activation0.bin": bytes(_ACT),
            "Pool0.bin": bytes(p), "PE0.bin": bytes(e), "SP0.bin": bytes(_SP)}


def synth_streams(M: int, K: int):
    if M == 128:
        if K < 64 or K > 256 or K % 64:
            raise ValueError(f"M128 family K must be 64..256 mult 64; got {K}")
        return _m128_family(M, K)
    if M == 64:
        if K in (128, 192, 256):
            return _m128_family(M, K)
        raise ValueError(f"M64 family K in {{128,192,256}}; got {K}")
    raise ValueError(f"dequant synth families M in {{64,128}}; got M={M}")


VALIDATED = {(128, 128), (128, 192), (128, 256),
             (64, 128), (64, 192), (64, 256)}