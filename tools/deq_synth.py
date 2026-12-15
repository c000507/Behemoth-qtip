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

M64 family: the compiler lowers M64 dequant into a DIFFERENT structure per K
(per-K buckets), NOT the M128 shape:
    K=192 -> M128-family structure (formula above, M=64). Byte-exact.
    K=128 -> identity/spill-reload lowering (PE 640B, SP 256B 2 descs,
             ACT 384B, exp_and_others act set, 3 def.json queues). Frozen
             bucket: tools/oracle_sg00/deq64x128.
    K=256 -> identity/spill-reload lowering (PE 1280B, SP 320B 3 descs,
             ACT 512B). Frozen bucket: tools/oracle_sg00/deq64x256.
  K=128/256 buckets are byte-copied (structure differs per K; no intra-bucket
  K formula derivable from a single oracle per bucket).

VALIDATED = {(128,128), (128,192), (128,256), (64,192), (64,128), (64,256)}.
Device: M128 128x{128,192,256} BIT-EXACT (prior). M64 device test pending.
"""
import struct
from pathlib import Path

_BASE = Path(__file__).parent / "oracle_sg00" / "dequant128"
_DVE = (_BASE / "DVE0.bin").read_bytes()
_ACT = (_BASE / "Activation0.bin").read_bytes()
_POOL = (_BASE / "Pool0.bin").read_bytes()
_PE = (_BASE / "PE0.bin").read_bytes()
_SP = (_BASE / "SP0.bin").read_bytes()

_STREAMS = ("DVE0.bin", "Activation0.bin", "Pool0.bin", "PE0.bin", "SP0.bin")

# M64 per-K buckets that use the distinct identity/spill-reload lowering.
# Value = oracle_sg00 dir name holding the frozen sg00 file set.
_M64_BUCKETS = {128: "deq64x128", 256: "deq64x256"}
_ORACLE = Path(__file__).parent / "oracle_sg00"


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


def _m64_bucket(K: int):
    """Frozen M64 bucket streams (identity/spill-reload lowering)."""
    base = _ORACLE / _M64_BUCKETS[K]
    return {fn: (base / fn).read_bytes() for fn in _STREAMS}


def m64_bucket_dir(K: int):
    """oracle_sg00 dir name for an M64 bucket K (None if M128-family)."""
    return _M64_BUCKETS.get(K)


def synth_streams(M: int, K: int):
    if M == 128:
        if K < 64 or K > 256 or K % 64:
            raise ValueError(f"M128 family K must be 64..256 mult 64; got {K}")
        return _m128_family(M, K)
    if M == 64:
        if K == 192:
            return _m128_family(M, K)
        if K in _M64_BUCKETS:
            return _m64_bucket(K)
        raise ValueError(f"M64 bucket K in {{128,192,256}}; got {K}")
    raise ValueError(f"dequant synth families M in {{64,128}}; got M={M}")


VALIDATED = {(128, 128), (128, 192), (128, 256),
             (64, 128), (64, 192), (64, 256)}