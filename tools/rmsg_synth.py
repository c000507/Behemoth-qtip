#!/usr/bin/env python3
"""Synthesize 2-output rms (rmsg) NEFF streams, byte-exact vs frozen oracles.

    y0 = x * rsqrt(mean(x^2, axis=-1) + eps)
    y1 = x * g   * rsqrt(mean(x^2, axis=-1) + eps)

Derived from 8 oracles in tools/oracle_sg00/: rmsg128, rmsg256x128,
rmsg384x128, rmsg512x128, rmsg128x256, rmsg128x384, rmsg128x512,
rmsg256x256.

Notation
    M, K    tile dims, multiples of 128
    P       M // 128
    N       M * K // 128        scaling unit (NOT max(M,K))
    g,q     (P-1)//2, (P+1)//2
    A,B,C   0x10+8g, A+8q, A+0x10q
    SHIFT   0x200               rmsg g-vector PSUM region
    PSUM    0x4000

Family A: DVE0 448B (7u, has op160), Pool0 576B (9u)
Family B: DVE0 384B (6u, no op160),  Pool0 640B (10u, extra op160)
          B iff P*Q >= 4, or (P*Q >= 3 and P >= 2)
          == N >= 512, or (N == 384 and P >= 2)
Templates: A -> rmsg128, B -> rmsg256x256 (family-fixed, shape-independent).
"""
import struct
import pathlib

BASE = pathlib.Path(__file__).resolve().parent / "oracle_sg00"
VALIDATED = {(128, 128), (256, 128), (384, 128), (512, 128),
             (128, 256), (128, 384), (128, 512), (256, 256)}

PSUM = 0x4000
SHIFT = 0x200


def dims(M, K):
    P = M // 128
    N = M * K // 128
    g = (P - 1) // 2
    q = (P + 1) // 2
    A = 0x10 + 8 * g
    return dict(M=M, K=K, P=P, N=N, g=g, q=q,
                A=A, B=A + 8 * q, C=A + 0x10 * q)


def family(M, K):
    """B iff N >= 512, or N == 384 with P >= 2.  Fits all 8 frozen oracles."""
    P, Q = M // 128, K // 128
    pq = P * Q
    return "B" if (pq >= 4 or (pq >= 3 and P >= 2)) else "A"


def _p(buf, off, val, fmt="<H"):
    struct.pack_into(fmt, buf, off, val)


TMPL = {"A": "rmsg128", "B": "rmsg256x256"}


def _load(engine, M, K):
    """Family-fixed template -- independent of the target shape."""
    return (BASE / TMPL[family(M, K)] / f"{engine}.bin").read_bytes()


# ---------------------------------------------------------------- DVE0

def synth_dve(M, K):
    d = dims(M, K)
    P, N, K_ = d["P"], d["N"], d["K"]
    fam = family(M, K)
    b = bytearray(_load("DVE0", M, K))

    # u4 = op66 TENSOR_REDUCE_ARITH
    u4 = 4 * 64
    _p(b, u4 + 12, 0x4208)
    _p(b, u4 + 18, 1 if P == 1 else K_)
    _p(b, u4 + 24, K_)
    _p(b, u4 + 26, P)
    _p(b, u4 + 44, PSUM + 4 * N + SHIFT + 8)
    _p(b, u4 + 56, P)

    # last unit = op65 TENSOR_TENSOR_ARITH
    last = (6 if fam == "A" else 5)
    u = last * 64
    _p(b, u + 16, -4 * N, "<h")
    _p(b, u + 26, N)
    _p(b, u + 38, 1 if P == 1 else 0)
    _p(b, u + 42, K_)
    _p(b, u + 44, P)
    _p(b, u + 48, PSUM + 8 * N + d["C"] + SHIFT)
    _p(b, u + 58, N)
    return bytes(b)


# ---------------------------------------------------------------- Pool0

def synth_pool(M, K):
    d = dims(M, K)
    P, N, K_ = d["P"], d["N"], d["K"]
    fam = family(M, K)
    b = bytearray(_load("Pool0", M, K))
    n4 = 4 * N
    sem9_off = -(4 * N + 4 * K_ + (8 * N if P > 1 else 0))

    descs = {}
    for i in range(len(b) // 64):
        s = b[i * 64:(i + 1) * 64]
        if s[0] == 212:
            descs[struct.unpack_from("<H", s, 12)[0]] = i * 64

    # sem8 = x input
    o = descs[0x0800]
    for f in (24, 36, 60):
        _p(b, o + f, n4)
    _p(b, o + 40, -n4, "<h")

    # sem9 = g input
    o = descs[0x0900]
    _p(b, o + 36, 4 * K_)
    _p(b, o + 40, sem9_off, "<h")
    _p(b, o + 60, 4 * K_)

    # op67 scalar mul
    for i in range(len(b) // 64):
        if b[i * 64] == 67:
            o = i * 64
            _p(b, o + 16, PSUM + n4 + SHIFT + d["A"])
            _p(b, o + 26, P)
            _p(b, o + 48, PSUM + n4 + d["B"] + SHIFT)
            _p(b, o + 58, P)
            break

    # sem10 = y0 output, sem11 = y1 output
    y0 = PSUM + 4 * N + d["C"] + SHIFT
    for sem, addr in ((0x0A00, y0), (0x0B00, y0 + 8 * N)):
        o = descs[sem]
        _p(b, o + 16, addr)
        for f in (36, 48, 60):
            _p(b, o + f, n4)
    return bytes(b)


# ---------------------------------------------------------------- PE0

def synth_pe(M, K):
    d = dims(M, K)
    P, N, K_ = d["P"], d["N"], d["K"]
    b = bytearray(_load("PE0", M, K))
    off = -(4 * N + 4 * K_ + (8 * N if P > 1 else 0))
    u4 = 4 * 64
    _p(b, u4 + 16, off, "<h")
    _p(b, u4 + 26, K_)
    _p(b, u4 + 58, K_)
    return bytes(b)


# ---------------------------------------------------------------- Activation0

def _ypass(o, j, P, fam):
    """(wait_mode, wait_idx, upd_mode, upd_idx, semval) for output o pass j."""
    last = (j == P - 1)
    upd = (0x13, 0x04) if last else (0, 0)
    if o == 0:
        return ((5, 3) if j == 0 else (0, 0)) + upd + (1 if j == 0 else 0,)
    a1 = (j == 0 and fam == "A")
    return ((5, 6) if a1 else (0, 0)) + upd + (4 if a1 else 0,)


def synth_act(M, K, eps=1e-6):
    d = dims(M, K)
    P, N, K_ = d["P"], d["N"], d["K"]
    fam = family(M, K)
    src = _load("Activation0", M, K)
    head = bytearray(src[:6 * 64])

    # u4 setup
    _p(head, 4 * 64 + 16, -4 * N, "<h")
    _p(head, 4 * 64 + 26, N)
    _p(head, 4 * 64 + 36, 1.0, "<f")
    _p(head, 4 * 64 + 40, 16384, "<I")
    _p(head, 4 * 64 + 58, N)

    # u5 sqrt/div
    _p(head, 5 * 64 + 16, PSUM + 4 * N + SHIFT + 8)
    _p(head, 5 * 64 + 26, P)
    _p(head, 5 * 64 + 36, 1.0 / K_, "<f")
    _p(head, 5 * 64 + 40, eps, "<f")
    _p(head, 5 * 64 + 48, PSUM + 4 * N + SHIFT + d["A"])
    _p(head, 5 * 64 + 58, P)

    out = bytearray(head)

    # y-pass templates come from the family template's own P
    Pt = (len(src) // 64 - 6) // 2
    y0t = bytearray(src[6 * 64:7 * 64])
    y1t = bytearray(src[6 * 64 + Pt * 64:6 * 64 + (Pt + 1) * 64])

    for o in (0, 1):
        for j in range(P):
            t = bytearray(y0t if o == 0 else y1t)
            wm, wi, um, ui, sv = _ypass(o, j, P, fam)
            t[4], t[5] = wm, wi
            t[6], t[7] = um, ui
            t[8] = sv
            _p(t, 16, (-4 * N + 4 * K_ * j) if o == 0
               else (PSUM + 8 * N + d["C"] + SHIFT + 4 * K_ * j), "<h")
            _p(t, 26, K_)
            _p(t, 36, PSUM + 4 * N + d["B"] + SHIFT + 4 * j)
            y0c = PSUM + 4 * N + d["C"] + SHIFT + 4 * K_ * j
            _p(t, 48, y0c if o == 0 else y0c + 8 * N)
            _p(t, 58, K_)
            out += t
    return bytes(out)


def synth_streams(M, K, eps=1e-6):
    if (M, K) not in VALIDATED:
        raise ValueError(f"rmsg synth validated only for {sorted(VALIDATED)}")
    return {"DVE0.bin": synth_dve(M, K),
            "Pool0.bin": synth_pool(M, K),
            "PE0.bin": synth_pe(M, K),
            "Activation0.bin": synth_act(M, K, eps)}


if __name__ == "__main__":
    import sys
    ok = bad = 0
    for (M, K) in sorted(VALIDATED):
        tag = "128" if (M, K) == (128, 128) else f"{M}x{K}"
        d = BASE / f"rmsg{tag}"
        for eng, fn in (("DVE0", synth_dve), ("Pool0", synth_pool),
                        ("PE0", synth_pe), ("Activation0", synth_act)):
            got = fn(M, K)
            want = (d / f"{eng}.bin").read_bytes()
            if got == want:
                ok += 1
            else:
                bad += 1
                diff = [i for i in range(min(len(got), len(want))) if got[i] != want[i]]
                print(f"DIFF {M}x{K} {eng}: len {len(got)}/{len(want)} "
                      f"bytes {len(diff)} first@{diff[0] if diff else '-'} "
                      f"got {got[diff[0]]:02x} want {want[diff[0]]:02x}" if diff
                      else f"DIFF {M}x{K} {eng}: len {len(got)}/{len(want)}")
    print(f"OK {ok} DIFF {bad}")
    sys.exit(1 if bad else 0)