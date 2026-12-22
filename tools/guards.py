#!/usr/bin/env python3
"""ONE command, CPU only, ~1.5 min: did anything in the direct-NEFF path change silently?

    python3 tools/guards.py            all guards (exit 0 = nothing changed, nothing unsafe)
    python3 tools/guards.py --quick    without the mutation test (~25 s)

 1. stream hashes        tools/stream_hashes.py: the engine streams of the fixed configs are byte-identical to the
                         committed golden hashes (after an intended change: `stream_hashes.py --update`, same commit,
                         and re-validate on the device).
 2. happens-before       tools/ve_raw_check.py -> tools/stream_check.py on ~30 configs of batch_stream / prefill_stream /
                         prefill_kv8 / head / device-append graphs: cross-engine data races, DVE / ACT read-after-write,
                         PSUM bank collisions (1004), DMA semaphore accounting, deadlocks, instruction / DMA caps; plus the
                         drop-one-wait mutation test.
 3. checker unit tests   tools/stream_check_test.py: every rule fires on its bug pattern, silent on the fix.
 4. emitter numerics     host arithmetic vs what the emitters encode (numpy):
                         - append offsets (loop_box.append_offsets) == the bytes the non-dapp graph's static append DMAs
                           write at POS, for every row and array; bound check rejects every out-of-row position
                         - the weight ring: the chunk DMAs of every weight tensor cover it exactly once (no hole, no
                           byte streamed twice), <= 8,192 elements each
                         - head argmax indicator max(1 + 2^30 (y - max), 0) * index: exact in f32, ties -> highest index
 4b. odd batch sizes     every PE transpose of odd-M graphs writes an 8-byte aligned, even-count PSUM tile (batch_stream.check_psum_transposes,
                         also run by emit(); docs/neuron-loop.md 20.11)
 5. older emitter gates  mm_synth_check, hip_frontend_test, no_cc_check (class-A emitters, fp8 codec, no compiler import)
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def sub(name, *cmd):
    t0 = time.time()
    r = subprocess.run([sys.executable, *cmd], cwd=HERE, capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} {name:26s} {tail[:110]}  ({time.time() - t0:.0f} s)", flush=True)
    if r.returncode:
        print("\n".join("     " + x for x in (r.stdout + r.stderr).strip().splitlines()[-25:]))
    return r.returncode == 0


def _loop_box_fns():
    """append_offsets / check_append_offsets without importing loop_box (it needs the box's prepared weights)."""
    src = (HERE / "loop_box.py").read_text()
    ns = {"np": np, "CHL": 512, "NKV": 4, "D": 128}
    exec(src[src.index("def append_offsets"):src.index("def stream_dec_weights")], ns)
    return ns


def t_append_offsets():
    import batch_stream as bt
    import stream_check as sc
    ns = _loop_box_fns()
    for B, S in ((2, 2048), (4, 512), (8, 1024)):
        c = bt.Cfg(B, kv8=True, CH=512, H=5120, NQ=16, NKV=4, S=S, I=16384, POS=S - 1, eps=1e-5, theta=1e9)
        c.pmask = True
        g_static = sc.Graph(bt.build(c, layers=1)[0])
        c.dapp = True
        g_dyn = sc.Graph(bt.build(c, layers=1)[0])
        clamp_check(c, bt, ns)
        kv_sem = 8 + 5
        stat = [o for o in g_static.q[kv_sem]]
        dyn = [o for o in g_dyn.q[kv_sem]]
        assert len(dyn) == 4 * B and all(getattr(o, "what", None) == "dyn" for o in dyn), "dapp graph: 4 register DMAs per row"
        # static graph: bytes written per cache table (all rows); dapp graph: the same DMA shapes at the host's offsets
        want = {}
        for o in stat:
            sp, runs = o.writes[0]
            want.setdefault(sp, set()).update(x for lo, hi in runs for x in range(lo, hi))
        pool = g_dyn_pool_bytes(c, bt)
        off = ns["append_offsets"]([S - 1] * B, B, S).reshape(4, B)
        got = {}
        for i, (slot, tbl, dims, elem) in enumerate(pool):
            b, kind = i // 4, i % 4
            s0, s1, c0, c1 = dims
            st = int(off[kind, b]) + (np.arange(c0)[:, None] * s0 + np.arange(c1)[None, :] * s1).ravel()
            got.setdefault(("H", tbl), set()).update(int(x) + e for x in st for e in range(elem))
        assert set(want) == set(got), (sorted(want), sorted(got))
        for k in want:
            assert want[k] == got[k], f"B={B} S={S} table {k}: host append offsets write {len(got[k])} bytes, the static graph " \
                                      f"{len(want[k])}; symmetric difference {len(want[k] ^ got[k])}"
        for n in (0, 1, 127, 128, 511, 512, S // 2, S - 2, S - 1):
            if n < S:
                ns["append_offsets"]([n] * B, B, S)
        for bad in (-1, S, S + 1, 2 * S, 2 ** 31):
            try:
                ns["append_offsets"]([0] * (B - 1) + [bad], B, S)
            except ValueError:
                continue
            raise AssertionError(f"n_past = {bad} accepted (B={B}, S={S})")
    return "append offsets == static append bytes, clamp immediates == row bounds (3 shapes); out-of-row positions rejected"


def clamp_check(c, bt, ns):
    """the clamp immediates of the default dapp build == the host's row bounds: per register DMA the two op168 before it
    are max(reg, first byte of the row) and min(reg, last offset whose write still ends inside the row)."""
    import struct
    pool = bt.build(c, layers=1)[0]["Pool0.bin"]
    sl = [pool[64 * i:64 * i + 64] for i in range(len(pool) // 64)]
    B, S = c.M, c.S
    hb = ns["append_bounds"](B, S)
    assert tuple(hb) == tuple(bt.append_bounds(c)), "loop_box.append_bounds != batch_stream.append_bounds"
    n = 0
    for i, b in enumerate(sl):
        if b[0] == 212 and b[47] == 0x28:
            row, kind = n // 4, n % 4
            rowb, span = hb[kind]
            mx, mn = sl[i - 2], sl[i - 1]
            assert mx[0] == 168 and mn[0] == 168 and mx[12] == 8 and mn[12] == 9, "append DMA without its max / min clamp"
            reg = struct.unpack_from("<Q", b, 40)[0] & 0xFFFFFFFF
            for a, imm in ((mx, row * rowb), (mn, (row + 1) * rowb - span)):
                src, dst, im = struct.unpack_from("<III", a, 16)
                assert (src, dst, im) == (reg, reg, imm), (row, kind, src, dst, im, imm)
            n += 1
    assert n == 4 * B


def g_dyn_pool_bytes(c, bt):
    """(slot, table, dst dims, elem) of the register-addressed DMAs of a dapp graph, in Pool order."""
    import struct
    pool = bt.build(c, layers=1)[0]["Pool0.bin"]
    out = []
    for i in range(len(pool) // 64):
        b = pool[64 * i:64 * i + 64]
        if b[0] == 212 and b[47] == 0x28:
            dst = struct.unpack_from("<Q", b, 40)[0]
            dd = struct.unpack_from("<IIHHH", b, 48)
            out.append((i, (dst >> 32) & 0xFFFFFF, dd[:4], dd[4]))
    return out


def t_ring():
    import batch_stream as bt
    import prefill_stream as ps
    import stream_check as sc
    n_dma = n_pe = 0
    for name, st, wtabs in (
            ("batch B2 K2", bt.build(_cfg(bt, 2, 512), layers=2)[0], None),
            ("batch B16 alias", bt.build(_cfg(bt, 16, 512, alias=True, b16={"gu", "rms", "o"}), layers=1)[0], None),
            ("prefill T0=0 K2", ps.build_layers(ps.Cfg(T0=0, kv8=True, S=2048), 2)[0], None)):
        g = sc.Graph(st).clocks()
        ring = {}                                    # SB slot region -> [(Pool-order DMA op)]
        cover = {}
        for sem, lst in g.q.items():
            for o in lst:
                if o.op != 212 or not o.reads:
                    continue
                (rs, rr), (ws, wr) = o.reads[0], o.writes[0]
                if isinstance(rs, tuple) and rs[0] == "H" and ws == "SB" and sum(h - l for l, h in wr) >= 4096:
                    cover.setdefault(rs, []).extend(rr)
                    n_dma += 1
        for tbl, runs in cover.items():
            runs = sorted(runs)
            tot = sum(h - l for l, h in runs)
            merged_hi = runs[0][1]
            for (l0, h0), (l1, h1) in zip(runs, runs[1:]):
                assert l1 >= h0, f"{name}: weight table {tbl} bytes [{l1}, {h0}) are streamed twice"
            assert runs[0][0] == 0, f"{name}: weight table {tbl} starts at {runs[0][0]}"
            assert tot == runs[-1][1], f"{name}: weight table {tbl} has holes ({tot} of {runs[-1][1]} bytes streamed)"
        n_pe += len(g.ops["PE"])
        errs = [e for e in g.check(limit=3) if e[0] in ("race", "caps")]
        assert not errs, (name, errs[:2])
    return f"{n_dma} ring DMAs cover every weight table exactly once (3 graphs, {n_pe} PE instructions race-checked)"


def _cfg(bt, M, S, **kw):
    c = bt.Cfg(M, kv8=True, CH=512, H=5120, NQ=16, NKV=4, S=S, I=16384, POS=S - 1, eps=1e-5, theta=1e9)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def t_odd_transposes():
    """odd batch sizes (docs/neuron-loop.md 20.6): every PE transpose (fp32 mode 2 matmul) writes PSUM at an 8-byte aligned
    address and an even element count. The device loses columns of odd-count transposes at 4 mod 8 bytes (B = 5: columns 1, 3 of
    odd tiles and column 4 of every tile came out zero); this is the structural guard, tools/rowgroup_job.py acc (ROWSHA, every B) the device one."""
    import batch_stream as bt
    n_tr = 0
    shapes = [(M, kw) for M in (3, 5, 7, 9, 15, 31) for kw in ({}, {"gin16": {"q", "o", "h", "d"}}, {"gin16": {"q", "o", "h", "d"}, "attn": "rowgroup"})
              if not (M == 31 and not kw.get("attn"))]
    for M, kw in shapes:
        c = _cfg(bt, M, 512, pmask=True, dapp=True, alias=M >= 16, **kw)
        for nm, st in bt.build(c, layers=1)[0].items():
            if nm != "PE0.bin":
                continue
            n_tr += bt.check_psum_transposes({"PE0.bin": st}, f"M={M} {kw}")
    return f"{n_tr} PE transposes of {len(shapes)} odd-M graphs write 8-byte aligned, even-count PSUM tiles"


def t_head_indicator():
    import batch_stream as bt
    rng = np.random.default_rng(5)
    K = np.float32(bt.HEAD_K)
    one = np.float32(1.0)
    n_ties = 0
    for trial in range(400):
        y = (rng.standard_normal(3072) * rng.choice([1e-3, 1.0, 30.0])).astype(np.float32)
        if trial % 4 == 0:                       # exact ties and one-ulp-below neighbours
            i, j = rng.choice(3072, 2, replace=False)
            y[j] = y[i] = y.max() + np.float32(1.0)
            k = rng.integers(3072)
            if k not in (i, j):
                y[k] = np.nextafter(y[i], np.float32(-np.inf))
            n_ties += 1
        m = y.max()
        ind = np.maximum(one + K * (y - m), np.float32(0.0)).astype(np.float32)
        idx = (ind * np.arange(1, 3073, dtype=np.float32)).max()
        want = int(np.nonzero(y == m)[0].max()) + 1
        assert set(np.unique(ind[y == m])) == {one}, "indicator is not exactly 1 at the maximum"
        assert int(idx) == want, (trial, int(idx), want)
        # hcand: the group's second value = max(y + ind * -HEAD_BIG); exact (y + -0.0 = y), every tie of the maximum masked
        y2 = (y + ind * np.float32(-bt.HEAD_BIG)).astype(np.float32)
        rest = y[y != m]
        assert y2.max() == rest.max(), (trial, float(y2.max()), float(rest.max()))
    return f"indicator argmax and second-max exact on 400 random rows ({n_ties} with ties / one-ulp neighbours)"


def py(name, fn):
    t0 = time.time()
    try:
        msg = fn()
        print(f"ok   {name:26s} {msg}  ({time.time() - t0:.0f} s)", flush=True)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {name:26s} {e!r}"[:600], flush=True)
        return False


def main():
    quick = "--quick" in sys.argv
    ok = True
    ok &= sub("stream hashes", "stream_hashes.py")
    ok &= sub("happens-before" + (" (no mutation)" if quick else " + mutation"), "ve_raw_check.py", *(["--no-mutate"] if quick else []))
    ok &= sub("checker unit tests", "stream_check_test.py")
    ok &= py("append offsets", t_append_offsets)
    ok &= py("weight ring", t_ring)
    ok &= py("head argmax indicator", t_head_indicator)
    ok &= py("odd-B PSUM transposes", t_odd_transposes)
    for t in ("mm_synth_check.py", "hip_frontend_test.py", "no_cc_check.py"):
        ok &= sub(t[:-3], t)
    print("GUARDS", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
