#!/usr/bin/env python3
"""Box side: fuzz the device KV append (Cfg.dapp) with canary bytes around every cache slot.

    fuzz_dapp.py PLAN MODE [L B S]        MODE = none | clamp | check  (the plan's Cfg.dapp_guard)

The decode plan runs WITHOUT weights (zero buffers: only the address arithmetic matters). Every K / V / SK / SV cache
tensor of every layer and core is filled with 0xA5, one decode step runs with a chosen n_past per row, all caches are
read back and the set of changed bytes is compared with the bytes the append of (row, n_past) may touch:
  in-range cases   (n_past = 0, 1, chunk and tile boundaries, S - 2, S - 1, mixed and random rows): the changed bytes
                   must be a subset of the expected slot bytes of the row (and cover them)
  out-of-range     (clamp / check only; the host-side check is bypassed on purpose): n_past = S, S + 1, 2 S, 10^6, -1 and
                   garbage offsets in one row. clamp: every changed byte stays inside THAT row's region; check: the run
                   must fail (status 1006, out-of-bound notification) whenever an offset is past the END of the row's region,
                   and the daemon must run the next in-range case exactly (`keep 1`). An offset BELOW the row is not
                   detected by that mode (it bounds only the end) - one more reason why clamp is the default.
Prints one line per case and FUZZ PASS / FAIL."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_stream as bt  # noqa: E402
import loop_box as lb  # noqa: E402

plan, mode = Path(sys.argv[1]), sys.argv[2]
L, B, S = (int(x) for x in sys.argv[3:6]) if len(sys.argv) > 5 else (10, 4, 2048)
CAN, NKV, CHL = 0xA5, lb.NKV, lb.CHL
c = lb.dec_cfg(B, S, True)
sh = bt.in_shapes(c)
ARR = ((3, "K"), (4, "V"), (12, "SK"), (20, "SV"))
size = {idx: 4 * int(np.prod(sh[idx])) for idx, _ in ARR}
bounds = bt.append_bounds(c)
si = {(k if k == "bytes" else int(k)): v for k, v in json.loads((plan.parent / "si.json").read_text()).items()}
d = lb.Daemon(plan, lb.OUT / f"daemon_fuzz_{mode}.log")
d.cmd("keep 1")
d.cmd("wd 20000")
views = [(f"L{l}_r{r}_{idx}", idx, k) for l in range(L) for r in range(2) for k, (idx, _) in enumerate(ARR)]


def raw_offsets(npast):
    """lb.append_offsets without its bound check (u32 wrap-around like a careless host)."""
    nb, ntl = S // CHL, CHL // 128
    KB = 128 * NKV * CHL
    off = np.zeros((4, B), np.int64)
    for b in range(B):
        n_ = int(npast[b])
        blk, tt = n_ // CHL, n_ % CHL
        pp, kt = tt % 128, tt // 128
        off[0, b] = (b * nb + blk) * KB + tt
        off[1, b] = ((b * nb + blk) * 128 * ntl + pp * ntl + kt) * 512
        off[2, b] = (b * NKV * S + n_) * 4
        off[3, b] = ((b * nb + blk) * 128 * ntl + pp * ntl + kt) * NKV * 4
    return (off & 0xFFFFFFFF).astype(np.uint32)


def expected(off, k, b):
    o = int(off[k, b])
    if k == 0:
        st = o + (np.arange(128)[:, None] * NKV * CHL + np.arange(NKV)[None, :] * CHL).ravel()
        return st
    if k == 1:
        return o + np.arange(512)
    if k == 2:
        return (o + (np.arange(NKV)[:, None] * S * 4 + np.arange(4)[None, :])).ravel()
    return o + np.arange(NKV * 4)


def fill():
    d.wmany([(v, np.full(size[idx], CAN, np.uint8), 0) for v, idx, _ in views])


def step(off):
    blob = np.zeros(si["bytes"], np.uint8)
    a = np.ascontiguousarray(off.reshape(1, 4 * B).astype(np.uint32))
    blob[si[22]:si[22] + a.nbytes] = a.view(np.uint8).reshape(-1)
    d.wmany([(f"SI_r{r}", blob, 0) for r in range(2)])
    try:
        d.run("d0", "d1")
        return None
    except RuntimeError as e:
        return str(e)


def changed():
    out = {}
    arrs = d.rmany([(v, 0, size[idx]) for v, idx, _ in views])
    for (v, idx, k), a in zip(views, arrs):
        out[(v, k)] = np.nonzero(a != CAN)[0]
    return out


def judge(off, rows_exact, rows_contained, ch):
    """rows_exact: rows whose writes must be exactly their slot; rows_contained: rows that may write anywhere inside
    their own region. -> (ok, text)"""
    bad, cov_n, cov_d = [], 0, 0
    for (v, k), idxs in ch.items():
        rowb, span = bounds[k]
        allowed = np.zeros(0, np.int64)
        for b in rows_exact:
            e = expected(off, k, b)
            allowed = np.concatenate([allowed, e])
            cov_d += len(e)
            cov_n += int(np.isin(e, idxs).sum())
        rest = idxs[~np.isin(idxs, allowed)]
        for b in rows_contained:
            rest = rest[~((rest >= b * rowb) & (rest < (b + 1) * rowb))]
        if len(rest):
            bad.append(f"{v} {ARR[k][1]}: {len(rest)} bytes outside the allowed slots, first at {int(rest[0])} "
                       f"(row {int(rest[0]) // rowb})")
    return (not bad and (cov_d == 0 or cov_n >= 0.98 * cov_d)), f"coverage {cov_n}/{cov_d}" + ("; " + "; ".join(bad[:3]) if bad else "")


rng = np.random.default_rng(7)
cases = [("uniform", [n] * B) for n in (0, 1, 127, 128, 511, 512, 513, 1023, 1024, 1535, 1536, S - 2, S - 1) if n < S]
cases += [("mixed", [0, S - 1, 511, 512][:B] + [3] * max(0, B - 4)), ("mixed", [S - 1, 0, 1024 % S, 127][:B] + [9] * max(0, B - 4))]
cases += [("random", [int(x) for x in rng.integers(0, S, B)]) for _ in range(5)]
ok_all = True
t0 = time.time()
for kind, npast in cases:
    fill()
    off = raw_offsets(npast)
    assert np.array_equal(off.reshape(1, -1), lb.append_offsets(npast, B, S)), "raw offsets != loop_box.append_offsets"
    err = step(off)
    okc, txt = judge(off, range(B), (), changed()) if err is None else (False, err)
    ok_all &= okc
    print(f"{'ok  ' if okc else 'FAIL'} [{mode}] in-range {kind:8s} n_past {npast}: {txt}", flush=True)
if mode in ("clamp", "check"):
    oob = [("n_past = S", S), ("S + 1", S + 1), ("2 S", 2 * S), ("10^6", 10 ** 6), ("-1", -1)]
    for name, n_bad in oob:
        for row in sorted({0, B - 1}):
            npast = [17 + 100 * b for b in range(B)]
            npast[row] = n_bad
            fill()
            off = raw_offsets(npast)
            err = step(off)
            good = [b for b in range(B) if b != row]
            ch = changed()
            if mode == "clamp":
                okc, txt = judge(off, good, [row], ch) if err is None else (False, err)
            else:
                # check: the runtime bounds only the END of the row's region. An offset past it must fail the run
                # (rows before the bad DMA may already have written their slots); an offset BELOW the row (n_past < 0
                # in a row > 0) is not caught and lands in an earlier row - the limit of this mode, reported as such.
                over = any(int(off[k, row]) + bounds[k][1] > (row + 1) * bounds[k][0] for k in range(4))
                okc, txt = judge(off, (), range(B), ch)
                okc = okc and ((err is not None) if over else True)
                txt = f"exec error = {err!r}{'' if over else ' (offset below the row: NOT detectable by the end-of-row check)'}; " + txt
            ok_all &= okc
            print(f"{'ok  ' if okc else 'FAIL'} [{mode}] OUT-OF-RANGE {name:10s} in row {row}: {txt}", flush=True)
            if mode == "check":      # recovery: the same daemon must run an in-range step exactly
                fill()
                off2 = raw_offsets([5 + b for b in range(B)])
                err2 = step(off2)
                okr, txt2 = judge(off2, range(B), (), changed()) if err2 is None else (False, err2)
                ok_all &= okr
                print(f"{'ok  ' if okr else 'FAIL'} [{mode}]   recovery step after the failed run: {txt2}", flush=True)
    for name, val in (("0xFFFFFFFF", 0xFFFFFFFF), ("0x7FFFFFFF", 0x7FFFFFFF), ("row 0 offsets in the last row", None)):
        fill()
        npast = [17 + 100 * b for b in range(B)]
        off = raw_offsets(npast)
        row = B - 1
        if val is None:
            off[:, row] = off[:, 0]
        else:
            off[:, row] = val
        err = step(off)
        good = [b for b in range(B) if b != row]
        ch = changed()
        if mode == "clamp":
            okc, txt = judge(off, good, [row], ch) if err is None else (False, err)
        else:
            # check only bounds the END of the row's region: an offset inside an earlier row is not caught by it
            okc, txt = judge(off, (), range(B), ch)
            txt = f"exec error = {err!r}; " + txt
            okc = okc and (err is not None or val is None)
        ok_all &= okc
        print(f"{'ok  ' if okc else 'FAIL'} [{mode}] GARBAGE offsets {name} in row {row}: {txt}", flush=True)
print(f"FUZZ {mode} {'PASS' if ok_all else 'FAIL'}  ({len(cases)} in-range cases, L={L} B={B} S={S}, {2 * L * 4} cache tensors with canaries, "
      f"{time.time() - t0:.0f} s)", flush=True)
d.close()
