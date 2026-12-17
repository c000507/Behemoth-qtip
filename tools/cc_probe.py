#!/usr/bin/env python3
"""Two-rank all-reduce probes on the trn1 box (both NeuronCores), P14.

    python3 tools/cc_probe.py WORKDIR NAME [NAME ...] [--iters N] [--env K=V ...]

NAME = an oracle NEFF in tools/oracle_cc (ar1_f32, ar8_f32, arc_f32) or a
cc_synth.py variant (ours, b8, b64, s8, sb8, ...), or nocc (no collective,
launch baseline). Rank r's input is a fixed random f32 row x_r [5120]; every
output is checked bit-exactly against the f32 sum on both ranks. One NAME per
call gives clean launch timing (several NEFFs alternate and pay model
switches). Device run timeout 300 s.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cc_synth  # noqa: E402
import neffchain_run  # noqa: E402

ORACLE = Path(__file__).resolve().parent / "oracle_cc"
N = 5120


def bf16_bits(a):
    """f32 -> bf16 bit patterns, round to nearest even."""
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_f32(h):
    return (np.asarray(h, np.uint16).astype(np.uint32) << 16).view(np.float32)


def expected(name, x0, x1):
    if name == "bf16":            # rows are 10240 bf16 values packed in the f32 tensors
        h = bf16_bits(bf16_f32(x0.view(np.uint16)) + bf16_f32(x1.view(np.uint16)))
        return h.view(np.float32)
    s = x0 + x1
    if name == "ar8_f32":
        return s * np.float32(0.5)
    if name == "arc_f32":
        return ((x0 * 2 + 1) + (x1 * 2 + 1)) * np.float32(3)
    if name == "nocc":
        return None
    reps = cc_synth.VARIANTS.get(name, {}).get("reps", 1)
    return s * np.float32(2.0 ** (reps - 1))


def main(work: Path, names, iters=200, env=()):
    plan = work / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    xs = [rng.standard_normal(N).astype(np.float32) for _ in range(2)]
    if "bf16" in names:           # then every graph gets bf16-packed rows (f32-sized tensors)
        assert names == ["bf16"], "bf16 runs alone"
        xs = [bf16_bits(rng.standard_normal(2 * N)).view(np.float32) for _ in range(2)]
    for r, x in enumerate(xs):
        x.tofile(plan / f"x{r}.bin")
    for nm in names:
        if (ORACLE / f"{nm}.neff").exists():
            (plan / f"{nm}.neff").write_bytes((ORACLE / f"{nm}.neff").read_bytes())
        elif nm == "nocc":
            (plan / "nocc.neff").write_bytes(cc_synth.emit_copy(work / "e_nocc").read_bytes())
        else:
            p = cc_synth.emit_allreduce(work / f"e_{nm}", name=nm, **cc_synth.VARIANTS[nm])
            (plan / f"{nm}.neff").write_bytes(p.read_bytes())
    L = [f"env {e.split('=')[0]} {e.split('=')[1]}" for e in env]
    if any(nm != "nocc" for nm in names):
        L.append("ccload 2")
    for r in range(2):
        L += [f"core {r}", f"buf X{r} {4 * N} x{r}.bin"] + [f"buf {nm}{r} {4 * N}" for nm in names]
    for nm in names:
        L.append("ccload off" if nm == "nocc" else "ccload 2")
        L.append("par on")
        for r in range(2):
            L += [f"core {r}", f"step {nm}.neff input0=X{r} output0={nm}{r}"]
        L.append("par off")
    L += [f"out {nm}{r}" for nm in names for r in range(2)] + [f"iters {iters}"]
    (plan / "plan.txt").write_text("\n".join(L) + "\n")
    out = work / "out"
    neffchain_run.run(plan, out, timeout=300)
    for nm in names:
        e = expected(nm, *xs)
        for r in range(2):
            y = np.fromfile(out / f"{nm}{r}", np.float32)
            if e is None:
                ok = np.array_equal(y, xs[r])
            else:
                ok = np.array_equal(y, e)
            if nm == "bf16" and not ok:
                d = np.abs(y.view(np.uint16).astype(np.int32) - e.view(np.uint16).astype(np.int32))
                print(f"bf16 rank {r}: {int((d != 0).sum())} of {d.size} differ, max {int(d.max())} ulp")
                continue
            print(f"{nm} rank {r}: {'EXACT' if ok else 'MISMATCH max|d| %.3e' % np.abs(y - (xs[r] if e is None else e)).max()}")


if __name__ == "__main__":
    a = sys.argv[1:]
    it, env = 200, []
    if "--iters" in a:
        i = a.index("--iters"); it = int(a[i + 1]); del a[i:i + 2]
    while "--env" in a:
        i = a.index("--env"); env.append(a[i + 1]); del a[i:i + 2]
    main(Path(a[0]), a[1:], it, env)
