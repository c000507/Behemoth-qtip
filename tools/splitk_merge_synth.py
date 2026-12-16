#!/usr/bin/env python3
"""Device-side split-K merge: S matmul partials -> op65 ADD chain -> single M*N y.

merge_partials() (hip_frontend.py, commit 7b17ad1) sums split-K partials
host-side (device-validated: 2 partitions of K=1024, maxdiff 9.775e-06).
This module builds the same sum as a device-side op65 ADD chain (commit
4bcee07, tools/dve_add_synth.py) so the merge math never leaves the device:

    acc = partial_0
    for i in 1..S-1:  acc = ADD(acc, partial_i)     # op65 ADD 0x8004
    y   = acc

S partials need S-1 ADDs. Each ADD is one elementwise container
(dve_add_synth.emit_add: ew template A, ALU ADD 0x8004, ACT scale 1.0 f32
passthrough, n = M*N > 128, P <= 4095).

Partial staging (RMW contract, memory 35): every matmul partial is its own
HBM variable (the partition container's output0); every ADD reads two
SEPARATE HBM variables (input0 = running acc, input1 = next partial) and
writes output0 to a separate HBM variable. The driver feeds each ADD's
out0 back as the next input0 (host-mediated ping-pong) - never alias an
input and the output of the same container (in-stream write-then-read
races, memory 35).

Efficiency vs the host-side merge: the (S-1) * M*N f32 adds run on the DVE
instead of the host, and only the final M*N y needs a host readback -
intermediate partials stay in HBM between chain steps.

Device test (tools/splitk_merge_device.sh): M=64 K=1024 N=128, split_width
512 -> 2 partitions of 512 (device-proven 64_512_128 buckets), n = M*N =
8192 (resadd_synth.VALIDATED), maxdiff < 1e-4 vs numpy sum-of-partials.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import dve_add_synth  # noqa: E402
import hip_frontend as hf  # noqa: E402
import resadd_synth  # noqa: E402


def check_merge_domain(n: int, S: int) -> int:
    """Raise unless (n, S) is inside the device-proven ADD-chain domain.

    n = M*N elements per partial; S = number of split-K partitions.
    Returns the number of ADD containers (S-1; 0 when S == 1).
    """
    if S < 1:
        raise ValueError(f"splitk_merge: S={S} < 1")
    if S == 1:
        return 0
    resadd_synth.check_domain(n)  # n > 128, P <= 4095, n device-validated
    return S - 1


def emit_merge_chain(outdir, n: int, S: int, name: str = "splitk_merge") -> dict:
    """Emit the S-1 ADD containers of the merge chain. Returns:

      {"adds": [neff paths in chain order], "n": n, "S": S}

    add i computes acc_{i+1} = acc_i + partial_{i+1} (op65 ADD, n = M*N).
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    n_adds = check_merge_domain(n, S)
    adds = [dve_add_synth.emit_add(out / f"add{i}", n,
                                   name=f"{name}_add{i}")
            for i in range(n_adds)]
    return {"adds": adds, "n": n, "S": S}


def merge_ref(partials) -> np.ndarray:
    """Numpy mirror of the device ADD chain: sequential f32 sum, chain order.

    Accepts f32 arrays or paths to raw f32 files (one per partition).
    Same order + same f32 arithmetic as the op65 chain, so it is the
    bit-comparable reference for a device merge of the same partials.
    """
    total = None
    for p in partials:
        a = np.asarray(p, dtype=np.float32) if isinstance(p, np.ndarray) \
            else np.fromfile(p, dtype=np.float32)
        total = a.copy() if total is None else (total + a).astype(np.float32)
    assert total is not None, "merge_ref: no partials"
    return total


def synthetic_splitk_inputs(M: int, K: int, N: int, seed: int = 202601):
    """Seeded synthetic projection inputs (same generator as the Phase 3
    device test): piecewise-const E4M3 weights, bf16 activations.
    Returns (codes, codebook, bs, ws, xq, xs).
    """
    rng = np.random.default_rng(seed)
    G = K // 8
    W_grouped = rng.standard_normal((G, N)).astype(np.float32)
    Wq = hf.encode_e4m3(W_grouped)
    codebook = np.zeros((65536, 8), np.uint8)
    codebook[np.arange(256), :] = np.arange(256, dtype=np.uint8)[:, None]
    codes = Wq.astype(np.uint16)
    bs = 0.5
    ws = (0.5 + rng.random(N)).astype(np.float32)
    x_bf = hf.f32_to_bf16(rng.standard_normal((M, K)).astype(np.float32))
    x = hf.bf16_to_f32(x_bf)
    xq, xs = hf.quantize_rows(x)
    return codes, codebook, bs, ws, xq, xs


def build_splitk_merge(M: int, K: int, N: int,
                       codes: np.ndarray, codebook: np.ndarray,
                       bs: float, ws: np.ndarray | None,
                       xq: np.ndarray, xs: np.ndarray,
                       split_width: int = hf.SPLIT_WIDTH,
                       group_major: bool = True,
                       outdir=None, name: str = "splitk_merge") -> dict:
    """Full local build: split-K partitions + device-side ADD chain + y_ref.

    Emits under outdir/:
      parts/part{i:02d}/   one emit_matmul_synth NEFF + in0/in1 per partition
      chain/add{i}/        one op65 ADD NEFF per chain step (S-1 total)
      y_ref.npy            f64-accumulated sum of the partition matmuls
      manifest.json        part_files, adds, widths, n, maxdiff_target

    Returns the manifest dict. The device driver (tools/splitk_merge_device.sh)
    runs the partitions, then the ADD chain with host-mediated ping-pong
    (acc = part00/out0; add_i(acc, part_i/out0) -> acc), and compares the
    final out0 against y_ref.
    """
    plan, ref = hf.build_splitk_plan(M, K, N, codes, codebook, bs, ws, xq, xs,
                                     split_width=split_width,
                                     group_major=group_major)
    S = plan.merge["parts"]
    n = M * N
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    parts = hf.execute_splitk_plan(plan, out / "parts", name=f"{name}_p")
    chain = emit_merge_chain(out / "chain", n, S, name=name)
    y_ref = ref["y_ref"]
    np.save(out / "y_ref.npy", y_ref)
    manifest = {
        "M": M, "K": K, "N": N, "bs": bs,
        "split_width": split_width,
        "parts": S,
        "widths": ref["widths"],
        "n": n,
        "adds": [str(p) for p in chain["adds"]],
        "part_files": parts,
        "maxdiff_target": 1e-4,
        "y_ref_shape": list(y_ref.shape),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def _selftest() -> int:
    """Local (no device) check: M=64 K=1024 N=128 -> 2x512, chain + refs."""
    import tempfile
    M, K, N = 64, 1024, 128
    codes, codebook, bs, ws, xq, xs = synthetic_splitk_inputs(M, K, N)
    with tempfile.TemporaryDirectory() as td:
        m = build_splitk_merge(M, K, N, codes, codebook, bs, ws, xq, xs,
                               outdir=Path(td))
        assert m["parts"] == 2 and m["widths"] == [512, 512], m
        assert m["n"] == M * N == 8192
        assert len(m["adds"]) == m["parts"] - 1 == 1
        y_ref = np.load(Path(td) / "y_ref.npy")
        # synthetic partials: f64 per-partition matmuls, f32 rounded
        plan, ref = hf.build_splitk_plan(M, K, N, codes, codebook, bs, ws,
                                         xq, xs)
        parts = []
        k_off = 0
        for w in ref["widths"]:
            x_part = ref["x_pre"][:, k_off:k_off + w]
            W_part = ref["W_folded"][k_off:k_off + w, :]
            parts.append((x_part.astype(np.float64)
                          @ W_part.astype(np.float64)).astype(np.float32))
            k_off += w
        y_merged = merge_ref(parts)
        d = np.abs(y_merged - y_ref).max()
        assert d < 1e-4, f"merge_ref vs y_ref diverge: {d}"
        # S=1 domain: no ADDs; S=0 rejected; bad n rejected
        assert check_merge_domain(8192, 1) == 0
        try:
            check_merge_domain(8192, 0)
            raise AssertionError("S=0 accepted")
        except ValueError:
            pass
        try:
            check_merge_domain(100, 2)  # n <= 128: template A requires n>128
            raise AssertionError("n=100 accepted")
        except ValueError:
            pass
    print(f"splitk_merge selftest OK: S=2 chain (1 ADD), n=8192, "
          f"merge_ref vs y_ref maxdiff {d:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())