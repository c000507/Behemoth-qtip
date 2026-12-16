#!/usr/bin/env python3
"""Plan builder for neffchain (tools/neurond/neffchain.cpp) + NEFF cache.

A ChainPlan collects device buffers / slices / steps and writes a plan dir
(plan.txt + NEFFs + init files) that tools/neffchain_run.py ships to trn1.
All NEFFs come from class-A emitters (lift_hip / rope_synth); no neuronx-cc.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

import lift_hip


class NeffCache:
    """Emit each distinct (kind, shape) NEFF once into dir/neffs."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.paths: dict[str, Path] = {}

    def _get(self, key: str, fn) -> Path:
        if key not in self.paths:
            tmp = self.root / f"_{key}"
            fn(tmp)
            neff = next(tmp.glob("*.neff"))
            dst = self.root / f"{key}.neff"
            shutil.copy(neff, dst)
            shutil.rmtree(tmp)
            self.paths[key] = dst
        return self.paths[key]

    def matmul(self, M, K, N):
        return self._get(f"mm_{M}_{K}_{N}",
                         lambda d: lift_hip.emit_matmul_synth(d, M, K, N, name="mm"))

    def mul(self, n):   # y = in0 * in1
        return self._get(f"mul_{n}",
                         lambda d: lift_hip.emit_elementwise(d, n=n, name="mul", scale=1.0))

    def add(self, n):   # y = in0 + in1
        return self._get(f"add_{n}", lambda d: lift_hip.emit_residual_add(d, n, name="add"))

    def silu(self, n):  # y = silu(in0) * in1
        return self._get(f"silu_{n}", lambda d: lift_hip.emit_silu(d, n, name="silu"))

    def rmsg(self, M, K, eps):  # out0 = rms(x), out1 = x*g*rms(x)
        return self._get(f"rmsg_{M}_{K}",
                         lambda d: lift_hip.emit_rms_g(d, M, K, eps=eps, name="rmsg"))

    def mlp(self, M, H, F, L=3.0e38):
        """Fused SwiGLU MLP, ONE graph (tools/glm_synth.py, from glm-nocc):
        out[M,H] = (silu(min(x Wg, L)) * clamp(x Wu, -L, L)) Wd. L=3e38 = no clamp."""
        import glm_synth
        return self._get(f"mlp_{M}_{H}_{F}",
                         lambda d: glm_synth.emit(d, M, H, F, L, name="mlp"))

    def qkvrope(self, M, H, RT, VT):
        """Fused q/k/v projection + rope, ONE graph (tools/qkv_rope_synth.py)."""
        import qkv_rope_synth
        return self._get(f"qkvrope_{M}_{H}_{RT}_{VT}",
                         lambda d: qkv_rope_synth.emit(d, M, H, RT, VT, name="qkvrope"))

    def projres(self, M, K, N):
        """Fused out = xres + a @ W, ONE graph (tools/proj_res_synth.py)."""
        import proj_res_synth
        return self._get(f"projres_{M}_{K}_{N}",
                         lambda d: proj_res_synth.emit(d, M, K, N, name="projres"))

    def block(self, H, NQ, I, POS, eps):
        """Whole decode block, ONE graph (tools/block_synth.py)."""
        import block_synth
        return self._get(f"block_{H}_{NQ}_{I}_{POS}",
                         lambda d: block_synth.emit(d, H, NQ, I, POS, eps, name="block"))

    def sdpa(self, h, M, S, d):
        return self._get(f"sdpa_{h}_{M}_{S}_{d}",
                         lambda o: lift_hip.emit_sdpa(o, h, M, S, d, name="sdpa"))


class ChainPlan:
    def __init__(self, root: Path):
        self.root = Path(root)
        if self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True)
        self.neffs = NeffCache(self.root)
        self.lines: list[str] = []
        self.sizes: dict[str, int] = {}
        self.outs: list[str] = []

    def buf(self, name: str, nbytes: int | None = None, init: np.ndarray | None = None):
        if init is not None:
            arr = np.ascontiguousarray(init, dtype=np.float32)
            nbytes = nbytes or arr.nbytes
            assert arr.nbytes == nbytes, (name, arr.nbytes, nbytes)
            arr.tofile(self.root / f"{name}.bin")
            self.lines.append(f"buf {name} {nbytes} {name}.bin")
        else:
            self.lines.append(f"buf {name} {nbytes}")
        self.sizes[name] = nbytes
        return name

    def view(self, name: str, base: str, offset: int, nbytes: int):
        assert offset + nbytes <= self.sizes[base], (name, base, offset, nbytes)
        self.lines.append(f"view {name} {base} {offset} {nbytes}")
        self.sizes[name] = nbytes
        return name

    def step(self, neff: Path, ins, outs):
        self.lines.append(f"step {Path(neff).name} {','.join(ins) or '-'} {','.join(outs) or '-'}")

    def copy(self, src: str, dst: str):
        self.lines.append(f"copy {src} {dst}")

    def out(self, v: str):
        self.outs.append(v)
        self.lines.append(f"out {v}")

    def write(self, iters: int = 20, bench: int = 0) -> Path:
        extra = [f"iters {iters}"] + ([f"bench {bench}"] if bench else [])
        (self.root / "plan.txt").write_text("\n".join(self.lines + extra) + "\n")
        return self.root

    def nsteps(self) -> int:
        return sum(1 for l in self.lines if l.startswith(("step", "copy")))


def read_out(outdir: Path, name: str, shape=None) -> np.ndarray:
    a = np.fromfile(Path(outdir) / name, dtype=np.float32)
    return a.reshape(shape) if shape is not None else a
