#!/usr/bin/env python3
"""bwgen: compile bandwidth-probe graphs on the trn1 box.

usage: bwgen.py KEY N SLICE_MB OP
  OP = sum   : N inputs -> scalar sum (pure HBM read)
  OP = mul1  : N inputs -> stack(x*2.0) (N reads + N writes)
  OP = mul2  : 2 inputs -> x*w (2 reads + 1 write; the 395-geometry shape)
Writes /home/ubuntu/work/bw/KEY/graph.mlirbc (compile separately w/ neuronx-cc).
"""
import io
import os
import sys

import jax
import jax.numpy as jnp

key, N, smb, op = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
d = f"/home/ubuntu/work/bw/{key}"
os.makedirs(d, exist_ok=True)
n = max(1, int(smb * 1024 * 1024 // 4))

if op == "sum":
    def f(*xs):
        return jnp.sum(jnp.stack([jnp.sum(x) for x in xs]))
    args = [jnp.zeros((n,), jnp.float32) for _ in range(N)]
elif op == "mul1":
    def f(*xs):
        return jnp.stack([x * 2.0 for x in xs])
    args = [jnp.zeros((n,), jnp.float32) for _ in range(N)]
elif op == "mul2":
    def f(x, w):
        return x * w
    args = [jnp.zeros((n,), jnp.float32), jnp.zeros((n,), jnp.float32)]
else:
    raise SystemExit(f"bad op {op}")

lowered = jax.jit(f).lower(*args)
buf = io.BytesIO()
lowered.compiler_ir().operation.write_bytecode(buf)
open(d + "/graph.mlirbc", "wb").write(buf.getvalue())
print("gen ok", key, N, smb, op, n)