#!/usr/bin/env python3
"""copygen: pure-copy (x*1.0) bandwidth probe graph.

neuronx-cc folds x*1.0 into a pure DMA copy: ONE op212 DIRECT2D desc,
HBM x var -> HBM y var, no SB round-trip, all engines idle. This is the
DIRECT2D copy geometry (docs/neff-opt.md); re-verified at ~355 GB/s
aggregate read+write (docs/neuron-hbm-bandwidth.md section 10).

usage: copygen.py KEY N_ELEMS
Writes /home/ubuntu/work/bw/KEY/graph.mlirbc
"""
import io
import os
import sys

import jax
import jax.numpy as jnp

key, n = sys.argv[1], int(sys.argv[2])
d = f"/home/ubuntu/work/bw/{key}"
os.makedirs(d, exist_ok=True)


def f(x):
    return x * 1.0


lowered = jax.jit(f).lower(jnp.zeros((n,), jnp.float32))
buf = io.BytesIO()
lowered.compiler_ir().operation.write_bytecode(buf)
open(d + "/graph.mlirbc", "wb").write(buf.getvalue())
print("gen ok", key, n)