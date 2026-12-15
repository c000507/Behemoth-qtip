#!/usr/bin/env python3
"""bwinputs: generate zero input files for a bw probe.

usage: bwinputs.py KEY N SLICE_MB OP
Creates /home/ubuntu/work/bw/KEY/in0..in<k> (f32 zeros, SLICE_MB each).
  sum/mul1: k = N files; mul2: k = 2 files.
"""
import os
import sys

import numpy as np

key, N, smb, op = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
d = f"/home/ubuntu/work/bw/{key}"
os.makedirs(d, exist_ok=True)
nb = int(smb * 1024 * 1024)
k = 2 if op == "mul2" else N
for i in range(k):
    np.zeros(nb // 4, dtype=np.float32).tofile(f"{d}/in{i}")
print("inputs ok", key, k, nb)