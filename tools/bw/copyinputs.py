#!/usr/bin/env python3
"""copyinputs: zero input file for a copy probe. usage: copyinputs.py KEY N_ELEMS"""
import os
import sys

import numpy as np

key, n = sys.argv[1], int(sys.argv[2])
d = f"/home/ubuntu/work/bw/{key}"
os.makedirs(d, exist_ok=True)
np.zeros(n, dtype=np.float32).tofile(f"{d}/in0")
print("inputs ok", key, n, n * 4)