#!/usr/bin/env python3
"""neuronx-cc all-reduce oracles (tools/oracle_cc/*.neff), traced on the trn1 box:
  source /opt/aws_neuronx_venv_pytorch_2_9/bin/activate
  python cc_oracle_trace.py {ar1_f32|ar1_bf16|ar8_f32|arc_f32} WORKDIR   -> WORKDIR/graph.neff
ar1: y = all_reduce(x); ar8: 8 x (all_reduce, *0.5); arc: all_reduce(2x+1)*3; x [1, 5120]."""
import os, sys
os.environ.setdefault('XLA_ALWAYS_ALLREDUCE', '1')
import torch, torch_neuronx
import torch_xla.core.xla_model as xm
kind, wd = sys.argv[1], sys.argv[2]
dt = torch.bfloat16 if 'bf16' in kind else torch.float32
ar = lambda x: xm.all_reduce(xm.REDUCE_SUM, x, groups=[[0, 1]])
if kind.startswith('ar1'):
    f = lambda x: ar(x)
elif kind.startswith('ar8'):
    def f(x):
        for _ in range(8):
            x = ar(x) * 0.5
        return x
elif kind.startswith('arc'):
    f = lambda x: ar(x * 2 + 1) * 3
torch_neuronx.trace(f, (torch.ones(1, 5120, dtype=dt),), compiler_workdir=wd)
print('NEFF', wd)
