#!/usr/bin/env python3
"""Convert a qwen4_ref.py output (.pt with all-position fp32 logits) to the QWEN_DUMP_TOP record format (lse, target logit,
top-64 ids/logits per predicted position) for kld.py.  usage: ref_dump.py ref.pt out.bin"""
import sys

import numpy as np
import torch

d = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
lg, ids = d["logits"].float(), d["ids"]
assert d.get("logits_pos0", 0) == 0, "need logits of all positions (--logits 0)"
n = min(lg.shape[0], len(ids)) - 1
recs = np.zeros((n, 130), dtype=np.float32)
for i0 in range(0, n, 256):
    x = lg[i0:min(n, i0 + 256)].double()
    lse = torch.logsumexp(x, -1)
    tgt = x.gather(1, ids[i0 + 1:i0 + 1 + x.shape[0]].long()[:, None])[:, 0]
    tv, ti = torch.topk(x, 64, -1)
    r = recs[i0:i0 + x.shape[0]]
    r[:, 0] = lse.float().numpy()
    r[:, 1] = tgt.float().numpy()
    pair = np.zeros((x.shape[0], 64, 2), dtype=np.float32)
    pair[:, :, 0] = ti.int().numpy().view(np.float32)
    pair[:, :, 1] = tv.float().numpy()
    r[:, 2:] = pair.reshape(x.shape[0], 128)
recs.tofile(sys.argv[2])
print("wrote", sys.argv[2], n, "positions")
