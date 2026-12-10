#!/usr/bin/env python3
"""KLD of two QWEN_DUMP_TOP dumps (qwen_eval --ppl): KLD(ref || test) on ref's top-64 (renormalised; test logits of ids missing
from its top-64 floored at its 64th), top-1 agreement, mean |d target logprob|, per position bucket.
usage: kld.py ref.bin test.bin [label]   -> 'kld <label>: n .. KLD mean .. top1 ..' + bucket lines"""
import sys

import numpy as np


def load(p):
    a = np.fromfile(p, dtype=np.uint8)
    rec = 4 * (2 + 128)
    n = len(a) // rec
    a = a[: n * rec].reshape(n, rec)
    lse = a[:, 0:4].copy().view(np.float32)[:, 0]
    tl = a[:, 4:8].copy().view(np.float32)[:, 0]
    top = a[:, 8:].copy().reshape(n, 64, 8)
    ids = top[:, :, :4].copy().view(np.int32)[:, :, 0]
    lg = top[:, :, 4:].copy().view(np.float32)[:, :, 0]
    return lse, tl, ids, lg


def main():
    r, t = load(sys.argv[1]), load(sys.argv[2])
    label = sys.argv[3] if len(sys.argv) > 3 else sys.argv[2]
    n = min(len(r[0]), len(t[0]))
    kl = np.zeros(n)
    agree = np.zeros(n)
    dt = np.zeros(n)
    for i in range(n):
        lse_r, tl_r, ids_r, lg_r = (x[i] for x in r)
        lse_t, tl_t, ids_t, lg_t = (x[i] for x in t)
        m = {int(k): float(v) for k, v in zip(ids_t, lg_t)}
        floor = float(lg_t[-1])
        lt = np.array([m.get(int(k), floor) for k in ids_r])
        pr = np.exp(lg_r.astype(np.float64) - lg_r.max())
        pr /= pr.sum()
        pt = np.exp(lt - lt.max())
        pt /= pt.sum()
        kl[i] = float(np.sum(pr * (np.log(pr + 1e-30) - np.log(pt + 1e-30))))
        agree[i] = ids_r[0] == ids_t[0]
        dt[i] = abs((tl_r - lse_r) - (tl_t - lse_t))
    nll_r = float(np.mean(r[0][:n] - r[1][:n]))
    nll_t = float(np.mean(t[0][:n] - t[1][:n]))
    print("kld %s: n %d KLD mean %.5f p99 %.4f top1 agree %.4f mean|dlogp| %.4f ppl ref %.4f test %.4f" % (
        label, n, kl.mean(), np.percentile(kl, 99), agree.mean(), dt.mean(), np.exp(nll_r), np.exp(nll_t)))
    edges = [0, 2048, 8192, 16384, 32768, 1 << 30]
    for lo, hi in zip(edges, edges[1:]):
        if lo >= n:
            break
        s = slice(lo, min(hi, n))
        print("  pos %6d..%6d: KLD %.5f top1 %.4f ppl ref %.4f test %.4f" % (lo, min(hi, n), kl[s].mean(), agree[s].mean(),
                                                                         np.exp(np.mean(r[0][s] - r[1][s])), np.exp(np.mean(t[0][s] - t[1][s]))))


if __name__ == "__main__":
    main()
