"""Requantisation error of the GLM repacker's FP8 weights (glm_repack.to_fp8_rows) for block-128 FP8 checkpoints, and the
alternatives, measured on the host (no device): per projection on random and structured weights, and end to end on a
tiny block-FP8 MoE checkpoint against the glm53 oracle (which dequantises the checkpoint exactly, then bf16).

The original GLM-5.3-Flash checkpoint stores projections as E4M3 codes with one f32 scale per 128 x 128 block
(weight_scale_inv). The Neuron graphs take E4M3 with one f32 scale per output row, so the repacker dequantises and
re-rounds: every element moves to the nearest code of a different grid (the 3-bit mantissa's rounding again).

Options (weight error = ||W_hat - W|| / ||W|| over the matrix, W = the exactly dequantised checkpoint weight; output
error = the same for y = x W^T including the graphs' per-row E4M3 activation quantisation, x with outlier channels):
  rows224     current: per-row scale amax / 224 (codes <= 224)
  rows240     per-row scale amax / 240: the whole trn1 code range (trn1 runs IEEE-style E4M3, max 240; the e4m3fn codes
              above 240 - up to 448 - are Inf/NaN there, so 448 is not available; 224 is the Neuron FP8 path's convention,
              tools_patch_fp8_hlo.py)
  rowsmse     per-row scale chosen from a grid of clip factors (0.70 .. 1.00 of amax / 224) to minimise the row's squared
              error (clipping vs max-abs)
  fold        per-input-block scale c[j // 128] (log-domain least squares fit of the block scales) folded into the
              activation, residual requantised per row: needs one more per-input-channel vector per projection in the graph
  block       keep the block scales (y = sum over 128-wide input blocks of partial matmuls x scale): exact weights; needs a
              K-blocked matmul in the graph (or an NKI kernel)

    GLM53_BIN=build-glm53/glm53 python neuron/tests/glm_requant_study.py [--quick]
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import glm_graphs as G
import glm_repack as RP
from glm_tiny import block_fp8, make_checkpoint, oracle_logits, tiny_config

F8 = torch.float8_e4m3fn


def e4m3(x):
    return x.to(F8).float()


def checkpoint_weight(w):
    """f32 -> the block-128 FP8 checkpoint's exact dequantised weight (codes * block scale)."""
    codes, s = block_fp8(w.numpy())
    o, i = w.shape
    q = torch.frombuffer(bytearray(codes), dtype=torch.uint8).view(F8).float().reshape(o, i)
    full = torch.from_numpy(np.repeat(np.repeat(s, 128, 0), 128, 1)[:o, :i])
    return q * full, torch.from_numpy(s)


def rows(w, qmax=224.0, alpha=None):
    """per-row E4M3 requantisation -> W_hat. alpha: [out] clip factors (scale = alpha * amax / 224, clamped to +-224)."""
    amax = w.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    s = amax / qmax if alpha is None else amax * alpha.reshape(-1, 1) / 224.0
    lim = qmax if alpha is None else 224.0
    return e4m3((w / s).clamp(-lim, lim)) * s


def rows_mse(w):
    grid = torch.linspace(0.70, 1.0, 31)
    best, err = None, None
    for a in grid:
        wh = rows(w, alpha=torch.full((w.shape[0],), float(a)))
        e = ((wh - w) ** 2).sum(-1)
        if best is None:
            best, err = wh.clone(), e
        else:
            better = e < err
            best[better], err[better] = wh[better], e[better]
    return best


def fold_factors(s, inp):
    """log2 S[bi, bj] ~ a[bi] + b[bj]: the column-block factor c = 2^b expanded to the input channels."""
    ls = torch.log2(s.clamp(min=1e-30))
    b = ls.mean(0) - ls.mean()
    return torch.repeat_interleave(torch.exp2(b), 128)[:inp]


def actq(x):
    a = x.abs().amax(-1, keepdim=True).clamp(min=1e-20) / 224.0
    return e4m3(x / a) * a


def rel(a, b):
    return float((a - b).norm() / b.norm())


def measure(w, x):
    """-> {option: (weight error, output error with activation quantisation)}."""
    W, s = checkpoint_weight(w)
    y = x @ W.T
    out = {}
    for name, wh in (('rows224', rows(W)), ('rows240', rows(W, 240.0)), ('rowsmse', rows_mse(W)), ('block', W)):
        out[name] = (rel(wh, W), rel(actq(x) @ wh.T, y))
    c = fold_factors(s, W.shape[1])
    wf = rows(W / c)
    out['fold'] = (rel(wf * c, W), rel(actq(x * c) @ wf.T, y))
    return out


def weight_sets(rng, n=1024, quick=False):
    o = i = 512 if quick else n
    g = lambda *s: torch.from_numpy(rng.standard_normal(s).astype(np.float32))
    yield 'gaussian', g(o, i) * 0.02
    yield 'row / column scales (lognormal 1.0)', g(o, i) * torch.from_numpy(np.exp(rng.normal(0, 1.0, (o, 1))).astype(np.float32)) * \
        torch.from_numpy(np.exp(rng.normal(0, 1.0, (1, i))).astype(np.float32)) * 0.02
    t = torch.from_numpy(rng.standard_t(3, (o, i)).astype(np.float32)) * 0.02
    yield 'student-t (3 dof, heavy tails)', t
    w = g(o, i) * 0.02
    w[:, rng.choice(i, 8, replace=False)] *= 30                       # a few outlier input channels
    yield 'gaussian + 8 outlier input channels x30', w


VARIANTS = {
    'bf16 weights, bf16 activations (reference level)': None,
    'rows224 (current)': 'saved',
    'rows240': lambda w: (lambda s: ((w / s.unsqueeze(-1)).to(G.F8), s.float()))(w.abs().amax(-1).clamp(min=1e-30) / 240.0),
    'rowsmse': lambda w: RP.to_fp8_rows_mse(w),
    # exact weights through the FP8 activation path (lin() widens the "codes" exactly on the CPU): what keeping the
    # block scales in the graph would give; only the activation quantisation remains
    'block (exact weights, FP8 activations)': lambda w: (w.float(), torch.ones(w.shape[:-1])),
}


def packers(model, g):
    saved = RP.to_fp8_rows
    try:
        for name, fn in VARIANTS.items():
            RP.to_fp8_rows = saved if fn == 'saved' else (fn or saved)
            pk = RP.Packer(RP.Checkpoint(model), g, fp8=fn is not None)
            yield name, [[pk.layer(l, k) for l in range(g.L)] for k in range(g.TP)], [pk.head(k) for k in range(g.TP)], pk.embed()
    finally:
        RP.to_fp8_rows = saved


def sub_blocks(model, cfg):
    """every sub-block once (TP=1, 8-token chunk, random residual): rel error of its residual update vs bf16 weights."""
    g = G.Geo(cfg, 1)
    torch.manual_seed(1)
    R, Q, P = 1, 8, 4
    x = G.bf(torch.randn(R * Q, g.S * g.H))
    step = {'x': x, 'pos': torch.arange(Q), 'wslot': torch.arange(Q), 'table': torch.arange(P).reshape(1, P), 'slot': torch.zeros(1, dtype=torch.int64)}
    out = {}
    for name, layers, _, _ in packers(model, g):
        deltas = []
        for l in range(g.L):
            for sub in ('attn', 'mlp'):
                kind = ('kda' if g.attn[l] == 'linear_attention' else 'mla') if sub == 'attn' else g.mlp[l]
                t = {k[len(sub) + 1:]: v for k, v in layers[0][l].items() if k.startswith(sub + '.')}
                t.update(step)
                t.update({k: G.zeros(*v) for k, v in G.state_shapes(kind, g, 8, 2).items()})
                deltas.append((kind, G.sublayer(kind, t, g, R, Q, P, lambda v: v)[0] - x))
        out[name] = deltas
    ref = out.pop(next(iter(VARIANTS)))
    return {name: {kind: rel(d, r) for (kind, d), (_, r) in zip(v, ref)} for name, v in out.items()}, [k for k, _ in ref]


def end_to_end(binary, quick):
    """tiny block-FP8 MoE checkpoint: logits of the CPU mirror (TP=2) per option vs the glm53 oracle."""
    from glm_runner import CpuRunner
    rng = np.random.default_rng(3)
    tokens = [int(t) for t in rng.integers(2, 290, 16 if quick else 32)]
    res = {}
    with tempfile.TemporaryDirectory() as d:
        cfg = tiny_config(moe=True, index_topk=512)
        model = make_checkpoint(Path(d) / 'm', cfg, fp8='block')
        blocks, kinds = sub_blocks(model, cfg)
        res['_blocks'] = blocks
        ref = oracle_logits(binary, model, tokens, list(range(len(tokens))), 'bf16')
        g = G.Geo(cfg, 2)
        for name, layers, heads, embed in packers(model, g):
            r = CpuRunner(g, layers, heads, embed, pages=65, slots=9, max_pages_per_seq=4)
            got = np.concatenate([r.step([(0, [t], i)]).numpy() for i, t in enumerate(tokens)])
            rl = np.linalg.norm(got - ref, axis=-1) / np.linalg.norm(ref, axis=-1)
            res[name] = (float(np.median(rl)), float(np.mean(got.argmax(-1) == ref.argmax(-1))))
        # per-projection requant error on the actual tiny checkpoint (rows224 vs the exact dequantised weight)
        ck = RP.Checkpoint(model)
        errs = [rel(rows(ck.linear(n[:-len('.weight')])), ck.linear(n[:-len('.weight')])) for n in ck.map if n.endswith('_proj.weight')]
        res['_proj_errors'] = (float(np.median(errs)), float(np.max(errs)))
    return res


def main():
    quick = '--quick' in sys.argv
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    print('per projection (1024 x 1024; x: 64 rows, gaussian + 4 outlier channels x20): weight rel error / output rel error')
    names = ['rows224', 'rows240', 'rowsmse', 'fold', 'block']
    print(f'{"weights":42s} ' + ' '.join(f'{n:>17s}' for n in names))
    for label, w in weight_sets(rng, quick=quick):
        x = torch.from_numpy(rng.standard_normal((64, w.shape[1])).astype(np.float32))
        x[:, rng.choice(w.shape[1], 4, replace=False)] *= 20
        m = measure(w, x)
        print(f'{label:42s} ' + ' '.join(f'{m[n][0]:8.4f}/{m[n][1]:.4f}' for n in names), flush=True)
    binary = os.environ.get('GLM53_BIN')
    if binary:
        print('\nend to end, tiny block-FP8 MoE checkpoint (hidden 256, 4 layers, TP=2 CPU mirror) vs glm53 oracle:')
        res = end_to_end(binary, quick)
        pe = res.pop('_proj_errors')
        blocks = res.pop('_blocks')
        print('  per sub-block (TP=1, residual update vs the same block with bf16 weights; median over the 8 sub-blocks / max):')
        for k, v in blocks.items():
            e = list(v.values())
            print(f'    {k:40s} {np.median(e):.4f} / {np.max(e):.4f}')
        print('  end to end (logits; a random tiny network amplifies any FP8 error chaotically, see test_glm_cpu "FP8 e2e (report)"):')
        for k, (med, top) in res.items():
            print(f'  {k:40s} logits rel L2 median {med:.4f}, top-1 {top:.3f}')
        print(f'  per-projection requant error (rows224) on this checkpoint: median {pe[0]:.4f}, max {pe[1]:.4f}')
    else:
        print('\n(GLM53_BIN not set: end-to-end comparison skipped)')


if __name__ == '__main__':
    main()
