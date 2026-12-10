"""Host checks of the GLM Neuron config path and repacker that need neither a device nor the glm53 oracle binary:
unsupported config features are rejected (glm_graphs.Geo.validate, the oracle's set), the all-dense model shards at
any TP its dense dimensions allow, trace-time constants are recorded, block-128 FP8 scales are read as the oracle reads
them, and the selection / routing top-k is lowest-index-first on ties.

    python neuron/tests/test_glm_config.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import glm_graphs as G
import glm_repack as RP
from glm_tiny import tiny_config, write_safetensors

failures, checks = [], 0


def check(ok, name):
    global checks
    checks += 1
    print(f'{"ok  " if ok else "FAIL"} {name}', flush=True)
    if not ok:
        failures.append(name)


def rejects(cfg, needle, tp=1, ep=None):
    try:
        G.Geo(cfg, tp, ep)
    except ValueError as e:
        return needle in str(e)
    return False


def fixture(name):
    return json.loads((ROOT / 'glm53' / 'tests' / 'fixtures' / name).read_text())


def unsupported_features():
    cases = [
        ({'index_kpool_always_select_tail': False}, 'index_kpool_always_select_tail'),
        ({'index_kpool_compress': False}, 'index_kpool_compress'),
        ({'mhc': False}, 'mhc'),
        ({'scoring_func': 'softmax'}, 'scoring_func'),
        ({'topk_method': 'greedy'}, 'topk_method'),
        ({'attention_bias': True}, 'attention_bias'),
        ({'num_key_value_heads': 2}, 'num_key_value_heads'),
        ({'index_topk': 18}, 'index_topk 18'),
        ({'index_topk': 2}, 'index_topk 2'),
        ({'hidden_act': 'gelu'}, 'hidden_act'),
        ({'model_type': 'glm4_moe'}, 'model_type'),
        ({'n_group': 3}, 'expert groups'),
        ({'topk_group': 3}, 'expert groups'),
    ]
    for override, needle in cases:
        check(rejects(tiny_config(moe=True, **override), needle), f'rejects {override}')
    cfg = tiny_config(moe=True)
    del cfg['text_config']['mhc']
    check(rejects(cfg, 'mhc'), 'rejects a config without mhc (the oracle requires mhc: true)')
    # routing options only matter with MoE layers (the oracle checks them per sparse layer)
    try:
        G.Geo(tiny_config(moe=False, scoring_func='softmax', topk_method='greedy'), 1)
        ok = True
    except ValueError:
        ok = False
    check(ok, 'all-dense model: routing options are not checked')
    # the existing rejections still hold
    check(rejects(tiny_config(qk_rope_head_dim=64), 'NoPE'), 'rejects RoPE MLA')
    check(rejects(tiny_config(indexer_types=['full', 'shared', 'full', 'full']), 'shared indexer'), 'rejects shared indexers')
    # indexer_rope_interleave is accepted and has no effect: with qk_rope_head_dim 0 the indexer has no rotary part
    a, b = G.Geo(tiny_config(indexer_rope_interleave=True), 1), G.Geo(tiny_config(indexer_rope_interleave=False), 1)
    check(a.meta() == b.meta(), 'indexer_rope_interleave accepted, no effect (NoPE indexer)')
    for name in ('dense_config.json', 'original_config.json'):
        try:
            G.Geo(fixture(name), 8)
            ok = True
        except ValueError as e:
            ok = False
            print('   ', e)
        check(ok, f'{name}: accepted')


def dense_tp():
    dense, moe = fixture('dense_config.json'), fixture('original_config.json')
    for tp in (8, 16, 32, 64):
        try:
            g = G.Geo(dense, tp)
            ok = g.El == 0 and g.ffl * tp == g.FF and not g.has_moe
        except ValueError as e:
            ok = False
            print('   ', e)
        check(ok, f'dense 80L (n_routed_experts 288 in its config, no MoE layer): TP={tp} accepted')
    check(rejects(moe, 'routed experts / EP', 64), 'MoE: TP=64 with EP=64 rejected (288 experts)')
    try:
        g = G.Geo(moe, 64, 32)
        ok = g.El == 9 and g.ETP == 2
    except ValueError:
        ok = False
    check(ok, 'MoE: TP=64 EP=32 (ETP=2) accepted')
    # the MoE checkpoint truncated to its first 3 (dense) layers: no expert sharding checks either
    try:
        G.Geo(RP.truncate_config(moe, 3), 64)
        ok = True
    except ValueError:
        ok = False
    check(ok, 'MoE checkpoint truncated to its 3 dense layers: TP=64 accepted')


def constants():
    a, b = G.Geo(tiny_config(), 2), G.Geo(tiny_config(index_topk=32, routed_scaling_factor=1.5), 2)
    ca, cb = a.meta()['constants'], b.meta()['constants']
    check(ca['index_topk'] == 16 and ca['routed_scaling_factor'] == 2.5 and ca['rms_norm_eps'] == 1e-5, 'constants recorded')
    check({k for k in ca if ca[k] != cb[k]} == {'index_topk', 'routed_scaling_factor'}, 'constants differ exactly where the config does')
    check(json.loads(json.dumps(a.meta())) == a.meta(), 'meta round-trips through JSON')


def block128():
    """weight_scale_inv blocks are 128 x 128 whatever the weight's size (the oracle: scale (i / 128, j / 128))."""
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        out, inp = 300, 200                      # not multiples of 128: 3 x 2 blocks, the last ones partial
        codes = torch.from_numpy(rng.standard_normal((out, inp)).astype(np.float32) * 50).to(G.F8)
        scales = rng.uniform(0.5, 2.0, (3, 2)).astype(np.float32)
        bad = rng.uniform(0.5, 2.0, (4, 2)).astype(np.float32)
        tensors = {'w.weight': ('F8_E4M3', [out, inp], codes.view(torch.uint8).numpy().tobytes()), 'w.weight_scale_inv': scales,
                   'v.weight': ('F8_E4M3', [out, inp], codes.view(torch.uint8).numpy().tobytes()), 'v.weight_scale_inv': bad}
        write_safetensors(Path(d) / 'model.safetensors', tensors)
        ck = RP.Checkpoint(d)
        got = ck.linear('w').numpy()
        i, j = np.meshgrid(np.arange(out), np.arange(inp), indexing='ij')
        want = codes.float().numpy() * scales[i // 128, j // 128]
        check(np.array_equal(got, want), 'block-128 dequantisation of a 300 x 200 weight (partial blocks) = oracle indexing')
        # the old inference (ceil(rows / scale_rows) = 100-row blocks) differs: the test would catch it
        check(not np.array_equal(got, codes.float().numpy() * scales[i // 100, j // 100]), '(block size not inferred from the scale shape)')
        try:
            ck.linear('v')
            ok = False
        except SystemExit as e:
            ok = '[4, 2]' in str(e) and '[3, 2]' in str(e)
        check(ok, 'a scale tensor of the wrong shape is refused')


def reference_topk(score, k, valid=None):
    """The oracle's selection: sort by (score descending, index ascending), first k valid entries."""
    out = np.zeros(score.shape, bool)
    for idx in np.ndindex(score.shape[:-1]):
        s = score[idx]
        cand = [i for i in range(len(s)) if valid is None or valid[idx][i]]
        for i in sorted(cand, key=lambda i: (-s[i], i))[:k]:
            out[idx][i] = True
    return out


def ties():
    rng = np.random.default_rng(5)
    ok_all = True
    for trial in range(200):
        n = int(rng.integers(3, 40))
        k = int(rng.integers(1, n + 1))
        score = rng.integers(-3, 4, (2, 3, n)).astype(np.float32) * float(rng.choice([1.0, 0.37, 1e-3]))  # many exact ties
        valid = rng.random((2, 3, n)) < 0.8 if trial % 2 else None
        got = G.topk_mask(torch.from_numpy(score), k, None if valid is None else torch.from_numpy(valid)).numpy()
        want = reference_topk(score, k, valid)
        if not np.array_equal(got, want):
            ok_all = False
            print('    mismatch', score, k, valid, got, want)
            break
    check(ok_all, 'topk_mask = oracle order (score desc, index asc) on 200 random tie-heavy cases, with / without a valid mask')
    # equal non-zero pool scores: exactly k pools, the lowest ones (the old score - pidx * 1e-30 tie-break selected all
    # of them: 1e-30 is below the resolution of a non-zero f32 score)
    score = torch.tensor([[[0.5, 0.25, 0.5, 0.5, 0.5, 0.1]]])
    old = score - torch.arange(6).float() * 1e-30
    old_count = int((old >= torch.topk(old, 2, dim=-1)[0][..., -1:]).sum())
    got = G.topk_mask(score, 2)
    check(got.tolist() == [[[True, False, True, False, False, False]]] and old_count == 4, 'equal non-zero pool scores: k pools, lowest first (old rule: 4 of k=2)')
    # MoE routing with tied router choices and tied groups: the oracle's experts (lowest index on ties)
    cfg = tiny_config(moe=True, n_routed_experts=8, num_experts_per_tok=2, n_group=4, topk_group=2)
    g = G.Geo(cfg, 1)
    H = g.H
    n = torch.randn(3, H)
    t = {'rw': torch.zeros(8, H), 'rb': torch.tensor([0.1, 0.1, 0.3, 0.1, 0.1, 0.1, 0.3, 0.1])}
    comb = G.route(n, t, g)
    # sigmoid(0) = 0.5: choice = 0.5 + rb. Group sums (top 2 of 2): [1.2, 1.4, 1.2, 1.4] -> groups 1 and 3; experts in them
    # {2: .8, 3: .6, 6: .8, 7: .6} -> 2 and 6
    sel = (comb > 0).numpy()
    check(all(np.flatnonzero(r).tolist() == [2, 6] for r in sel), 'routing ties -> oracle experts [2, 6]')
    t['rb'] = torch.full((8,), 0.2)          # everything tied: groups 0 and 1, experts 0 and 1
    sel = (G.route(n, t, g) > 0).numpy()
    check(all(np.flatnonzero(r).tolist() == [0, 1] for r in sel), 'all-tied routing -> experts [0, 1]')
    w = G.route(n, t, g)
    check(torch.allclose(w.sum(-1), torch.full((3,), g.rscale)), 'routing weights still sum to routed_scaling_factor')


def fp8_scale_modes():
    """--fp8-scale mse keeps the graphs' contract (E4M3 codes <= 224, f32 per-row scale) and lowers the row error."""
    torch.manual_seed(3)
    w = torch.randn(2, 64, 300) * torch.exp(torch.randn(2, 64, 1))
    ca, sa = RP.to_fp8_rows(w)
    cm, sm = RP.to_fp8_rows_mse(w)
    ok = cm.dtype == G.F8 and cm.shape == w.shape and sm.shape == w.shape[:-1] and bool(torch.isfinite(cm.float()).all())
    ok = ok and float(cm.float().abs().max()) <= 224 and bool((sm > 0).all())
    err = lambda c, s: float(((c.float() * s.unsqueeze(-1) - w) ** 2).sum())
    check(ok and err(cm, sm) <= err(ca, sa), f'mse row scales: contract kept, squared error {err(cm, sm):.4g} <= amax {err(ca, sa):.4g}')
    check(RP.FP8_SCALE == 'amax' and float(ca.float().abs().max()) == 224, 'default stays amax / 224')


def main():
    for fn in (unsupported_features, dense_tp, constants, block128, ties, fp8_scale_modes):
        print(f'-- {fn.__name__}')
        fn()
    if failures:
        raise SystemExit(f'FAILED {len(failures)} of {checks}: ' + ', '.join(failures))
    print(f'PASS glm_config: {checks} checks')


if __name__ == '__main__':
    main()
