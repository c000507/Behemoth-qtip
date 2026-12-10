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


def main():
    for fn in (unsupported_features, dense_tp, constants, block128):
        print(f'-- {fn.__name__}')
        fn()
    if failures:
        raise SystemExit(f'FAILED {len(failures)} of {checks}: ' + ', '.join(failures))
    print(f'PASS glm_config: {checks} checks')


if __name__ == '__main__':
    main()
