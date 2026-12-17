#!/usr/bin/env python3
"""Box-side: largest attention logit (q.k / sqrt(D)) per layer, f64 forward of
the 4 batch_prep prompts (128 tokens each) through 40 Devstral layers. Answers
whether the old exp-without-max-subtraction (f32 exp overflows above 88.7)
was ever at risk.

    python3 score_max.py NP L
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_prep as bp  # noqa: E402
import real_prep as rp  # noqa: E402


def main(NP, L):
    emb = rp.safetensor("model.embed_tokens.weight")
    Hs = [rp.bf16_rows(emb[bp.tokens(p)]).astype(np.float64) for p in range(NP)]
    D, G, T = rp.D, rp.NQ // rp.NKV, bp.POS + 1
    causal = np.tril(np.ones((T, T), bool))
    worst = (-1e30, None)
    for l in range(L):
        Wfull, g1, g2 = rp.layer_codes(l)
        Wf = {k: rp.deq(cd, sc) for k, (cd, sc) in Wfull.items()}
        mx_all, mx_last = -1e30, -1e30
        for p in range(NP):
            xn = rp.rms(Hs[p], g1)
            q = rp.rope((xn @ Wf["q"]).reshape(T, rp.NQ, D), np.arange(T))
            k = rp.rope((xn @ Wf["k"]).reshape(T, rp.NKV, D), np.arange(T))
            for h in range(rp.NQ):
                sc = q[:, h] @ k[:, h // G].T / np.sqrt(D)
                mx_all = max(mx_all, float(sc[causal].max()))
                mx_last = max(mx_last, float(sc[-1].max()))
            Hs[p] = rp.forward_seq(Hs[p], Wf, g1, g2)[0]
        worst = max(worst, (mx_all, l))
        print(f"layer {l:2d}: max logit over all positions {mx_all:8.2f}, at the decode position {mx_last:8.2f}",
              flush=True)
    print(f"largest logit {worst[0]:.2f} (layer {worst[1]}); f32 exp overflows above 88.72, bf16 the same")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
