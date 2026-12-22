#!/usr/bin/env python3
"""f32 teacher-forced reference forward for the loop validation (box side, CPU).

Weights: the engine's prepared fp8 shards dequantised to f32 (the SAME weights the device uses; activations, KV and
the attention are f32, nothing is quantised). So the reference isolates activation / KV / softmax quantisation of the
direct path (fp8 activations per row, fp8 KV) from weight quantisation. It is NOT the bf16 HF model: the bf16
checkpoint is not on the box.

usage: loop_ref.py JOB.json
  job: {"tokdir", "out", "ngen", "seqs": [{"name", "prompt", "cont": [...ngen tokens...]}], "save_h": false,
        "no_logits": false}
  save_h: also out/<name>.h.npy = the last-layer hidden states [ngen, H] f32 (before the final norm);
  no_logits: skip the [ngen, V] logits files (the hidden states are enough for a head study).
For every sequence = prompt tokens + cont[:ngen-1] (teacher forcing) the logits that predict cont[0..ngen-1] are
saved to out/<name>.npy ([ngen, V] f32): logits[j] = distribution after prompt + cont[:j].
The prompt part is computed once per prompt and shared by all its continuations (layer by layer, weights dequantised
once per layer).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_prep as rp  # noqa: E402

H, D, NQ, NKV, EPS = rp.H, rp.D, rp.NQ, rp.NKV, rp.EPS
G = NQ // NKV


def rms32(x, g):
    x64 = x.astype(np.float64)
    return (x64 / np.sqrt((x64 * x64).mean(-1, keepdims=True) + EPS) * g).astype(np.float32)


def rope32(z, pos):
    return rp.rope(z.astype(np.float64), pos).astype(np.float32)


def attend(q, K, V, qpos0):
    """q [Tq, NQ, D] (positions qpos0..), K / V [Tk, NKV, D] (positions 0..Tk-1) -> [Tq, NQ*D]; causal."""
    Tq, Tk = q.shape[0], K.shape[0]
    out = np.empty((Tq, NQ, D), np.float32)
    mask = np.arange(Tk)[None, :] > (qpos0 + np.arange(Tq))[:, None]
    for h in range(NQ):
        j = h // G
        sc = (q[:, h] @ K[:, j].T) * np.float32(1.0 / np.sqrt(D))
        sc[mask] = -np.inf
        sc -= sc.max(1, keepdims=True)
        p = np.exp(sc)
        p /= p.sum(1, keepdims=True)
        out[:, h] = p @ V[:, j]
    return out.reshape(Tq, NQ * D)


def layer(Wf, g1, g2, Hp, Hcs):
    """one decoder layer on the prompt rows Hp [n, H] and a list of continuation row blocks Hcs [[m, H]]; the
    continuation rows attend to the prompt K/V and to their own earlier rows."""
    n = Hp.shape[0]

    def qkv(Hx, pos):
        xn = rms32(Hx, g1)
        q = rope32((xn @ Wf["q"]).reshape(-1, NQ, D), pos)
        k = rope32((xn @ Wf["k"]).reshape(-1, NKV, D), pos)
        v = (xn @ Wf["v"]).reshape(-1, NKV, D)
        return q, k, v

    def finish(Hx, a):
        h1 = Hx + a @ Wf["o"]
        hn = rms32(h1, g2)
        gg, uu = hn @ Wf["g"], hn @ Wf["u"]
        return h1 + ((gg / (1 + np.exp(-gg))) * uu) @ Wf["d"]

    q, k, v = qkv(Hp, np.arange(n))
    outp = finish(Hp, attend(q, k, v, 0))
    outc = []
    for Hc in Hcs:
        m = Hc.shape[0]
        qc, kc, vc = qkv(Hc, n + np.arange(m))
        outc.append(finish(Hc, attend(qc, np.concatenate([k, kc]), np.concatenate([v, vc]), n)))
    return outp, outc


def main(job):
    t00 = time.time()
    ngen = job["ngen"]
    tokdir = Path(job["tokdir"])
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    emb = rp.safetensor("model.embed_tokens.weight")
    normf = rp.bf16_rows(rp.safetensor("model.norm.weight"))
    head = rp.safetensor("lm_head.weight")
    byp = {}
    for s in job["seqs"]:
        byp.setdefault(s["prompt"], []).append(s)
    state = {}
    for pr, seqs in byp.items():
        toks = json.loads((tokdir / f"{pr}.json").read_text())
        Hp = rp.bf16_rows(emb[np.asarray(toks)]).astype(np.float32)
        Hcs = [rp.bf16_rows(emb[np.asarray(s["cont"][:ngen - 1])]).astype(np.float32) for s in seqs]
        state[pr] = (Hp, Hcs)
    L = job.get("L", 40)
    for l in range(L):
        t0 = time.time()
        Wfull, g1, g2 = rp.layer_codes(l)
        Wf = {k: rp.deq(cd, sc).astype(np.float32) for k, (cd, sc) in Wfull.items()}
        del Wfull
        for pr in byp:
            Hp, Hcs = state[pr]
            state[pr] = layer(Wf, g1, g2, Hp, Hcs)
        print(f"ref layer {l}: {time.time() - t0:.1f} s (total {time.time() - t00:.0f} s)", flush=True)
    del Wf
    V = head.shape[0]
    if not job.get("no_logits"):
        head32 = np.empty(head.shape, np.float32)
        for i in range(0, V, 8192):
            head32[i:i + 8192] = rp.bf16_rows(head[i:i + 8192])
    for pr, seqs in byp.items():
        Hp, Hcs = state[pr]
        for s, Hc in zip(seqs, Hcs):
            rows = np.concatenate([Hp[-1:], Hc])            # hidden after prompt + cont[:j], j = 0..ngen-1
            if job.get("save_h"):
                np.save(out / f"{s['name']}.h.npy", rows.astype(np.float32))
            if job.get("no_logits"):
                continue
            h = rms32(rows, normf)
            np.save(out / f"{s['name']}.npy", (head32 @ h.T).T.astype(np.float32))
            print("saved", s["name"], flush=True)
    print(f"ref done {time.time() - t00:.0f} s", flush=True)


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()))
