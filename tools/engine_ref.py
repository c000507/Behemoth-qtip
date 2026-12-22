#!/usr/bin/env python3
"""Box side, CPU: engine greedy tokens vs the f32 reference (tools/loop_ref.py: f32 forward over the SAME fp8 weights, teacher-forced).

  engine_ref.py DIAG_DIR OUT_DIR [--n 6] [--max-prompt 800] [--min-prompt 150]
Takes greedy requests (temperature 0) with exactly 64 generated tokens from a BEHEMOTH_DIAGNOSTIC_DIR (exact prompt + delivered token ids),
runs the reference on prompt + generated[:63], and reports per request: equal leading tokens (first divergence), top-1 agreement over the 64
steps, and at the first divergence the reference's top-1 / top-2 gap and the rank of the engine's token in the reference logits.
Writes OUT_DIR/ref_summary.json.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

diag, out = Path(sys.argv[1]), Path(sys.argv[2])
a = sys.argv[3:]
opt = lambda k, d: int(a[a.index(k) + 1]) if k in a else d
N, HI, LO = opt("--n", 6), opt("--max-prompt", 800), opt("--min-prompt", 150)
out.mkdir(parents=True, exist_ok=True)
tokdir = out / "tok"
tokdir.mkdir(exist_ok=True)
seen, picks = set(), []
for p in sorted(diag.glob("chatcmpl-*.json"), key=lambda p: p.stat().st_mtime):
    j = json.loads(p.read_text())
    n = j["prompt_tokens"]
    gen = j["tokens"][n:]
    if j["request"].get("temperature", 1) != 0 or len(gen) != 64 or not LO <= n <= HI:
        continue
    key = tuple(j["tokens"][:n])
    if key in seen:
        continue
    seen.add(key)
    picks.append((p.name, n, j["tokens"][:n], gen))
# spread over lengths: shortest, longest, then the rest by quantile
picks.sort(key=lambda x: x[1])
idx = sorted({round(i * (len(picks) - 1) / max(1, N - 1)) for i in range(N)}) if len(picks) > N else range(len(picks))
picks = [picks[i] for i in idx]
seqs = []
for k, (nm, n, pr, gen) in enumerate(picks):
    (tokdir / f"p{k}.json").write_text(json.dumps(pr))
    seqs.append({"name": f"s{k}", "prompt": f"p{k}", "cont": gen})
job = {"tokdir": str(tokdir), "out": str(out / "ref"), "ngen": 64, "seqs": seqs}
(out / "job.json").write_text(json.dumps(job))
print("picked", [(nm, n) for nm, n, _, _ in picks], flush=True)
subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "loop_ref.py"), str(out / "job.json")], check=True)
res = []
for k, (nm, n, pr, gen) in enumerate(picks):
    lg = np.load(out / "ref" / f"s{k}.npy")                      # [64, V]: logits[j] predicts gen[j]
    am = lg.argmax(1)
    eq = am == np.asarray(gen)
    first = int(np.argmax(~eq)) if (~eq).any() else None
    r = {"diag": nm, "prompt_tokens": n, "top1_agree": int(eq.sum()), "steps": 64, "first_divergence": first}
    if first is not None:
        row = lg[first]
        o = np.argsort(-row)
        r["gap_ref_top1_top2"] = float(row[o[0]] - row[o[1]])
        r["gap_ref_top1_vs_engine_token"] = float(row[o[0]] - row[gen[first]])
        r["rank_of_engine_token_in_ref"] = int(np.flatnonzero(o == gen[first])[0])
    # all disagreements: gaps
    r["disagreement_gaps"] = [float(lg[j].max() - lg[j][gen[j]]) for j in np.flatnonzero(~eq)]
    res.append(r)
    print(json.dumps(r), flush=True)
(out / "ref_summary.json").write_text(json.dumps(res, indent=1))
