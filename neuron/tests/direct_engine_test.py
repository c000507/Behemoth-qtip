#!/usr/bin/env python3
"""Host test of the direct-NEFF backend behind the real engine (neuron_engine_cli_direct, built by neuron/cpp/host_test.sh) on the
fake worker (tools/direct_worker.py --fake): the token after a row's history is a hash of the WHOLE history, so a row mix-up, a wrong
position, a lost prompt chunk or a leaked / reused row changes the stream.

  direct_engine_test.py BUILD/neuron_engine_cli_direct
Checks: more requests than rows (queued by max_running), mixed prompt lengths, prefill chunking (256 / 128 / 1000), device-argmax tokens vs
the logits path (BEHEMOTH_NEURON_DEVICE_ARGMAX=0, also top_k=1 sampling), cancellation (rows reused afterwards), and a worker failure
(the engine fails the in-flight requests, restarts the worker, serves the next wave correctly).
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import direct_session as ds  # noqa: E402

CLI = sys.argv[1]
WORKER = ROOT / "tools" / "direct_worker.py"
VOCAB = 131072
fails = 0


def check(cond, msg):
    global fails
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    fails += not cond


def expected(prompt, n):
    s = ds.FakeSession(B=1, vocab=VOCAB)
    s.prefill(0, prompt)
    out = [s.nxt(0)]
    while len(out) < n:
        s.hist[0].append(out[-1])
        out.append(s.nxt(0))
    return out


def prompt_of(seed, n):
    return [1] + [(seed * 7919 + i * 104729) % (VOCAB - 3) + 3 for i in range(n - 1)]


def run(reqs, B=4, env=None, extra="", timeout=300):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "config.json").write_text(json.dumps({"vocab_size": VOCAB, "eos_token_id": 2}))
        (Path(d) / "requests.json").write_text(json.dumps(reqs))
        e = dict(os.environ)
        e["BEHEMOTH_NEURON_DIRECT_CMD"] = f"python3 {WORKER} --fake --B {B} --S 2048 --vocab {VOCAB} --model-dir {d} {extra}"
        e["BEHEMOTH_NEURON_NEFF_DIR"] = d
        e.update(env or {})
        p = subprocess.run([CLI, d, str(Path(d) / "requests.json")], capture_output=True, text=True, env=e, timeout=timeout)
        if p.returncode:
            print(p.stderr[-2000:])
            raise SystemExit(f"cli failed rc={p.returncode}")
        out = json.loads(p.stdout[p.stdout.index("{"):])
        return out, p.stderr


def mixed(n_req=7, new=24):
    lens = [5, 100, 300, 700, 1500, 2000, 129, 128, 1]
    return [{"tokens": prompt_of(i, lens[i % len(lens)]), "max_new": new, "temperature": 0} for i in range(n_req)]


def verify(name, reqs, out, skip=()):
    ok = True
    for i, (r, o) in enumerate(zip(reqs, out["requests"])):
        if i in skip:
            continue
        exp = expected(r["tokens"], r["max_new"])
        if o["tokens"] != exp or o.get("finish") not in ("length", "stop"):
            ok = False
            print(f"   request {i} (prompt {len(r['tokens'])}): got {o['tokens'][:6]}... finish={o.get('finish')} error={o.get('error')} expected {exp[:6]}...")
    check(ok, name)


reqs = mixed()
out, _ = run(reqs)
verify("7 mixed-length requests on 4 rows, device argmax, chunk 256", reqs, out)
out, _ = run(reqs, env={"BEHEMOTH_PREFILL_CHUNK": "128"})
verify("same, prefill chunk 128 (prompts arrive in several chunks)", reqs, out)
out, _ = run(reqs, env={"BEHEMOTH_PREFILL_CHUNK": "1000", "BEHEMOTH_TOKEN_BUDGET": "2048"})
verify("same, chunk 1000", reqs, out)
out, _ = run(reqs, env={"BEHEMOTH_NEURON_DEVICE_ARGMAX": "0"})
verify("same through the logits path (host sampling, argmax)", reqs, out)
sreq = [dict(r, temperature=1.0, top_k=1, seed=3 + i) for i, r in enumerate(mixed(6))]
out, _ = run(sreq, env={"BEHEMOTH_NEURON_DEVICE_ARGMAX": "0"})
verify("top_k=1 sampling at temperature 1 (logits path)", sreq, out)
out, _ = run(sreq)   # sampling requests: the engine must not take device tokens, and the result is the same here
verify("temperature > 0 requests with device argmax default (engine falls back to logits)", sreq, out)

# cancellation: request 1 is cancelled after 3 tokens; 9 requests on 2 rows still all finish (rows are freed and reused)
creq = [dict(r) for r in mixed(9, 40)]
creq[1]["cancel_after"] = 3
creq[4]["cancel_after"] = 1
out, _ = run(creq, B=2, extra="--step-ms 15")      # slow steps: the CLI polls every 20 ms, a cancel must land while the request runs
verify("cancellation on 2 rows with 9 requests (the others exact)", creq, out, skip=(1, 4))
check(out["requests"][1]["finish"] == "cancelled" and out["requests"][4]["finish"] == "cancelled", "cancelled requests report cancelled")

# worker failure: wave 1 fails (engine stays up), wave 2 on the restarted worker is exact
marker = tempfile.mktemp()
w1 = [dict(r) for r in mixed(3, 40)]
w2 = [dict(r) for r in mixed(5, 20)]
w2[0]["barrier"] = True
out, err = run(w1 + w2, extra=f"--fake-fail-after 6 --fake-fail-marker {marker}")
rs = out["requests"]
check(all(r.get("finish") == "error" for r in rs[:3]), "wave 1: in-flight requests fail with error on a worker failure")
verify("wave 2 after the restart is exact", w2, {"requests": rs[3:]})
check(out["metrics"].get("backend_restarts") == 1, "backend_restarts == 1 in the metrics")
try:
    os.unlink(marker)
except OSError:
    pass
print("FAILED" if fails else "PASS direct engine tests")
sys.exit(1 if fails else 0)
