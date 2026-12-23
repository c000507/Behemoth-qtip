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
        e["BEHEMOTH_NEURON_DIRECT_CMD"] = f"python3 {WORKER} --fake --B {B} --S 2048 --vocab {VOCAB} --model-dir {d} --stats-file {STATS} {extra}"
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


STATS = tempfile.mktemp()


def wstats(_err=None):
    try:
        return json.loads(Path(STATS).read_text())
    except (OSError, ValueError):
        return {}


# the session contract of chunked prefill (fake): chunks == whole prompt, a row mid-prefill cannot decode, free abandons, one prompt in flight
s = ds.FakeSession(B=3, vocab=VOCAB)
pr = prompt_of(5, 700)
s.prefill(1, pr[:256], 0, False)
s.prefill(1, pr[256:512], 256, False)
try:
    s.decode({1: 7})
    check(False, "decode of a row mid-prefill is refused")
except ds.SessionError:
    check(True, "decode of a row mid-prefill is refused")
try:
    s.prefill(1, pr[512:], 500, True)
    check(False, "a chunk at the wrong position is refused")
except ds.SessionError:
    check(True, "a chunk at the wrong position is refused")
s.prefill(1, pr[512:], 512, True)
w = ds.FakeSession(B=1, vocab=VOCAB)
w.prefill(0, pr)
check(s.nxt(1) == w.nxt(0) and s.npast[1] == 700, "chunked prefill of 700 tokens == whole prompt")
s.prefill(2, pr[:128], 0, False)
s.free(2)
try:
    s.prefill(2, pr[128:256], 128, False)
    check(False, "a chunk of a freed (cancelled) prompt is refused")
except ds.SessionError:
    check(True, "a chunk of a freed (cancelled) prompt is refused")

reqs = mixed()
out, err = run(reqs, extra="--step-ms 4")
verify("7 mixed-length requests on 4 rows, device argmax, chunk 256", reqs, out)
ws = wstats(err)
check(ws.get("max_chunk_tokens", 9999) <= 256 and ws.get("prefill_chunks", 0) > 7 and ws.get("mixed_steps", 0) > 0,
      f"prompts reach the worker in chunks of <= 256 tokens with decode rows in the same steps ({ws})")
out, err = run(reqs, env={"BEHEMOTH_PREFILL_CHUNK": "128"})
verify("same, prefill chunk 128 (prompts arrive in several chunks)", reqs, out)
check(wstats(err).get("max_chunk_tokens", 9999) <= 128, "chunk 128: no chunk above 128 tokens")
out, err = run(reqs, env={"BEHEMOTH_PREFILL_CHUNK": "1000", "BEHEMOTH_TOKEN_BUDGET": "2048"})
verify("same, chunk 1000 (rounded down to 896)", reqs, out)
check(wstats(err).get("max_chunk_tokens", 9999) <= 896, "chunk 1000 is rounded down to a multiple of 128")
out, err = run(reqs, env={"BEHEMOTH_PREFILL_CHUNK": "200", "BEHEMOTH_TOKEN_BUDGET": "300"})
verify("same, chunk 200 / budget 300 (rounded to 128, budget raised past chunk + rows)", reqs, out)
out, _ = run(reqs, env={"BEHEMOTH_NEURON_DEVICE_ARGMAX": "0"})
verify("same through the logits path (host sampling, argmax)", reqs, out)
sreq = [dict(r, temperature=1.0, top_k=1, seed=3 + i) for i, r in enumerate(mixed(6))]
out, _ = run(sreq, env={"BEHEMOTH_NEURON_DEVICE_ARGMAX": "0"})
verify("top_k=1 sampling at temperature 1 (logits path)", sreq, out)
out, _ = run(sreq)   # sampling requests: the engine must not take device tokens, and the result is the same here
verify("temperature > 0 requests with device argmax default (engine falls back to logits)", sreq, out)

# prefill order: fifo = arrival order (one prompt in prefill at a time), shortest = fewest remaining prompt tokens first
oreq = [{"tokens": prompt_of(i, n), "max_new": 4, "temperature": 0} for i, n in enumerate((1800, 900, 100, 400))]
out, _ = run(oreq, B=4)
ft = [r["first_token_ms"] for r in out["requests"]]
verify("prefill order test requests exact (fifo)", oreq, out)
check(ft == sorted(ft), f"fifo: first tokens in arrival order ({[round(x) for x in ft]})")
out, _ = run(oreq, B=4, env={"BEHEMOTH_PREFILL_ORDER": "shortest"})
ft = [r["first_token_ms"] for r in out["requests"]]
verify("prefill order test requests exact (shortest first)", oreq, out)
check(ft[2] < ft[3] < ft[1] < ft[0], f"shortest first: 100, 400, 900, 1800-token prompts in that order ({[round(x) for x in ft]})")

# cancellation: request 1 is cancelled after 3 tokens; 9 requests on 2 rows still all finish (rows are freed and reused)
creq = [dict(r) for r in mixed(9, 40)]
creq[1]["cancel_after"] = 3
creq[4]["cancel_after"] = 1
out, _ = run(creq, B=2, extra="--step-ms 15")      # slow steps: the CLI polls every 20 ms, a cancel must land while the request runs
verify("cancellation on 2 rows with 9 requests (the others exact)", creq, out, skip=(1, 4))
check(out["requests"][1]["finish"] == "cancelled" and out["requests"][4]["finish"] == "cancelled", "cancelled requests report cancelled")

# cancellation MID-PREFILL (a 2000-token prompt, 8 chunks of 256 at ~30 ms each, cancelled at the first 20 ms poll): the row is freed, the next
# prompts (3 more than rows) run exact on it
mreq = [dict(r) for r in mixed(6, 12)]
mreq[0] = {"tokens": prompt_of(99, 2000), "max_new": 12, "temperature": 0, "cancel_after": 0}
mreq[1] = {"tokens": prompt_of(98, 1900), "max_new": 12, "temperature": 0, "cancel_after": 0}
out, _ = run(mreq, B=2, extra="--step-ms 60")
verify("cancel of prompts mid-prefill on 2 rows with 6 requests (the others exact)", mreq, out, skip=(0, 1))
check(out["requests"][0]["finish"] == "cancelled" and len(out["requests"][0]["tokens"]) == 0, "mid-prefill cancel: reported cancelled, no tokens")
check(out["metrics"].get("kv_pages_free") == out["metrics"].get("kv_pages_total", out["metrics"].get("kv_pages_free")), "pages all free after the run")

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
