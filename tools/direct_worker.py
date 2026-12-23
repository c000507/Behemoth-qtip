#!/usr/bin/env python3
"""Worker process of the engine's direct-NEFF backend (neuron/cpp/direct_model.cpp spawns it).

Protocol: one JSON object per line on stdin, one JSON reply per line on stdout (stdout carries nothing else; all logging goes to
stderr). Logits for the non-greedy path travel through a shared file (/dev/shm), mmapped by the C++ side.

  {"op":"step","free":[rows of retired requests],"prefill":[{"row":3,"tokens":[...]}],"decode":[{"row":1,"token":5,"pos":17}],"sample":[3,1],"logits":false}
      prefill: prompt chunks into rows: tokens = prompt[begin : begin + len] (begin = 0 starts the row's prompt; a chunk before the final one
      is a whole number of 128-token blocks; "final": true ends the prompt: the row is then copied into its decode row and can be
      sampled; begin / final default to 0 / true = a whole prompt; ONE prompt at a time is in flight); decode: one token per row at position pos (must equal the row's n_past);
      sample: the rows whose next token the caller wants, in order; logits: also the f32 logits of those rows into the shared
      file ([len(sample), vocab], row i of the file = sample[i]).
      -> {"ok":true,"tokens":[...per sample row...],"ms":{...}}   (errors: {"ok":false,"error":"...","fatal":bool})
  {"op":"free","row":3}   -> {"ok":true}
  {"op":"state"}          -> {"ok":true,"npast":[...]}
  {"op":"quit"}

  direct_worker.py --fake [--B 4 --S 2048 --vocab 131072]     host-only FakeSession (tests)
  direct_worker.py --plan PLAN.txt --B 8 --S 2048 --L 40 --K 5 --NB 16 --model-dir DIR   real device
"""
import argparse
import json
import mmap
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direct_session as ds  # noqa: E402


def elog(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def model_eos(model_dir):
    eos = set()
    for fn in ("config.json", "generation_config.json"):
        try:
            c = json.loads((Path(model_dir) / fn).read_text())
        except (OSError, ValueError):
            continue
        e = c.get("eos_token_id")
        if isinstance(e, int):
            eos.add(e)
        elif isinstance(e, list):
            eos.update(int(x) for x in e)
    return sorted(eos) or [2]


class Worker:
    def __init__(self, sess, B, S, vocab, eos):
        self.s, self.B, self.S, self.V, self.eos = sess, B, S, vocab, eos
        self.lpath = f"/dev/shm/direct_logits_{os.getpid()}"
        nb = B * vocab * 4
        with open(self.lpath, "wb") as f:
            f.truncate(nb)
        self.lf = open(self.lpath, "r+b")
        self.lmap = mmap.mmap(self.lf.fileno(), nb)
        self.lview = np.frombuffer(self.lmap, np.float32).reshape(B, vocab)
        self.stats = {"steps": 0, "prefill_chunks": 0, "max_chunk_tokens": 0, "mixed_steps": 0, "prefill_tokens": 0}
        self.stats_file = None      # --stats-file FILE: step / chunk counters, rewritten every step (tests)
        self.gaplog = None          # --gaplog FILE: top-5 (id, logit) of every logits-path sample, for near-tie analysis

    def ready(self):
        return {"ready": True, "B": self.B, "S": self.S, "vocab": self.V, "eos": self.eos, "logits_file": self.lpath,
                "max_context": self.S - 1}

    def step(self, req):
        t0 = time.time()
        s = self.s
        want_logits = bool(req.get("logits"))
        sample = list(req.get("sample", []))
        ms = {}
        got = {}                       # row -> (token, logits row)
        for r in req.get("free", []):
            s.free(int(r))
        pre = req.get("prefill", [])
        st = self.stats
        st["steps"] += 1
        st["prefill_chunks"] += len(pre)
        st["mixed_steps"] += int(bool(pre) and bool(req.get("decode")))
        for p in pre:
            st["prefill_tokens"] += len(p["tokens"])
            st["max_chunk_tokens"] = max(st["max_chunk_tokens"], len(p["tokens"]))
        for p in pre:
            info = s.prefill(int(p["row"]), p["tokens"], int(p.get("begin", 0)), bool(p.get("final", True)))
            for k, v in info.items():
                ms[k] = ms.get(k, 0.0) + v * 1e3
        newly = [int(p["row"]) for p in pre if p.get("final", True) and int(p["row"]) in sample]
        if newly:
            t1 = time.time()
            toks, lg = s.head(newly, want_logits)
            ms["head1"] = (time.time() - t1) * 1e3
            for k, v in getattr(s, "read_info", {}).items():
                ms["h1_" + k] = v
            for i, r in enumerate(newly):
                got[r] = (toks[i], None if lg is None else lg[i])
        dec = req.get("decode", [])
        if dec:
            feeds = {}
            for d_ in dec:
                r = int(d_["row"])
                if r in feeds:
                    raise ValueError(f"row {r} twice in one step")
                if int(d_["pos"]) != s.npast[r]:
                    raise ValueError(f"row {r}: position {d_['pos']} != n_past {s.npast[r]}")
                feeds[r] = int(d_["token"])
            t1 = time.time()
            toks, lg = s.decode(feeds, want_logits)
            ms["decode"] = (time.time() - t1) * 1e3
            for k, v in getattr(s, "read_info", {}).items():
                ms[k] = v
            for i, r in enumerate(feeds):
                got[r] = (toks[i], None if lg is None else lg[i])
        out = []
        for i, r in enumerate(sample):
            if r not in got:
                raise ValueError(f"sample row {r} has no prefill / decode in this step")
            tok, lrow = got[r]
            out.append(tok)
            if want_logits:
                self.lview[i, :] = lrow
                if self.gaplog:
                    top = np.argpartition(-lrow, 5)[:5]
                    top = top[np.argsort(-lrow[top])]
                    self.gaplog.write(json.dumps({"row": r, "pos": int(s.npast[r]), "tok": int(tok), "top": [[int(t), float(lrow[t])] for t in top]}) + "\n")
                    self.gaplog.flush()
        self.dump_stats()
        ms["total"] = (time.time() - t0) * 1e3
        return {"ok": True, "tokens": out, "ms": ms}

    def handle(self, req):
        op = req.get("op")
        if op == "step":
            return self.step(req)
        if op == "free":
            self.s.free(int(req["row"]))
            return {"ok": True}
        if op == "state":
            return {"ok": True, "npast": list(self.s.npast)}
        raise ValueError(f"unknown op {op!r}")

    def dump_stats(self):
        if self.stats_file:
            Path(self.stats_file).write_text(json.dumps(self.stats))

    def close(self):
        self.dump_stats()
        self.s.close()
        try:
            os.unlink(self.lpath)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--plan")
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--S", type=int, default=2048)
    ap.add_argument("--L", type=int, default=40)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--NB", type=int, default=16)
    ap.add_argument("--vocab", type=int, default=131072)
    ap.add_argument("--model-dir", default="/home/ubuntu/work/b18/model")
    ap.add_argument("--gaplog", default="", help="append top-5 logits of every logits-path sample (JSON lines)")
    ap.add_argument("--stats-file", default="")
    ap.add_argument("--step-ms", type=float, default=0.0, help="fake: simulated device time per decode step")
    ap.add_argument("--fake-fail-after", type=int, default=0, help="fake: die with a fatal error at this step (restart tests)")
    ap.add_argument("--fake-fail-marker", default="", help="fake: fail only if this file does not exist yet (created at the failure)")
    a = ap.parse_args()
    eos = model_eos(a.model_dir) if Path(a.model_dir).exists() else [2]
    if a.fake:
        sess = ds.FakeSession(B=a.B, S=a.S, vocab=a.vocab, eos=eos)
        sess.step_ms = a.step_ms
    else:
        import loop_box as lb
        lb.log = elog                   # lb.log prints to stdout: stdout is the protocol channel
        sess = ds.DirectSession(a.plan, a.B, a.S, a.L, a.K, a.NB, Path(a.plan).parent, log=elog)
    w = Worker(sess, a.B, a.S, a.vocab, eos)
    w.stats_file = a.stats_file or None
    if a.gaplog:
        w.gaplog = open(a.gaplog, "a")
    print(json.dumps(w.ready()), flush=True)
    steps = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("op") == "quit":
            break
        steps += 1
        if a.fake_fail_after and steps >= a.fake_fail_after and not (a.fake_fail_marker and Path(a.fake_fail_marker).exists()):
            if a.fake_fail_marker:
                Path(a.fake_fail_marker).write_text("failed\n")
            print(json.dumps({"ok": False, "error": "injected device error", "fatal": True}), flush=True)
            os._exit(3)
        try:
            rep = w.handle(req)
        except ds.SessionError as e:
            rep = {"ok": False, "error": str(e), "fatal": False}
        except (ValueError, KeyError) as e:
            rep = {"ok": False, "error": f"bad request: {e}", "fatal": False}
        except Exception as e:  # noqa: BLE001  device errors: the daemon / device state is unknown
            rep = {"ok": False, "error": f"{type(e).__name__}: {e}", "fatal": True}
        print(json.dumps(rep), flush=True)
        if not rep["ok"] and rep.get("fatal"):
            break
    w.close()


if __name__ == "__main__":
    main()
