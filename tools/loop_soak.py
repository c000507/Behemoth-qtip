#!/usr/bin/env python3
"""Soak of the device loop (box side): continuous batching on the combined plan (tools/loop_tp.py --serve), B rows.

  loop_soak.py JOBJSON
  job: {"S","L","B","K","NB","plan","tokdir","seed","total_tokens","replay_alone","long_prompt","out":name,
        "canary_every": 25}

What runs, in ONE process / one weight copy:
  1. soak: a stream of random requests (prompt = a slice of the real-text token files, length from a mix of block-boundary
     lengths and random lengths, ngen from 6 to 700, some chosen so that the last fed position is exactly S-1 = 2047). Whenever a
     row finishes, the next request is prefilled (chained 128-row blocks), its cache copied into that row and its first token taken
     from the device head, while the other rows keep their state. Idle rows are fed token 1 at position 0. Runs until
     `total_tokens` tokens are generated. Every `canary_every`-th request is the SAME fixed request (prompt + ngen); for it the
     last-layer hidden state of its row is hashed at every step: all canary instances must be bitwise identical whatever row,
     neighbours and time they ran in.
  2. replay: R requests of the soak are run again alone (one row, the rest idle, a different row than in the soak) and once all
     together; tokens must be bitwise equal to the soak's.
  3. long single stream: one request to the context limit (last fed position S-1).
Logs: step-time distribution (steps without a prefill in the iteration), per-window p50 / p99 / max (drift), host / daemon RSS,
/dev/shm use and the device memory counters of both cores every `sample_every` steps, any daemon error."""
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loop_box as lb  # noqa: E402
import real_prep as rp  # noqa: E402

TPn = 2
log = lb.log


DEV_HASH = os.environ.get("SOAK_DEV_HASH", "0") == "1"      # canary hashes through the daemon's `hash` command (0.08 ms / row)


def rss_kb(pid):
    try:
        for ln in open(f"/proc/{pid}/status"):
            if ln.startswith("VmRSS"):
                return int(ln.split()[1])
    except OSError:
        pass
    return -1


def devmem():
    out = []
    for c in range(2):
        try:
            out.append(int(open(f"/sys/devices/virtual/neuron_device/neuron0/neuron_core{c}/stats/memory_usage/device_mem/total").read()))
        except OSError:
            out.append(-1)
    return out


def shm_used():
    try:
        st = os.statvfs("/dev/shm")
        return (st.f_blocks - st.f_bfree) * st.f_frsize
    except OSError:
        return -1


class Ctx:
    def __init__(self, job):
        import loop_head as lh
        import prefill_kv8 as k8m
        import prefill_prep as pp
        import prefill_stream as ps
        self.job = job
        S, L, B, K, NB = job["S"], job["L"], job["B"], job["K"], job["NB"]
        self.S, self.L, self.B, self.K, self.NB = S, L, B, K, NB
        c = lb.dec_cfg(B, S, True)
        self.head = lb.Head(lm=False)
        self.d = lb.Daemon(Path(job["plan"]), lb.OUT / "daemon_soak.log")
        d = self.d
        log("daemon ready")
        t0 = time.time()
        lb.stream_dec_weights(d, c, L, B)
        log(f"weights streamed {time.time() - t0:.1f} s")
        for r in range(TPn):
            d.w(f"PFMASK_r{r}", k8m.causal_mask_q())
            d.w(f"PFSEL_r{r}", k8m.sel8_const(lb.NKV))
        for b in range(NB):
            cs = ps.rope_cs(pp.cfg(128 * b))
            d.wmany([(f"CS{b}_r{r}", cs, 0) for r in range(TPn)])
        self.hd = lh.make_head(d, B, job["plan"], L)
        log("head weights to device %.1f s" % self.hd.load())
        self.rows = lb.Rows(d, c, L, B, S, self.head)
        si_f = Path(job["plan"]).parent / "si.json"
        self.rows.si = {(k if k == "bytes" else int(k)): v for k, v in json.loads(si_f.read_text()).items()}
        self.ng = L // K
        self.tokdir = Path(job["tokdir"])
        self.corpus = {p.stem: json.loads(p.read_text()) for p in sorted(self.tokdir.glob("*.json")) if "__" not in p.stem}
        self.pid = d.p.pid

    def prefill_row(self, b, toks):
        """prefill `toks` (BOS first) into row b of the decode cache; returns the last prompt token's hidden state [H]."""
        d, rows, ng = self.d, self.rows, self.ng
        n = len(toks)
        nb = -(-n // 128)
        assert nb <= self.NB
        padded = np.zeros(nb * 128, np.int64)
        padded[:n] = toks
        padded[n:] = toks[-1]
        emb = self.head.embed(padded)
        d.wmany([(f"X{bb}_r{r}", emb[128 * bb:128 * bb + 128], 0) for bb in range(nb) for r in range(TPn)])
        us = d.run("pb0", f"pb{nb}")
        ylast = d.rmany([(f"YG{ng - 1}_r0", 0, 4 * 128 * rp.H)])[0].view(np.float32).reshape(128, rp.H)[(n - 1) % 128].copy()
        d.run(f"cp{b}a", f"cp{b}b")
        return ylast, us / 1e6

    def first_token(self, b, ylast):
        """first generated token of row b from the device head (the other rows of the head input are zero)."""
        y0 = np.zeros((self.B, rp.H), np.float32)
        y0[b] = ylast
        for r in range(TPn):
            self.d.w(f"Y{self.L - 1}_{r}", y0)
        self.d.run("d1", "h1")
        tok, _ = self.hd.read_tokens(rows=[b])
        return int(tok[b])

    def read_y(self):
        return self.d.rmany([(f"Y{self.L - 1}_0", 0, 4 * self.B * rp.H)])[0].view(np.float32).reshape(self.B, rp.H)


def make_requests(ctx, rng, n_req):
    """random requests: dict(id, name, off, n, ngen, kind)."""
    S = ctx.S
    names = sorted(ctx.corpus)
    bnd = [1, 2, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 1535, 1536, 1537]
    out = []
    for i in range(n_req):
        nm = names[rng.integers(len(names))]
        full = len(ctx.corpus[nm])
        u = rng.random()
        if u < 0.25:
            n = int(bnd[rng.integers(len(bnd))])
        else:
            n = int(rng.integers(2, 1900))
        n = min(n, full)
        off = int(rng.integers(0, max(1, full - n)))
        v = rng.random()
        if v < 0.15:
            ngen = S + 1 - n                      # last fed position n + ngen - 2 = S - 1 (the limit)
            kind = "limit"
        elif v < 0.30:
            ngen = int(rng.integers(500, 900))
            kind = "long"
        else:
            ngen = int(rng.integers(6, 300))
            kind = "short"
        ngen = max(2, min(ngen, S + 1 - n))
        out.append(dict(id=i, name=nm, off=off, n=n, ngen=ngen, kind=kind))
    return out


def req_tokens(ctx, rq):
    full = ctx.corpus[rq["name"]]
    if rq["n"] <= 1:
        return [1]
    return [1] + full[1 + rq["off"]:rq["n"] + rq["off"]]


def run_batch(ctx, queue, stop_tokens=None, canary_ids=(), tag="soak", sample_every=250, idle_pos=0):
    """continuous batching over `queue` (list of requests, consumed in order, `row` field optional = pinned row).
    Returns (results {id: dict(tokens, row, ...)}, step records, samples)."""
    d, rows, B, S = ctx.d, ctx.rows, ctx.B, ctx.S
    res, steps, samples, hashes = {}, [], [], {}
    slot = [None] * B
    tok = [1] * B
    rows.npast = [idle_pos] * B
    qi = 0
    total = 0
    it = 0
    t_start = time.time()
    pf_log = []
    while True:
        # admission
        adm = 0
        for b in range(B):
            if slot[b] is None and qi < len(queue) and (stop_tokens is None or total < stop_tokens):
                rq = queue[qi]
                if rq.get("row") is not None and rq["row"] != b:
                    continue
                qi += 1
                toks = req_tokens(ctx, rq)
                t0 = time.time()
                ylast, us = ctx.prefill_row(b, toks)
                t1 = ctx.first_token(b, ylast)
                pf_log.append(dict(id=rq["id"], n=rq["n"], dev_s=us, wall_s=time.time() - t0))
                slot[b] = dict(rq=rq, gen=[t1], row=b, yh=[] if rq["id"] in canary_ids else None)
                rows.npast[b] = rq["n"]
                tok[b] = t1
                adm += 1
        act = [b for b in range(B) if slot[b] is not None]
        if not act:
            break
        t_all = time.time()
        feed = [tok[b] if slot[b] is not None else 1 for b in range(B)]
        tin = rows.write_inputs(feed)
        for b in range(B):
            assert rows.npast[b] < S, (b, rows.npast[b])
        dev = d.run("d0", "h1") / 1e6
        t0 = time.time()
        new, _ = ctx.hd.read_tokens(rows=act)
        rd = time.time() - t0
        want_y = any(slot[b] is not None and slot[b]["yh"] is not None for b in range(B))
        dev_hash = DEV_HASH and want_y
        if dev_hash:        # the daemon hashes the canary row's hidden state itself (`hash`: one device read, no file)
            yh_dev = {b: d.cmd(f"hash Y{ctx.L - 1}_0 {b * 4 * rp.H} {4 * rp.H}").split()[1] for b in range(B)
                      if slot[b] is not None and slot[b]["yh"] is not None}
        elif want_y:
            Y = ctx.read_y()
        step = time.time() - t_all
        steps.append(dict(i=it, step=step, dev=dev, tin=tin, rd=rd, adm=adm, active=len(act), y=want_y))
        for b in act:
            s_ = slot[b]
            if s_["yh"] is not None:
                s_["yh"].append(yh_dev[b] if dev_hash else hashlib.sha1(Y[b].tobytes()).hexdigest()[:16])
            rows.npast[b] += 1
            tok[b] = int(new[b])
            s_["gen"].append(tok[b])
            total += 1
            if len(s_["gen"]) >= s_["rq"]["ngen"]:
                res[s_["rq"]["id"]] = dict(tokens=s_["gen"], row=b, yh=s_["yh"], rq=s_["rq"], end_it=it)
                slot[b] = None
                rows.npast[b] = idle_pos
                tok[b] = 1
        it += 1
        if it % sample_every == 0:
            sm = dict(it=it, t=time.time() - t_start, total=total, py_rss_mb=rss_kb(os.getpid()) / 1024, daemon_rss_mb=rss_kb(ctx.pid) / 1024,
                      shm_mb=shm_used() / 2 ** 20, devmem=devmem(), done=len(res))
            samples.append(sm)
            ps_ = [s_["step"] for s_ in steps[-sample_every:] if not s_["adm"] and not s_["y"]]
            log(f"[{tag}] it {it} tokens {total} done {len(res)} step p50 {np.percentile(ps_, 50) * 1e3:.1f} max {max(ps_) * 1e3:.1f} ms; "
                f"rss py {sm['py_rss_mb']:.0f} MB daemon {sm['daemon_rss_mb']:.0f} MB shm {sm['shm_mb']:.0f} MB devmem {sm['devmem']}")
    return res, steps, samples, pf_log


def dist(xs):
    xs = np.asarray(xs) * 1e3
    return dict(n=int(len(xs)), mean=float(xs.mean()), p50=float(np.percentile(xs, 50)), p90=float(np.percentile(xs, 90)),
                p99=float(np.percentile(xs, 99)), p999=float(np.percentile(xs, 99.9)), max=float(xs.max()), min=float(xs.min()))


def main(job):
    rng = np.random.default_rng(job.get("seed", 1))
    ctx = Ctx(job)
    out = {"job": job}
    od = lb.OUT / job.get("out", "soak")
    od.mkdir(parents=True, exist_ok=True)
    try:
        # ---------------- 1. soak
        tot = job["total_tokens"]
        reqs = make_requests(ctx, rng, 4000)
        canary = dict(id=-1, name="en_thermo", off=0, n=200, ngen=100, kind="canary")
        queue, cids = [], set()
        for i, rq in enumerate(reqs):
            if i % job.get("canary_every", 25) == 0:
                c_ = dict(canary, id=100000 + i)
                cids.add(c_["id"])
                queue.append(c_)
            queue.append(rq)
        t0 = time.time()
        res, steps, samples, pf_log = run_batch(ctx, queue, stop_tokens=tot, canary_ids=cids, tag="soak", sample_every=job.get("sample_every", 250))
        wall = time.time() - t0
        ntok = sum(len(r["tokens"]) for r in res.values())
        pure = [s["step"] for s in steps if not s["adm"] and not s["y"]]
        win = 1000
        drift = []
        for w in range(0, len(pure), win):
            seg = pure[w:w + win]
            if len(seg) >= 200:
                drift.append(dict(first_step=w, **dist(seg)))
        out["soak"] = dict(wall_s=wall, requests=len(res), tokens=ntok, steps=len(steps), pure_steps=len(pure), step_ms=dist(pure),
                           step_ms_dev=dist([s["dev"] for s in steps if not s["adm"] and not s["y"]]), drift=drift,
                           samples=samples, prefill=dict(n=len(pf_log), dev_ms=dist([p["dev_s"] for p in pf_log]), wall_ms=dist([p["wall_s"] for p in pf_log])),
                           active_mean=float(np.mean([s["active"] for s in steps])),
                           by_kind={k: sum(1 for r in res.values() if r["rq"]["kind"] == k) for k in ("short", "long", "limit", "canary")},
                           max_fed_pos=max((r["rq"]["n"] + len(r["tokens"]) - 2) for r in res.values()))
        out["soak"]["read_ms"] = dist([s["rd"] for s in steps if not s["adm"] and not s["y"]])      # result read (+ host rescoring of the candidate head)
        out["soak"]["head"] = dict(mode=ctx.hd.mode, **{k: v for k, v in getattr(ctx.hd, "stats", {}).items()})
        log(f"head {out['soak']['head']}; read ms {out['soak']['read_ms']}")
        cs = [r for i, r in res.items() if i in cids]
        out["soak"]["canary"] = dict(instances=len(cs), rows=sorted({r["row"] for r in cs}),
                                     tokens_equal=all(c["tokens"] == cs[0]["tokens"] for c in cs),
                                     hashes_equal=all(c["yh"] == cs[0]["yh"] for c in cs))
        log("soak: %d requests %d tokens %d steps wall %.0f s; step ms p50 %.2f p99 %.2f max %.2f; canary %s" % (
            len(res), ntok, len(steps), wall, out["soak"]["step_ms"]["p50"], out["soak"]["step_ms"]["p99"], out["soak"]["step_ms"]["max"], out["soak"]["canary"]))
        (od / "soak_tokens.json").write_text(json.dumps({str(i): dict(tokens=r["tokens"], row=r["row"], rq=r["rq"]) for i, r in res.items()}))
        # ---------------- 2. replay: bitwise vs standalone
        cand = [r for i, r in res.items() if i not in cids]
        cand.sort(key=lambda r: r["rq"]["id"])
        pick = []
        for kind in ("limit", "long", "short"):
            pick += [r for r in cand if r["rq"]["kind"] == kind][:job.get("replay_alone", 6) // 3]
        alone_ok, alone = [], []
        for r in pick:
            rq = dict(r["rq"], row=(r["row"] + 3) % ctx.B)
            rr, st_, _, _ = run_batch(ctx, [rq], tag="alone", sample_every=10 ** 9)
            tk = rr[rq["id"]]["tokens"]
            ok = tk == r["tokens"]
            first_bad = next((i for i, (a, b_) in enumerate(zip(tk, r["tokens"])) if a != b_), None)
            alone.append(dict(id=rq["id"], kind=rq["kind"], n=rq["n"], ngen=rq["ngen"], soak_row=r["row"], alone_row=rq["row"], equal=ok, first_diff=first_bad))
            alone_ok.append(ok)
            log(f"replay alone id {rq['id']} {rq['kind']} n={rq['n']} ngen={rq['ngen']} row {r['row']}->{rq['row']}: {'EQUAL' if ok else 'DIFF at ' + str(first_bad)}")
        grp = pick[:ctx.B]
        q2 = [dict(r["rq"], row=(r["row"] + 5) % ctx.B) for r in grp]
        rr, _, _, _ = run_batch(ctx, q2, tag="together", sample_every=10 ** 9)
        tog = [rr[q["id"]]["tokens"] == r["tokens"] for q, r in zip(q2, grp)]
        out["replay"] = dict(alone=alone, together_equal=tog)
        log(f"replay together (shuffled rows): {sum(tog)}/{len(tog)} equal; alone {sum(alone_ok)}/{len(alone_ok)} equal")
        # ---------------- 3. long single stream to the context limit
        n_l = job.get("long_prompt", 200)
        lq = dict(id=7777, name="en_thermo", off=0, n=n_l, ngen=ctx.S + 1 - n_l, kind="limit", row=0)
        t0 = time.time()
        rr, st_, sm_, _ = run_batch(ctx, [lq], tag="long", sample_every=500)
        tk = rr[7777]["tokens"]
        pst = [s["step"] for s in st_ if not s["adm"]]
        tail = tk[-200:]
        out["long"] = dict(n=n_l, ngen=len(tk), last_fed_pos=n_l + len(tk) - 2, wall_s=time.time() - t0, step_ms=dist(pst),
                           step_ms_first200=dist(pst[:200]), step_ms_last200=dist(pst[-200:]), distinct_tail_tokens=len(set(tail)),
                           tokens_head=tk[:40], tokens_tail=tk[-40:], samples=sm_)
        (od / "long_tokens.json").write_text(json.dumps(tk))
        log(f"long single stream: {len(tk)} tokens to position {n_l + len(tk) - 2}; step p50 {out['long']['step_ms']['p50']:.2f} max {out['long']['step_ms']['max']:.2f} ms")
        out["ok"] = True
    except Exception:  # noqa: BLE001
        out["ok"] = False
        out["error"] = traceback.format_exc()
        log("FAILED " + out["error"])
        try:
            out["daemon_log_tail"] = Path(lb.OUT / "daemon_soak.log").read_text()[-3000:]
        except OSError:
            pass
    (od / "soak.json").write_text(json.dumps(out))
    try:
        ctx.d.close()
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    lb.OUT.mkdir(parents=True, exist_ok=True)
    main(json.loads(Path(sys.argv[1]).read_text()))
