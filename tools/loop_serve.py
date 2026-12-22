#!/usr/bin/env python3
"""Box side of the combined plan (tools/loop_tp.py `--serve`): prefill, decode and head graphs in ONE process / one set of
weight buffers. A job = rows (prompts): per row prefill (chained 128-row blocks) -> device copy of its fp8 KV cache into
row b of the decode cache -> first token through the device head -> all rows decode together with the device head.

  loop_serve.py serve JOBJSON
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loop_box as lb  # noqa: E402
import real_prep as rp  # noqa: E402

TPn = 2


def run_serve(job):
    import loop_head as lh
    import prefill_kv8 as k8m
    import prefill_prep as pp
    import prefill_stream as ps
    S, L, B, K, NB = job["S"], job["L"], job["B"], job["K"], job["NB"]
    log = lb.log
    c = lb.dec_cfg(B, S, True)
    head = lb.Head(lm=any(j_.get("verify") for j_ in job["jobs"]))
    d = lb.Daemon(Path(job["plan"]), lb.OUT / "daemon_serve.log")
    log("daemon ready (prefill + decode + head NEFFs loaded)")
    t0 = time.time()
    lb.stream_dec_weights(d, c, L, B)
    log(f"weights streamed {time.time() - t0:.1f} s (one copy: prefill and decode share it)")
    for r in range(TPn):
        d.w(f"PFMASK_r{r}", k8m.causal_mask_q())
        d.w(f"PFSEL_r{r}", k8m.sel8_const(lb.NKV))
    for b in range(NB):
        cs = ps.rope_cs(pp.cfg(128 * b))
        d.wmany([(f"CS{b}_r{r}", cs, 0) for r in range(TPn)])
    hd = lh.make_head(d, B, job["plan"], L, host=head)
    log(f"head: {hd.mode}" + (f" (delta {float(hd.delta)}, host lm_head rows in position order {hd.t_init:.1f} s)" if hd.mode == "cand" else ""))
    log("head weights to device %.1f s" % hd.load())
    rows = lb.Rows(d, c, L, B, S, head)
    si_f = Path(job["plan"]).parent / "si.json"
    rows.si = {(k if k == "bytes" else int(k)): v for k, v in json.loads(si_f.read_text()).items()}
    ng = L // K
    tokdir = Path(job["tokdir"])
    for jb in job["jobs"]:
        names = jb["rows"]
        t_req = time.time()
        y0 = np.zeros((B, rp.H), np.float32)
        ylay0 = {g * K + K - 1: np.zeros((B, rp.H), np.float32) for g in range(ng)} if jb.get("ylayers") else None
        pf_info = []
        for b, nm in enumerate(names):
            toks = json.loads((tokdir / f"{nm}.json").read_text())
            n = len(toks)
            nb = -(-n // 128)
            assert nb <= NB and n + jb.get("ngen", job["ngen"]) + 1 < S, (nm, n)
            padded = np.zeros(nb * 128, np.int64)
            padded[:n] = toks
            padded[n:] = toks[-1]
            emb = head.embed(padded)
            t0 = time.time()
            d.wmany([(f"X{bb}_r{r}", emb[128 * bb:128 * bb + 128], 0) for bb in range(nb) for r in range(TPn)])
            t_in = time.time() - t0
            us = d.run("pb0", f"pb{nb}")
            t0 = time.time()
            ylast = d.rmany([(f"YG{ng - 1}_r0", 0, 4 * 128 * rp.H)])[0].view(np.float32).reshape(128, rp.H)
            y0[b] = ylast[(n - 1) % 128]
            if ylay0 is not None:            # the prefill's output at every layer-group boundary, last prompt row
                for g_, a_ in enumerate(d.rmany([(f"YG{g}_r0", 0, 4 * 128 * rp.H) for g in range(ng)])):
                    ylay0[g_ * K + K - 1][b] = a_.view(np.float32).reshape(128, rp.H)[(n - 1) % 128]
            t_rd = time.time() - t0
            t0 = time.time()
            ucp = d.run(f"cp{b}a", f"cp{b}b")
            t_cp = time.time() - t0
            rows.npast[b] = n
            pf_info.append(dict(row=b, prompt=nm, n=n, blocks=nb, prefill_dev_s=us / 1e6, host_in_s=t_in, read_s=t_rd,
                                cache_copy_s=t_cp))
            log(f"row {b} {nm}: n={n} prefill device {us / 1e3:.0f} ms, host in {t_in * 1e3:.0f} ms, last-row read {t_rd * 1e3:.0f} ms, "
                f"cache copy to row {b}: {t_cp * 1e3:.0f} ms")
        t_pf = time.time() - t_req
        t0 = time.time()
        ylog = [] if jb.get("ylog") else None
        force = None
        if jb.get("force"):            # teacher forcing: per row the tokens fed at step j (j < ngen - 1)
            force = [list(json.loads((tokdir / f"{fn}.json").read_text())) for fn in jb["force"]]
        ylayers = {l_: [] for l_ in ylay0} if ylay0 is not None else None
        toks, steps, flips = lb.generate_dev(rows, hd, jb.get("ngen", job["ngen"]), y0, force, verify=head if jb.get("verify") else None,
                                             ylog=ylog, ylayers=ylayers, ylay0=ylay0)
        wall = time.time() - t0
        od = lb.OUT / jb["name"]
        od.mkdir(parents=True, exist_ok=True)
        if ylog is not None:
            np.save(od / "y.npy", np.stack(ylog, 1))          # [B, ngen, H] f32
        if ylayers is not None:                               # [B, n_groups, ngen, H] f32 (layers K-1, 2K-1, ...)
            np.save(od / "ylayers.npy", np.stack([np.stack(ylayers[l_], 1) for l_ in sorted(ylayers)], 1))
        keys = ("in", "dev", "rd", "step")
        agg = {k: float(np.mean([s_[k] for s_ in steps[1:]])) for k in keys}
        (od / "result.json").write_text(json.dumps({"rows": names, "tokens": toks, "steps": steps, "mean": agg, "wall": wall,
                                                    "prefill": pf_info, "prefill_total_s": t_pf, "flips": flips,
                                                    "force": jb.get("force"),
                                                    "head": hd.mode, "head_stats": dict(getattr(hd, "stats", {}))}))
        nfl = sum(1 for st in flips for (a, b_, g) in st if a != b_)
        log(f"job {jb['name']}: prefill+copy {t_pf:.2f} s, decode {wall:.2f} s, mean step " +
            " ".join(f"{k} {v * 1e3:.2f} ms" for k, v in agg.items()) + (f"; flips vs host f32 head {nfl}/{sum(len(s_) for s_ in flips)}" if flips else ""))
        if hd.mode == "cand":
            log(f"head stats (cumulative): {json.dumps(hd.stats)}")
    if job.get("bench"):          # device-only timing of the layer chain and of the head (state left by the last job)
        for nm, a, b in (("layers (d0->d1)", "d0", "d1"), ("head (d1->h1)", "d1", "h1"), ("layers+head (d0->h1)", "d0", "h1")):
            ts = [d.run(a, b) for _ in range(40)][5:]
            log(f"BENCH B={B} {nm}: mean {np.mean(ts) / 1e3:.2f} ms  min {np.min(ts) / 1e3:.2f}  max {np.max(ts) / 1e3:.2f}")
    d.close()


if __name__ == "__main__":
    lb.OUT.mkdir(parents=True, exist_ok=True)
    run_serve(json.loads(Path(sys.argv[2]).read_text()))
