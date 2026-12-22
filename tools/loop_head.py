#!/usr/bin/env python3
"""Box side of the device head (tools/batch_stream.py head graph, tools/loop_tp.py head_steps).

  prep JOBJSON   quantise the bf16 lm_head to fp8 (per vocab row scale = max|w| / 224, E4M3 codes), split over the 2 cores
                 (vocab halves), write HEADDIR/{wlm,ws}_r{0,1}.bin, the constants and the final norm gain tiles
  prep perm      the same shards in a seeded PERMUTED vocabulary order -> HEADPDIR (+ perm.bin: position -> token id); the
                 layout of the candidate head (HeadCand): frequent tokens (low ids) are spread over all column groups
  test JOBJSON   head-only plan (L = 0, dbglog): rows = prefill last-token hidden states (and random scaled ones):
                 device logits vs the host f32 head over the bf16 weights, argmax, timing
Helpers used by loop_box: HeadDev (load constants / weights into a daemon, run, combine the two cores' argmax),
HeadCand (the default since 2026-12-21, docs/neuron-loop.md section 20: the device head returns per column group its
(max, index, second max); the host decides among the near-maximal candidates with exact f32 logits over the bf16 rows),
make_head (picks the class from the plan: a plan with HCAND buffers was built for the candidate head).
"""
import json
import os
import sys
import time
from pathlib import Path

import ml_dtypes
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loop_box as lb  # noqa: E402
import real_prep as rp  # noqa: E402

HEADDIR = Path("/home/ubuntu/work/loopdata/head")
HEADPDIR = Path(os.environ.get("LOOP_HEADPDIR", "/home/ubuntu/work/loopdata/head_p"))    # permuted vocabulary order
HEADW16DIR = Path("/home/ubuntu/work/loopdata/head_w16")                                  # bf16 shards (evaluation)
PERM_SEED = 20261221
# HeadCand margin (logits): every group winner within DELTA of the best device logit is rescored exactly. The fp8 head's
# error on the difference of two near-top logits was <= DELTA_MEASURED_MAX on the measured decisions (section 20)
DELTA = float(os.environ.get("LOOP_HEAD_DELTA", "0.5"))
NV, HG, H, KT = 65536, 3072, 5120, 40
NG = -(-NV // HG)
E4 = ml_dtypes.float8_e4m3fn
DIV = 224.0


def vocab_perm(V=2 * NV):
    """position (core * NV + shard column) -> token id; a fixed seeded permutation of the vocabulary."""
    return np.random.default_rng(PERM_SEED).permutation(V).astype(np.int32)


def prep(perm=False, w16=False):
    HEADDIR_ = HEADW16DIR if w16 else HEADPDIR if perm else HEADDIR
    HEADDIR_.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    head = rp.safetensor("lm_head.weight")                       # [V, H] bf16 (uint16)
    V = head.shape[0]
    assert V == 2 * NV, V
    order = vocab_perm(V) if perm else np.arange(V, dtype=np.int32)
    if perm:
        order.tofile(HEADDIR_ / "perm.bin")
    for r in range(2 if w16 else 0):                             # the bf16 bits themselves, [H, NV] per core
        np.ascontiguousarray(np.asarray(head[r * NV:(r + 1) * NV]).T).tofile(HEADDIR_ / f"wlm_r{r}.bin")
        np.ones(NV, np.float32).tofile(HEADDIR_ / f"ws_r{r}.bin")
    for r in range(0 if w16 else 2):
        W = np.empty((H, NV), np.uint8)
        ws = np.empty(NV, np.float32)
        for v0 in range(0, NV, 2048):
            w = rp.bf16_rows(head[np.sort(order[r * NV + v0:r * NV + v0 + 2048])] if perm else
                             head[r * NV + v0:r * NV + v0 + 2048])             # [2048, H] f32
            if perm:                                                            # memmap gather in file order, then permute
                o_ = order[r * NV + v0:r * NV + v0 + 2048]
                w = w[np.argsort(np.argsort(o_))]
            s = np.maximum(np.abs(w).max(1) / np.float32(DIV), np.float32(2.0 ** -126)).astype(np.float32)
            codes = (w / s[:, None]).astype(E4).view(np.uint8)
            assert int((codes & 0x7F).max()) < 0x78
            W[:, v0:v0 + 2048] = codes.T
            ws[v0:v0 + 2048] = s
        W.tofile(HEADDIR_ / f"wlm_r{r}.bin")
        ws.tofile(HEADDIR_ / f"ws_r{r}.bin")
        print(f"rank {r} done {time.time() - t0:.0f} s", flush=True)
    g = rp.bf16_rows(rp.safetensor("model.norm.weight")).astype(np.float32)
    import batch_stream as bt
    bt.tiles(g, KT).tofile(HEADDIR_ / "gw.bin")
    np.ones((128, 128), np.float32).tofile(HEADDIR_ / "ones.bin")
    np.arange(1, HG + 1, dtype=np.float32).tofile(HEADDIR_ / "iota.bin")
    (np.arange(NG, dtype=np.float32) * HG).tofile(HEADDIR_ / "gbase.bin")


class HeadDev:
    """constants + weights of the head into the daemon's HW / HONES / HG / HWS / HIO / HGB buffers."""

    DIR = HEADDIR
    mode = "fp8"

    def __init__(self, d, B, dbglog=False):
        self.d, self.B, self.dbglog = d, B, dbglog

    def load(self):
        d = self.d
        t0 = time.time()
        for r in range(2):
            d.cmd(f"w HW_r{r} 0 {self.DIR / f'wlm_r{r}.bin'}")
            d.cmd(f"w HWS_r{r} 0 {self.DIR / f'ws_r{r}.bin'}")
            d.cmd(f"w HONES_r{r} 0 {self.DIR / 'ones.bin'}")
            d.cmd(f"w HG_r{r} 0 {self.DIR / 'gw.bin'}")
            d.cmd(f"w HIO_r{r} 0 {self.DIR / 'iota.bin'}")
            d.cmd(f"w HGB_r{r} 0 {self.DIR / 'gbase.bin'}")
        return time.time() - t0

    def read_tokens(self, rows=None):
        """-> tokens [B] (int), maxlogit [B] from the two cores' (max, 1-based index) results."""
        res = self.d.rmany([(f"HRES_r{r}", 0, 8 * self.B) for r in range(2)])
        res = [x.view(np.float32).reshape(self.B, 2) for x in res]
        v = np.stack([x[:, 0] for x in res])               # [2, B]
        i = np.stack([x[:, 1] for x in res]).astype(np.int64) - 1
        core = np.argmax(v, 0)                            # tie -> core 0 (lower index)
        tok = np.array([int(i[core[b], b]) + int(core[b]) * NV for b in range(self.B)])
        return tok, v.max(0)

    def read_logits(self):
        raw = self.d.rmany([(f"HDBG_r{r}", 0, 4 * self.B * NV) for r in range(2)])
        return np.concatenate([x.view(np.float32).reshape(self.B, NV) for x in raw], 1)


class HeadCand(HeadDev):
    """Two-stage head. Device (batch_stream Cfg.hcand, shards in the permuted vocabulary order of HEADPDIR): per core and
    column group (22 groups of 3072 columns) the group's max logit, its 1-based shard index and the group's second
    largest logit. Host, per row: m = the best group max; candidates = the winners of all groups whose max >= m - DELTA;
    a group whose SECOND value is >= m - DELTA may hide a further candidate, so all of its rows become candidates. One
    candidate -> that token (no host arithmetic). Otherwise the row's hidden state is read back, f64 rms norm -> f32,
    and the f32 logits of the candidate rows of the bf16 lm_head decide (ties: lowest token id, as np.argmax over the full
    host logits). The result equals the host f32 head (`loop_box.Head.logits` argmax) whenever the fp8 head ranks the
    true token within DELTA of its own maximum."""
    DIR = HEADPDIR
    mode = "cand"

    def __init__(self, d, B, yview, dbglog=False, delta=None, host=None):
        super().__init__(d, B, dbglog)
        self.yview, self.delta = yview, np.float32(DELTA if delta is None else delta)
        if not (self.DIR / "perm.bin").exists():
            raise FileNotFoundError(f"{self.DIR}: no permuted lm_head shards - run `loop_head.py prep perm` once on this box "
                                    f"(or build the plan with LOOP_HEAD=fp8 for the old head)")
        self.pos2tok = np.fromfile(self.DIR / "perm.bin", np.int32)
        assert self.pos2tok.shape[0] == 2 * NV and np.array_equal(self.pos2tok, vocab_perm()), "perm.bin is not the seeded permutation"
        self.g = rp.bf16_rows(rp.safetensor("model.norm.weight")).astype(np.float64)
        # the bf16 lm_head as f32 rows in POSITION order (2.7 GB of host RAM): a column group of the device is a
        # contiguous [3072, H] block, so rescoring a whole group is one sgemv (~3 ms), a few winners a few 20 KB rows
        t0 = time.time()
        src = host.head if (host is not None and getattr(host, "head", None) is not None) else rp.safetensor("lm_head.weight")
        self.W = np.empty((2 * NV, H), np.float32)
        for p0 in range(0, 2 * NV, 4096):
            t_ = self.pos2tok[p0:p0 + 4096]
            o_ = np.argsort(t_)
            w = src[t_[o_]]                                      # gather in file order
            self.W[p0 + o_] = w if w.dtype == np.float32 else rp.bf16_rows(w)
        self.t_init = time.time() - t0
        self.gsz = np.array([min(HG, NV - g * HG) for g in range(NG)])
        self.stats = dict(decisions=0, rescored=0, deep=0, changed=0, cand_rows=0, t_rescore=0.0, t_deep=0.0)
        self.last = None
        try:
            from threadpoolctl import ThreadpoolController
            self.tpc = ThreadpoolController()
        except ImportError:
            self.tpc = None

    def read_cand(self):
        raw = self.d.rmany([(f"HCAND_r{r}", 0, 12 * NG * self.B) for r in range(2)])
        c = np.stack([x.view(np.float32).reshape(self.B, 3, NG) for x in raw], 1)         # [B, core, 3, NG]
        return c[:, :, 0], c[:, :, 1].astype(np.int64) - 1, c[:, :, 2]                    # max, 0-based shard index, second

    def read_y(self, rows):
        """hidden states of the given rows -> {row: [H] f32} (one pipelined read per row: 20 KB each)."""
        got = self.d.rmany([(self.yview, 4 * H * b, 4 * H) for b in rows])
        return {b: a.view(np.float32) for b, a in zip(rows, got)}

    def decide(self, vals, idx, sec, yfn, rows=None):
        """vals / idx / sec [B, 2, NG]; yfn(rows) -> {row: hidden state [H]} (called once, only for the rows that need
        rescoring). Returns (tokens [B], best device logit [B])."""
        B = self.B
        st = self.stats
        flat = vals.reshape(B, -1)
        m = flat.max(1)
        am = flat.argmax(1)                                      # the device's own argmax (first core / group on ties)
        t_dev = self.pos2tok[(am // NG) * NV + idx.reshape(B, -1)[np.arange(B), am]].astype(np.int64)
        thr = (m - self.delta)[:, None, None]
        nwin = (vals >= thr).sum((1, 2))
        ndeep = (sec >= thr).sum((1, 2))
        tok = t_dev.copy()
        sel = range(B) if rows is None else rows
        need = [b for b in sel if nwin[b] > 1 or ndeep[b] > 0]
        st["decisions"] += len(sel)
        info = [(b, 1, 0, int(t_dev[b]), int(t_dev[b])) for b in sel if b not in need]
        if need:
            t0 = time.time()
            Y = yfn(need)
            for b in need:
                t1 = time.time()
                h = rp.rms(np.asarray(Y[b], np.float64), self.g).astype(np.float32)
                deep = [(int(r_), int(g_)) for r_, g_ in np.argwhere(sec[b] >= thr[b, 0, 0])]
                dset = set(deep)
                pos = np.array([r_ * NV + idx[b, r_, g_] for r_, g_ in np.argwhere(vals[b] >= thr[b, 0, 0])
                                if (int(r_), int(g_)) not in dset], np.int64)
                # a few rows: einsum (no BLAS: OpenBLAS worker threads woken here keep spinning into the next device
                # `run` and slow it by milliseconds, docs/neuron-loop.md sections 12 and 20)
                lg = np.einsum("ij,j->i", self.W[pos], h) if len(pos) else np.zeros(0, np.float32)
                for r_, g_ in deep:                              # a whole group: one contiguous [3072, H] block, 1 BLAS thread
                    p0 = r_ * NV + g_ * HG
                    pos = np.concatenate([pos, np.arange(p0, p0 + int(self.gsz[g_]))])
                    if self.tpc is not None:
                        with self.tpc.limit(limits=1, user_api="blas"):
                            lgd = self.W[p0:p0 + int(self.gsz[g_])] @ h
                    else:
                        lgd = self.W[p0:p0 + int(self.gsz[g_])] @ h
                    lg = np.concatenate([lg, lgd])
                toks = self.pos2tok[pos]
                tok[b] = int(toks[np.flatnonzero(lg == lg.max())].min())            # ties: lowest token id
                st["rescored"] += 1
                st["deep"] += int(len(deep) > 0)
                st["changed"] += int(tok[b] != t_dev[b])
                st["cand_rows"] += len(toks)
                st["t_deep"] += (time.time() - t1) if deep else 0.0
                info.append((b, len(toks), len(deep), int(t_dev[b]), int(tok[b])))
            st["t_rescore"] += time.time() - t0
        self.last = info
        return tok, m

    def read_tokens(self, rows=None):
        vals, idx, sec = self.read_cand()
        return self.decide(vals, idx, sec, self.read_y, rows)


class HeadW16(HeadDev):
    DIR = HEADW16DIR
    mode = "w16"


def make_head(d, B, plan, L, dbglog=False, host=None):
    """HeadCand if the plan was built with the candidate head (LOOP_HEAD=cand, the default of tools/loop_tp.py), else
    the device-argmax HeadDev (LOOP_HEAD=fp8)."""
    txt = Path(plan).read_text()
    if "HCAND_r0" in txt:
        return HeadCand(d, B, "HX_r0" if L == 0 else f"Y{L - 1}_0", dbglog, host=host)
    if f"buf HW_r0 {2 * H * NV}\n" in txt:
        return HeadW16(d, B, dbglog)
    return HeadDev(d, B, dbglog)


def run_test(job):
    B = job["B"]
    head = lb.Head()
    d = lb.Daemon(Path(job["plan"]), lb.OUT / "daemon_head.log")
    hd = HeadDev(d, B, dbglog=True)
    log = lb.log
    log("head weights loaded to device in %.1f s" % hd.load())
    rng = np.random.default_rng(5)
    pf = Path(job["pfdir"])
    names = job["prompts"]
    ys = [np.fromfile(pf / nm / "y_last", np.float32) for nm in names]
    cases = [("real", np.stack(ys[i:i + B])) for i in range(0, len(ys) - B + 1, B)]
    for k in range(job.get("nrand", 6)):                 # scaled / shifted variants of the real rows (different logit gaps)
        base = np.stack(ys[(k * B) % len(ys):(k * B) % len(ys) + B]) if (k * B) % len(ys) + B <= len(ys) else np.stack(ys[:B])
        cases.append((f"rand{k}", (base * rng.uniform(0.5, 2.0) + rng.standard_normal(base.shape).astype(np.float32) * float(np.abs(base).mean()) * rng.uniform(0.0, 1.0)).astype(np.float32)))
    res = []
    for nm, Y in cases:
        for r in range(2):
            d.w(f"HX_r{r}", Y.astype(np.float32))
        us = d.run("d1", "h1")
        tok, mx = hd.read_tokens()
        lg = hd.read_logits()
        ref = head.logits(Y)                              # host f32 over bf16 weights
        for b in range(B):
            t_ref = int(np.argmax(ref[b]))
            top2 = np.argsort(-ref[b])[:2]
            gap = float(ref[b][top2[0]] - ref[b][top2[1]])
            rel = float(np.linalg.norm(lg[b] - ref[b]) / np.linalg.norm(ref[b]))
            dev_arg = int(np.argmax(lg[b]))               # argmax of the device logits on the host
            r_ = dict(case=nm, row=b, tok_dev=int(tok[b]), tok_ref=t_ref, tok_dev_logits_argmax=dev_arg, gap_ref=gap, rel_l2=rel,
                      max_dev=float(mx[b]), max_logits=float(lg[b].max()), us=us)
            res.append(r_)
            log(json.dumps(r_))
    # timing of the head alone (no debug output cost: the dbglog build writes the logits; reported separately)
    ts = [d.run("d1", "h1") for _ in range(20)]
    log(f"head (dbglog build) run d1->h1: mean {np.mean(ts) / 1e3:.3f} ms  min {np.min(ts) / 1e3:.3f}")
    (lb.OUT / "head_test.json").write_text(json.dumps(res))
    d.close()


def run_replay(job):
    """head-only plan (dbglog; candidate head or not): replay logged hidden states (loop_serve `ylog` runs) through the
    device head, B rows per run. Checks per decision: the device's group (max, index, second) against the same values
    computed from the device's own logits, the candidate decision for several margins and the plain device argmax
    against the host f32 head, the device logits against the emulation of the design (fp8 rows x fp8 input in f32).
    job: {"B", "plan", "runs": [dirs with y.npy], "deltas": [...], "out": name, "max": N}"""
    import ml_dtypes as mld
    B = job["B"]
    log = lb.log
    host = lb.Head()
    d = lb.Daemon(Path(job["plan"]), lb.OUT / "daemon_head.log")
    hd = make_head(d, B, job["plan"], 0, dbglog=True, host=host)
    cand = hd.mode == "cand"
    lm16 = "lm16.neff" in Path(job["plan"]).read_text()          # the `lm` head: bf16 normed state into the matmul
    log(f"head {hd.mode}{' lm16' if lm16 else ''}: weights loaded to device in %.1f s" % hd.load())
    pos2tok = hd.pos2tok if cand else np.arange(2 * NV)
    W8 = np.empty((2 * NV, H), np.float32)                        # the device's fp8 rows, POSITION order
    if hd.mode == "w16":
        W8 = host.head
    for r in range(0 if hd.mode == "w16" else 2):
        codes = np.fromfile(hd.DIR / f"wlm_r{r}.bin", np.uint8).reshape(H, NV)
        ws = np.fromfile(hd.DIR / f"ws_r{r}.bin", np.float32)
        for v0 in range(0, NV, 8192):
            W8[r * NV + v0:r * NV + v0 + 8192] = codes[:, v0:v0 + 8192].T.view(mld.float8_e4m3fn).astype(np.float32) * ws[v0:v0 + 8192, None]
    Ys = np.concatenate([np.load(Path(r_) / "y.npy").reshape(-1, H) for r_ in job["runs"]])[:job.get("max", 10 ** 9)]
    N = Ys.shape[0] // B * B
    deltas = job.get("deltas", [float(DELTA)])
    gsz = np.array([min(HG, NV - g * HG) for g in range(NG)])
    out = dict(n=N, mode=hd.mode, cand_mismatch=dict(max=0, idx=0, second=0), res_mismatch=0, dev_flips=0, emu_flips=0, dev_ne_emu=0,
               rel_dev_ref=[], rel_dev_emu=[], rel_emu_ref=[], dev_flip_gaps=[], delta={str(x): dict(flips=0, rescored=0, deep=0, cand_rows=0, flip_gaps=[]) for x in deltas},
               margin=[], us=[])
    for i0 in range(0, N, B):
        Y = Ys[i0:i0 + B]
        for r in range(2):
            d.w(f"HX_r{r}", Y)
        out["us"].append(d.run("d1", "h1"))
        res = d.rmany([(f"HRES_r{r}", 0, 8 * B) for r in range(2)])
        res = np.stack([x.view(np.float32).reshape(B, 2) for x in res], 1)          # [B, core, 2]
        lgp = hd.read_logits()                                                      # [B, V] POSITION order
        ref = host.logits(Y)                                                        # [B, V] token order
        rarg = ref.argmax(1)
        part = np.partition(ref, -2, axis=1)
        gap = part[:, -1] - part[:, -2]
        h = rp.rms(Y.astype(np.float64), rp.bf16_rows(rp.safetensor("model.norm.weight"))).astype(np.float32)
        s_ = np.maximum(np.abs(h).max(1, keepdims=True) / np.float32(232.0), np.float32(2.0 ** -126)).astype(np.float32)
        h8 = (h * (np.float32(1.0) / s_)).astype(mld.float8_e4m3fn).astype(np.float32) * s_
        if hd.mode == "w16" or lm16:                                                # design: bf16 input
            u_ = h.view(np.uint32)
            h8 = ((u_ + np.uint32(0x7FFF) + ((u_ >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)
        emu = h8 @ W8.T                                                             # position order
        refp = ref[:, pos2tok]
        out["rel_dev_ref"] += list(np.linalg.norm(lgp - refp, axis=1) / np.linalg.norm(refp, axis=1))
        out["rel_dev_emu"] += list(np.linalg.norm(lgp - emu, axis=1) / np.linalg.norm(emu, axis=1))
        out["rel_emu_ref"] += list(np.linalg.norm(emu - refp, axis=1) / np.linalg.norm(refp, axis=1))
        dtok = pos2tok[lgp.argmax(1)]
        etok = pos2tok[emu.argmax(1)]
        out["dev_flips"] += int((dtok != rarg).sum())
        out["dev_flip_gaps"] += [float(x) for x in gap[dtok != rarg]]
        out["emu_flips"] += int((etok != rarg).sum())
        out["dev_ne_emu"] += int((dtok != etok).sum())
        out["margin"] += list(lgp.max(1) - lgp[np.arange(B), np.argsort(pos2tok)[rarg]])
        # output 0 (max, 1-based shard index per core) against the device logits
        for b in range(B):
            for r in range(2):
                sh = lgp[b, r * NV:(r + 1) * NV]
                if res[b, r, 0] != sh.max() or sh[int(res[b, r, 1]) - 1] != sh.max():
                    out["res_mismatch"] += 1
        if cand:
            vals, idx, sec = hd.read_cand()
            for b in range(B):
                for r in range(2):
                    for g in range(NG):
                        seg = lgp[b, r * NV + g * HG:r * NV + g * HG + gsz[g]]
                        mx = seg.max()
                        rest = seg[seg != mx]
                        out["cand_mismatch"]["max"] += int(vals[b, r, g] != mx)
                        out["cand_mismatch"]["idx"] += int(not (0 <= idx[b, r, g] - g * HG < gsz[g]) or seg[idx[b, r, g] - g * HG] != mx)
                        out["cand_mismatch"]["second"] += int(sec[b, r, g] != (rest.max() if len(rest) else -HEAD_BIG_F))
            for x in deltas:
                hd.delta = np.float32(x)
                hd.stats = dict(decisions=0, rescored=0, deep=0, changed=0, cand_rows=0, t_rescore=0.0, t_deep=0.0)
                tok, _ = hd.decide(vals, idx, sec, lambda rows_: {b_: Y[b_] for b_ in rows_})
                o = out["delta"][str(x)]
                o["flips"] += int((tok != rarg).sum())
                o["flip_gaps"] += [float(v) for v in gap[tok != rarg]]
                for k in ("rescored", "deep", "cand_rows"):
                    o[k] += hd.stats[k]
        if (i0 // B) % 32 == 0:
            log(f"replay {i0 + B} / {N}: device argmax flips {out['dev_flips']}, emulation flips {out['emu_flips']}, device != emulation {out['dev_ne_emu']}, "
                f"cand mismatch {out['cand_mismatch']}, res mismatch {out['res_mismatch']}" +
                ("".join(f"; delta {k}: {v['flips']} flips" for k, v in out["delta"].items()) if cand else ""))
    for k in ("rel_dev_ref", "rel_dev_emu", "rel_emu_ref", "margin"):
        v = np.asarray(out[k], np.float64)
        out[k] = dict(mean=float(v.mean()), p50=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(v.max()))
    us = np.asarray(out.pop("us")[3:])
    out["head_ms_dbglog_build"] = dict(mean=float(us.mean() / 1e3), min=float(us.min() / 1e3))
    log("REPLAY " + json.dumps(out))
    (lb.OUT / f"{job.get('out', 'head_replay')}.json").write_text(json.dumps(out, indent=1))
    d.close()


def run_time(job):
    """head-only plan WITHOUT dbglog: device time of `run d1 h1` and host time of read_tokens on real hidden states.
    job: {"B", "plan", "runs": [dirs with y.npy], "n": 300}"""
    B = job["B"]
    log = lb.log
    d = lb.Daemon(Path(job["plan"]), lb.OUT / "daemon_head.log")
    hd = make_head(d, B, job["plan"], 0)
    hd.load()
    Ys = np.concatenate([np.load(Path(r_) / "y.npy").reshape(-1, H) for r_ in job["runs"]])
    us, rd = [], []
    for i in range(job.get("n", 300)):
        Y = Ys[(i * B) % (len(Ys) - B):][:B]
        for r in range(2):
            d.w(f"HX_r{r}", Y)
        us.append(d.run("d1", "h1"))
        t0 = time.time()
        hd.read_tokens()
        rd.append((time.time() - t0) * 1e3)
    us, rd = np.asarray(us[10:]) / 1e3, np.asarray(rd[10:])
    q = lambda v: "p10 %.3f p50 %.3f p90 %.3f min %.3f mean %.3f" % (np.percentile(v, 10), np.median(v), np.percentile(v, 90), v.min(), v.mean())
    log(f"HEADTIME {hd.mode} B={B}: device d1->h1 ms {q(us)}; host read_tokens ms {q(rd)}" +
        (f"; stats {json.dumps(hd.stats)}" if hd.mode == "cand" else ""))
    d.close()


HEAD_BIG_F = np.float32(1.0e9)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(perm=len(sys.argv) > 2 and sys.argv[2] == "perm", w16=len(sys.argv) > 2 and sys.argv[2] == "w16")
    elif cmd == "time":
        lb.OUT.mkdir(parents=True, exist_ok=True)
        run_time(json.loads(Path(sys.argv[2]).read_text()))
    elif cmd == "replay":
        lb.OUT.mkdir(parents=True, exist_ok=True)
        run_replay(json.loads(Path(sys.argv[2]).read_text()))
    else:
        lb.OUT.mkdir(parents=True, exist_ok=True)
        run_test(json.loads(Path(sys.argv[2]).read_text()))
