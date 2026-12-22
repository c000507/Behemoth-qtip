#!/usr/bin/env python3
"""Box side (CPU): where do the device head's token flips come from, and what would each fix buy?

  loop_headana.py OUT.json RUNDIR[,RUNDIR...] [--ref REFDIR] [--perm SEED] [--fast]

RUNDIR = a `loop_serve.py` job dir with y.npy ([B, ngen, H] f32: the device's last-layer hidden state behind every
decision, `ylog`) and result.json (tokens = what the device head returned; rows). REFDIR (optional) = `loop_ref.py`
`save_h` output: <prompt>__C.h.npy = the f32 reference hidden states of the teacher-forced continuation C; used for
runs whose result.json has `force` rows named <prompt>__C (decomposition part a: upstream error).

Reference decision = the host f32 head: f64 rms norm -> f32 normed state h -> bf16 lm_head (as f32) @ h -> argmax
(`loop_box.Head.logits`). Every variant changes one thing and is scored against it on the SAME hidden state:
  w8     fp8 lm_head rows (the device's shard files: per vocab row scale max|w| / 224, E4M3 codes), exact h
  a8     bf16 lm_head, h quantised like the device does (per row max|h| / 232, E4M3)
  a16    bf16 lm_head, h rounded to bf16                     (= a bf16 lm_head on the device with the `lm` input)
  w8a8   fp8 rows + fp8 h     = the design of the default device head
  w8a16  fp8 rows + bf16 h    = the `lm` head
  a8d224 / w8a8d224   the same with the input scale max|h| / 224 (the row's largest element exactly representable)
  w8o    fp8 rows with the per-row scale picked from 8 candidates (max / 224 * 2^(j/8)) for the smallest row MSE, exact h
  device the tokens the device head actually returned (result.json)
Per variant: flips (argmax != reference), by reference top-2 gap; logits rel-L2; rank of the reference token in the
variant's logits (what a top-k candidate list needs); margin = variant max - variant logit of the reference token (what
a margin-triggered rescoring needs); number of tokens within a margin delta of the variant's maximum.
Two-stage simulation (`cand`): the fp8 head returns per column group (3072 vocab columns of a core's shard) its
(max, index, second max); the host rescoring takes every group winner within delta of the best, plus the whole group
when its SECOND value is within delta too (a hidden candidate), and decides with the exact f32 logits of those rows.
Vocabulary order of the shards: contiguous token ids (`cont`) or a seeded permutation of the vocabulary (`perm`).
"""
import json
import sys
import time
from pathlib import Path

import ml_dtypes
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_prep as rp  # noqa: E402

HEADDIR = Path("/home/ubuntu/work/loopdata/head")
E4 = ml_dtypes.float8_e4m3fn
NV, HG, H = 65536, 3072, 5120
ACT_DIV = 232.0
GAPS = (0.0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 1e9)
DELTAS = (0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def bf16_round(x):
    """f32 -> nearest bf16 (RNE), returned as f32."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    u = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return u.view(np.float32)


def q8_rows(h, div=ACT_DIV):
    """the device's per-row fp8 activation quantisation (batch_stream quantize): s = max|h| / 232, codes E4M3.
    With 232 the row's largest element sits exactly on the tie between the codes 224 and 240 (-3.4 % or +3.4 %);
    div = 224 makes it exact."""
    s = np.maximum(np.abs(h).max(1, keepdims=True) / np.float32(div), np.float32(2.0 ** -126)).astype(np.float32)
    return (h * (np.float32(1.0) / s)).astype(E4).astype(np.float32) * s


def load_w16():
    head = rp.safetensor("lm_head.weight")
    W = np.empty(head.shape, np.float32)
    for i in range(0, head.shape[0], 8192):
        W[i:i + 8192] = rp.bf16_rows(head[i:i + 8192])
    return W


def load_w8():
    """the device's fp8 shards dequantised: [V, H] f32."""
    W = np.empty((2 * NV, H), np.float32)
    for r in range(2):
        codes = np.fromfile(HEADDIR / f"wlm_r{r}.bin", np.uint8).reshape(H, NV)
        ws = np.fromfile(HEADDIR / f"ws_r{r}.bin", np.float32)
        for v0 in range(0, NV, 8192):
            W[r * NV + v0:r * NV + v0 + 8192] = codes[:, v0:v0 + 8192].T.view(E4).astype(np.float32) * ws[v0:v0 + 8192, None]
    return W


def opt_scale_w8(W16):
    """fp8 rows with the scale chosen per row among max / 224 * 2^(j/8), j = 0..7 (never above code 0x77)."""
    W = np.empty_like(W16)
    gain = []
    for v0 in range(0, W16.shape[0], 4096):
        w = W16[v0:v0 + 4096]
        s0 = np.maximum(np.abs(w).max(1) / np.float32(224.0), np.float32(2.0 ** -126)).astype(np.float32)
        best, be = None, None
        for j in range(8):
            s = (s0 * np.float32(2.0 ** (j / 8.0)))[:, None]
            q = (w / s).astype(E4).astype(np.float32) * s
            e = ((q - w).astype(np.float64) ** 2).sum(1)
            if best is None:
                best, be, e0 = q, e, e
            else:
                m = e < be
                best[m], be[m] = q[m], e[m]
        W[v0:v0 + 4096] = best
        gain.append(np.sqrt(be.sum() / e0.sum()))
    return W, float(np.mean(gain))


class Acc:
    """per-variant statistics against the reference logits."""

    def __init__(self, name):
        self.name = name
        self.rel, self.flip, self.gap, self.rank, self.margin, self.arg = [], [], [], [], [], []
        self.ncand = {d: [] for d in DELTAS}
        self.errtop = []

    def add(self, lg, ref, rarg, rgap, top8):
        n = lg.shape[0]
        ar = np.arange(n)
        self.rel += list(np.linalg.norm(lg - ref, axis=1) / np.linalg.norm(ref, axis=1))
        a = lg.argmax(1)
        self.arg += list(a)
        self.flip += list(a != rarg)
        self.gap += list(rgap)
        vmax = lg.max(1)
        vr = lg[ar, rarg]
        self.rank += list((lg > vr[:, None]).sum(1))
        self.margin += list(vmax - vr)
        for d in DELTAS:
            self.ncand[d] += list((lg >= (vmax - np.float32(d))[:, None]).sum(1))
        self.errtop.append((lg[ar[:, None], top8] - ref[ar[:, None], top8]))

    def summary(self):
        rel, flip, gap, rank, margin = map(np.asarray, (self.rel, self.flip, self.gap, self.rank, self.margin))
        n = len(rel)
        bins = []
        for lo, hi in zip(GAPS[:-1], GAPS[1:]):
            m = (gap >= lo) & (gap < hi)
            bins.append([lo, hi if hi < 1e8 else None, int(flip[m].sum()), int(m.sum())])
        et = np.concatenate(self.errtop)                      # [n, 8] logit errors on the reference top-8
        pair = et[:, 0] - et[:, 1]                             # error of the top-1 minus top-2 difference
        o = dict(n=n, flips=int(flip.sum()), flip_pct=100.0 * float(flip.mean()), by_gap=bins,
                 flipped_gap_max=float(gap[flip].max()) if flip.any() else 0.0,
                 rel_mean=float(rel.mean()), rel_p50=float(np.median(rel)), rel_p95=float(np.percentile(rel, 95)), rel_max=float(rel.max()),
                 rank_hist={str(k): int((rank == k).sum()) for k in range(0, 8)}, rank_max=int(rank.max()),
                 margin_max=float(margin.max()), margin_p999=float(np.percentile(margin, 99.9)),
                 top8_err_rms=float(np.sqrt((et.astype(np.float64) ** 2).mean())), top8_err_absmax=float(np.abs(et).max()),
                 top2_diff_err_rms=float(np.sqrt((pair.astype(np.float64) ** 2).mean())), top2_diff_err_absmax=float(np.abs(pair).max()),
                 ncand={str(d): dict(multi_pct=100.0 * float((np.asarray(v) > 1).mean()), mean=float(np.mean(v)), p99=float(np.percentile(v, 99)),
                                     max=int(np.max(v))) for d, v in self.ncand.items()})
        return o


def two_stage(lg, ref, rarg, pos, out):
    """lg = the fp8 head's logits [n, V] in TOKEN order, pos[t] = position of token t in the device order (core = pos
    // NV, group = (pos % NV) // HG). Simulates the candidate head for every delta; appends per-decision records."""
    n = lg.shape[0]
    grp = (pos // NV) * 64 + (pos % NV) // HG                  # group id per token
    order = np.argsort(grp, kind="stable")
    gs_ = grp[order]
    starts = np.flatnonzero(np.r_[True, gs_[1:] != gs_[:-1]])
    lgo = lg[:, order]
    refo = ref[:, order]
    gmax = np.maximum.reduceat(lgo, starts, axis=1)            # [n, NGt]
    garg = np.empty(gmax.shape, np.int64)
    g2 = np.empty_like(gmax)
    ends = np.r_[starts[1:], lgo.shape[1]]
    for k, (s, e) in enumerate(zip(starts, ends)):
        seg = lgo[:, s:e]
        a = seg.argmax(1)
        garg[:, k] = s + a
        t = seg.copy()
        t[np.arange(n), a] = -np.inf
        g2[:, k] = t.max(1)
    m = gmax.max(1)
    rpos = np.empty(len(order), np.int64)
    rpos[order] = np.arange(len(order))
    rgrp_k = np.searchsorted(starts, rpos[rarg], side="right") - 1      # group index (in starts) of the reference token
    for d in DELTAS:
        thr = (m - np.float32(d))[:, None]
        win = gmax >= thr
        deep = g2 >= thr
        res = out.setdefault(str(d), dict(flip2=0, flip1=0, flip_nodeep=0, multi=0, deep=0, ncand=[], nrows_deep=[], n=0))
        for i in range(n):
            cand = set(garg[i, win[i]].tolist())
            # host decision without the deep-group fallback (winners only), and with it
            c = np.fromiter(cand, np.int64)
            pick1 = c[np.argmax(refo[i, c])]
            res["flip_nodeep"] += int(order[pick1] != rarg[i])
            dk = np.flatnonzero(deep[i])
            best, bv = pick1, refo[i, pick1]
            for k in dk:
                s, e = starts[k], ends[k]
                a = s + int(np.argmax(refo[i, s:e]))
                if refo[i, a] > bv:
                    best, bv = a, refo[i, a]
            res["flip2"] += int(order[best] != rarg[i])
            res["multi"] += int(len(cand) > 1 or len(dk) > 0)
            res["deep"] += int(len(dk) > 0)
            res["ncand"].append(len(cand))
            res["nrows_deep"].append(int(sum(ends[k] - starts[k] for k in dk)))
        res["n"] += n
    return


def main():
    a = sys.argv[1:]
    refdir = Path(a[a.index("--ref") + 1]) if "--ref" in a else None
    seed = int(a[a.index("--perm") + 1]) if "--perm" in a else 20261221
    fast = "--fast" in a
    outp = Path(a[0])
    runs = [Path(x) for x in a[1].split(",")]
    g = rp.bf16_rows(rp.safetensor("model.norm.weight")).astype(np.float32)
    log("loading lm_head (bf16 and the device's fp8 shards)")
    W16 = load_w16()
    W8 = load_w8()
    werr = np.linalg.norm((W8 - W16).astype(np.float64), axis=1) / np.maximum(np.linalg.norm(W16.astype(np.float64), axis=1), 1e-30)
    winfo = dict(row_rel_err_mean=float(werr.mean()), row_rel_err_p50=float(np.median(werr)), row_rel_err_max=float(werr.max()),
                 fro_rel=float(np.linalg.norm((W8 - W16).astype(np.float64)) / np.linalg.norm(W16.astype(np.float64))))
    log("fp8 lm_head rows vs bf16:", json.dumps(winfo))
    W8o = None
    if not fast:
        W8o, gain = opt_scale_w8(W16)
        winfo["opt_scale_rms_err_ratio"] = gain
        log(f"opt-scale fp8 rows: row error x {gain:.3f} of the max/224 rows")
    # ---- decisions
    Ys, dev, meta, Yref = [], [], [], []
    for rd in runs:
        Y = np.load(rd / "y.npy")
        r = json.loads((rd / "result.json").read_text())
        B, ngen = Y.shape[0], Y.shape[1]
        for b in range(B):
            Ys.append(Y[b])
            dev.append(np.asarray(r["tokens"][b][:ngen]))
            meta += [(rd.name, r["rows"][b], j) for j in range(ngen)]
            f = refdir / f"{r['rows'][b]}__C.h.npy" if (refdir is not None and rd.name.startswith("C")) else None
            Yref.append(np.load(f)[:ngen] if (f is not None and f.exists()) else np.full((ngen, H), np.nan, np.float32))
    Ys, dev, Yref = np.concatenate(Ys), np.concatenate(dev), np.concatenate(Yref)
    N = Ys.shape[0]
    log(f"{N} decisions from {len(runs)} runs")
    rng = np.random.default_rng(seed)
    pos_perm = rng.permutation(2 * NV)
    pos_cont = np.arange(2 * NV)
    names = ["w8", "a8", "a16", "w8a8", "w8a16", "a8d224", "w8a8d224"] + ([] if fast else ["w8o"])
    acc = {k: Acc(k) for k in names}
    ts = {"cont": {}, "perm": {}}
    ts16 = {"perm": {}}
    rargs, rgaps, emu_arg, maxshare = [], [], [], []
    up = dict(n=0, flips=0, rel=[], gaps=[], hrel=[])
    CH = 128
    for c0 in range(0, N, CH):
        Y = Ys[c0:c0 + CH]
        h = rp.rms(Y.astype(np.float64), g).astype(np.float32)
        ref = h @ W16.T
        rarg = ref.argmax(1)
        part = np.partition(ref, -2, axis=1)
        rgap = part[:, -1] - part[:, -2]
        top8 = np.argsort(-ref, axis=1)[:, :8]
        rargs += list(rarg)
        rgaps += list(rgap)
        h8, h16, h8b = q8_rows(h), bf16_round(h), q8_rows(h, 224.0)
        imax = np.abs(h).argmax(1)
        hm = np.zeros_like(h)
        hm[np.arange(len(h)), imax] = h[np.arange(len(h)), imax]
        maxshare += list(np.linalg.norm(hm @ W16.T, axis=1) / np.linalg.norm(ref, axis=1))
        lg_w8a8 = None
        for nm, (W, hh) in (("w8", (W8, h)), ("a8", (W16, h8)), ("a16", (W16, h16)), ("w8a8", (W8, h8)), ("w8a16", (W8, h16)),
                            ("a8d224", (W16, h8b)), ("w8a8d224", (W8, h8b)), ("w8o", (W8o, h))):
            if nm not in acc:
                continue
            lg = hh @ W.T
            acc[nm].add(lg, ref, rarg, rgap, top8)
            if nm == "w8a8":
                lg_w8a8 = lg
                emu_arg += list(lg.argmax(1))
            if nm == "a16":
                two_stage(lg, ref, rarg, pos_perm, ts16["perm"])
        two_stage(lg_w8a8, ref, rarg, pos_cont, ts["cont"])
        two_stage(lg_w8a8, ref, rarg, pos_perm, ts["perm"])
        # (a) upstream: the host f32 head on the f32 reference hidden state of the same step
        yr = Yref[c0:c0 + CH]
        ok = ~np.isnan(yr[:, 0])
        if ok.any():
            hr = rp.rms(yr[ok].astype(np.float64), g).astype(np.float32)
            lr = hr @ W16.T
            up["n"] += int(ok.sum())
            up["flips"] += int((lr.argmax(1) != rarg[ok]).sum())
            up["rel"] += list(np.linalg.norm(ref[ok] - lr, axis=1) / np.linalg.norm(lr, axis=1))
            up["hrel"] += list(np.linalg.norm(h[ok] - hr, axis=1) / np.linalg.norm(hr, axis=1))
            pr = np.partition(lr, -2, axis=1)
            up["gaps"] += [float(x) for x, f_ in zip(pr[:, -1] - pr[:, -2], lr.argmax(1) != rarg[ok]) if f_]
        log(f"{min(N, c0 + CH)} / {N}")
    rargs, rgaps, emu_arg = np.asarray(rargs), np.asarray(rgaps), np.asarray(emu_arg)
    out = dict(n=N, runs=[str(r) for r in runs], weights=winfo, variants={k: v.summary() for k, v in acc.items()},
               largest_element_share_of_logits_norm=dict(mean=float(np.mean(maxshare)), p50=float(np.median(maxshare)),
                                                         min=float(np.min(maxshare)), max=float(np.max(maxshare))))
    dflip = dev != rargs
    bins = []
    for lo, hi in zip(GAPS[:-1], GAPS[1:]):
        m = (rgaps >= lo) & (rgaps < hi)
        bins.append([lo, hi if hi < 1e8 else None, int(dflip[m].sum()), int(m.sum())])
    out["device"] = dict(n=N, flips=int(dflip.sum()), flip_pct=100.0 * float(dflip.mean()), by_gap=bins,
                         flipped_gap_max=float(rgaps[dflip].max()) if dflip.any() else 0.0,
                         differs_from_w8a8_emulation=int((dev != emu_arg).sum()),
                         emu_flips_also_device_flips=int((dflip & (emu_arg != rargs)).sum()),
                         flip_list=[(meta[i][0], meta[i][1], meta[i][2], int(dev[i]), int(rargs[i]), float(rgaps[i])) for i in np.flatnonzero(dflip)])
    by_run = {}
    for i, (rn, _, _) in enumerate(meta):
        e = by_run.setdefault(rn, [0, 0])
        e[0] += int(dflip[i])
        e[1] += 1
    out["device"]["by_run"] = by_run
    if up["n"]:
        out["upstream"] = dict(n=up["n"], flips=up["flips"], flip_pct=100.0 * up["flips"] / up["n"], rel_mean=float(np.mean(up["rel"])),
                               rel_p50=float(np.median(up["rel"])), rel_p95=float(np.percentile(up["rel"], 95)), rel_max=float(np.max(up["rel"])),
                               normed_hidden_rel_mean=float(np.mean(up["hrel"])), flipped_ref_gap_max=float(np.max(up["gaps"])) if up["gaps"] else 0.0,
                               flipped_ref_gaps=sorted(round(x, 4) for x in up["gaps"]))
    def fin(tsd):
        o = {}
        for lay, dd in tsd.items():
            o[lay] = {}
            for d, r in dd.items():
                n_ = r["n"]
                nd = np.asarray(r["nrows_deep"])
                o[lay][d] = dict(n=n_, flips=r["flip2"], flips_without_deep_fallback=r["flip_nodeep"], rescoring_pct=100.0 * r["multi"] / n_,
                                 deep_pct=100.0 * r["deep"] / n_, ncand_mean=float(np.mean(r["ncand"])), ncand_max=int(np.max(r["ncand"])),
                                 deep_rows_max=int(nd.max()))
        return o
    out["two_stage_fp8"] = fin(ts)
    out["two_stage_bf16w"] = fin(ts16)
    outp.write_text(json.dumps(out, indent=1))
    np.savez(outp.with_suffix(".npz"), rarg=rargs, rgap=rgaps, dev=dev, emu=emu_arg)
    for k, v in out["variants"].items():
        log(f"VAR {k:6s} flips {v['flips']:4d} / {v['n']} ({v['flip_pct']:.2f} %)  max flipped gap {v['flipped_gap_max']:.3f}  rel-L2 mean {v['rel_mean']:.4f} "
            f"p95 {v['rel_p95']:.4f}  rank max {v['rank_max']}  margin max {v['margin_max']:.3f}  top2-diff err rms {v['top2_diff_err_rms']:.4f} max {v['top2_diff_err_absmax']:.3f}")
    log("largest |h| element's share of the logits norm:", json.dumps(out["largest_element_share_of_logits_norm"]))
    d_ = out["device"]
    log(f"DEVICE flips {d_['flips']} / {N} ({d_['flip_pct']:.2f} %) max gap {d_['flipped_gap_max']:.3f}; device != w8a8 emulation {d_['differs_from_w8a8_emulation']}; by run {by_run}")
    if "upstream" in out:
        u = out["upstream"]
        log(f"UPSTREAM host f32 head on device hidden vs on f32 reference hidden: {u['flips']} / {u['n']} ({u['flip_pct']:.2f} %), logits rel-L2 mean {u['rel_mean']:.4f} "
            f"p95 {u['rel_p95']:.4f}, max flipped ref gap {u['flipped_ref_gap_max']:.3f}")
    for key in ("two_stage_fp8", "two_stage_bf16w"):
        for lay, dd in out[key].items():
            for d, r in dd.items():
                log(f"2STAGE {key[10:]:6s} {lay} delta {d:>5s}: flips {r['flips']} (winners only {r['flips_without_deep_fallback']})  rescoring {r['rescoring_pct']:.1f} %  "
                    f"deep-group {r['deep_pct']:.2f} %  cand mean {r['ncand_mean']:.2f} max {r['ncand_max']}")


if __name__ == "__main__":
    main()
