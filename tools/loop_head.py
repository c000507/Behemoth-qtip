#!/usr/bin/env python3
"""Box side of the device head (tools/batch_stream.py head graph, tools/loop_tp.py head_steps).

  prep JOBJSON   quantise the bf16 lm_head to fp8 (per vocab row scale = max|w| / 224, E4M3 codes), split over the 2 cores
                 (vocab halves), write HEADDIR/{wlm,ws}_r{0,1}.bin, the constants and the final norm gain tiles
  test JOBJSON   head-only plan (L = 0, dbglog): rows = prefill last-token hidden states (and random scaled ones):
                 device logits vs the host f32 head over the bf16 weights, argmax, timing
Helpers used by loop_box: HeadDev (load constants / weights into a daemon, run, combine the two cores' argmax).
"""
import json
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
NV, HG, H, KT = 65536, 3072, 5120, 40
NG = -(-NV // HG)
E4 = ml_dtypes.float8_e4m3fn
DIV = 224.0


def prep():
    HEADDIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    head = rp.safetensor("lm_head.weight")                       # [V, H] bf16 (uint16)
    V = head.shape[0]
    assert V == 2 * NV, V
    for r in range(2):
        W = np.empty((H, NV), np.uint8)
        ws = np.empty(NV, np.float32)
        for v0 in range(0, NV, 2048):
            w = rp.bf16_rows(head[r * NV + v0:r * NV + v0 + 2048])             # [2048, H] f32
            s = np.maximum(np.abs(w).max(1) / np.float32(DIV), np.float32(2.0 ** -126)).astype(np.float32)
            codes = (w / s[:, None]).astype(E4).view(np.uint8)
            assert int((codes & 0x7F).max()) < 0x78
            W[:, v0:v0 + 2048] = codes.T
            ws[v0:v0 + 2048] = s
        W.tofile(HEADDIR / f"wlm_r{r}.bin")
        ws.tofile(HEADDIR / f"ws_r{r}.bin")
        print(f"rank {r} done {time.time() - t0:.0f} s", flush=True)
    g = rp.bf16_rows(rp.safetensor("model.norm.weight")).astype(np.float32)
    import batch_stream as bt
    bt.tiles(g, KT).tofile(HEADDIR / "gw.bin")
    np.ones((128, 128), np.float32).tofile(HEADDIR / "ones.bin")
    np.arange(1, HG + 1, dtype=np.float32).tofile(HEADDIR / "iota.bin")
    (np.arange(NG, dtype=np.float32) * HG).tofile(HEADDIR / "gbase.bin")


class HeadDev:
    """constants + weights of the head into the daemon's HW / HONES / HG / HWS / HIO / HGB buffers."""

    def __init__(self, d, B, dbglog=False):
        self.d, self.B, self.dbglog = d, B, dbglog

    def load(self):
        d = self.d
        t0 = time.time()
        for r in range(2):
            d.cmd(f"w HW_r{r} 0 {HEADDIR / f'wlm_r{r}.bin'}")
            d.cmd(f"w HWS_r{r} 0 {HEADDIR / f'ws_r{r}.bin'}")
            d.cmd(f"w HONES_r{r} 0 {HEADDIR / 'ones.bin'}")
            d.cmd(f"w HG_r{r} 0 {HEADDIR / 'gw.bin'}")
            d.cmd(f"w HIO_r{r} 0 {HEADDIR / 'iota.bin'}")
            d.cmd(f"w HGB_r{r} 0 {HEADDIR / 'gbase.bin'}")
        return time.time() - t0

    def read_tokens(self):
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


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep()
    else:
        lb.OUT.mkdir(parents=True, exist_ok=True)
        run_test(json.loads(Path(sys.argv[2]).read_text()))
