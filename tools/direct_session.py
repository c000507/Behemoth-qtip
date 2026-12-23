#!/usr/bin/env python3
"""Direct-NEFF serving session: the row / request-level operations the engine adapter needs, on top of the combined
prefill + decode + head plan (tools/loop_tp.py `build --serve`, docs/neuron-engine-integration.md).

  DirectSession  real device (box only): one neffchain daemon, ONE weight copy, B decode rows of S slots each.
  FakeSession    host-only stand-in with the same interface (deterministic tokens from the row's token history); used to test
                 the worker protocol, the C++ backend and the engine without a device.

Row model (all state is per row b in 0..B-1; the C++ backend owns the row <-> request mapping):
  prefill(row, tokens, begin=0, final=True)
                         the prompt of a request into its row, in chunks: tokens = prompt[begin:begin+len(tokens)], chained 128-row
                         blocks against the one-row prefill cache (ONE prompt in flight: begin = 0 starts it, abandoning an unfinished
                         one; a non-final chunk is a whole number of blocks). The final chunk copies the cache device -> device into
                         the row, sets npast[row] = prompt length, keeps the hidden state of the last prompt token for head().
                         A row mid-prefill has npast 0 and is never in a decode feed.
  head(rows, logits)     first token of freshly prefilled rows: device head on their last-token hidden states
  decode(feeds, logits)  one step for ALL rows; feeds = {row: token fed at position npast[row]}; only those rows advance. Rows
                         not in feeds run a dummy token: the device appends at slot npast (its own row), which the next real
                         step of that row overwrites before the mask admits it, so an idle row is unaffected.
  free(row)              npast[row] = 0 (the cache bytes stay; the next prefill copies over the whole row)
Both head and decode return ([token per requested row], logits [n, V] f32 or None).
"""
import time
from pathlib import Path

import numpy as np

TPn = 2


class SessionError(RuntimeError):
    pass


class FakeSession:
    """Deterministic fake: the token after a row's history h is mix(h) % vocab (a function of the WHOLE row history, so a
    row mix-up, a wrong position or a missed append changes the stream). logits: peaked at that token."""

    def __init__(self, B=4, S=2048, vocab=131072, eos=(2,), **_):
        self.B, self.S, self.V, self.eos = B, S, vocab, list(eos)
        self.hist = [None] * B
        self.npast = [0] * B
        self.pf = None
        self.step_ms = 0.0

    @staticmethod
    def mix(hist):
        h = 1469598103934665603
        for t in hist:
            h = ((h ^ (int(t) + 1)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            h ^= h >> 29
        return h

    def nxt(self, row):
        return int(self.mix(self.hist[row]) % (self.V - 3)) + 3          # never a special id (0..2)

    def _out(self, rows, logits):
        toks = [self.nxt(r) for r in rows]
        lg = None
        if logits:
            lg = np.zeros((len(rows), self.V), np.float32)
            for i, r in enumerate(rows):
                rng = np.random.default_rng(self.mix(self.hist[r]) & 0xFFFFFFFF)
                lg[i] = rng.random(self.V, dtype=np.float32)
                lg[i, toks[i]] = 4.0
        return toks, lg

    def prefill(self, row, tokens, begin=0, final=True):
        if begin == 0:
            self.pf = row
            self.hist[row] = []
            self.npast[row] = 0
        elif self.pf != row or self.hist[row] is None or len(self.hist[row]) != begin:
            raise SessionError(f"prefill chunk of row {row} at {begin}: not the prompt in flight")
        if not final and len(tokens) % 128:
            raise SessionError("a non-final prefill chunk must be whole 128-token blocks")
        if begin + len(tokens) >= self.S or not tokens:
            raise SessionError("prompt length")
        self.hist[row] = self.hist[row] + list(tokens)
        if final:
            self.npast[row] = len(self.hist[row])
            self.pf = None
        if self.step_ms:
            time.sleep(self.step_ms * len(tokens) / 128 / 1e3 / 4)
        return {"prefill_dev": 0.0, "host_in": 0.0, "copy": 0.0}

    def head(self, rows, logits=False):
        return self._out(rows, logits)

    def decode(self, feeds, logits=False):
        if self.step_ms:
            time.sleep(self.step_ms / 1e3)
        for r, t in feeds.items():
            if self.hist[r] is None or len(self.hist[r]) != self.npast[r]:
                raise SessionError(f"decode on row {r} without a prefilled history")
            self.hist[r].append(int(t))
            self.npast[r] += 1
        rows = list(feeds)
        return self._out(rows, logits)

    def free(self, row):
        self.hist[row] = None
        self.npast[row] = 0
        if self.pf == row:
            self.pf = None

    def close(self):
        pass


class DirectSession:
    def __init__(self, plan, B, S, L, K, NB, workdir, log=print):
        import loop_box as lb
        import loop_head as lh
        import prefill_kv8 as k8m
        import prefill_prep as pp
        import prefill_stream as ps
        import real_prep as rp
        import json
        self.lb, self.rp, self.log = lb, rp, log
        self.B, self.S, self.L, self.K, self.NB = B, S, L, K, NB
        self.V = 2 * lh.NV
        c = lb.dec_cfg(B, S, True)
        self.head_emb = lb.Head(lm=False)
        lb.OUT.mkdir(parents=True, exist_ok=True)
        self.d = lb.Daemon(Path(plan), lb.OUT / "daemon_serve.log")
        log("daemon ready (prefill + decode + head NEFFs loaded)")
        t0 = time.time()
        lb.stream_dec_weights(self.d, c, L, B)
        log(f"weights streamed {time.time() - t0:.1f} s")
        for r in range(TPn):
            self.d.w(f"PFMASK_r{r}", k8m.causal_mask_q())
            self.d.w(f"PFSEL_r{r}", k8m.sel8_const(lb.NKV))
        for b in range(NB):
            cs = ps.rope_cs(pp.cfg(128 * b))
            self.d.wmany([(f"CS{b}_r{r}", cs, 0) for r in range(TPn)])
        self.hd = lh.make_head(self.d, B, plan, L, host=self.head_emb)
        log(f"head: {self.hd.mode}")
        self.pos2tok = getattr(self.hd, "pos2tok", None)       # candidate head: device vocabulary positions are permuted
        log("head weights to device %.1f s" % self.hd.load())
        self.rows = lb.Rows(self.d, c, L, B, S, self.head_emb)
        si_f = Path(plan).parent / "si.json"
        self.rows.si = {(k if k == "bytes" else int(k)): v for k, v in json.loads(si_f.read_text()).items()}
        self.has_logits_head = "mark h2" in Path(plan).read_text()
        self.y0 = np.zeros((B, rp.H), np.float32)
        self.npast = self.rows.npast
        self.read_info = {}                # last head read: candidate-head rescoring cost (ms) and counts
        self.pf = None                     # (row, tokens done) of the prompt in flight
        self.ng = L // K
        self.H = rp.H

    # -- prompt -> row
    def prefill(self, row, tokens, begin=0, final=True):
        """One chunk of a prompt: the graphs of blocks begin/128 ... (each block is its own NEFF set at T0 = 128 * block, reading the
        earlier blocks' K / V from the one-row prefill cache), so the result is bit-identical to the whole prompt in one call."""
        d = self.d
        n = len(tokens)
        if begin == 0:
            self.pf = (row, 0)                  # a new prompt (an unfinished one is abandoned: its request was cancelled)
        elif self.pf is None or self.pf[0] != row or self.pf[1] != begin:
            raise SessionError(f"prefill chunk of row {row} at {begin}: the prompt in flight is {self.pf}")
        total = begin + n
        b0, nb = begin // 128, -(-n // 128)
        if not (0 < n and total < self.S and b0 + nb <= self.NB and (final or n % 128 == 0)):
            self.pf = None
            raise SessionError(f"prompt chunk of {n} tokens at {begin} does not fit (S={self.S}, NB={self.NB}, final={final})")
        padded = np.zeros(nb * 128, np.int64)
        padded[:n] = tokens
        t0 = time.time()
        emb = self.head_emb.embed(padded)
        d.wmany([(f"X{b0 + bb}_r{r}", emb[128 * bb:128 * bb + 128], 0) for bb in range(nb) for r in range(TPn)])
        t_in = time.time() - t0
        us = d.run(f"pb{b0}", f"pb{b0 + nb}")
        out = {"prefill_dev": us / 1e6, "host_in": t_in}
        if not final:
            self.pf = (row, total)
            return out
        ylast = d.rmany([(f"YG{self.ng - 1}_r0", 0, 4 * 128 * self.H)])[0].view(np.float32).reshape(128, self.H)
        self.y0[row] = ylast[(total - 1) % 128]
        t0 = time.time()
        d.run(f"cp{row}a", f"cp{row}b")
        self.npast[row] = total
        self.pf = None
        out["copy"] = time.time() - t0
        return out

    def _read(self, rows, logits):
        st = getattr(self.hd, "stats", None)
        s0 = dict(st) if st else None
        t0 = time.time()
        toks, _ = self.hd.read_tokens(rows=list(rows))
        if s0 is not None:           # candidate head: host rescoring cost of this read (seconds / decisions rescored / needing the deep path)
            self.read_info = {"read_tokens": (time.time() - t0) * 1e3, "rescore": (st["t_rescore"] - s0["t_rescore"]) * 1e3,
                              "deep": (st["t_deep"] - s0["t_deep"]) * 1e3, "rescored_n": st["rescored"] - s0["rescored"],
                              "decisions_n": st["decisions"] - s0["decisions"]}
        lg = None
        if logits:
            full = self.hd.read_logits()[list(rows)]
            if self.pos2tok is not None:             # position order -> token order
                lg = np.empty_like(full)
                lg[:, self.pos2tok] = full
            else:
                lg = full
        return [int(toks[r]) for r in rows], lg

    def head(self, rows, logits=False):
        """device head over the stored last-prompt-token hidden states y0 of `rows`."""
        for r in range(TPn):
            self.d.w(f"Y{self.L - 1}_{r}", self.y0)
        self.d.run("d1", "h2" if logits else "h1")
        return self._read(rows, logits)

    def decode(self, feeds, logits=False):
        rows_, B = self.rows, self.B
        feed = [0] * B
        for r, t in feeds.items():
            feed[r] = int(t)
        for r in feeds:
            if self.npast[r] + 1 >= self.S:
                raise SessionError(f"row {r} is full (npast {self.npast[r]}, S {self.S})")
        rows_.write_inputs(feed)
        self.d.run("d0", "h2" if logits else "h1")
        out = self._read(list(feeds), logits)
        for r in feeds:
            self.npast[r] += 1
        return out

    def free(self, row):
        self.npast[row] = 0
        if self.pf is not None and self.pf[0] == row:
            self.pf = None

    def close(self):
        self.d.close()
