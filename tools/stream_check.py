#!/usr/bin/env python3
"""Static happens-before checker for the hand-scheduled engine streams (PE / ACT / DVE / Pool) of one NEFF graph.

The builders (batch_stream, prefill_stream, prefill_kv8, loop_head, block_stream) order the four engines by hand with
semaphore waits. Nothing on the device interlocks cross-engine data (and the DVE / ACT do not even interlock their own
read-after-write), so a missing wait is a silent race. This module decodes the emitted streams (bytes only, no knowledge
of the builder) and proves, for every pair of instructions that touch the same bytes, that the semaphore waits order them.

Model
  threads   PE, ACT, DVE, POOL (issue order = stream order) and one queue thread per asynchronous completion semaphore
            (a PSEUDO_DMA_DIRECT2D op212 adds 16 x (+1) to its queue semaphore when it completes, a collective op217 adds 1;
            the identity load is one op on the SP queue, semaphore 24).
  own order PE and the synchronous Pool ops run one after the other; ACT: an op can overtake only the instruction right
            before it (ACT_WINDOW, device finding 2026-12-17); DVE: no implicit order at all (device finding 2026-12-16).
            Completion is in order within a thread.
  clocks    S[x][T] = number of leading ops of thread T known to have STARTED when x starts, K[x][T] = known COMPLETE.
            A wait (sem, v) on a single-owner semaphore (PE 5 / ACT 4 / DVE 6 / Pool 3: +1 per updating op) gives the v-th
            updating op u: K |= K[u] | {T: u + 1}. A wait (q, 16 k) on a DMA semaphore gives "the first k DMAs of q are
            complete" ONLY IF DMA k + 1 of that queue is causally after some instruction that waits for exactly 16 k (so it
            cannot be in flight and contribute part of its 16 increments: AGENTS item 66 bug class). Otherwise the wait is
            reported (`dma-accounting`) and gives nothing.
Checks
  race            read/write or write/write of the same bytes (SB per-partition offset, PSUM, HBM table bytes that some
                  DMA of the graph writes, collective scratch) on two threads, neither proven to finish before the other
                  starts. Covers PE/ACT -> DVE, DVE -> PE, engine <-> DMA, KV append <-> KV chunk load, ...
  psum-bank       the same for PSUM at BANK granularity: PE writing a bank while another engine still reads any part of it
                  is status 1004 (PSUM_COLLISION) on the device even when the bytes differ.
  dve-raw/act-raw read-after-write inside the DVE (any distance) and the ACT (adjacent instructions).
  dma-accounting  see above; also wait values that are not a multiple of 16.
  deadlock        a wait for a count the semaphore never reaches, or a wait cycle (the launch would hang).
  caps            <= 65,536 instructions per engine stream, DIRECT2D count0 * count1 <= 8,192 elements, shared semaphores.

usage: python3 tools/stream_check.py [--mutate N] [--all]     (see tools/ve_raw_check.py for the regression entry point)
"""
from __future__ import annotations

import bisect
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

PSUM, BANK, PART_STRIDE, IDENT = 0x02000000, 0x800, 0x40000, 0x2FE00
SEM_POOL, SEM_ACT, SEM_PE, SEM_DVE, SEM_IDENT = 3, 4, 5, 6, 24
OWNER = {SEM_PE: "PE", SEM_ACT: "ACT", SEM_DVE: "DVE", SEM_POOL: "POOL"}
FILES = {"PE": "PE0.bin", "ACT": "Activation0.bin", "DVE": "DVE0.bin", "POOL": "Pool0.bin"}
MAX_INSTR = 65536              # per engine stream (docs/neuron-loop.md section 16: what the device does above it)
MAX_DMA_ELEMS = 8192           # DIRECT2D count0 * count1 (16,384 died on device: sequencer BAD_OPCODE, AGENTS item 63)
ACT_WINDOW = 1
GRAN = {"SB": 256, "PS": 256, "H": 4096, "V": 4096}
ES = {0x0A: 4, 0x06: 2, 0x0E: 1}


def _es(code):
    return ES.get(code & 0xF, 4)


_runs_cache = {}


def _merge(st, ln):
    """sorted unique starts + one length -> merged [(lo, hi)]"""
    st = np.unique(st)
    if len(st) == 1:
        return ((int(st[0]), int(st[0]) + ln),)
    brk = np.nonzero(st[1:] > st[:-1] + ln)[0]
    lo = np.concatenate(([st[0]], st[brk + 1]))
    hi = np.concatenate((st[brk], [st[-1]])) + ln
    return tuple(zip(lo.tolist(), hi.tolist()))


def pat_runs(b, off, es):
    """engine access pattern (addr u32, 3 steps, 3 counts; steps in elements) -> (space, runs)"""
    key = (b[off:off + 16], es)
    r = _runs_cache.get(key)
    if r is None:
        addr, s0, s1, s2, n0, n1, n2 = struct.unpack_from("<IhHHHHH", b, off)
        n0, n1, n2 = max(n0, 1), max(n1, 1), max(n2, 1)
        space = "PS" if addr >= PSUM else "SB"
        if space == "PS":
            addr -= PSUM
        base = (np.arange(n1, dtype=np.int64)[:, None] * s1 + np.arange(n2, dtype=np.int64)[None, :] * s2).ravel()
        if s0 in (1, -1):
            st = addr + es * base + (es * (1 - n0) if s0 < 0 else 0)
            ln = es * n0
        elif s0 == 0:
            st, ln = addr + es * base, es
        else:
            st = (addr + es * (base[:, None] + np.arange(n0, dtype=np.int64)[None, :] * s0)).ravel()
            ln = es
        r = _runs_cache[key] = (space, _merge(st, ln))
    return r


def dma_runs(addr, dims, elem):
    """DIRECT2D side: 64-bit address + (stride0, stride1, count0, count1) -> (space, runs, unbounded)"""
    key = (addr, dims, elem)
    r = _runs_cache.get(key)
    if r is None:
        mark, var, off = addr >> 56, (addr >> 32) & 0xFFFFFF, addr & 0xFFFFFFFF
        s0, s1, c0, c1 = dims
        st = (off + np.arange(max(c0, 1), dtype=np.int64)[:, None] * s0 + np.arange(max(c1, 1), dtype=np.int64)[None, :] * s1).ravel()
        if mark == 0x10 and var == 0:
            r = ("SB", _merge(st % PART_STRIDE, elem), False)
        elif mark == 0x10:
            r = (("V", var), _merge(st, elem), False)
        elif mark == 0x20:
            r = (("H", var), _merge(st, elem), False)
        elif mark == 0x28:        # table + Pool register: the offset is data
            r = (("H", var), ((0, 1 << 62),), True)
        else:
            raise ValueError(f"unknown DMA address marker {mark:#x}")
        _runs_cache[key] = r
    return r


class StreamCapError(ValueError):
    pass


def assert_caps(streams: dict, what="graph"):
    """Build-time guard, called by every emitter: a clear error with the numbers instead of a bare assert.
    NEFF_ALLOW_OVER_CAP=1 lets an over-cap graph through (device experiments only)."""
    import os
    cnt = {k: len(v) // 64 for k, v in streams.items()}
    over = {k: c for k, c in cnt.items() if c > MAX_INSTR}
    if over and os.environ.get("NEFF_ALLOW_OVER_CAP") != "1":
        raise StreamCapError(
            f"{what}: engine stream over the {MAX_INSTR}-instruction cap: "
            + ", ".join(f"{k} {c} (+{c - MAX_INSTR})" for k, c in over.items())
            + f"; all streams: {cnt}. Build fewer layers per graph (K), a smaller batch / context per graph, or split "
              f"the layer (docs/neuron-loop.md section 16).")
    return cnt


class Op:
    __slots__ = ("thread", "ord", "slot", "op", "reads", "writes", "wait", "what")

    def __init__(self, thread, ord_, slot, op, wait=None):
        self.thread, self.ord, self.slot, self.op, self.wait = thread, ord_, slot, op, wait
        self.reads, self.writes = [], []

    def __repr__(self):
        return f"{self.thread}#{self.ord}(op{self.op}@{self.slot * 64})"


def _wait(b):
    return (b[5], struct.unpack_from("<I", b, 8)[0]) if b[4] == 5 else None


def _upd(b):
    return b[7] if b[6] == 19 else None


class Graph:
    """Decoded streams of one NEFF graph."""

    def __init__(self, streams: dict):
        self.errors = []                     # (kind, text)
        self.ops = {t: [] for t in FILES}    # sync threads: one Op per 64-byte slot
        self.upd = {s: [] for s in OWNER}    # single-owner semaphore -> [op ord of each +1]
        self.q = {}                          # async semaphore -> [Op] (thread = ("Q", sem)); .slot = Pool slot
        self.qunit = {}
        self.size = {t: len(streams[f]) // 64 for t, f in FILES.items() if f in streams}
        for t, f in FILES.items():
            if f not in streams:
                continue
            getattr(self, "_dec_" + t.lower())(streams[f])
        # identity load (SP queue): one async op, issued before everything
        ident = Op(("Q", SEM_IDENT), 0, -1, 193)
        ident.writes.append(("SB", ((IDENT, IDENT + 512),)))
        self.q.setdefault(SEM_IDENT, []).insert(0, ident)
        self.qunit.setdefault(SEM_IDENT, 16)
        for s, lst in self.q.items():
            for i, o in enumerate(lst):
                o.ord = i
        for t, n_ in self.size.items():
            if n_ > MAX_INSTR:
                self.errors.append(("caps", f"{FILES[t]}: {n_} instructions > {MAX_INSTR} per engine stream"))

    # ---- decoders -------------------------------------------------------------------------------------------------
    def _note_upd(self, t, i, b):
        u = _upd(b)
        if u is None:
            return
        if u in OWNER:
            if OWNER[u] != t:
                self.errors.append(("caps", f"{t} op @{i * 64} updates semaphore {u} owned by {OWNER[u]}"))
            else:
                self.upd[u].append(i)
        else:
            self.errors.append(("caps", f"{t} op{b[0]} @{i * 64} updates unknown semaphore {u}"))

    def _dec_pe(self, st):
        ops = self.ops["PE"]
        for i in range(len(st) // 64):
            b = st[64 * i:64 * i + 64]
            o = Op("PE", i, i, b[0], _wait(b) if b[0] in (1, 2, 160) else None)
            if b[0] == 1:
                o.reads.append(pat_runs(b, 16, _es(b[32])))
            elif b[0] == 2:
                o.reads.append(pat_runs(b, 16, _es(b[32])))
                o.writes.append(pat_runs(b, 48, 4))
                self._note_upd("PE", i, b)
            ops.append(o)

    def _dec_act(self, st):
        ops = self.ops["ACT"]
        for i in range(len(st) // 64):
            b = st[64 * i:64 * i + 64]
            o = Op("ACT", i, i, b[0], _wait(b) if b[0] == 33 else None)
            if b[0] == 33:
                o.reads.append(pat_runs(b, 16, _es(b[32])))
                if b[13] == 1:
                    a = struct.unpack_from("<I", b, 36)[0]
                    o.reads.append(("SB", ((a, a + 4),)))
                if not (b[12] == 1 and b[15] == 1):
                    a = struct.unpack_from("<I", b, 40)[0]
                    o.reads.append(("SB", ((a, a + 4),)))
                o.writes.append(pat_runs(b, 48, _es(b[33])))
                self._note_upd("ACT", i, b)
            ops.append(o)

    def _dec_dve(self, st, thread="DVE"):
        ops = self.ops[thread]
        for i in range(len(st) // 64):
            b = st[64 * i:64 * i + 64]
            o = Op(thread, i, i, b[0], _wait(b) if b[0] in (65, 66, 67, 72) else None)
            self._ve_acc(o, b)
            if b[0] in (65, 66, 67, 72):
                self._note_upd(thread, i, b)
            ops.append(o)

    @staticmethod
    def _ve_acc(o, b):
        if b[0] == 65:
            o.reads += [pat_runs(b, 16, _es(b[12])), pat_runs(b, 32, _es(b[12] >> 4))]
            o.writes.append(pat_runs(b, 48, _es(b[13])))
        elif b[0] == 67:
            o.reads.append(pat_runs(b, 16, _es(b[32])))
            o.writes.append(pat_runs(b, 48, _es(b[33])))
        elif b[0] in (66, 72):
            o.reads.append(pat_runs(b, 12, _es(b[32])))
            o.writes.append(pat_runs(b, 44, _es(b[33])))
        elif b[0] == 73:
            a = struct.unpack_from("<I", b, 44)[0]
            o.writes.append(("SB", ((a, a + 4),)))

    def _dec_pool(self, st):
        ops = self.ops["POOL"]
        nsl = len(st) // 64
        i = 0
        while i < nsl:
            b = st[64 * i:64 * i + 64]
            op = b[0]
            o = Op("POOL", i, i, op, _wait(b) if op in (212, 217, 67, 206, 164, 160, 168) else None)
            ops.append(o)
            if op == 212:
                sem, unit = b[13], b[14]
                src = struct.unpack_from("<Q", b, 16)[0]
                sd = struct.unpack_from("<IIHHH", b, 24)
                dst = struct.unpack_from("<Q", b, 40)[0]
                dd = struct.unpack_from("<IIHHH", b, 48)
                a = Op(("Q", sem), 0, i, 212)
                rs, rr, _ = dma_runs(src, sd[:4], sd[4])
                ws, wr, unb = dma_runs(dst, dd[:4], dd[4])
                a.reads.append((rs, rr))
                a.writes.append((ws, wr))
                if dst >> 56 == 0x28:
                    a.what = "dyn"
                if sd[2] * sd[3] > MAX_DMA_ELEMS or dd[2] * dd[3] > MAX_DMA_ELEMS:
                    self.errors.append(("caps", f"Pool DMA @{i * 64}: {max(sd[2] * sd[3], dd[2] * dd[3])} elements > "
                                                f"{MAX_DMA_ELEMS} per DIRECT2D descriptor"))
                if unit != 16:
                    self.errors.append(("caps", f"Pool DMA @{i * 64}: completion amount {unit} != 16"))
                if sem in OWNER:
                    self.errors.append(("caps", f"Pool DMA @{i * 64} completes on engine semaphore {sem}"))
                if self.qunit.setdefault(sem, 16) != 16:
                    self.errors.append(("caps", f"semaphore {sem} is shared by a DMA queue and a collective"))
                self.q.setdefault(sem, []).append(a)
            elif op == 217:
                sem = _upd(b)
                es = _es(b[13])
                src, _, _, ne, _ = struct.unpack_from("<QIIII", b, 16)
                b2 = st[64 * (i + 1):64 * (i + 2)]
                assert b2[0] == 218, "collective without its extension slot"
                dst = struct.unpack_from("<Q", b2, 8)[0]
                a = Op(("Q", sem), 0, i, 217)
                a.reads.append(dma_runs(src, (1, 1, 1, 1), ne * es)[:2])
                a.writes.append(dma_runs(dst, (1, 1, 1, 1), ne * es)[:2])
                if self.qunit.setdefault(sem, 1) != 1 or sem in OWNER:
                    self.errors.append(("caps", f"collective @{i * 64}: semaphore {sem} is shared"))
                self.q.setdefault(sem, []).append(a)
                ops.append(Op("POOL", i + 1, i + 1, 218))
                i += 1
            elif op == 67:
                self._ve_acc(o, b)
                self._note_upd("POOL", i, b)
            elif op == 206:
                a = struct.unpack_from("<I", b, 20)[0]
                o.reads.append(("SB", ((a, a + 4),)))
            i += 1

    # ---- clocks ---------------------------------------------------------------------------------------------------
    def _threads(self):
        ts = [t for t in FILES if t in self.size]
        return ts + [("Q", s) for s in sorted(self.q)]

    def clocks(self):
        """S / K rows per sync thread at its wait ops (a row holds until the thread's next wait)."""
        T = self._threads()
        self.tix = {t: i for i, t in enumerate(T)}
        sync = [t for t in FILES if t in self.size]
        self.wops = {t: [o for o in self.ops[t] if o.wait is not None] for t in sync}
        self.wpos = {t: [o.ord for o in self.wops[t]] for t in sync}
        D = len(T)
        self.acct_ok = {}

        def run(phase, Sprev=None):
            rows = {t: [np.zeros(D, np.int64)] for t in sync}
            ptr = {t: 0 for t in sync}
            stuck_reported = False

            def frontier(t):
                return self.wpos[t][ptr[t]] if ptr[t] < len(self.wpos[t]) else self.size[t]

            def row_at(t, ordn):
                return rows[t][bisect.bisect_right(self.wpos[t], ordn, 0, ptr[t])]

            def provider(o):
                """-> (state, grant): state 'ok' | 'blocked' | 'never'"""
                sem, val = o.wait
                if val == 0:
                    return "ok", None
                if sem in OWNER:
                    F, ul = OWNER[sem], self.upd[sem]
                    if F not in self.size or val > len(ul):
                        return "never", f"wait ({sem}, {val}) but the semaphore only reaches {len(ul) if F in self.size else 0}"
                    u = ul[val - 1]
                    if F == o.thread:
                        if u >= o.ord:
                            return "never", f"waits for its own thread's later op (sem {sem} >= {val})"
                    elif frontier(F) <= u:
                        return "blocked", None
                    g = row_at(F, u).copy()
                    g[self.tix[F]] = max(g[self.tix[F]], u + 1)
                    return "ok", g
                if sem in self.q:
                    unit, lst = self.qunit[sem], self.q[sem]
                    k = -(-val // unit)
                    if k > len(lst):
                        return "never", f"wait ({sem}, {val}) but the queue semaphore only reaches {unit * len(lst)}"
                    a = lst[k - 1]
                    g = np.zeros(D, np.int64)
                    if a.slot >= 0:
                        if o.thread == "POOL":
                            if a.slot >= o.ord:
                                return "never", f"Pool waits for a DMA it issues later (sem {sem} >= {val})"
                        elif frontier("POOL") <= a.slot:
                            return "blocked", None
                        g = row_at("POOL", a.slot).copy()
                        if phase == "S":
                            g[self.tix["POOL"]] = max(g[self.tix["POOL"]], a.slot + 1)
                    if phase == "S":
                        g[self.tix[("Q", sem)]] = max(g[self.tix[("Q", sem)]], k)
                    elif self.acct_ok.get((sem, k), False):
                        g[self.tix[("Q", sem)]] = max(g[self.tix[("Q", sem)]], k)
                    else:
                        g = None            # unsound wait: nothing is known
                    return "ok", g
                return "never", f"wait on semaphore {sem} that nothing in the graph updates"

            while True:
                progress, pending = False, False
                for t in sync:
                    while ptr[t] < len(self.wops[t]):
                        o = self.wops[t][ptr[t]]
                        state, g = provider(o)
                        if state == "blocked":
                            pending = True
                            break
                        r = rows[t][-1]
                        if state == "never":
                            if phase == "S":
                                self.errors.append(("deadlock", f"{o}: {g}"))
                        elif g is not None:
                            if phase == "S" and g[self.tix[t]] > o.ord:
                                self.errors.append(("deadlock", f"{o}: wait {o.wait} depends on a later op of its own engine"))
                            r = np.maximum(r, g)
                        rows[t].append(r)
                        ptr[t] += 1
                        progress = True
                if not pending:
                    break
                if not progress:
                    # wait cycle: report once, then force the first blocked thread on (keeps the analysis going)
                    t = next(t for t in sync if ptr[t] < len(self.wops[t]))
                    if phase == "S" and not stuck_reported:
                        self.errors.append(("deadlock", f"wait cycle: {self.wops[t][ptr[t]]} wait {self.wops[t][ptr[t]].wait} "
                                                        f"can never be satisfied (circular dependency)"))
                        stuck_reported = True
                    rows[t].append(rows[t][-1])
                    ptr[t] += 1
            return rows

        self.S = run("S")
        # DMA accounting: the wait (q, unit * k) is sound iff DMA k + 1 of q is causally after an op waiting for exactly it
        waiters = {}
        for t in sync:
            for wi, o in enumerate(self.wops[t]):
                sem, val = o.wait
                if sem in self.q and val > 0:
                    unit = self.qunit[sem]
                    if val % unit:
                        self.errors.append(("dma-accounting", f"{o}: wait ({sem}, {val}) is not a multiple of {unit}"))
                        continue
                    waiters.setdefault((sem, val // unit), []).append((t, o.ord))
        for (sem, k), ws in waiters.items():
            lst = self.q[sem]
            ok = k <= len(lst)
            if ok and k < len(lst):
                nxt = lst[k]
                srow = self._row(self.S, "POOL", nxt.slot) if nxt.slot >= 0 else None
                ok = srow is not None and any(
                    (srow[self.tix[t]] > o) or (t == "POOL" and nxt.slot >= o) for t, o in ws)
                if not ok:
                    t, o = ws[0]
                    self.errors.append(("dma-accounting",
                                        f"wait ({sem}, {self.qunit[sem] * k}) at {self.ops[t][o]}: DMA {k + 1} of that queue "
                                        f"(Pool @{nxt.slot * 64}) is not ordered after any waiter of DMA {k}, so its partial "
                                        f"completion increments can satisfy the wait early"))
            self.acct_ok[(sem, k)] = ok
        self.K = run("K")
        return self

    def _row(self, rows, t, ordn):
        return rows[t][bisect.bisect_right(self.wpos[t], ordn)]

    def krow(self, o):
        """K clock of an op at its start (async op: at its Pool issue, all earlier Pool slots issued / done)."""
        if isinstance(o.thread, tuple):
            if o.slot < 0:
                return np.zeros(len(self.tix), np.int64)
            r = self._row(self.K, "POOL", o.slot).copy()
            r[self.tix["POOL"]] = max(r[self.tix["POOL"]], o.slot)
            return r
        r = self._row(self.K, o.thread, o.ord)
        own = {"PE": o.ord, "POOL": o.ord, "ACT": max(0, o.ord - ACT_WINDOW), "DVE": 0}[o.thread]
        if own > r[self.tix[o.thread]]:
            r = r.copy()
            r[self.tix[o.thread]] = own
        return r

    # ---- hazards --------------------------------------------------------------------------------------------------
    def all_ops(self):
        for t in FILES:
            if t in self.size:
                yield from self.ops[t]
        for s in sorted(self.q):
            yield from self.q[s]

    def carriers(self):
        """ids of pure ordering carriers: ops whose only effect is a write of <= 8 SB bytes that nothing but other
        carriers ever reads (VeChain's `ext` carrier word, the head graph's hz self-copies). Their operand values are
        don't-care, so their own reads / writes are not hazards (their waits and semaphore updates still count)."""
        cand = {}
        for t in ("DVE", "ACT", "POOL"):
            for o in self.ops.get(t, []):
                if o.writes and all(sp == "SB" and sum(h - l for l, h in r) <= 8 for sp, r in o.writes):
                    cand[id(o)] = o
        words = sorted({(l, h) for o in cand.values() for _, r in o.writes for l, h in r})
        if not words:
            return set()
        los = [w[0] for w in words]
        readers = {w: [] for w in words}
        for o in self.all_ops():
            for sp, runs in o.reads:
                if sp != "SB":
                    continue
                for lo, hi in runs:
                    i = max(0, bisect.bisect_left(los, lo) - 1)
                    while i < len(words) and words[i][0] < hi:
                        if words[i][1] > lo:
                            readers[words[i]].append(o)
                        i += 1
        dead = set(cand)
        changed = True
        while changed:
            changed = False
            for i_ in list(dead):
                o = cand[i_]
                if any(id(r) not in dead for _, rr in o.writes for w in rr for r in readers[w]):
                    dead.discard(i_)
                    changed = True
        return dead

    def check(self, bank_level=True, limit=40):
        """-> list of (kind, text). Call clocks() first."""
        errs = list(self.errors)
        dead = self.carriers()
        self.ncarriers = len(dead)
        written_h = set()
        for o in self.all_ops():
            for sp, _ in o.writes:
                if isinstance(sp, tuple):
                    written_h.add(sp)
        # writer / reader index: space -> granule -> thread -> ([ord], [op], [runs])
        widx, ridx = {}, {}

        def add(idx, sp, runs, o, gran):
            d = idx.setdefault(sp, {})
            for lo, hi in runs:
                if hi - lo > 1 << 40:
                    g_iter = (-1,)
                else:
                    g_iter = range(lo // gran, (hi - 1) // gran + 1)
                for g in g_iter:
                    e = d.setdefault(g, {}).setdefault(o.thread, ([], [], []))
                    if not e[0] or e[1][-1] is not o:
                        e[0].append(o.ord)
                        e[1].append(o)
                        e[2].append(runs)

        def gran_of(sp):
            return GRAN[sp if isinstance(sp, str) else sp[0]]

        def keep(sp):
            return isinstance(sp, str) or sp in written_h

        acc = []            # (op, space, runs, is_write)
        for o in self.all_ops():
            if id(o) in dead:
                continue
            for sp, runs in o.writes:
                add(widx, sp, runs, o, gran_of(sp))
                acc.append((o, sp, runs, True))
            for sp, runs in o.reads:
                if keep(sp):
                    acc.append((o, sp, runs, False))
        if bank_level:      # PE writes per bank / non-PE reads per bank
            bw, br = {}, {}
            for o in self.ops.get("PE", []):
                for sp, runs in o.writes:
                    if sp == "PS":
                        for bnk in {lo // BANK for lo, _ in runs} | {(hi - 1) // BANK for _, hi in runs}:
                            e = bw.setdefault(bnk, ([], []))
                            if not e[0] or e[0][-1] != o.ord:
                                e[0].append(o.ord)
                                e[1].append(o)

        def ov(r1, r2):
            if len(r1) == 1 and len(r2) == 1:
                return r1[0][0] < r2[0][1] and r2[0][0] < r1[0][1]
            i = j = 0
            while i < len(r1) and j < len(r2):
                if r1[i][0] < r2[j][1] and r2[j][0] < r1[i][1]:
                    return True
                if r1[i][1] <= r2[j][1]:
                    i += 1
                else:
                    j += 1
            return False

        def cands(idx, sp, runs):
            """granule buckets an access touches (plus the unbounded bucket)"""
            d = idx.get(sp)
            if not d:
                return
            gran = gran_of(sp)
            seen = set()
            if runs[0][1] - runs[0][0] > 1 << 40:
                for g, e in d.items():
                    yield e
                return
            for lo, hi in runs:
                for g in range(lo // gran, (hi - 1) // gran + 1):
                    if g not in seen:
                        seen.add(g)
                        e = d.get(g)
                        if e:
                            yield e
            e = d.get(-1)
            if e:
                yield e

        tix = self.tix
        seen_pairs = set()
        counts = {}

        def report(kind, text):
            counts[kind] = counts.get(kind, 0) + 1
            if counts[kind] <= limit:
                errs.append((kind, text))

        kcache = {}

        def K(o):
            r = kcache.get(id(o))
            if r is None:
                r = kcache[id(o)] = self.krow(o)
            return r

        def ordkey(o):
            return o.ord

        for o, sp, runs, is_w in acc:
            ko = K(o)
            first = {}          # other thread -> first not-known-complete overlapping writer
            last_same = None
            for e in cands(widx, sp, runs):
                for F, (ords, wops, wruns) in e.items():
                    if F == o.thread:
                        if is_w or o.thread not in ("DVE", "ACT"):
                            continue
                        p = bisect.bisect_left(ords, o.ord) - 1
                        while p >= 0 and (last_same is None or ords[p] > last_same.ord):
                            if ov(runs, wruns[p]):
                                last_same = wops[p]
                                break
                            p -= 1
                        continue
                    p = bisect.bisect_left(ords, int(ko[tix[F]]))
                    best = first.get(F)
                    while p < len(ords) and (best is None or ords[p] < best.ord):
                        if ov(runs, wruns[p]):
                            first[F] = wops[p]
                            break
                        p += 1
            if last_same is not None and ko[tix[o.thread]] < last_same.ord + 1:
                report("dve-raw" if o.thread == "DVE" else "act-raw",
                       f"{o} reads what {last_same} wrote without waiting for it (known complete: {int(ko[tix[o.thread]])})")
            for F, w in first.items():
                if K(w)[tix[o.thread]] >= o.ord + 1:
                    continue
                key = (id(o), id(w)) if id(o) < id(w) else (id(w), id(o))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                report("race", f"{o} {'writes' if is_w else 'reads'} {sp} [{runs[0][0]:#x}..) and {w} writes it: no order "
                               f"proven either way (known complete at the first: {F} < {int(ko[tix[F]])}; "
                               f"at the second: {o.thread} < {int(K(w)[tix[o.thread]])})")
        if bank_level:
            for o in self.all_ops():
                if o.thread == "PE" or id(o) in dead:
                    continue
                for sp, runs in o.reads:
                    if sp != "PS":
                        continue
                    ko = K(o)
                    for bnk in {lo // BANK for lo, _ in runs} | {(hi - 1) // BANK for _, hi in runs}:
                        e = bw.get(bnk)
                        if not e:
                            continue
                        p = bisect.bisect_left(e[0], int(ko[tix["PE"]]))
                        if p < len(e[0]) and K(e[1][p])[tix[o.thread]] < o.ord + 1:
                            key = (id(o), id(e[1][p]))
                            if key not in seen_pairs:
                                seen_pairs.add(key)
                                report("psum-bank", f"{o} reads PSUM bank {bnk} while {e[1][p]} may write the bank "
                                                    f"(status 1004 class; PE known complete < {int(ko[tix['PE']])})")
        for k_, c_ in counts.items():
            if c_ > limit:
                errs.append((k_, f"... {c_ - limit} more"))
        self.counts = counts
        return errs


def check_streams(streams: dict, bank_level=True, limit=40):
    g = Graph(streams).clocks()
    return g.check(bank_level=bank_level, limit=limit)


# ---- mutation testing ---------------------------------------------------------------------------------------------
def wait_sites(streams: dict):
    """[(file, slot, sem, val, thread)] of every instruction that carries a wait."""
    g = Graph(streams)
    out = []
    for t, f in FILES.items():
        for o in g.ops.get(t, []):
            if o.wait is not None and o.wait[1] > 0:
                out.append((f, o.slot, o.wait[0], o.wait[1], t))
    return out


def drop_wait(streams: dict, f, slot):
    b = bytearray(streams[f])
    b[64 * slot + 4] = 0
    b[64 * slot + 5] = 0
    b[64 * slot + 8:64 * slot + 12] = b"\0\0\0\0"
    m = dict(streams)
    m[f] = bytes(b)
    return m


def clocks_signature(g: Graph):
    """K clock of every instruction that touches memory or issues an asynchronous op (rows that only cover pure wait
    slots are left out: a wait slot directly followed by one that grants the same is redundant)."""
    out = []
    for t in sorted(g.K):
        ops, wpos, rows = g.ops[t], g.wpos[t], g.K[t]
        has = np.cumsum([bool(o.reads or o.writes or o.op in (212, 217)) for o in ops] + [0])
        bounds = [0] + list(wpos) + [len(ops)]
        sig = []
        for i in range(len(rows)):
            lo, hi = bounds[i], bounds[i + 1]
            cnt = int(has[hi - 1] - (has[lo - 1] if lo else 0)) if hi > lo else 0
            if cnt:                       # run-length over the memory-touching ops
                r = bytes(rows[i])
                if sig and sig[-1][0] == r:
                    sig[-1] = (r, sig[-1][1] + cnt)
                else:
                    sig.append((r, cnt))
        out.append(tuple(sig))
    return tuple(out)


def mutate(streams: dict, sites=None, cross_only=True, sample=None, seed=0):
    """Drop one wait at a time. -> dict(total, detected, redundant, missed=[site...]).
    redundant = the K clocks of every instruction are unchanged without the wait (another wait already implies it)."""
    base = Graph(streams).clocks()
    sig0 = clocks_signature(base)
    base_errs = base.check()
    assert not base_errs, f"baseline is not clean: {base_errs[:3]}"
    own = {v: k for k, v in OWNER.items()}
    sites = sites if sites is not None else wait_sites(streams)
    if cross_only:
        sites = [s for s in sites if own.get(s[4]) != s[2]]
    if sample is not None and sample < len(sites):
        rng = np.random.default_rng(seed)
        sites = [sites[i] for i in sorted(rng.choice(len(sites), sample, replace=False))]
    res = dict(total=len(sites), detected=0, redundant=0, missed=[])
    for s in sites:
        g = Graph(drop_wait(streams, s[0], s[1])).clocks()
        if clocks_signature(g) == sig0:
            res["redundant"] += 1
            continue
        if g.check(limit=1):
            res["detected"] += 1
        else:
            res["missed"].append(s)
    return res


if __name__ == "__main__":
    import time

    import stream_hashes as sh
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(sh.CONFIGS)
    for name in names:
        t0 = time.time()
        st = sh.CONFIGS[name]()
        errs = check_streams(st)
        print(f"{name:40s} {'OK' if not errs else 'FAIL'}  ({time.time() - t0:.1f} s)")
        for k, x in errs[:12]:
            print("   ", k, x)
