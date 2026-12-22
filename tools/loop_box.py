#!/usr/bin/env python3
"""Box side of the autoregressive loop (generated and shipped by tools/loop_tp.py).

Runs on the trn1 box next to the prepared Devstral fp8 shards. It drives the `neffchain` daemon (`serve` mode,
tools/neurond/neffchain.cpp): weights are written once, then every token is `run` + small host transfers.

  selftest JOBJSON   decode graph (S = 512, pmask) vs the f64 reference of the batchref prompts: row = 127 real keys in
                     slots 0..126, the new token at slot S-1, keys 127..S-2 masked. Same check as batch_prep.post.
  prefill JOBJSON    prefill daemon: for every prompt run the chained 128-row blocks, save the fp8 cache and the hidden
                     state of the last prompt token.
  decode  JOBJSON    decode daemon: for every job load caches, generate (free) or teacher-force tokens, per step
                     host work timed separately. Saves tokens, logits (f32) and timings.

Layout facts used here (tools/batch_stream.py kv8_cache, S = capacity, CHL = 512, NKV = 4 kv heads per rank):
  K^T  [row][S/CHL][128 d][NKV][CHL] u8      V [row][S/CHL][128 p][CHL/128][NKV*128] u8 (key = blk*CHL + kt*128 + p)
  SK   [row*NKV][S] f32 (negated scales)     SV [row][S/CHL][128 p][CHL/128][NKV] f32
The decode graph is built for POS = S - 1: the new token's k / v are always appended at the LAST slot by the graph;
the host then moves them to slot n_past of the row (`append`), and the key mask makes the length data.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_prep as rp  # noqa: E402

NEFFCHAIN = os.environ.get("NEFFCHAIN", "/home/ubuntu/work/nd_direct/neffchain")
SHM = Path("/dev/shm/loop")
OUT = Path(os.environ.get("LOOP_OUT", "/home/ubuntu/work/loopout"))
BIG = 1.0e9
CHL = 512
NKV, D = 4, 128
TPn = 2


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Daemon:
    def __init__(self, plan: Path, logf: Path):
        SHM.mkdir(parents=True, exist_ok=True)
        self.n = 0
        self.p = subprocess.Popen([NEFFCHAIN, str(plan), str(OUT)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(logf, "w"), text=True, bufsize=1)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"daemon died while loading, see {logf}")
            if line.strip() == "READY":
                break
        # watchdog (neffchain `wd MS`): a `run` that hangs longer makes the daemon print ERR and exit 3, which surfaces
        # here as RuntimeError -> the caller restarts the daemon (weights have to be streamed again). LOOP_WD_MS=0: off.
        wd = int(os.environ.get("LOOP_WD_MS", "30000"))
        if wd:
            try:
                self.cmd(f"wd {wd}")
            except RuntimeError:        # an older neffchain binary without the command
                pass

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def recv(self):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("daemon: EOF")
            if line.startswith("OK"):
                return line.strip()
            if line.startswith("ERR"):
                raise RuntimeError(f"daemon: {line.strip()}")
            # runtime warnings printed to stdout by libnrt / nccl: ignore

    def cmd(self, s):
        self.send(s)
        return self.recv()

    def tmp(self):
        self.n += 1
        return SHM / f"t{self.n % 4096}.bin"

    def w(self, view, arr, off=0):
        path = self.tmp()
        np.ascontiguousarray(arr).tofile(path)
        self.cmd(f"w {view} {off} {path}")
        path.unlink()

    def wmany(self, items):          # [(view, arr, off)] pipelined
        paths = []
        for view, arr, off in items:
            path = self.tmp()
            np.ascontiguousarray(arr).tofile(path)
            paths.append(path)
            self.send(f"w {view} {off} {path}")
        for _ in items:
            self.recv()
        for path in paths:
            path.unlink()

    def rmany(self, items):          # [(view, off, nbytes)] -> list of u8 arrays
        paths = []
        for view, off, nb in items:
            path = self.tmp()
            paths.append(path)
            self.send(f"r {view} {off} {nb} {path}")
        for _ in items:
            self.recv()
        res = [np.fromfile(p, np.uint8) for p in paths]
        for p in paths:
            p.unlink()
        return res

    def hash(self, view, off, nbytes):
        """fnv1a-64 (hex) of device bytes, computed by the daemon (no file round trip): per-step canaries."""
        return self.cmd(f"hash {view} {off} {nbytes}").split()[1]

    def z(self, view):
        self.cmd(f"z {view}")

    def run(self, a, b):
        return float(self.cmd(f"run {a} {b}").split()[1])

    def close(self):
        try:
            self.cmd("q")
        except Exception:  # noqa: BLE001
            pass
        self.p.wait(timeout=60)


class Head:
    """embedding lookup, final rms norm, lm_head, argmax on the host (bf16 weights from the engine's safetensors)."""

    def __init__(self, lm=True):
        t0 = time.time()
        self.emb = rp.safetensor("model.embed_tokens.weight")
        self.normf = rp.bf16_rows(rp.safetensor("model.norm.weight"))
        head = rp.safetensor("lm_head.weight")
        self.V = head.shape[0]
        if lm:
            self.head = np.empty(head.shape, np.float32)
            for i in range(0, head.shape[0], 8192):
                self.head[i:i + 8192] = rp.bf16_rows(head[i:i + 8192])
        log(f"head loaded {time.time() - t0:.1f} s")

    def embed(self, toks):
        return rp.bf16_rows(self.emb[np.asarray(toks)]).astype(np.float32)

    def logits(self, Y):                      # Y [B, H] -> [B, V] f32
        h = rp.rms(np.asarray(Y, np.float64), self.normf).astype(np.float32)
        return (self.head @ h.T).T


# ------------------------------------------------------------------------------------------------ decode side
def dec_cfg(B, S, dapp=False):
    import batch_stream as bt
    c = bt.Cfg(B, kv8=True, CH=512, H=5120, NQ=16, NKV=4, S=S, I=16384, POS=S - 1, eps=1e-5, theta=1e9)
    c.pmask = True
    c.dapp = dapp
    return c


def append_offsets(npast, B, S):
    """byte offsets of the new token's slot per row for the device append: [K | V | SK | SV] x B (u32)."""
    nb, ntl = S // CHL, CHL // 128
    KB = 128 * NKV * CHL
    off = np.zeros((4, B), np.uint32)
    if len(npast) != B:
        raise ValueError(f"append_offsets: {len(npast)} positions for B = {B} rows")
    for b in range(B):
        n_ = int(npast[b])
        # the append DMA has NO device bound check (docs/neuron-loop.md section 8): an offset outside the row is an
        # out-of-bounds write into another row's cache or past the tensor. This check is the guard.
        if not 0 <= n_ < S:
            raise ValueError(f"append_offsets: row {b} n_past = {n_} outside [0, {S}) - refusing to build an out-of-row "
                             f"append offset")
        blk, tt = n_ // CHL, n_ % CHL
        pp, kt = tt % 128, tt // 128
        off[0, b] = (b * nb + blk) * KB + tt
        off[1, b] = ((b * nb + blk) * 128 * ntl + pp * ntl + kt) * 512
        off[2, b] = (b * NKV * S + n_) * 4
        off[3, b] = ((b * nb + blk) * 128 * ntl + pp * ntl + kt) * NKV * 4
    check_append_offsets(off, B, S)
    return off.reshape(1, 4 * B)


def append_bounds(B, S):
    """per array (K, V, SK, SV): (bytes of one row's region, span of one append write inside it) - the device writes
    [off, off + span) with off from `append_offsets`; row b owns [b * rowbytes, (b + 1) * rowbytes)."""
    nb, ntl = S // CHL, CHL // 128
    rowK = nb * 128 * NKV * CHL
    return ((rowK, (128 - 1) * NKV * CHL + (NKV - 1) * CHL + 1),          # K^T column: 128 d x NKV heads, 1 B each
            (nb * 128 * ntl * 512, (NKV - 1) * 128 + 128),                  # V row: NKV x 128 B contiguous
            (NKV * S * 4, (NKV - 1) * S * 4 + 4),                           # SK: one f32 per kv head, stride S
            (nb * 128 * ntl * NKV * 4, NKV * 4))                            # SV: NKV f32 contiguous


def check_append_offsets(off, B, S):
    """every append write of row b must stay inside row b's region of the cache tensor (host-side bound check of the
    values that become DMA destinations). off: [4, B] or [1, 4 * B] u32."""
    off = np.asarray(off, np.uint32).reshape(4, B).astype(np.int64)
    for k, (rowbytes, span) in enumerate(append_bounds(B, S)):
        for b in range(B):
            lo = int(off[k, b]) - b * rowbytes
            if not (0 <= lo and lo + span <= rowbytes):
                raise ValueError(f"append offset out of row: array {'K V SK SV'.split()[k]} row {b} offset {int(off[k, b])} "
                                 f"(row region [{b * rowbytes}, {(b + 1) * rowbytes}), write span {span})")


def stream_dec_weights(d, c, L, B, cache_of=None):
    """Every layer / rank input of the decode graph except the shared (rope table, mask) and the per-token ones.
    cache_of(l, hk) -> (Ks, Vs) per row (selftest) or None (caches start empty, written per job)."""
    import batch_stream as bt
    for l in range(L):
        t0 = time.time()
        w = rp.load_prepared(l)
        g1, g2 = w[(0, 100)].view(np.float32).copy(), w[(0, 101)].view(np.float32).copy()
        FFl = rp.I // TPn
        f32v = lambda bb: bb.view(np.float32)
        for r in range(TPn):
            Wr = {"q": (w[(r, 0)].reshape(rp.H, -1), f32v(w[(r, 1)])), "k": (w[(r, 4)].reshape(rp.H, -1), f32v(w[(r, 5)])),
                  "v": (w[(r, 6)].reshape(rp.H, -1), f32v(w[(r, 7)])), "o": (w[(r, 2)].reshape(-1, rp.H), f32v(w[(r, 3)])),
                  "g": (rp.untile(w[(r, 8)], rp.H, FFl), f32v(w[(r, 9)])),
                  "u": (rp.untile(w[(r, 10)], rp.H, FFl), f32v(w[(r, 11)])),
                  "d": (rp.untile(w[(r, 12)], FFl, rp.H), f32v(w[(r, 13)]))}
            hk = slice(r * rp.NKV // TPn, (r + 1) * rp.NKV // TPn)
            if cache_of:
                Ks, Vs = cache_of(l, hk)
            else:
                Ks = Vs = [np.zeros((NKV, 0, D), np.float32)] * B
            ins = bt.assemble(c, np.zeros((B, rp.H), np.float32), Ks, Vs, Wr, g1, g2)
            items = []
            for i, a_ in enumerate(ins):
                if i == 2 or (i == 0 and l > 0):
                    continue
                if i in (3, 4, 12, 20) and not cache_of:
                    continue
                if i == 0:
                    continue          # per token
                items.append((f"L{l}_r{r}_{i}", a_, 0))
            d.wmany(items)
        log(f"decode weights layer {l}: {time.time() - t0:.1f} s")


class Rows:
    """B rows of the decode graph: per row its own prompt cache, n_past (= the position of the token fed next)."""

    def __init__(self, d, c, L, B, S, head):
        self.d, self.c, self.L, self.B, self.S, self.head = d, c, L, B, S, head
        self.npast = [0] * B
        self.si = None            # set by the job when the plan has the SI_r per-step input buffers

    def load_caches(self, dirs, npast):
        d, S = self.d, self.S
        self.npast = list(npast)
        t0 = time.time()
        for l in range(self.L):
            items = []
            for r in range(TPn):
                for nm, idx in (("KC", 3), ("VC", 4), ("SK", 12), ("SV", 20)):
                    arr = np.concatenate([np.fromfile(Path(dr) / f"{nm}{l}_{r}", np.uint8) for dr in dirs])
                    items.append((f"L{l}_r{r}_{idx}", arr, 0))
            d.wmany(items)
        return time.time() - t0

    def write_inputs(self, toks):
        """embedding rows + rope tables + key mask (+ append offsets) of the next step (host -> both cores)."""
        import qkv_rope_synth as qr
        d, c, B, S, L = self.d, self.c, self.B, self.S, self.L
        t0 = time.time()
        x = self.head.embed(toks)
        cs = qr.pack_tables(list(self.npast), c.theta, B, c.RT).astype(np.float32)
        mk = np.full((B, S), BIG, np.float32)
        for b in range(B):
            if c.dapp:
                mk[b, :self.npast[b] + 1] = 0.0          # the new token is written at slot n_past on device
            else:
                mk[b, :self.npast[b]] = 0.0
                mk[b, S - 1] = 0.0
        items = []
        if self.si:
            blob = np.zeros(self.si["bytes"], np.uint8)
            for i, a in ((0, x), (2, cs), (21, mk), (22, append_offsets(self.npast, B, S))):
                a = np.ascontiguousarray(a)
                blob[self.si[i]:self.si[i] + a.nbytes] = a.view(np.uint8).reshape(-1)
            items = [(f"SI_r{r}", blob, 0) for r in range(TPn)]
        else:
            for r in range(TPn):
                items += [(f"L0_r{r}_0", x, 0), (f"C_r{r}_2", cs, 0), (f"C_r{r}_21", mk, 0)]
                if c.dapp:
                    items += [(f"C_r{r}_22", append_offsets(self.npast, B, S), 0)]
        d.wmany(items)
        return time.time() - t0

    def step(self, toks):
        """feed toks (one per row) at positions npast; returns (Y [B,H] f32, device us, timing dict)."""
        d, c, B, S, L = self.d, self.c, self.B, self.S, self.L
        tm = {}
        tm["in"] = self.write_inputs(toks)
        tm["dev"] = d.run("d0", "d1") / 1e6
        t0 = time.time()
        Y = d.rmany([(f"Y{L - 1}_0", 0, 4 * B * rp.H)])[0].view(np.float32).reshape(B, rp.H).copy()
        tm["rd"] = time.time() - t0
        return Y, tm

    def append(self):
        """move the token just computed (graph wrote it at slot S-1) to slot npast of each row; npast += 1."""
        d, B, S, L = self.d, self.B, self.S, self.L
        if self.c.dapp:
            for b in range(B):
                self.npast[b] += 1
            return {"append_read": 0.0, "append": 0.0}
        t0 = time.time()
        nb = S // CHL
        sb = nb - 1
        KB = 128 * NKV * CHL
        ntl = CHL // 128
        src_t = CHL - 1
        src_p, src_k = src_t % 128, src_t // 128
        reads = []                 # (view, off, n)
        meta = []
        for l in range(L):
            for r in range(TPn):
                for b in range(B):
                    n_ = self.npast[b]
                    db, tt = n_ // CHL, n_ % CHL
                    reads.append((f"L{l}_r{r}_3", (b * nb + sb) * KB, KB))
                    meta.append(("ks", l, r, b))
                    if db != sb:
                        reads.append((f"L{l}_r{r}_3", (b * nb + db) * KB, KB))
                        meta.append(("kd", l, r, b))
                    reads.append((f"L{l}_r{r}_4", ((b * nb + sb) * 128 + src_p) * ntl * 512 + src_k * 512, 512))
                    meta.append(("vs", l, r, b))
                    reads.append((f"L{l}_r{r}_20", (((b * nb + sb) * 128 + src_p) * ntl + src_k) * 16, 16))
                    meta.append(("svs", l, r, b))
                reads.append((f"L{l}_r{r}_12", 0, B * NKV * S * 4))
                meta.append(("sk", l, r, -1))
        got = []
        for q in range(0, len(reads), 256):
            got += d.rmany(reads[q:q + 256])
        t_read = time.time() - t0
        by = {}
        for m, g in zip(meta, got):
            by[m] = g
        writes = []
        for l in range(L):
            for r in range(TPn):
                sk = by[("sk", l, r, -1)].view(np.float32).reshape(B * NKV, S).copy()
                for b in range(B):
                    n_ = self.npast[b]
                    db, tt = n_ // CHL, n_ % CHL
                    p_, k_ = tt % 128, tt // 128
                    ks = by[("ks", l, r, b)].reshape(128, NKV, CHL)
                    if db == sb:
                        kd = ks.copy()
                        col = ks[:, :, src_t].copy()
                    else:
                        kd = by[("kd", l, r, b)].reshape(128, NKV, CHL).copy()
                        col = ks[:, :, src_t]
                    kd[:, :, tt] = col
                    writes.append((f"L{l}_r{r}_3", kd, (b * nb + db) * KB))
                    writes.append((f"L{l}_r{r}_4", by[("vs", l, r, b)], ((b * nb + db) * 128 + p_) * ntl * 512 + k_ * 512))
                    writes.append((f"L{l}_r{r}_20", by[("svs", l, r, b)], (((b * nb + db) * 128 + p_) * ntl + k_) * 16))
                    for j in range(NKV):
                        sk[b * NKV + j, n_] = sk[b * NKV + j, S - 1]
                writes.append((f"L{l}_r{r}_12", sk, 0))
        # the slot S-1 copy of the K block must not be overwritten before it is read: all reads are done above
        for q in range(0, len(writes), 256):
            d.wmany(writes[q:q + 256])
        for b in range(B):
            self.npast[b] += 1
        return {"append_read": t_read, "append": time.time() - t0}


def generate_dev(rows: Rows, hd, ngen, y0, force=None, verify=None, ylog=None, ylayers=None, ylay0=None):
    """No host head: layers + head graph per step (`run d0 h1`), the host only embeds the returned token ids.
    y0 [B, H]: last-prompt-token hidden states (first token through the device head too). verify: the host f32
    Head -> per step the host argmax / top-2 gap of the same hidden state (read back, not on the timed path).
    ylog: list; if given, the hidden state that produced each returned token (y0, then the read-back Y of every step) is
    appended ([B, H] f32 each, ngen entries) - for the accuracy evaluation (tools/loop_eval.py), off the timed path.
    ylayers: list of layer indices; if given, the output of those layers (Y{l}, [B, H] f32) is read back after every step into ylayers[l] (a
    list per layer); ylay0 {l: [B, H]} = the same for the first token (taken from the prefill by the caller).
    Returns tokens [B][ngen], per-step timing dicts, flip records."""
    d, B, L = rows.d, rows.B, rows.L
    for r in range(TPn):
        d.w(f"Y{L - 1}_{r}", np.asarray(y0, np.float32))
    d.run("d1", "h1")
    tok, _ = hd.read_tokens()
    toks = [[] for _ in range(B)]
    steps, flips = [], []
    if ylog is not None:
        ylog.append(np.asarray(y0, np.float32).copy())
    if ylayers is not None:
        for l_, v_ in ylayers.items():
            v_.append(np.asarray(ylay0[l_], np.float32).copy())
    if verify is not None:
        ref = verify.logits(y0)
        flips.append([(int(np.argmax(ref[b])), int(tok[b]), float(np.sort(ref[b])[-1] - np.sort(ref[b])[-2])) for b in range(B)])
    for j in range(ngen):
        for b in range(B):
            toks[b].append(int(tok[b]))
        if j == ngen - 1:
            break
        feed = [force[b][j] for b in range(B)] if force else [int(t) for t in tok]
        t_all = time.time()
        tm = {"in": rows.write_inputs(feed)}
        tm["dev"] = d.run("d0", "h1") / 1e6
        t0 = time.time()
        tok, _ = hd.read_tokens()
        tm["rd"] = time.time() - t0
        tm["step"] = time.time() - t_all
        for b in range(B):
            rows.npast[b] += 1
        if ylog is not None:
            ylog.append(d.rmany([(f"Y{L - 1}_0", 0, 4 * B * rp.H)])[0].view(np.float32).reshape(B, rp.H).copy())
        if ylayers is not None:
            for l_, v_ in ylayers.items():
                v_.append(d.rmany([(f"Y{l_}_0", 0, 4 * B * rp.H)])[0].view(np.float32).reshape(B, rp.H).copy())
        if verify is not None:
            Y = d.rmany([(f"Y{L - 1}_0", 0, 4 * B * rp.H)])[0].view(np.float32).reshape(B, rp.H).copy()
            ref = verify.logits(Y)
            flips.append([(int(np.argmax(ref[b])), int(tok[b]), float(np.sort(ref[b])[-1] - np.sort(ref[b])[-2])) for b in range(B)])
        steps.append(tm)
    return toks, steps, flips


def read_slots(rows: Rows, layers, pos):
    """cache entries of slot pos[b] of every row (K column, V row, SK, SV) at the given layers, both ranks ->
    {(l, r): [K [B,128,NKV], V [B,NKV*128], SK [B,NKV], SV [B,NKV]]} (uint8 / f32 arrays)."""
    d, B, S = rows.d, rows.B, rows.S
    nb, ntl = S // CHL, CHL // 128
    KB = 128 * NKV * CHL
    out = {}
    for l in layers:
        for r in range(TPn):
            reads = []
            for b in range(B):
                n_ = pos[b]
                blk, tt = n_ // CHL, n_ % CHL
                pp, kt = tt % 128, tt // 128
                reads.append((f"L{l}_r{r}_3", (b * nb + blk) * KB, KB))
                reads.append((f"L{l}_r{r}_4", ((b * nb + blk) * 128 + pp) * ntl * 512 + kt * 512, 512))
                reads.append((f"L{l}_r{r}_20", (((b * nb + blk) * 128 + pp) * ntl + kt) * 16, 16))
            reads.append((f"L{l}_r{r}_12", 0, B * NKV * S * 4))
            got = d.rmany(reads)
            sk = got[-1].view(np.float32).reshape(B, NKV, S)
            K, V, SKs, SVs = [], [], [], []
            for b in range(B):
                tt = pos[b] % CHL
                K.append(got[3 * b].reshape(128, NKV, CHL)[:, :, tt].copy())
                V.append(got[3 * b + 1].copy())
                SVs.append(got[3 * b + 2].view(np.float32).copy())
                SKs.append(sk[b, :, pos[b]].copy())
            out[(l, r)] = [np.stack(K), np.stack(V), np.stack(SKs), np.stack(SVs)]
    return out


def generate(rows: Rows, first_logits, ngen, force=None, probe=None):
    """rows.npast set, caches loaded. first_logits [B, V] predict token 0. force: per row token list (teacher forcing).
    Returns tokens [B][ngen], logits [B, ngen, V] (logits[:, j] predicts token j), timings per step."""
    head, B = rows.head, rows.B
    V = head.V
    logits = np.zeros((B, ngen, V), np.float32)
    toks = [[] for _ in range(B)]
    logits[:, 0] = first_logits
    steps = []
    for j in range(ngen):
        nxt = [int(np.argmax(logits[b, j])) for b in range(B)]
        feed = [force[b][j] if force else nxt[b] for b in range(B)]
        for b in range(B):
            toks[b].append(nxt[b])
        if j == ngen - 1:
            break
        pos0 = list(rows.npast)
        Y, tm = rows.step(feed)
        t0 = time.time()
        logits[:, j + 1] = head.logits(Y)
        tm["head"] = time.time() - t0
        tm.update(rows.append())
        steps.append(tm)
        if probe is not None and j == 0:
            sl = read_slots(rows, [0, 1, 20, 39], pos0)
            np.savez(probe, **{f"l{l}_r{r}_{i}": a for (l, r), arrs in sl.items() for i, a in enumerate(arrs)})
    return toks, logits, steps


def run_decode(job):
    S, L, B = job["S"], job["L"], job["B"]
    dhead = job.get("dhead", False)
    c = dec_cfg(B, S, job.get("dapp", False) or dhead)
    head = Head(lm=(not dhead) or job.get("verify", False) or any(j_.get("mode") == "host" for j_ in job["jobs"]))
    d = Daemon(Path(job["plan"]), OUT / "daemon_dec.log")
    log("daemon ready (NEFFs loaded)")
    t0 = time.time()
    stream_dec_weights(d, c, L, B)
    log(f"weights streamed {time.time() - t0:.1f} s")
    rows = Rows(d, c, L, B, S, head)
    si_f = Path(job["plan"]).parent / "si.json"
    if si_f.exists():
        rows.si = {(k if k == "bytes" else int(k)): v for k, v in json.loads(si_f.read_text()).items()}
    pf = Path(job["pfdir"])
    def host_job(jb):
        names = jb["rows"]
        meta = [json.loads((pf / nm / "meta.json").read_text()) for nm in names]
        tcache = rows.load_caches([pf / nm for nm in names], [m["n"] for m in meta])
        yl = np.stack([np.fromfile(pf / nm / "y_last", np.float32) for nm in names])
        first = head.logits(yl)
        force = [json.loads((Path(job["tokdir"]) / f"{jb['force'][b]}.json").read_text())[:job["ngen"]] for b in range(B)] \
            if jb.get("force") else None
        t0 = time.time()
        toks, logits, steps = generate(rows, first, job["ngen"], force,
                                       probe=str(OUT / f"slot_{jb['name']}.npz") if job.get("probe") else None)
        wall = time.time() - t0
        od = OUT / jb["name"]
        od.mkdir(parents=True, exist_ok=True)
        for b in range(B):
            np.save(od / f"logits{b}.npy", logits[b])
        keys = ("in", "dev", "rd", "head", "append")
        agg = {k: float(np.mean([s[k] for s in steps])) for k in keys}
        (od / "result.json").write_text(json.dumps({"rows": names, "tokens": toks, "force": jb.get("force"), "steps": steps,
                                                    "mean": agg, "wall": wall, "cache_load_s": tcache}))
        log(f"job {jb['name']}: {wall:.1f} s wall, mean step " + " ".join(f"{k} {v * 1e3:.1f} ms" for k, v in agg.items()))
    if dhead:
        import loop_head as lh
        hd = lh.make_head(d, B, job["plan"], L)
        log("head weights to device %.1f s" % hd.load())
        for jb in job["jobs"]:
            if jb.get("mode") == "host":
                host_job(jb)
                continue
            names = jb["rows"]
            meta = [json.loads((pf / nm / "meta.json").read_text()) for nm in names]
            tcache = rows.load_caches([pf / nm for nm in names], [m["n"] for m in meta])
            y0 = np.stack([np.fromfile(pf / nm / "y_last", np.float32) for nm in names])
            force = [json.loads((Path(job["tokdir"]) / f"{jb['force'][b]}.json").read_text())[:job["ngen"]] for b in range(B)] \
                if jb.get("force") else None
            t0 = time.time()
            toks, steps, flips = generate_dev(rows, hd, job["ngen"], y0, force, verify=head if job.get("verify") else None)
            wall = time.time() - t0
            od = OUT / jb["name"]
            od.mkdir(parents=True, exist_ok=True)
            keys = ("in", "dev", "rd", "step")
            agg = {k: float(np.mean([s_[k] for s_ in steps[1:]])) for k in keys}        # drop the first step (warm-up)
            (od / "result.json").write_text(json.dumps({"rows": names, "tokens": toks, "force": jb.get("force"), "steps": steps,
                                                        "mean": agg, "wall": wall, "cache_load_s": tcache, "flips": flips}))
            nfl = sum(1 for st in flips for (a, b_, g) in st if a != b_)
            log(f"job {jb['name']}: {wall:.1f} s wall, mean step " + " ".join(f"{k} {v * 1e3:.2f} ms" for k, v in agg.items())
                + (f"; device vs host f32 head argmax: {nfl} flips of {sum(len(st) for st in flips)}" if flips else ""))
        d.close()
        return
    if not dhead:
        for jb in job["jobs"]:
            host_job(jb)
    d.close()


def run_selftest(job):
    """decode graph with pmask vs the f64 reference (batchref p0.. prompts: 127 real keys, token position 127)."""
    S, L, B = job["S"], job["L"], job["B"]
    c = dec_cfg(B, S)
    cache = Path("/home/ubuntu/work/batchref")
    head = Head()
    d = Daemon(Path(job["plan"]), OUT / "daemon_st.log")
    P = [b % job["NP"] for b in range(B)]
    kcache = {}

    def cache_of(l, hk):
        Ks = [np.load(cache / f"p{p}" / f"K{l}.npy")[hk] for p in P]
        Vs = [np.load(cache / f"p{p}" / f"V{l}.npy")[hk] for p in P]
        return Ks, Vs
    stream_dec_weights(d, c, L, B, cache_of)
    rows = Rows(d, c, L, B, S, head)
    rows.npast = [127] * B
    x0 = np.stack([np.load(cache / f"p{p}" / "x0.npy") for p in P])
    # one step with explicit x0 (the reference's embedding of the last token): bypass head.embed
    import qkv_rope_synth as qr
    cs = qr.pack_tables([127] * B, c.theta, B, c.RT).astype(np.float32)
    mk = np.full((B, S), BIG, np.float32)
    mk[:, :127] = 0.0
    mk[:, S - 1] = 0.0
    items = []
    for r in range(TPn):
        items += [(f"L0_r{r}_0", x0, 0), (f"C_r{r}_2", cs, 0), (f"C_r{r}_21", mk, 0)]
    d.wmany(items)
    for it in range(job.get("iters", 1)):
        us = d.run("d0", "d1")
    Y = d.rmany([(f"Y{L - 1}_0", 0, 4 * B * rp.H), (f"Y{L - 1}_1", 0, 4 * B * rp.H)])
    Y = [y.view(np.float32).reshape(B, rp.H) for y in Y]
    log(f"selftest run {us / 1e3:.2f} ms; ranks bit-identical {np.array_equal(Y[0], Y[1])}")
    res = {}
    for b in range(B):
        yr = np.load(cache / f"p{P[b]}" / f"y{L - 1}.npy")
        y = Y[0][b]
        e = float(np.linalg.norm(y - yr) / np.linalg.norm(yr))
        lg, lr = head.logits(y[None])[0], head.logits(yr[None].astype(np.float32))[0]
        top, tr = np.argsort(-lg)[:10], np.argsort(-lr)[:10]
        res[b] = dict(y_rel_l2=e, logits_rel_l2=float(np.linalg.norm(lg - lr) / np.linalg.norm(lr)), top1_eq=bool(top[0] == tr[0]),
                      top10=len(set(top) & set(tr)), finite=bool(np.isfinite(y).all()))
        log(f"row {b} prompt {P[b]}: {res[b]}")
    # sanity: a second run on the same inputs is bitwise equal (cache slot S-1 is rewritten by the graph)
    d.run("d0", "d1")
    Y2 = d.rmany([(f"Y{L - 1}_0", 0, 4 * B * rp.H)])[0].view(np.float32).reshape(B, rp.H)
    res["rerun_bitwise_equal"] = bool(np.array_equal(Y2, Y[0]))
    log("rerun bitwise equal:", res["rerun_bitwise_equal"])
    (OUT / "selftest.json").write_text(json.dumps(res))
    d.close()


# ------------------------------------------------------------------------------------------------ prefill side
def run_prefill(job):
    import prefill_kv8 as k8m
    import prefill_prep as pp
    import prefill_stream as ps
    S, L, NB = job["S"], job["L"], job["NB"]
    head = Head()
    d = Daemon(Path(job["plan"]), OUT / "daemon_pf.log")
    log("prefill daemon ready")
    c0 = ps.Cfg(H=rp.H, NQ=rp.NQ // TPn, NKV=rp.NKV // TPn, I=rp.I // TPn, T0=0, eps=rp.EPS, theta=rp.THETA)
    c = pp.cfg(0)
    t0 = time.time()
    for l in range(L):
        w = rp.load_prepared(l)
        g1, g2 = w[(0, 100)].view(np.float32).copy(), w[(0, 101)].view(np.float32).copy()
        for r in range(TPn):
            W = pp.rank_w(w, r)
            A = ps.assemble_attn(c0, np.zeros((128, rp.H), np.float32), W, g1)
            A[6] = k8m.causal_mask_q()
            A += [k8m.sel8_const(c.NKV)] + list(pp.kv8_arrays(None, None, S, 0, 1))
            Mi = ps.assemble_mlp(c, np.zeros((128, rp.H), np.float32), W, g2)
            items = [(f"A{l}_r{r}_{i}", a_, 0) for i, a_ in enumerate(A) if i not in (0, 2) and i < 11]
            items += [(f"M{l}_r{r}_{i}", a_, 0) for i, a_ in enumerate(Mi) if i not in (0, 4)]
            d.wmany(items)
        log(f"prefill weights layer {l}: {time.time() - t0:.1f} s")
    for b in range(NB):
        cs = ps.rope_cs(pp.cfg(128 * b))
        d.wmany([(f"CS{b}_r{r}", cs, 0) for r in range(TPn)])
    Ky = (("KC", 11), ("VC", 12), ("SK", 13), ("SV", 14))
    for pr in job["prompts"]:
        toks = json.loads((Path(job["tokdir"]) / f"{pr}.json").read_text())
        n = len(toks)
        nb = -(-n // 128)
        assert nb <= NB and n + job["ngen"] + 1 < S, (pr, n, nb)
        padded = np.zeros(nb * 128, np.int64)
        padded[:n] = toks
        padded[n:] = toks[-1]
        emb = head.embed(padded)
        for l in range(L):
            for r in range(TPn):
                for _, i in Ky:
                    d.z(f"A{l}_r{r}_{i}")
        t0 = time.time()
        d.wmany([(f"X{b}_r{r}", emb[128 * b:128 * b + 128], 0) for b in range(nb) for r in range(TPn)])
        t_in = time.time() - t0
        us = d.run("pb0", f"pb{nb}")
        t0 = time.time()
        ylast = d.rmany([(f"YG{L // job['K'] - 1}_r0", 0, 4 * 128 * rp.H)])[0].view(np.float32).reshape(128, rp.H)
        y = ylast[(n - 1) % 128].copy()
        od = Path(job.get("pfdir", OUT / "pf")) / pr
        od.mkdir(parents=True, exist_ok=True)
        y.tofile(od / "y_last")
        ylast.tofile(od / "y_block")
        rd = []
        for l in range(L if job.get("save_cache", True) else 0):
            for r in range(TPn):
                rd += [(f"A{l}_r{r}_{i}", 0, sz) for (_, i), sz in zip(Ky, (4 * 128 * S, 512 * S, 4 * 4 * S, 16 * S))]
        got = []
        for q in range(0, len(rd), 128):
            got += d.rmany(rd[q:q + 128])
        k = 0
        for l in range(L if job.get("save_cache", True) else 0):
            for r in range(TPn):
                for nm, _ in Ky:
                    got[k].tofile(od / f"{nm}{l}_{r}")
                    k += 1
        t_rd = time.time() - t0
        (od / "meta.json").write_text(json.dumps({"n": n, "nb": nb, "run_s": us / 1e6, "in_s": t_in, "read_s": t_rd}))
        log(f"prefill {pr}: n={n} blocks={nb} device {us / 1e3:.0f} ms ({n / (us / 1e6):.0f} tok/s incl. pad to {nb * 128}), "
            f"host in {t_in:.2f} s, cache read {t_rd:.1f} s")
    d.close()


if __name__ == "__main__":
    cmd = sys.argv[1]
    job = json.loads(Path(sys.argv[2]).read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    {"selftest": run_selftest, "prefill": run_prefill, "decode": run_decode}[cmd](job)
