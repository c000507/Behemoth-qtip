#!/usr/bin/env python3
"""Golden hashes of the engine instruction streams the hand-written builders emit (off-device regression guard).

Every serving builder is deterministic python: for a fixed config the five engine streams (PE / ACT / DVE / Pool / SP)
are fixed bytes. A change to any of them can alter device numerics or timing without any off-device signal (there is no
emulator), so the streams of ~20 representative configs are hashed (sha256) and committed in tools/stream_hashes.json.

  python3 tools/stream_hashes.py            compare against the committed file (exit 1 on any difference)
  python3 tools/stream_hashes.py --update   rewrite the file (do this in the same commit as an intended change,
                                            and re-validate on the device)

A matching hash proves "byte-identical streams" (what the docs call "bit-identical after refactor"); it does not prove
the streams are correct. Build env: the PF_* switches default as in the serving path (PF_DQ=1).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for k in [k for k in os.environ if k.startswith("PF_") or k in ("PREFILL_RING",)]:
    del os.environ[k]
import batch_stream as bt  # noqa: E402
import block_stream as bst  # noqa: E402
import block_synth as bs  # noqa: E402
import prefill_stream as ps  # noqa: E402

GOLDEN = HERE / "stream_hashes.json"


def dec(M, S, K, kv8=True, pmask=False, **kw):
    def f():
        c = bt.Cfg(M, kv8=kv8, CH=512, H=5120, NQ=16, NKV=4, S=S, I=16384, POS=S - 1 if kv8 else min(S - 1, 127), eps=1e-5,
                   theta=1e9)
        c.pmask = pmask
        for k, v in kw.items():
            setattr(c, k, v)
        return bt.build(c, layers=K)[0]
    return f


def head(M, **kw):
    def f():
        c = bt.Cfg(M, H=5120, NQ=16, NKV=4, S=128, I=16384, POS=127, eps=1e-5, theta=1e9)
        c.head = True
        for k, v in kw.items():
            setattr(c, k, v)
        return bt.build(c, layers=1)[0]
    return f


# the prefill kernel switches (prefill_stream.Cfg): FP8IN = the pre-2026-12-21 path (fp8 GEMM inputs, f32 all-reduce, DVE
# column scales, DVE rms) - kept byte-identical behind PF_G16=none PF_AR16=0 PF_CSA=0 PF_ARSPLIT=0 PF_RMSA=0
FP8IN = dict(gin16="", ar16=0, csa=0, arsplit=0, rmsa=0)


def pf(T0, K, S, mlp=True, **sw):
    def f():
        return ps.build_layers(ps.Cfg(T0=T0, kv8=True, S=S, **sw), K, mlp=mlp)[0]
    return f


def blk(fp8):
    def f():
        return bst.build(bst.Cfg(**bs.LARGE), fp8=fp8)[0]
    return f


CONFIGS = {
    "batch kv8 B2 S2048 K5": dec(2, 2048, 5),
    "batch kv8 B2 S2048 K1": dec(2, 2048, 1),
    "batch kv8 B2 S2048 K5 pmask": dec(2, 2048, 5, pmask=True),
    "batch kv8 B2 S512 K2 pmask": dec(2, 512, 2, pmask=True),
    "batch kv8 B2 S2048 K5 pmask dapp": dec(2, 2048, 5, pmask=True, dapp=True),
    "batch kv8 B8 S512 K2 pmask dapp": dec(8, 512, 2, pmask=True, dapp=True),
    "batch kv8 B2 S2048 K5 pmask dapp gin16": dec(2, 2048, 5, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}),
    "batch kv8 B8 S2048 K5 pmask dapp gin16": dec(8, 2048, 5, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}),
    # the serving default of tools/loop_tp.py since 2026-12-21: bf16 GEMM inputs + the streamed-attention schedule switches
    "batch kv8 B2 S2048 K5 pmask dapp gin16 kv": dec(2, 2048, 5, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, kvopt={"ord", "mp", "ra"}),
    "batch kv8 B8 S2048 K5 pmask dapp gin16 kv": dec(8, 2048, 5, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, kvopt={"ord", "mp", "ra"}),
    "batch kv8 B8 S512 K2 pmask dapp noguard": dec(8, 512, 2, pmask=True, dapp=True, dapp_guard=None),
    # row-group decode attention (Cfg.attn = "rowgroup", docs/neuron-loop.md section 20)
    "batch kv8 B2 S2048 K5 pmask dapp gin16 rowgroup": dec(2, 2048, 5, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
    "batch kv8 B8 S2048 K5 pmask dapp gin16 rowgroup": dec(8, 2048, 5, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
    "batch kv8 B12 S1024 K2 pmask dapp gin16 rowgroup": dec(12, 1024, 2, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
    # odd batch sizes (docs/neuron-loop.md 20.6): the PE transposes of odd M write even-stride PSUM tiles
    "batch kv8 B3 S512 K2 pmask dapp": dec(3, 512, 2, pmask=True, dapp=True),
    "batch kv8 B5 S2048 K5 pmask dapp gin16 kv": dec(5, 2048, 5, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, kvopt={"ord", "mp", "ra"}),
    "batch kv8 B5 S2048 K5 pmask dapp gin16 rowgroup": dec(5, 2048, 5, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
    "batch kv8 B7 S1024 K2 pmask dapp gin16 rowgroup": dec(7, 1024, 2, pmask=True, dapp=True, gin16={"q", "o", "h", "d"}, attn="rowgroup"),
    "head B3": head(3),
    "head B2": head(2),
    "head B8 lm16": head(8, gin16={"lm"}),
    "head B8 dbglog": head(8, dbglog=True),
    "head B8 cand lm16": head(8, hcand=True, gin16={"lm"}),        # the serving default (loop_tp LOOP_HEAD=cand)
    "head B8 cand": head(8, hcand=True),
    "head B2 cand lm16 dbglog": head(2, hcand=True, gin16={"lm"}, dbglog=True),
    "head B8 w16": head(8, hw16=True),
    "batch kv8 B4 S512 K2": dec(4, 512, 2),
    "batch kv8 B16 S2048 K1 alias b16": dec(16, 2048, 1, alias=True, b16={"gu", "rms", "o"}),
    "batch f32 B2 S128 K2": dec(2, 128, 2, kv8=False),
    "batch f32 B16 S128 K1": dec(16, 128, 1, kv8=False),
    "prefill kv8 T0=0 K5 S2048": pf(0, 5, 2048),
    "prefill kv8 T0=1920 K5 S2048": pf(1920, 5, 2048),
    "prefill kv8 T0=2048 K4 S2560": pf(2048, 4, 2560),
    "prefill kv8 T0=0 K5 S2048 fp8in": pf(0, 5, 2048, **FP8IN),
    "prefill kv8 T0=1920 K5 S2048 fp8in": pf(1920, 5, 2048, **FP8IN),
    "prefill kv8 T0=2048 K4 S2560 fp8in": pf(2048, 4, 2560, **FP8IN),
    "block_stream large f32": blk(False),
    "block_stream large fp8": blk(True),
}


def compute():
    out = {}
    for name, f in CONFIGS.items():
        st = f()
        out[name] = {k: hashlib.sha256(v).hexdigest()[:20] for k, v in sorted(st.items())}
    return out


if __name__ == "__main__":
    cur = compute()
    if "--update" in sys.argv:
        GOLDEN.write_text(json.dumps(cur, indent=1, sort_keys=True) + "\n")
        print(f"wrote {GOLDEN} ({len(cur)} configs)")
        sys.exit(0)
    gold = json.loads(GOLDEN.read_text())
    bad = []
    for name in sorted(set(gold) | set(cur)):
        if gold.get(name) != cur.get(name):
            diff = [k for k in set(gold.get(name, {})) | set(cur.get(name, {})) if gold.get(name, {}).get(k) != cur.get(name, {}).get(k)]
            bad.append(f"{name}: streams differ: {sorted(diff)}")
    for b in bad:
        print("DIFF", b)
    print("STREAM HASHES FAIL" if bad else f"STREAM HASHES OK ({len(cur)} configs)")
    sys.exit(1 if bad else 0)
