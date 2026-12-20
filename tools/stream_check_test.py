#!/usr/bin/env python3
"""Unit tests of tools/stream_check.py on tiny hand-made streams: every rule must fire on its bug pattern and stay
silent on the fixed version (CPU only, < 1 s).

usage: python3 tools/stream_check_test.py      (exit 0 = all rules behave)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nisa as n  # noqa: E402
import stream_check as sc  # noqa: E402

A, Bq, C = 0x8000, 0x9000, 0xA000          # SB regions
PS = n.PSUM
SB = n.sbuf
PSd = n.PART_STRIDE


def streams(pe=b"", act=b"", dve=b"", pool=b""):
    return {"PE0.bin": n.PROLOGUE + pe, "Activation0.bin": n.PROLOGUE + n.slot(35) + act, "DVE0.bin": n.PROLOGUE + dve,
            "Pool0.bin": n.PROLOGUE + pool, "SP0.bin": n.PROLOGUE}


def kinds(st):
    return sorted({k for k, _ in sc.check_streams(st)})


def din(sem, dst, wait=None, tbl=0):
    return n.dma(sem, n.hbm(tbl), (512, 1, 128, 1), SB(dst), (PSd, 1, 128, 1), 512, wait=wait)


def dve(src, dst, wait=None, k=128):
    return n.ts(src, dst, k, n.ALU_MUL, 1.0, n.ALU_BYPASS, 0.0, wait=wait, upd=n.SEM_DVE)


def act(src, dst, wait=None, k=128, **kw):
    return n.act(src, dst, k, n.F_COPY, wait=wait, upd=n.SEM_ACT, **kw)


def pe(lw, mov, dst, wait=None, k=128):
    return n.ldweights(lw + 4 * k - 4, k, 128, k, 1, wait=wait) + n.matmul(mov, k, 128, k, 1, 3, dst, k, upd=n.SEM_PE)


def pe_wait(sem, val):
    return n.slot(160, wait=(sem, val))


CASES = [
    # name, streams, expected kinds
    ("dve reads a DMA'd region without a wait", streams(pool=din(8, A), dve=dve(A, Bq)), ["race"]),
    ("... with the wait", streams(pool=din(8, A), dve=dve(A, Bq, wait=(8, 16))), []),
    ("DMA accounting: two DMAs in flight on one semaphore",
     streams(pool=din(8, A) + din(8, Bq), dve=dve(A, C, wait=(8, 16))), ["dma-accounting", "race"]),
    ("... second DMA behind the consumer", streams(pool=din(8, A) + din(8, Bq, wait=(n.SEM_DVE, 1)),
                                                    dve=dve(A, C, wait=(8, 16))), []),
    ("... both waited for (full count)", streams(pool=din(8, A) + din(8, Bq), dve=dve(A, C, wait=(8, 32))), []),
    ("DMA wait that is not a multiple of 16", streams(pool=din(8, A), dve=dve(A, C, wait=(8, 8))),
     ["dma-accounting", "race"]),
    ("PE reads what the DVE writes (DVE -> PE)",
     streams(pool=din(8, A), dve=dve(A, Bq, wait=(8, 16)), pe=pe(Bq, A, PS, wait=(8, 16))), ["race"]),
    ("... PE waits for the DVE", streams(pool=din(8, A), dve=dve(A, Bq, wait=(8, 16)),
                                         pe=pe(Bq, A, PS, wait=(n.SEM_DVE, 1))), []),
    ("ACT -> DVE: DVE reads the ACT copy without a wait",
     streams(pool=din(8, A), pe=pe(A, A, PS, wait=(8, 16)), act=act(PS, Bq, wait=(n.SEM_PE, 1)),
             dve=dve(Bq, C, wait=(n.SEM_PE, 1))), ["race"]),
    ("... DVE waits for the ACT", streams(pool=din(8, A), pe=pe(A, A, PS, wait=(8, 16)),
                                          act=act(PS, Bq, wait=(n.SEM_PE, 1)), dve=dve(Bq, C, wait=(n.SEM_ACT, 1))), []),
    ("PSUM bank: PE rewrites another part of a bank the ACT still reads (1004)",
     streams(pool=din(8, A), pe=pe(A, A, PS, wait=(8, 16)) + pe(A, A, PS + 1024),
             act=act(PS, Bq, wait=(n.SEM_PE, 1)) + act(PS + 1024, C, wait=(n.SEM_PE, 2))), ["psum-bank"]),
    ("... PE claims the bank (waits for the reader)",
     streams(pool=din(8, A), pe=pe(A, A, PS, wait=(8, 16)) + pe_wait(n.SEM_ACT, 1) + pe(A, A, PS + 1024),
             act=act(PS, Bq, wait=(n.SEM_PE, 1)) + act(PS + 1024, C, wait=(n.SEM_PE, 2))), []),
    ("... another bank needs no claim",
     streams(pool=din(8, A), pe=pe(A, A, PS, wait=(8, 16)) + pe(A, A, PS + n.BANK),
             act=act(PS, Bq, wait=(n.SEM_PE, 1)) + act(PS + n.BANK, C, wait=(n.SEM_PE, 2))), []),
    ("DVE read-after-write without SEM_DVE wait",
     streams(pool=din(8, A), dve=dve(A, Bq, wait=(8, 16)) + dve(Bq, C)), ["dve-raw"]),
    ("... with it", streams(pool=din(8, A), dve=dve(A, Bq, wait=(8, 16)) + dve(Bq, C, wait=(n.SEM_DVE, 1))), []),
    ("ACT adjacent read-after-write (scale_ptr right behind its producer)",
     streams(pool=din(8, A), act=act(A, Bq, wait=(8, 16), k=1) + act(A, C, scale_ptr=Bq)), ["act-raw"]),
    ("... one instruction in between", streams(pool=din(8, A), act=act(A, Bq, wait=(8, 16), k=1) + act(A, C + 512)
                                                 + act(A, C, scale_ptr=Bq)), []),
    ("deadlock: wait for a count never reached", streams(pool=din(8, A), dve=dve(A, Bq, wait=(8, 32))),
     ["deadlock", "race"]),
    ("deadlock: wait cycle", streams(pool=din(8, A, wait=(n.SEM_DVE, 1)), dve=dve(A, Bq, wait=(8, 16))), ["deadlock"]),
    ("write/write: DMA overwrites a region the DVE is still writing",
     streams(pool=din(8, A) + din(9, Bq, wait=(8, 16)), dve=dve(A, Bq, wait=(8, 16))), ["race"]),
    ("in-place HBM: load of bytes an append DMA writes, unordered",
     streams(pool=din(8, A) + n.dma(9, SB(A), (PSd, 1, 128, 1), n.hbm(3), (512, 1, 128, 1), 512, wait=(8, 16))
             + din(10, Bq, tbl=3), dve=dve(Bq, C, wait=(10, 16))), ["race"]),
    ("... load behind the append", streams(pool=din(8, A) + n.dma(9, SB(A), (PSd, 1, 128, 1), n.hbm(3), (512, 1, 128, 1),
                                                                  512, wait=(8, 16)) + din(10, Bq, wait=(9, 16), tbl=3),
                                           dve=dve(Bq, C, wait=(10, 16))), []),
    ("cap: DIRECT2D with 16,384 elements",
     streams(pool=n.dma(8, n.hbm(0), (4, 512, 128, 128), SB(A), (4, PSd, 128, 128), 4), dve=dve(A, Bq, wait=(8, 16))),
     ["caps"]),
    ("cap: 65,537 instructions in one stream", streams(pe=pe_wait(8, 0) * (sc.MAX_INSTR - 1)), ["caps"]),
    ("carrier words are not hazards (ext carrier + unordered self-copy on another engine)",
     streams(pool=din(8, A), dve=n.ts(n.IDENT, 0x4040, 1, n.ALU_BYPASS, 0.0, n.ALU_BYPASS, 0.0, wait=(8, 16), upd=n.SEM_DVE)
             + dve(A, Bq, wait=(n.SEM_DVE, 1)), act=act(0x4040, 0x4040, k=1)), []),
]


def main():
    bad = 0
    for name, st, want in CASES:
        got = kinds(st)
        ok = got == sorted(want)
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:75s} -> {got or 'clean'}" + ("" if ok else f"   (expected {want or 'clean'})"))
    try:
        sc.assert_caps({"PE0.bin": bytes(64 * (sc.MAX_INSTR + 5))}, "unit")
        print("FAIL assert_caps did not raise")
        bad += 1
    except sc.StreamCapError as e:
        print("ok   assert_caps:", str(e)[:110], "...")
    print("STREAM CHECK TEST", "FAIL" if bad else f"PASS ({len(CASES) + 1} cases)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
