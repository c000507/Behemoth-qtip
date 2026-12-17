#!/usr/bin/env python3
"""How many KV-cache bytes fit next to the Devstral TP=2 weights on one
NeuronCore (trn1, 16 GiB HBM per core): allocate the 40 per-layer weight
tensors (277,872,640 B each, the batch_stream fp8 weights per core), plus the
batch graph's small per-layer inputs, then 64 MiB KV blocks until
nrt_tensor_allocate fails. neffchain prints the failing plan line.

    python3 tools/kv_pool_probe.py WORKDIR [CORE]
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neffchain_run  # noqa: E402

WBYTES = 277_872_640
BLK = 64 << 20


def main(work: Path, core=0):
    plan = work / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    lines = [f"core {core}"]
    for l in range(40):
        lines.append(f"buf W{l} {WBYTES}")
        lines.append(f"buf S{l} {4 * 128 * 512}")         # scales / tables / ones (~260 KB per layer)
    first = len(lines) + 1
    lines += [f"buf KV{i} {BLK}" for i in range(256)]        # 16 GiB of blocks: fails well before
    lines += ["iters 1"]
    (plan / "plan.txt").write_text("\n".join(lines) + "\n")
    r = neffchain_run.run(plan, work / "out", timeout=300)
    txt = "".join((work / "out" / f).read_text() for f in ("stdout.txt", "stderr.txt") if (work / "out" / f).exists())
    m = re.search(r"line (\d+): buf", txt)
    if m:
        n = int(m.group(1)) - first
        print(f"KV blocks of 64 MiB allocated before failure: {n} = {n * BLK / 2**30:.2f} GiB "
              f"(weights {40 * WBYTES / 2**30:.2f} GiB)")
        print(f"fp8 KV at 42,240 B / token / core (40 layers): {n * BLK // 42240:,} tokens; "
              f"f32 KV at 163,840 B: {n * BLK // 163840:,} tokens")
    else:
        print(txt[-2000:], r)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0)
