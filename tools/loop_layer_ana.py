#!/usr/bin/env python3
"""Per-depth error of the device residual stream against the references (host side, numpy).

usage: loop_layer_ana.py ANA.json
  {"ref": dir (loop_ref16 output with --save-layers 5: <variant>/<name>__C__L{4,9,..,39}.npy [64, H]),
   "runs": {tag: {"y": ylayers.npy [B, 8, 64, H] of the device run, "rows": [names]}},
   "variants": [...], "out": json}
For each run, variant and depth (layer-group boundary 4, 9, ..., 39): rel-L2 |dev - ref| / |ref| of the raw residual stream, for row 0
(the last prompt token = pure prefill path), rows 1..63 (decode steps), mean over the prompts."""
import json
import sys
from pathlib import Path

import numpy as np


def main(a):
    ref = Path(a["ref"])
    res = {}
    for tag, run in a["runs"].items():
        Y = np.load(run["y"])                       # [B, G, 64, H]
        G = Y.shape[1]
        out = {}
        for v in a["variants"]:
            r0, rd = np.zeros(G), np.zeros(G)
            for b, nm in enumerate(run["rows"]):
                for g in range(G):
                    R = np.load(ref / v / f"{nm}__C__L{5 * g + 4}.npy")
                    d = np.linalg.norm(Y[b, g] - R, axis=1) / np.linalg.norm(R, axis=1)
                    r0[g] += d[0]
                    rd[g] += d[1:].mean()
            out[v] = dict(prefill_row=(r0 / len(run["rows"])).tolist(), decode_rows=(rd / len(run["rows"])).tolist())
        res[tag] = out
        print(tag)
        for v in a["variants"]:
            print("  vs", v.ljust(14), "prefill row", " ".join(f"{x:.4f}" for x in out[v]["prefill_row"]))
            print("  ".ljust(20), "decode rows", " ".join(f"{x:.4f}" for x in out[v]["decode_rows"]))
    json.dump(res, open(a["out"], "w"))


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()))
