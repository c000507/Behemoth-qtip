#!/usr/bin/env python3
"""dump_oracle2.py: dump compiler-oracle streams for port_gate2.

Writes oracle_ref2.txt next to this script, one line per stream:
    <name> <engine> <hex>
engines: PE0 SP0 DVE0 Activation0 Pool0
names:
    ew_a / ew_b           elementwise templates (n=8192 / n=100, scale 3.3214889)
    act_<M>_<K>_<N>       activation streams, all shape buckets
    rms128 / rms256        rmsnorm (M=128/256, K=128, eps=1e-6)
    deq128 / deq128x256    dequant (M=128, K=128/256)
    deq64x192              dequant (M=64, K=192; M128-family structure)
    deq64x128 / deq64x256  dequant (M=64, K=128/256): PYTHON-SYNTH ground
                           truth (compiler lowers these into a distinct
                           identity/spill-reload bucket; we synthesize the
                           M128-family structure - device BIT-EXACT)
    sf128 / sf96x384       softmax (M=128 K=128 / M=96 K=384)
    rmsg<tag>              2-output rms; tag = 128 | <M>x<K> over the 8
                           frozen oracles (rmsg128, rmsg256x128, ...)
    sdpa_<h>_<M>_<S>_<d>   sdpa (attention) streams, all 29 frozen
                           oracle dirs with streams
"""
import json
from pathlib import Path

HERE = Path(__file__).parent          # tools/neuron_asm
TOOLS = HERE.parent                    # tools
OUT = HERE / "oracle_ref2.txt"
ENGINES = ("PE0", "SP0", "DVE0", "Activation0", "Pool0")


def emit(lines, name, sgdir):
    for eng in ENGINES:
        p = Path(sgdir) / f"{eng}.bin"
        if p.exists():
            lines.append(f"{name} {eng} {p.read_bytes().hex()}")


def main():
    lines = []
    emit(lines, "ew_a", TOOLS / "ew_templates/A/sg00")
    emit(lines, "ew_b", TOOLS / "ew_templates/B/sg00")
    t = json.load(open(TOOLS / "shape_templates.json"))
    for key, v in t.items():
        M, K, N = (int(x) for x in key.split("_"))
        lines.append(f"act_{M}_{K}_{N} Activation0 {v['act_hex']}")
    emit(lines, "rms128", TOOLS / "rms_oracles/rms128")
    emit(lines, "rms256", TOOLS / "oracle_sg00/rms256")
    emit(lines, "deq128", TOOLS / "oracle_sg00/dequant128")
    emit(lines, "deq128x256", TOOLS / "oracle_sg00/dq128x256")
    emit(lines, "deq64x192", TOOLS / "oracle_sg00/deq64x192")
    import sys
    sys.path.insert(0, str(TOOLS))
    import deq_synth
    for K in (128, 256):
        streams = deq_synth.synth_streams(64, K)
        for eng in ENGINES:
            lines.append(f"deq64x{K} {eng} {streams[eng + '.bin'].hex()}")
    emit(lines, "sf128", TOOLS / "oracle_sg00/softmax128")
    emit(lines, "sf96x384", TOOLS / "oracle_sg00/softmax96x384")
    for tag in ("128", "256x128", "384x128", "512x128",
                "128x256", "128x384", "128x512", "256x256"):
        emit(lines, f"rmsg{tag}", TOOLS / f"oracle_sg00/rmsg{tag}")
    for d in sorted((TOOLS / "oracle_sg00").glob("sdpa_*")):
        if (d / "PE0.bin").exists():
            emit(lines, d.name, d)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(lines)} streams)")


if __name__ == "__main__":
    main()