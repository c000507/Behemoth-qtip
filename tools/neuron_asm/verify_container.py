#!/usr/bin/env python3
"""verify_container.py: C++ container emitter vs Python emitter.

For each case:
  1. rebuild emit_neff if any source is newer than the binary
  2. C++ emit  -> <case>/cpp.neff   (tools/neuron_asm/emit_neff)
  3. Python emit -> <case>/py.neff  (lift_hip.emit_*)
  4. unpack both with ../neff_unpack.py
  5. compare: header name field, member set, per-member bytes
     (.json = semantic deep-equal, everything else byte-exact)

The .neff files themselves are NOT byte-identical by design (C++ packs
stored-block gzip, Python uses zlib deflate); acceptance = unpacked members
semantically equal + streams byte-exact.

usage: python3 verify_container.py [--keep]
exit 0 = all PASS.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
TOOLS = HERE.parent
import os
WORK = Path(os.environ.get("VERIFY_WORK", "/tmp/opencode/verify"))
BIN = HERE / "emit_neff"
SOURCES = sorted(HERE.glob("*.hpp")) + [HERE / "emit_neff.cpp"]

# family -> (cli args, python emit kwargs, name)
CASES = [
    ("elementwise", ["256", "1.0"], dict(n=256, scale=1.0), "elementwise"),
    ("elementwise", ["100", "2.5"], dict(n=100, scale=2.5), "elementwise"),
    ("matmul", ["128", "128", "128"], dict(M=128, K=128, N=128), "matmul"),
    ("matmul", ["64", "384", "128"], dict(M=64, K=384, N=128), "matmul"),
    ("rms", ["128", "128", "1e-6"], dict(M=128, K=128, eps=1e-6), "rmsnorm"),
    ("rms", ["256", "128", "1e-3"], dict(M=256, K=128, eps=1e-3), "rmsnorm"),
    ("rmsg", ["128", "128", "1e-6"], dict(M=128, K=128, eps=1e-6), "rmsg"),
    ("rmsg", ["256", "256", "1e-6"], dict(M=256, K=256, eps=1e-6), "rmsg"),
    ("dequant", ["128", "128"], dict(M=128, K=128), "dequant"),
    ("dequant", ["128", "256"], dict(M=128, K=256), "dequant"),
    ("softmax", ["128", "128"], dict(M=128, K=128), "softmax"),
    ("softmax", ["96", "384"], dict(M=96, K=384), "softmax"),
    ("sdpa", ["1", "128", "128", "64"], dict(h=1, M=128, S=128, d=64), "sdpa"),
    ("sdpa", ["2", "128", "128", "64"], dict(h=2, M=128, S=128, d=64), "sdpa"),
    ("sdpa", ["1", "250", "200", "64"], dict(h=1, M=250, S=200, d=64), "sdpa"),
    ("add", ["1024"], dict(n=1024), "resadd"),
    ("add", ["8192"], dict(n=8192), "resadd"),
    ("silu", ["1024"], dict(n=1024), "silu"),
    ("silu", ["8192"], dict(n=8192), "silu"),
    ("gather", ["256", "128", "64"], dict(N=256, K=128, M=64), "gather"),
]


def rebuild():
    newest_src = max(s.stat().st_mtime for s in SOURCES)
    if not BIN.exists() or BIN.stat().st_mtime < newest_src:
        subprocess.run(["g++", "-std=c++20", "-I.", "emit_neff.cpp", "-o", "emit_neff"],
                       cwd=HERE, check=True)
        print("rebuilt emit_neff")


def unpack(neff: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    subprocess.run([sys.executable, str(TOOLS / "neff_unpack.py"),
                    str(neff), str(dst)], check=True, capture_output=True)


def members(root: Path):
    return {p.relative_to(root).as_posix(): p
            for p in root.rglob("*") if p.is_file()}


def json_order_equal(a, b) -> bool:
    """Recursive key-ORDER equality (def.json is order-sensitive on device:
    a reordered var = nrt load-fail-2 even with identical content)."""
    if isinstance(a, dict):
        if not isinstance(b, dict) or list(a.keys()) != list(b.keys()):
            return False
        return all(json_order_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            return False
        return all(json_order_equal(x, y) for x, y in zip(a, b))
    return a == b


def compare_member(rel: str, a: Path, b: Path):
    if rel.endswith(".json"):
        ja = json.loads(a.read_text())
        jb = json.loads(b.read_text())
        if ja != jb:
            return False, "json mismatch"
        if not json_order_equal(ja, jb):
            return False, "json key ORDER differs"
        return True, ""
    ba, bb = a.read_bytes(), b.read_bytes()
    return ba == bb, f"bytes differ ({len(ba)} vs {len(bb)})"


def header_name(neff: Path) -> bytes:
    return neff.read_bytes()[0xDC:0xDC + 64].rstrip(b"\0")


def run_case(family: str, args, pykw, name: str) -> bool:
    case = WORK / (family + "_" + "_".join(args))
    case.mkdir(parents=True, exist_ok=True)
    cpp_neff = case / "cpp.neff"
    py_neff = case / "py.neff"

    subprocess.run([str(BIN), family, *args, "--out", str(cpp_neff),
                    "--tables", str(TOOLS / "ref_tables"), "--name", name],
                   check=True, capture_output=True)
    sys.path.insert(0, str(TOOLS))
    import lift_hip
    if family == "elementwise":
        lift_hip.emit_elementwise(case / "pydir", name=name, **pykw)
    elif family == "matmul":
        lift_hip.emit_matmul_synth(case / "pydir", name=name, **pykw)
    elif family == "rms":
        lift_hip.emit_rmsnorm(case / "pydir", name=name, **pykw)
    elif family == "rmsg":
        lift_hip.emit_rms_g(case / "pydir", name=name, **pykw)
    elif family == "softmax":
        lift_hip.emit_softmax(case / "pydir", name=name, **pykw)
    elif family == "sdpa":
        lift_hip.emit_sdpa(case / "pydir", name=name, **pykw)
    elif family == "add":
        lift_hip.emit_residual_add(case / "pydir", name=name, **pykw)
    elif family == "silu":
        lift_hip.emit_silu(case / "pydir", name=name, **pykw)
    elif family == "gather":
        lift_hip.emit_gather(case / "pydir", name=name, **pykw)
    else:
        lift_hip.emit_dequant(case / "pydir", name=name, **pykw)
    shutil.copy(case / "pydir" / f"{name}.neff", py_neff)

    unpack(cpp_neff, case / "cpp_x")
    unpack(py_neff, case / "py_x")

    fails = []
    hn_a, hn_b = header_name(cpp_neff), header_name(py_neff)
    if hn_a != hn_b:
        fails.append(f"header name {hn_a!r} != {hn_b!r}")
    ma, mb = members(case / "cpp_x"), members(case / "py_x")
    if set(ma) != set(mb):
        fails.append(f"member set differs: only-cpp={sorted(set(ma)-set(mb))} "
                     f"only-py={sorted(set(mb)-set(ma))}")
    for rel in sorted(set(ma) & set(mb)):
        ok, why = compare_member(rel, ma[rel], mb[rel])
        if not ok:
            fails.append(f"{rel}: {why}")
    if fails:
        print(f"FAIL {case.name}")
        for f in fails:
            print(f"  {f}")
        return False
    print(f"PASS {case.name} ({len(ma)} members)")
    return True


def main():
    rebuild()
    WORK.mkdir(parents=True, exist_ok=True)
    ok = all(run_case(*c) for c in CASES)
    if "--keep" not in sys.argv:
        shutil.rmtree(WORK, ignore_errors=True)
    print("ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())