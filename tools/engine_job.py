#!/usr/bin/env python3
"""Box job of the engine integration (docs/neuron-engine-integration.md): build neuron_server on the box from this tree, start it
with the direct-NEFF backend on a serve plan, run the HTTP battery (neuron/tests/engine_http_bench.py), shut it down.

  engine_job.py WORK            builds the serve plans (B = 2 and B = 8, --logits), ships plans + sources, runs tools/engine_phase.sh
                                phases under the shared device lock (own neffchain dir via NEFFCHAIN_BOXDIR)
  engine_job.py WORK --phases p1,p2   which phases (default: all); phase = name in PHASES below
Results land in WORK/out_<id>/ (small files: bench json, server log tails, diag dir tarred).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("NEFFCHAIN_BOXDIR", "/home/ubuntu/work/nd_direct_eng2")
import loop_tp as lt  # noqa: E402
import neffchain_run as nr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PHASES = ("b2", "b8")      # + "ref": f32 reference check of the b8 greedy streams (CPU, tools/engine_ref.py), run after the others

JOB = r'''set -x
W=/home/ubuntu/work/eng
BD=$W/BUILD_e2
SRC=$W/src_e2
PY=/opt/aws_neuronx_venv_jax_0_9/bin/python
export PATH=$PATH:/usr/local/bin:/opt/aws/neuron/bin
LK="flock -w 7200 /home/ubuntu/work/DEVICE.lock"
df -h / /dev/shm | tail -2
H=$(sha256sum src.tgz | cut -c1-16)
if [ ! -x $BD/neuron_server ] || [ "$(cat $BD/src.hash 2>/dev/null)" != "$H" ]; then
  rm -rf $SRC && mkdir -p $SRC && tar xzf src.tgz -C $SRC
  ( cd $SRC && bash neuron/cpp/build.sh $BD srv ) > $LOOP_OUT/build.log 2>&1 || { tail -30 $LOOP_OUT/build.log; echo BUILD FAILED; exit 1; }
  echo $H > $BD/src.hash
fi
tail -2 $LOOP_OUT/build.log
export ENG_W=$W ENG_BD=$BD ENG_SRC=$SRC ENG_PY=$PY ENG_SHIP=$PWD ENG_NEFFCHAIN=%(NEFFCHAIN)s
for ph in %(PHASES)s; do
  if [ $ph = ref ]; then
    $PY $PWD/engine_ref.py $W/e2_b8/diag $LOOP_OUT/ref_b8 --n 6 2>&1 | grep -v "^ref layer" | tail -30
    $PY $PWD/engine_ref.py $W/e2_b2/diag $LOOP_OUT/ref_b2 --n 4 2>&1 | grep -v "^ref layer" | tail -20
    rm -rf $LOOP_OUT/ref_b8/ref $LOOP_OUT/ref_b2/ref
  else
    $LK bash $PWD/engine_phase.sh $ph 2>&1 | tail -80
  fi
done
ls -la $LOOP_OUT
du -sh $LOOP_OUT
'''


def main():
    a = sys.argv[1:]
    work = Path(a[0]).resolve()
    phases = list(PHASES)
    if "--phases" in a:
        phases = a[a.index("--phases") + 1].split(",")
    for B, nm in ((8, "w8"), (2, "w2")):
        if not (work / nm / "ship" / "serve" / "plan.txt").exists():
            lt.build(work / nm, B=B, serve=True, logits=True, st=True)
    ship = work / "w8" / "ship"
    if (ship / "serve2").exists():
        shutil.rmtree(ship / "serve2")
    shutil.copytree(work / "w2" / "ship" / "serve", ship / "serve2")
    shutil.copy(ROOT / "tools" / "engine_phase.sh", ship / "engine_phase.sh")
    shutil.copy(ROOT / "tools" / "engine_ref.py", ship / "engine_ref.py")
    src = work / "src.tgz"
    subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar.gz", "-o", str(src), "HEAD", "neuron", "runtime", "glm53", "third_party"], check=True)
    js = JOB % dict(PHASES=" ".join(phases), NEFFCHAIN=nr.BOXDIR + "/neffchain")
    lt.run(work / "w8", js, extra={"src.tgz": src}, timeout=7200)


if __name__ == "__main__":
    main()
