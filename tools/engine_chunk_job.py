#!/usr/bin/env python3
"""Box job of the chunked-prefill benchmark (docs/neuron-engine-integration.md section 3.4): reuses the serve plans built for the engine
battery (WORK/w8/ship/serve, WORK/w2/ship/serve: the NEFFs are unchanged by chunking), ships the CURRENT worker modules plus the OLD
(neff-engine2) direct_session / direct_worker under old/, builds both servers on the box, runs tools/chunk_bench.py (device level) and
tools/engine_chunk_phase.sh variants under the shared device lock.

  engine_chunk_job.py WORK --plans-from DIR --old-rev 2d96747 [--variants old,c256,c512,c128,c1024] [--bench]
WORK/ship is built here; --plans-from has w8/ship/serve (+ w2/ship/serve for --b2).
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("NEFFCHAIN_BOXDIR", "/home/ubuntu/work/nd_direct_eng3")
import loop_tp as lt  # noqa: E402
import neffchain_run as nr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

JOB = r'''set -x
W=/home/ubuntu/work/eng
BDO=$W/BUILD_ch_old; BDN=$W/BUILD_ch_new
SRCO=$W/src_ch_old; SRCN=$W/src_ch_new
PY=/opt/aws_neuronx_venv_jax_0_9/bin/python
export PATH=$PATH:/usr/local/bin:/opt/aws/neuron/bin
LK="flock -w 7200 /home/ubuntu/work/DEVICE.lock"
df -h / /dev/shm | tail -2
for X in old new; do
  if [ $X = old ]; then SR=$SRCO; BD=$BDO; TG=src_old.tgz; else SR=$SRCN; BD=$BDN; TG=src_new.tgz; fi
  H=$(sha256sum $TG | cut -c1-16)
  if [ ! -x $BD/neuron_server ] || [ "$(cat $BD/src.hash 2>/dev/null)" != "$H" ]; then
    rm -rf $SR && mkdir -p $SR && tar xzf $TG -C $SR
    ( cd $SR && bash neuron/cpp/build.sh $BD srv ) > $LOOP_OUT/build_$X.log 2>&1 || { tail -30 $LOOP_OUT/build_$X.log; echo BUILD FAILED; exit 1; }
    echo $H > $BD/src.hash
  fi
done
export CH_W=$W CH_SHIP=$PWD CH_BD_OLD=$BDO CH_BD_NEW=$BDN CH_SRC=$SRCN CH_PY=$PY CH_NEFFCHAIN=%(NEFFCHAIN)s
for ph in %(PHASES)s; do
  case $ph in
    bench) $LK env NEFFCHAIN=$CH_NEFFCHAIN LOOP_OUT=$LOOP_OUT/cb NEURON_RT_VISIBLE_CORES=0-1 NEURON_RT_ROOT_COMM_ID=127.0.0.1:62141 PYTHONPATH=$PWD \
             $PY $PWD/chunk_bench.py --plan $PWD/serve/plan.txt --B 8 --out $LOOP_OUT/chunk_bench.json 2>&1 | grep -E "RUN|INTERLEAVE|EQUAL|MISMATCH|Error|Traceback" | tail -60;;
    cancel) $LK env CH_ONLY=cancel CH_CANCEL=1 bash $PWD/engine_chunk_phase.sh c256 2>&1 | tail -40; grep -c "client_disconnect" $LOOP_OUT/res_c256/server.log;;
    b2:*) $LK env CH_PLAN=serve2 bash $PWD/engine_chunk_phase.sh ${ph#b2:} 2>&1 | tail -40;;
    *) $LK bash $PWD/engine_chunk_phase.sh $ph 2>&1 | tail -40;;
  esac
done
ls -la $LOOP_OUT
du -sh $LOOP_OUT
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--plans-from", required=True)
    ap.add_argument("--old-rev", default="2d96747")
    ap.add_argument("--phases", default="bench,old,c256,c512,c128,c1024")
    a = ap.parse_args()
    work = Path(a.work).resolve()
    ship = work / "ship"
    if ship.exists():
        shutil.rmtree(ship)
    ship.mkdir(parents=True)
    pf = Path(a.plans_from)
    shutil.copytree(pf / "w8" / "ship" / "serve", ship / "serve")
    if (pf / "w2" / "ship" / "serve").exists():
        shutil.copytree(pf / "w2" / "ship" / "serve", ship / "serve2")
    for m in lt.MODS:                                  # the CURRENT module set (the plan's NEFFs are unchanged)
        shutil.copy(ROOT / "tools" / m, ship / m)
    for extra in ("chunk_bench.py", "engine_chunk_phase.sh"):
        shutil.copy(ROOT / "tools" / extra, ship / extra)
    old = ship / "old"
    old.mkdir()
    for m in ("direct_session.py", "direct_worker.py"):
        (old / m).write_bytes(subprocess.check_output(["git", "-C", str(ROOT), "show", f"{a.old_rev}:tools/{m}"]))
    for tag, rev in (("new", "HEAD"), ("old", a.old_rev)):
        subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar.gz", "-o", str(ship / f"src_{tag}.tgz"), rev,
                        "neuron", "runtime", "glm53", "third_party"], check=True)
    if rev := subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "neuron", "runtime", "tools"], text=True).strip():
        print("WARNING: uncommitted changes are not in the shipped source (git archive HEAD):\n" + rev)
    js = JOB % dict(PHASES=" ".join(a.phases.split(",")), NEFFCHAIN=nr.BOXDIR + "/neffchain")
    lt.run(work, js, timeout=9000)


if __name__ == "__main__":
    main()
