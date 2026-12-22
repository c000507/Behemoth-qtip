#!/usr/bin/env python3
"""Device jobs of the row-group attention round (docs/neuron-loop.md section 20): build plan variants, ship, run on the box.

  rowgroup_job.py bench WORK NAME:B:S:K[:ENV=VAL,...] ... [--reps 2] [--n 40] [--prof NAME]
        timing-only decode plans (zero buffers, every layer on layer 0's buffers: loop_tp.dec_plan(share=True)), 40-run
        loop_bench.py each, `reps` passes over the list; --prof: neuron-profile capture of that plan's graph
  rowgroup_job.py acc WORK NAME[:ENV=VAL,...] ... [--B 8] [--flip] [--perm K]   (--perm: rows rotated by K - 1, then reversed)
        serve plan per variant (real weights, prefill + decode + head), 64 teacher-forced steps x 8 rows with the hidden
        states logged (loop_acc.py: sha256 of them, logits vs the f32 reference), optionally the 90-step free run
  rowgroup_job.py soak WORK [ENV=VAL,...] [--tokens 4000] [--B 8]
Every device command runs under the shared device lock; the neffchain binary is this agent's own (NEFFCHAIN_BOXDIR).
"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("NEFFCHAIN_BOXDIR", "/home/ubuntu/work/nd_direct_rg")
import loop_tp as lt  # noqa: E402
import neffchain_run as nr  # noqa: E402
import real_layer as rl  # noqa: E402

HEAD = r'''set -x
PY=/opt/aws_neuronx_venv_jax_0_9/bin/python
BD=%s
LK="flock -w 7200 /home/ubuntu/work/DEVICE.lock"
mkdir -p $LOOP_OUT
export NEFFCHAIN=$BD/neffchain
df -h / /dev/shm | tail -2
''' % nr.BOXDIR


class Env:
    def __init__(self, spec):
        self.kv = dict(x.split("=", 1) for x in spec.split(",") if x)

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kv}
        os.environ.update(self.kv)

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                del os.environ[k]
            else:
                os.environ[k] = v


def ship_dir(work):
    ship = work / "ship"
    if ship.exists():
        shutil.rmtree(ship)
    ship.mkdir(parents=True)
    for m in lt.MODS + tuple(rl.MODULES) + ("stream_check.py", "loop_rss.py", "loop_acc.py"):
        if (lt.TOOLS / m).exists():
            shutil.copy(lt.TOOLS / m, ship / m)
    return ship


def opt(a, name, default, conv=int):
    if name in a:
        i = a.index(name)
        v = conv(a[i + 1])
        del a[i:i + 2]
        return v
    return default


def bench(work, a):
    reps, n, prof = opt(a, "--reps", 2), opt(a, "--n", 40), opt(a, "--prof", "", str)
    wd = opt(a, "--wd", 8000)
    w0, w1 = opt(a, "--w0", 0), opt(a, "--w1", 500)
    ship = ship_dir(work)
    names = []
    for spec in a:
        f = spec.split(":")
        nm, B, S, K = f[0], int(f[1]), int(f[2]), int(f[3])
        with Env(f[4] if len(f) > 4 else ""):
            lt.dec_plan(ship / nm, 40, K, B, S, dapp=True, share=True)
        names.append(nm)
    js = HEAD + f"export LOOP_WD_MS={wd}\n" + f"for rep in {' '.join(str(i) for i in range(reps))}; do for p in {' '.join(names)}; do\n" \
        f"  $LK timeout 900 $PY loop_bench.py $PWD/$p/plan.txt d0 d1 {n} 2>&1 | grep \"BENCH\\|watchdog\\|ERR\" || {{ echo \"bench $p FAILED\"; tail -3 $LOOP_OUT/daemon_bench.log; }}\ndone; done\n"
    extra = {}
    if prof:
        ana = lt.TOOLS.parent / "deploy" / "neuron-reap" / "decode-prof" / "ana.py"
        extra = {"ana.py": ana, "rowgroup_win.py": lt.TOOLS / "rowgroup_win.py"}
        js += r'''export PATH=/usr/local/bin:/opt/aws/neuron/bin:$PATH HOME=/home/ubuntu NEURON_RT_VISIBLE_CORES=0-1 NEURON_RT_ROOT_COMM_ID=127.0.0.1:62129
for p in %s; do
  ( cd $p; nf=$(ls *.neff | head -1); mkdir -p cap; cp $nf cap/graph.neff; cd cap
    $LK timeout 240 neuron-profile capture -n graph.neff -s ../prof.ntff --collectives-workers-per-node 2 --collectives-worker-count 2 --num-exec 3 --profile-nth-exec 3 > cap.log 2>&1 || { echo capture rc $?; tail -5 cap.log; }
    neuron-profile view -n graph.neff -s ../prof_rank_0_exec_3.ntff --output-format json --output-file ../prof.json > view.log 2>&1 || ls ..
    cd ..; echo "== PROFILE $p"; $PY ../ana.py prof.json --seg attn,mlp --top 12 --dmasz > $LOOP_OUT/prof_$p.txt 2>&1; head -34 $LOOP_OUT/prof_$p.txt
    $PY ../rowgroup_win.py prof.json %d %d > $LOOP_OUT/win_$p.txt 2>&1
    rm -f prof*.ntff prof.json )
done
''' % (prof, w0, w1)
    return lt.run(work, js, extra=extra, timeout=7200 + 1000 * len(names) * reps)


ACC_PY = r'''$PY - <<PYX
import json,os
P=["wiki_a","wiki_b","code_py","code_cpp"]
C=[(p,p+"_E") for p in P]+[(p,p+"_D") for p in P]
if %(B)d != 8: C=[C[(3*i+1)%%8] for i in range(64)]      # other batch sizes: the 8 (prompt, continuation) pairs in another order, repeated
R=[c[0] for c in C][:%(B)d]
F=[c[1] for c in C][:%(B)d]
if %(perm)d:                                                    # --perm k: rotate the rows by k - 1, then reverse them (k = 1: reverse only)
    k=%(perm)d - 1; R=R[k:]+R[:k]; F=F[k:]+F[:k]; R=R[::-1]; F=F[::-1]
jobs=[{"name":"acc_$v","rows":R,"force":F,"ylog":True}]
if %(flip)d: jobs.append({"name":"flip_$v","rows":(P+P)[:%(B)d],"verify":True,"ngen":90})
json.dump({"S":2048,"L":40,"B":%(B)d,"K":5,"NB":16,"ngen":64,"plan":os.getcwd()+"/serve_$v/plan.txt","tokdir":"/home/ubuntu/work/loopin/tok","jobs":jobs,"bench":True},open("job_$v.json","w"))
PYX
'''


def acc(work, a):
    B, perm, flip = opt(a, "--B", 8), opt(a, "--perm", 0), "--flip" in a
    a = [x for x in a if x != "--flip"]
    ship = ship_dir(work)
    names = []
    for spec in a:
        nm, _, env = spec.partition(":")
        with Env(env):
            lt.dec_plan(ship / f"serve_{nm}", 40, 5, B, 2048, dapp=True, head=True, serve=True, NB=16)
        names.append(nm)
    js = HEAD + "export LOOP_WD_MS=20000\nfor v in %s; do\n" % " ".join(names) + ACC_PY % dict(B=B, flip=int(flip), perm=perm) + \
        "$LK timeout 1500 $PY loop_serve.py serve job_$v.json 2>&1 | grep \"job \\|BENCH\\|rror\\|ERR\\|row 0\\|row 1\" || { echo \"serve $v FAILED\"; tail -5 $LOOP_OUT/daemon_serve.log; }\ndone\n" \
        "$PY loop_acc.py %s | grep \"ACC\\|MISSING\\|ROWSHA\"\n" % ",".join(names)
    js += r'''$PY - <<'PYX'
import json, os, hashlib
from pathlib import Path
O = Path(os.environ["LOOP_OUT"])
for v in "%s".split():
    a = json.loads((O / f"acc_{v}" / "result.json").read_text())
    print(f"STEP {v}: teacher-forced step mean ms", {k: round(x * 1e3, 2) for k, x in a["mean"].items()})
    f = O / f"flip_{v}" / "result.json"
    if not f.exists(): continue
    r = json.loads(f.read_text())
    fl = r["flips"]; nr = len(r["tokens"]) // 2; n = len(fl) * nr
    f_ = [(si, row, a_, b, round(g, 4)) for si, st in enumerate(fl) for row, (a_, b, g) in enumerate(st) if row < nr and a_ != b]
    dup = all(r["tokens"][i] == r["tokens"][i + nr] for i in range(nr))
    print(f"FLIPS {v}: device head vs host f32 head (first half of the rows; the second half are duplicates): {len(f_)} / {n} decisions {f_}; duplicate rows identical: {dup}; free-run tokens sha {hashlib.sha256(json.dumps(r['tokens']).encode()).hexdigest()[:16]}; step mean ms", {k: round(x * 1e3, 2) for k, x in r["mean"].items()})
PYX
rm -f $LOOP_OUT/acc_*/y.npy
''' % " ".join(names)
    return lt.run(work, js, timeout=3600 + 1800 * len(names))


def soak(work, a):
    B, tokens = opt(a, "--B", 8), opt(a, "--tokens", 4000)
    ship = ship_dir(work)
    with Env(a[0] if a else ""):
        lt.dec_plan(ship / "serve", 40, 5, B, 2048, dapp=True, head=True, serve=True, NB=16)
    js = HEAD + r"""export SOAK_DEV_HASH=1
TOK=$(ls -d /home/ubuntu/work/loop/*/ship/tok 2>/dev/null | head -1)
$PY - <<PYX
import json, os
json.dump({"S":2048,"L":40,"B":%d,"K":5,"NB":16,"seed":23,"total_tokens":%d,"replay_alone":3,"long_prompt":200,"canary_every":8,"sample_every":250,
           "out":"soak_rg","plan":os.getcwd()+"/serve/plan.txt","tokdir":"$TOK"},open("job_soak.json","w"))
PYX
$LK timeout 3000 $PY loop_soak.py job_soak.json 2>&1 | grep -v "^+" | tail -30
grep -c "ERROR" $LOOP_OUT/daemon_soak.log; grep "ERROR" $LOOP_OUT/daemon_soak.log | grep -v "Failed to find model\|NCCL init" | head -5
$PY - <<'PYX'
import json, os
from pathlib import Path
o = json.loads((Path(os.environ["LOOP_OUT"]) / "soak_rg" / "soak.json").read_text())
s = o.get("soak", {})
print("SOAK", {k: v for k, v in s.items() if k not in ("samples", "windows", "prefill")})
sm = s.get("samples") or o.get("samples") or []
if sm: print("SOAK rss first/last", sm[0].get("daemon_rss_mb"), sm[-1].get("daemon_rss_mb"), "n samples", len(sm))
for k in o:
    if k != "soak": print("SOAK", k, str(o[k])[:900])
PYX
rm -f $LOOP_OUT/soak_rg/*.npy
""" % (B, tokens)
    return lt.run(work, js, timeout=7200)


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd, work = a[0], Path(a[1])
    work.mkdir(parents=True, exist_ok=True)
    {"bench": bench, "acc": acc, "soak": soak}[cmd](work, a[2:])
