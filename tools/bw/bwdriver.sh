#!/bin/bash
# bwdriver: HBM bandwidth probe sweep on trn1 box. Runs in background.
set -u
cd /home/ubuntu/work/bw
export PATH=/opt/aws_neuronx_venv_jax_0_9/bin:/usr/local/bin:/opt/aws/neuron/bin:$PATH
export LD_LIBRARY_PATH=/opt/aws/neuron/lib:${LD_LIBRARY_PATH:-}
export JAX_PLATFORMS=cpu
PY=/opt/aws_neuronx_venv_jax_0_9/bin/python
R=results.txt
log() { echo "[$(date +%H:%M:%S)] $*" >> "$R"; echo "[$(date +%H:%M:%S)] $*"; }

run_cfg() {
    local key=$1 N=$2 SL=$3 OP=$4 ITERS=${5:-100}
    log "CFG $key N=$N slice=${SL}MB op=$OP iters=$ITERS"
    if ! $PY bwgen.py "$key" "$N" "$SL" "$OP" >> "$R" 2>&1; then log "FAIL gen $key"; return; fi
    if ! $PY bwinputs.py "$key" "$N" "$SL" "$OP" >> "$R" 2>&1; then log "FAIL inputs $key"; return; fi
    if ! neuronx-cc compile "$key/graph.mlirbc" --framework XLA --target trn1 --output "$key/o.neff" >> "$R" 2>&1; then
        log "FAIL compile $key"; return
    fi
    local k=$N; [ "$OP" = "mul2" ] && k=2
    local ins=""
    for ((i=0;i<k;i++)); do ins="$ins $key/in$i"; done
    local out rc
    out=$(./bwtiming "$key/o.neff" "$ITERS" $ins 2>&1); rc=$?
    if [ $rc -eq 0 ]; then log "RES $key $out"; else log "FAIL run $key rc=$rc out=$out"; fi
}

if [ ! -x ./bwtiming ]; then
    g++ -std=c++20 -O2 -I/opt/aws/neuron/include -o bwtiming bwtiming.cpp -L/opt/aws/neuron/lib -lnrt >> "$R" 2>&1 \
        && log "BUILD ok" || { log "FAIL build"; exit 1; }
fi

log "=== BW SWEEP START ==="
run_cfg floor 1 0.004 sum 200
for N in 1 2 4 8 16 32; do run_cfg "sumN$N" "$N" 4 sum; done
for SL in 1 2 4 8 16 32; do run_cfg "sum8s${SL}m" 8 "$SL" sum; done
run_cfg mul1n1 1 4 mul1
run_cfg mul1n4 4 4 mul1
run_cfg mul1n8 8 4 mul1
run_cfg mul2 1 2 mul2
run_cfg floor2 1 0.004 sum 200
log "=== BW SWEEP DONE ==="