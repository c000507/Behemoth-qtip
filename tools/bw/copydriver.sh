#!/bin/bash
# copydriver: true HBM->HBM copy (x*1.0) bandwidth sweep on trn1 box.
# Size sweep 0.5-64 MB. Re-verifies the DIRECT2D copy figure.
# See docs/neuron-hbm-bandwidth.md section 10. Runs in background.
set -u
cd /home/ubuntu/work/bw
export PATH=/opt/aws_neuronx_venv_jax_0_9/bin:/usr/local/bin:/opt/aws/neuron/bin:$PATH
export LD_LIBRARY_PATH=/opt/aws/neuron/lib:${LD_LIBRARY_PATH:-}
export JAX_PLATFORMS=cpu
PY=/opt/aws_neuronx_venv_jax_0_9/bin/python
R=copyaudit.txt
log() { echo "[$(date +%H:%M:%S)] $*" >> "$R"; echo "[$(date +%H:%M:%S)] $*"; }

run_cfg() {
    local key=$1 N=$2 ITERS=${3:-200}
    log "CFG $key n=$N iters=$ITERS"
    if [ ! -f "$key/o.neff" ]; then
        if ! $PY copygen.py "$key" "$N" >> "$R" 2>&1; then log "FAIL gen $key"; return; fi
        if ! $PY copyinputs.py "$key" "$N" >> "$R" 2>&1; then log "FAIL inputs $key"; return; fi
        if ! neuronx-cc compile "$key/graph.mlirbc" --framework XLA --target trn1 --output "$key/o.neff" >> "$R" 2>&1; then
            log "FAIL compile $key"; return
        fi
    fi
    local out rc
    out=$(./bwtiming "$key/o.neff" "$ITERS" "$key/in0" 2>&1); rc=$?
    if [ $rc -eq 0 ]; then log "RES $key $out"; else log "FAIL run $key rc=$rc out=$out"; fi
}

if [ ! -x ./bwtiming ]; then
    g++ -std=c++20 -O2 -I/opt/aws/neuron/include -o bwtiming bwtiming.cpp -L/opt/aws/neuron/lib -lnrt >> "$R" 2>&1 \
        && log "BUILD ok" || { log "FAIL build"; exit 1; }
fi

log "=== COPY SWEEP START ==="
run_cfg copy131072 131072 200
run_cfg copy262144 262144 200
run_cfg copy524288 524288 200
run_cfg copy1048576 1048576 200
run_cfg copy2097152 2097152 200
run_cfg copy4194304 4194304 100
run_cfg copy8388608 8388608 100
run_cfg copy16777216 16777216 50
log "=== COPY SWEEP DONE ==="