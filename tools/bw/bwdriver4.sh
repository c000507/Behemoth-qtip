#!/bin/bash
# bwdriver4: mul2 (x*w, 2-read+1-write) at large slices = reliable 395-geometry rate.
set -u
cd /home/ubuntu/work/bw
export PATH=/opt/aws_neuronx_venv_jax_0_9/bin:/usr/local/bin:/opt/aws/neuron/bin:$PATH
export LD_LIBRARY_PATH=/opt/aws/neuron/lib:${LD_LIBRARY_PATH:-}
export JAX_PLATFORMS=cpu
PY=/opt/aws_neuronx_venv_jax_0_9/bin/python
R=results.txt
log() { echo "[$(date +%H:%M:%S)] $*" >> "$R"; echo "[$(date +%H:%M:%S)] $*"; }

run_mul2() {
    local SL=$1
    local key=mul2s${SL}m
    log "CFG $key slice=${SL}MB op=mul2"
    if ! $PY bwgen.py "$key" 2 "$SL" mul2 >> "$R" 2>&1; then log "FAIL gen $key"; return; fi
    if ! $PY bwinputs.py "$key" 2 "$SL" mul2 >> "$R" 2>&1; then log "FAIL inputs $key"; return; fi
    if ! neuronx-cc compile "$key/graph.mlirbc" --framework XLA --target trn1 --output "$key/o.neff" >> "$R" 2>&1; then
        log "FAIL compile $key"; return
    fi
    local out rc
    out=$(./bwtiming "$key/o.neff" 200 "$key/in0" "$key/in1" 2>&1); rc=$?
    if [ $rc -eq 0 ]; then log "RES $key $out"; else log "FAIL run $key rc=$rc out=$out"; fi
}

log "=== BW SWEEP 4 START ==="
for SL in 4 8 16 32; do run_mul2 "$SL"; done
log "=== BW SWEEP 4 DONE ==="