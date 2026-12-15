#!/bin/bash
# bwdriver2: push copy geometry + read-only ceiling + 2NC.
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

log "=== BW SWEEP 2 START ==="
# push copy geometry (read+write) higher
run_cfg mul1n16 16 4 mul1
run_cfg mul1n32 32 4 mul1
run_cfg mul1n8s8 8 8 mul1
run_cfg mul1n8s16 8 16 mul1
run_cfg mul1n16s8 16 8 mul1
# push read-only ceiling
run_cfg sumN48 48 4 sum
run_cfg sumN64 64 4 sum
run_cfg sum16s64m 16 64 sum
# 2NC on existing configs
log "--- 2NC sumN8 ---"
bash bw2nc.sh sumN8 8 4 sum 100
log "--- 2NC mul1n8 ---"
bash bw2nc.sh mul1n8 8 4 mul1 100
log "=== BW SWEEP 2 DONE ==="