#!/bin/bash
# bw2nc: run one probe config on BOTH NeuronCores concurrently.
# usage: bw2nc.sh KEY N SLICE_MB OP [ITERS]
cd /home/ubuntu/work/bw
export PATH=/opt/aws_neuronx_venv_jax_0_9/bin:/usr/local/bin:/opt/aws/neuron/bin:$PATH
export LD_LIBRARY_PATH=/opt/aws/neuron/lib:${LD_LIBRARY_PATH:-}
key=$1; N=$2; SL=$3; OP=$4; ITERS=${5:-100}
k=$N; [ "$OP" = "mul2" ] && k=2
ins=""
for ((i=0;i<k;i++)); do ins="$ins $key/in$i"; done
echo "[$(date +%H:%M:%S)] 2NC $key start" >> results.txt
NEURON_RT_VISIBLE_CORES=0 ./bwtiming "$key/o.neff" "$ITERS" $ins > nc0.txt 2>&1 &
P0=$!
NEURON_RT_VISIBLE_CORES=1 ./bwtiming "$key/o.neff" "$ITERS" $ins > nc1.txt 2>&1 &
P1=$!
wait $P0; R0=$?
wait $P1; R1=$?
echo "[$(date +%H:%M:%S)] 2NC $key NC0 rc=$R0: $(cat nc0.txt | tr '\n' ' ')" >> results.txt
echo "[$(date +%H:%M:%S)] 2NC $key NC1 rc=$R1: $(cat nc1.txt | tr '\n' ' ')" >> results.txt