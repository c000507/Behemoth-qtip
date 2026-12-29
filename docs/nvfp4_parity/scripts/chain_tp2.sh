#!/bin/bash
# runs inside flock gpu0.lock + gpu1.lock (both cards)
cd /mnt/nvme/nvfp4_test; unset HIP_VISIBLE_DEVICES
FP8=/mnt/nvme/models/Qwen4-35B-A3B-FP8-mtp2; NV=/mnt/nvme/models/Qwen4-35B-A3B-NVFP4-mtp2
echo "== got both locks $(date +%T)"; amd-smi monitor -v 2>/dev/null; amd-smi process 2>/dev/null | grep -c PID
u0=$(amd-smi monitor -v 2>/dev/null | awk "\$1==0{print \$3}"); echo "card0 used $u0 MB"
[ "${u0:-99999}" -lt 1000 ] 2>/dev/null || { echo "card 0 not idle, abort"; exit 1; }
echo "== fp8 ppl $(date +%T)"; scripts/run_ppl.sh fp8_tp2 $FP8 --gpus 0,1 --tp
echo "== fp8 sppl $(date +%T)"; EXTRA="--gpus 0,1 --tp" scripts/run_sppl.sh fp8_tp2 $FP8
echo "== fp8 tasks $(date +%T)"; scripts/srv_tasks.sh fp8_tp2 8041 $FP8 0,1 1
echo "== fp8 perf $(date +%T)"; scripts/run_perf.sh fp8_tp2 $FP8 --gpus 0,1 --tp
echo "== nv perf tp2 $(date +%T)"; scripts/run_perf.sh nv_tp2 $NV --gpus 0,1 --tp
echo "== nv sppl tp2 $(date +%T)"; EXTRA="--gpus 0,1 --tp" scripts/run_sppl.sh nv_tp2 $NV
echo "== nv ppl tp2 $(date +%T)"; scripts/run_ppl.sh nv_tp2 $NV --gpus 0,1 --tp
echo "== tp2 done $(date +%T)"
