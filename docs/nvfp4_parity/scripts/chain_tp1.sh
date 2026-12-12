#!/bin/bash
cd /mnt/nvme/nvfp4_test; export HIP_VISIBLE_DEVICES=1
NV=/mnt/nvme/models/Qwen4-35B-A3B-NVFP4-mtp2
L=/mnt/nvme/glmq/gpu1.lock; D=/mnt/nvme/q4/data; T=/mnt/nvme/nvfp4_test/tok
echo "== tasks $(date +%T)"; flock $L scripts/srv_tasks.sh nv_tp1 8042 $NV 0 0
echo "== ppl rest $(date +%T)"; PPL_FILES="$T/prose_pp8k.i32 $T/wiki_a8k.i32 $T/wiki_b8k.i32 $(ls $D/agent?.i32 $D/code?.i32 $D/lp?.i32 $D/long0.i32 | tr "\n" " ")" flock $L scripts/run_ppl.sh nv_tp1 $NV --device 0
echo "== sppl $(date +%T)"; EXTRA="--device 0" flock $L scripts/run_sppl.sh nv_tp1 $NV
echo "== perf $(date +%T)"; flock $L scripts/run_perf.sh nv_tp1 $NV --device 0
echo "== ppl prescaled $(date +%T)"; PPL_FILES="$T/prose_moby64k.i32 $T/prose_pp32k.i32 $T/code_cpp32k.i32 $T/wiki_a8k.i32 $D/lp0.i32 $D/long0.i32" QWEN4_NVFP4_PRE=1 flock $L scripts/run_ppl.sh nv_tp1_pre $NV --device 0
echo "== done $(date +%T)"
