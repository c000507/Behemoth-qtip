#!/bin/bash
# run_sppl.sh TAG MODEL [extra qwen_eval args]: teacher-forced serving-path decode, top-64 dumps
. /mnt/nvme/nvfp4_test/env.sh
TAG=$1; M=$2; shift 2
O=/mnt/nvme/nvfp4_test/res/sppl_$TAG; mkdir -p $O
T=/mnt/nvme/nvfp4_test/tok
for spec in "prose_moby64k 2048 1000 16 $T" "prose_pp32k 4096 1000 16 $T" "code_cpp32k 1024 1000 16 $T" "wiki_b8k 512 1000 8 $T" "agent0 1024 1000 4 $D" "agent1 1024 1000 4 $D"; do
  set -- $spec; n=$1
  rm -f $O/$n.sp
  QWEN_SPPL_DUMP=$O/$n.sp nice -n 5 $B/qwen_eval --model $M --kv fp8 --chunk 2048 --max-context 16384 --serve-seqs 16 $EXTRA --serve-ppl $2 $3 $4 $5/$n.i32 > $O/$n.log 2>&1
  echo "$n $(grep -E "serve ppl|error|serving:|load" $O/$n.log | tr "\n" " ")"
done
