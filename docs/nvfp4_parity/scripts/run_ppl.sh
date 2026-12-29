#!/bin/bash
# run_ppl.sh TAG MODEL [extra qwen_eval args]   (env: HIP_VISIBLE_DEVICES set by caller)
. /mnt/nvme/nvfp4_test/env.sh
TAG=$1; M=$2; shift 2
O=/mnt/nvme/nvfp4_test/res/ppl_$TAG; mkdir -p $O
FILES="/mnt/nvme/nvfp4_test/tok/*.i32 $D/agent?.i32 $D/code?.i32 $D/lp?.i32 $D/long0.i32"
[ "$TAG" = nv_tp2 ] && FILES="/mnt/nvme/nvfp4_test/tok/prose_moby64k.i32 /mnt/nvme/nvfp4_test/tok/prose_pp32k.i32 /mnt/nvme/nvfp4_test/tok/wiki_a8k.i32 $D/agent0.i32 $D/lp0.i32 $D/long0.i32"
[ -n "$PPL_FILES" ] && FILES="$PPL_FILES"
for f in $FILES; do
  n=$(basename $f .i32)
  QWEN_DUMP_TOP=$O/$n.top nice -n 5 $B/qwen_eval --model $M --kv fp8 --chunk 2048 --max-context 70000 "$@" --ppl $f > $O/$n.log 2>&1
  echo "$n $(grep -E "^ppl|error" $O/$n.log)"
done
