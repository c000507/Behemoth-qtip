#!/bin/bash
# run_perf.sh TAG MODEL [device args...]: prefill + decode (MTP off/on) benchmarks, 3 repeats
. /mnt/nvme/nvfp4_test/env.sh
TAG=$1; M=$2; shift 2
O=/mnt/nvme/nvfp4_test/res/perf_$TAG; mkdir -p $O
for r in 1 2 3; do
  nice -n 5 $B/qwen_eval --model $M --kv fp8 --chunk 2048 --max-context 40000 "$@" \
    --bench-prefill 512 --bench-prefill 512 --bench-prefill 2048 --bench-prefill 2048 --bench-prefill 8192 --bench-prefill 8192 --bench-prefill 32768 --bench-prefill 32768 > $O/prefill_$r.log 2>&1
  QBENCH_DISTINCT=64 nice -n 5 $B/qwen_eval --model $M --kv fp8 --chunk 2048 --max-context 16384 "$@" --serve-seqs 17 --mtp --mtp-seqs 16 --mtp-k 1 \
    --bench-file /mnt/nvme/nvfp4_test/tok/prose_pp32k.i32 --bench-ctxs 1024,8192 --bench-ks 0,1 --bench-batch 1,4,8,16 --bench-steps 64 > $O/decode_$r.log 2>&1
  echo "rep $r: $(grep -c prefill $O/prefill_$r.log) prefill lines, $(grep -c kbench $O/decode_$r.log) kbench lines"
done
