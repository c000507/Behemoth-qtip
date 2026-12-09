#!/bin/bash
# ONE window: A/B old vs new MTP weights (qwen_eval suites + new-model server checks), then restore the live server on the OLD model.
cd /mnt/nvme/q4
exec 9>/mnt/nvme/q27_fp8/gpu_window2.lock; flock 9
./srv.sh stop > /dev/null 2>&1
echo "q4 mtp2 begin $(date +%T)" >> /mnt/nvme/q27_fp8/downtime.log
QE=/mnt/nvme/q4/src_tree/runtime/build-rocm/qwen_eval
OLD=/mnt/nvme/models/Qwen4-35B-A3B-FP8; NEW=/mnt/nvme/models/Qwen4-35B-A3B-FP8-mtp2
export QWEN4_AR_FUSED=1 QWEN4_HC_FUSE=1 QWEN4_MOE_FUSE=1 QWEN4_COMB_FUSE=1 Q4_GU16=1 QWEN4_FP8_LIN=all QWEN4_HC_QUANT=1 QWEN4_HC_FP8=1
LP=data/lp0.i32,data/lp1.i32,data/lp2.i32,data/lp3.i32,data/lp4.i32,data/lp5.i32,data/lp6.i32,data/lp7.i32
com() { echo "--model $1 --gpus 0,1 --tp --chunk 512 --max-context 8192 --kv fp8 --serve-seqs 17 --batch-test-gen 64 --mtp --mtp-seqs 16"; }
for TAG in old new; do
  [ $TAG = old ] && M=$OLD || M=$NEW
  for k in 1 2 3; do
    timeout 900 $QE $(com $M) --mtp-k $k --bench-batch 1,4,16 --bench-ctx 1024 --bench-steps 20 --bench-file data/long0.i32 \
      --mtp-test 8 $LP --mtp-test 8 data/long0.i32 --mtp-test 3 data/agent0.i32,data/agent1.i32,data/agent2.i32 \
      --mtp-test 3 data/code0.i32,data/code1.i32,data/code2.i32 > m2_${TAG}_k$k.log 2>&1
  done
done
# new model: batched identity B=2/4 at k=3, prefix tests with MTP
timeout 900 $QE $(com $NEW) --mtp-k 3 --mtp-test 2 data/lp0.i32,data/lp1.i32 --mtp-test 4 data/lp0.i32,data/lp1.i32,data/lp2.i32,data/lp3.i32 > m2_new_b24.log 2>&1
timeout 900 $QE --model $NEW --gpus 0,1 --tp --chunk 512 --max-context 8192 --kv fp8 --serve-seqs 6 --batch-test-gen 24 --mtp --mtp-seqs 8 --mtp-k 2 \
   --prefix-test 1500 700 data/long0.i32 --prefix-test 3000 2100 data/long0.i32 > m2_new_prefix.log 2>&1
# new model on the server (adaptive k up to 3): structured outputs, tools, decode rate
MODEL=$NEW MTP=1 MTP_K=3 NOCOPY=1 ./srv.sh start 9>&- > m2_srv_new_start.log 2>&1
( cd so; /mnt/nvme/q4/venv/bin/python so_test.py --only conf,invalid,mixed,speed --n 1 > ../m2_new_so.log 2>&1
  /mnt/nvme/q4/venv/bin/python qwen_tool_test.py --url http://127.0.0.1:8031/v1 --openai > ../m2_new_tools.log 2>&1
  /mnt/nvme/q4/venv/bin/python decode_rate.py 3 > ../m2_new_decode.log 2>&1 )
grep "MTP" srv/server.log | tail -2 > m2_new_srv_mtp.log
./srv.sh stop > /dev/null 2>&1
echo "q4 mtp2 end $(date +%T)" >> /mnt/nvme/q27_fp8/downtime.log
exec 9>&-
EXTRA="--vision-threads 24" ./srv_full.sh > /dev/null 2>&1   # live server back on the OLD model (k=1, vision on)
echo mtp2-done > m2_done.txt
