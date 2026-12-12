#!/bin/bash
# run_srv.sh TAG PORT MODEL GPUS TP(0|1) [MAXCTX] [MAXSEQS]  -> foreground server (wrap in flock + nohup); log res/srv_TAG.log
. /mnt/nvme/nvfp4_test/env.sh
TAG=$1; PORT=$2; M=$3; G=$4; TP=$5; CTX=${6:-200000}; SEQS=${7:-16}
[ "$PORT" = 8031 -o "$PORT" = 1337 ] && { echo "refusing production port"; exit 1; }
cd /mnt/nvme/nvfp4_test
exec nice -n 5 /mnt/nvme/q4/venv/bin/python src/runtime/tools/qwen_openai_server.py --worker build/qwen_worker \
  --model $M --gpus $G ${TP:+$( [ "$TP" = 1 ] && echo --tp )} --host 127.0.0.1 --port $PORT --max-context $CTX --max-seqs $SEQS --kv fp8 \
  --chunk 2048 --prefix-cache 1 --prefix-cache-host-gb ${PCGB:-32} --decode-prefill-cost 1024 --feed-max 0 \
  --mtp --mtp-seqs 16 --mtp-max 0 --mtp-k 1 --name qwen4-test-$TAG
