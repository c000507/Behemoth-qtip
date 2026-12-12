#!/bin/bash
# srv_tasks.sh TAG PORT MODEL GPUS TP TASKS: start server, wait ready, run task evals, stop server (exact PID)
TAG=$1; PORT=$2; M=$3; G=$4; TP=$5; TASKS=${6:-gsm8k,mmlu,arc,humaneval,ifeval,tool,sampled,needle,det}
R=/mnt/nvme/nvfp4_test/res; mkdir -p $R
/mnt/nvme/nvfp4_test/scripts/run_srv.sh $TAG $PORT $M $G $TP > $R/srv_$TAG.log 2>&1 &
SP=$!
for i in $(seq 300); do curl -s -m 2 http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $SP 2>/dev/null || break; sleep 2; done
echo "server $TAG pid $SP up after $((i*2)) s: $(curl -s -m 2 http://127.0.0.1:$PORT/v1/models | head -c 200)"
grep -E "load|serving|KV" $R/srv_$TAG.log | head -5
amd-smi monitor -v 2>/dev/null | tail -2
nice -n 5 /mnt/nvme/q4/venv/bin/python /mnt/nvme/nvfp4_test/scripts/eval_tasks.py --port $PORT --out $R/tasks_$TAG --tasks $TASKS
amd-smi monitor -v 2>/dev/null | tail -2
# stop: server pid and its worker child, checked by cmdline
for p in $(pgrep -P $SP) $SP; do c=$(tr "\0" " " < /proc/$p/cmdline 2>/dev/null); case "$c" in *nvfp4_test*|*qwen_worker*) kill $p;; esac; done
for i in $(seq 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done
echo "server $TAG stopped"
