#!/bin/bash
# one server phase on the box (called by tools/engine_job.py under the device lock): neuron_server + direct backend on a serve plan,
# HTTP battery, shutdown. $1 = b2 | b8. Environment: ENG_W ENG_BD ENG_SRC ENG_PY ENG_SHIP ENG_NEFFCHAIN, LOOP_OUT.
PH=$1
W=$ENG_W
case $PH in
  b2) PLAN=serve2; B=2; CONCS="2";;
  b8) PLAN=serve;  B=8; CONCS="2 4 8";;
  b2l) PLAN=serve2; B=2; CONCS="";;      # B = 2 plan, only the 1952-token prompt (the b2 run of 2026-12-22 17:08 lost it to a calibration bug)
esac
OUT=$W/e2_$PH                       # kept on the box (diag dir = exact prompts and tokens per request)
rm -rf "$OUT"; mkdir -p "$OUT/diag" "$OUT/loopout"
export PATH=$PATH:/usr/local/bin:/opt/aws/neuron/bin
unset NEURON_LOGICAL_NC_CONFIG
export NEURON_RT_VISIBLE_CORES=0-1 NEURON_RT_ROOT_COMM_ID=127.0.0.1:62141
export BEHEMOTH_DIAGNOSTIC_DIR=$OUT/diag BEHEMOTH_NEURON_STEP_LOG=1 BEHEMOTH_NEURON_NEFF_DIR=/home/ubuntu/work/sw/graphs_fp8   # unused by the direct backend, the server insists on it
export BEHEMOTH_NEURON_DIRECT_CMD="env NEFFCHAIN=$ENG_NEFFCHAIN LOOP_OUT=$OUT/loopout PYTHONPATH=$ENG_SHIP $ENG_PY $ENG_SHIP/direct_worker.py --plan $ENG_SHIP/$PLAN/plan.txt --B $B --S 2048 --L 40 --K 5 --NB 16 --model-dir $W/model --gaplog $OUT/gaplog.jsonl"
$ENG_BD/neuron_server --model $W/model --host 127.0.0.1 --port 18080 > $OUT/server.log 2>&1 &
SRV=$!
echo "server pid $SRV"
t0=$(date +%s)
for i in $(seq 1 600); do
  curl -sf -m 2 http://127.0.0.1:18080/health >/dev/null && break
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 $OUT/server.log; exit 1; }
  sleep 3
done
echo "server up after $(( $(date +%s) - t0 )) s"
BN="python3 $ENG_SRC/neuron/tests/engine_http_bench.py --text-dir $W/corpus --url http://127.0.0.1:18080 --calibrate"
R=$OUT/res; mkdir -p $R
$BN --conc 1 --lens 224 --max-tokens 16 --out $R/warm.json
# single stream (B=1 served as one row of the plan): TTFT per prompt length + per-token latency
LENS="224 704 1312 1952"; [ $PH = b2l ] && LENS="1952"
n=100; for L in $LENS; do n=$((n+7)); $BN --conc 1 --lens $L --rounds 3 --salt $n --out $R/c1_$L.json; done
[ $PH = b2l ] || $BN --conc 1 --lens 224 --max-tokens 256 --rounds 2 --salt 190 --out $R/c1_long.json
for C in $CONCS; do
  $BN --conc $C --lens 224,704,1312,1952 --rounds 3 --salt $((200 + C)) --out $R/mix_c$C.json
  $BN --conc $C --lens 224 --max-tokens 256 --rounds 2 --salt $((300 + C)) --out $R/long_c$C.json
done
if [ $PH = b8 ]; then
  $BN --conc 8 --lens 704 --rounds 2 --salt 400 --out $R/same704_c8.json
  # row independence: the same 8 greedy prompts all together, then one of them alone (another row and another batch): equal streams
  $BN --conc 8 --lens 224,704,1312,1952 --max-tokens 64 --salt 600 --out $R/ind_all.json
  $BN --conc 8 --lens 224,704,1312,1952 --max-tokens 64 --salt 600 --only 3 --out $R/ind_3.json
  $BN --conc 8 --lens 224,704,1312,1952 --max-tokens 64 --salt 600 --only 6 --out $R/ind_6.json
  python3 $ENG_SRC/neuron/tests/engine_compare.py --self $OUT/diag > $R/self_check.txt 2>&1; tail -12 $R/self_check.txt
  # host sampling path (logits through the second head), cancel, structured output
  $BN --conc 4 --lens 224,704 --temperature 0.8 --top-p 0.9 --rounds 2 --salt 500 --out $R/sampled_c4.json
  $BN --conc 4 --lens 704 --max-tokens 128 --cancel 1:5,3:20 --salt 510 --out $R/cancel_c4.json
  $BN --conc 2 --lens 224 --salt 520 --out $R/after_cancel.json
  curl -s -m 120 http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"model","max_tokens":80,"temperature":0,
    "messages":[{"role":"user","content":"Give a JSON object describing a cat with fields name (string) and age (integer)."}],
    "response_format":{"type":"json_schema","json_schema":{"name":"cat","strict":true,"schema":{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}}}}' > $R/json_schema.out
  head -c 600 $R/json_schema.out; echo
fi
curl -s http://127.0.0.1:18080/metrics > $R/metrics_end.json
kill $SRV; wait $SRV 2>/dev/null
cp -r $R $LOOP_OUT/res_$PH
cp $OUT/server.log $LOOP_OUT/res_$PH/server.log
cp $OUT/gaplog.jsonl $LOOP_OUT/res_$PH/ 2>/dev/null
grep "round " -h $LOOP_OUT/res_$PH/*.json >/dev/null 2>&1
echo "phase $PH done"
