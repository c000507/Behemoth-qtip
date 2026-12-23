#!/bin/bash
# One server variant of the chunked-prefill benchmark (called by tools/engine_chunk_job.py under the device lock).
#   engine_chunk_phase.sh VARIANT      VARIANT = old | cNNN | cNNNs  (s: --prefill-order shortest; old = the neff-engine2 server + worker: a prompt is one worker call;
#                                      cNNN = the chunked-prefill server with --prefill-chunk NNN)
# Environment: CH_W (work dir on the box) CH_SHIP (shipped dir) CH_BD_OLD / CH_BD_NEW (server builds) CH_SRC (new source tree) CH_PY CH_NEFFCHAIN LOOP_OUT, CH_PLAN (default serve)
V=$1
W=$CH_W
PLAN=${CH_PLAN:-serve}; B=8; [ $PLAN = serve2 ] && B=2
OUT=$W/ch_$V$([ $PLAN = serve2 ] && echo _b2)
rm -rf "$OUT"; mkdir -p "$OUT/diag" "$OUT/loopout"
export PATH=$PATH:/usr/local/bin:/opt/aws/neuron/bin
unset NEURON_LOGICAL_NC_CONFIG
export NEURON_RT_VISIBLE_CORES=0-1 NEURON_RT_ROOT_COMM_ID=127.0.0.1:62141
export BEHEMOTH_DIAGNOSTIC_DIR=$OUT/diag BEHEMOTH_NEURON_STEP_LOG=1 BEHEMOTH_NEURON_NEFF_DIR=/home/ubuntu/work/sw/graphs_fp8
if [ $V = old ]; then BD=$CH_BD_OLD; WD=$CH_SHIP/old; FLAGS=""; else
  BD=$CH_BD_NEW; WD=$CH_SHIP; C=${V#c}; FLAGS="--prefill-chunk ${C%s}"      # cNNN = FIFO prompt order, cNNNs = shortest prompt first
  [ "${C%s}" != "$C" ] && FLAGS="$FLAGS --prefill-order shortest"
fi
export BEHEMOTH_NEURON_DIRECT_CMD="env NEFFCHAIN=$CH_NEFFCHAIN LOOP_OUT=$OUT/loopout PYTHONPATH=$CH_SHIP:$WD $CH_PY $WD/direct_worker.py --plan $CH_SHIP/$PLAN/plan.txt --B $B --S 2048 --L 40 --K 5 --NB 16 --model-dir $W/model"
$BD/neuron_server --model $W/model --host 127.0.0.1 --port 18080 $FLAGS > $OUT/server.log 2>&1 &
SRV=$!
t0=$(date +%s)
for i in $(seq 1 600); do
  curl -sf -m 2 http://127.0.0.1:18080/health >/dev/null && break
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 $OUT/server.log; exit 1; }
  sleep 3
done
echo "variant $V: server up after $(( $(date +%s) - t0 )) s"
T=$CH_SRC/neuron/tests
BN="python3 $T/engine_http_bench.py --text-dir $W/corpus --url http://127.0.0.1:18080 --calibrate"
R=$OUT/res; mkdir -p $R
$BN --conc 1 --lens 224 --max-tokens 16 --out $R/warm.json | tail -1
# lone stream: decode rate (224-token prompt, 256 new) and TTFT of the longest prompt alone
if [ -z "$CH_ONLY" ]; then
$BN --conc 1 --lens 224 --max-tokens 256 --rounds 2 --salt 190 --out $R/c1_long.json
$BN --conc 1 --lens 1952 --rounds 3 --salt 107 --out $R/c1_1952.json
$BN --conc 1 --lens 704 --rounds 3 --salt 114 --out $R/c1_704.json
# the mixed load: 8 streams, 224 / 704 / 1312 / 1952-token prompts submitted together, 64 new tokens (greedy: texts must match across variants)
$BN --conc 8 --lens 224,704,1312,1952 --rounds 3 --salt 201 --out $R/mix_c8.json
# decoding streams under prompt arrivals
python3 $T/engine_stall_load.py --text-dir $W/corpus --out $R/stag.json --rounds 2 --salt 700
fi
# cancel mid-prefill (decode streams running, a 1952-token request closed inside its prefill, a queued one must run exact on the freed row)
[ -n "$CH_CANCEL" ] && python3 $T/engine_cancel_prefill.py --text-dir $W/corpus --out $R/cancel_prefill.json
# decode-bound (no prefill pressure): aggregate must not regress
[ -z "$CH_ONLY" ] && $BN --conc 8 --lens 224 --max-tokens 256 --rounds 2 --salt 308 --out $R/long_c8.json
curl -s http://127.0.0.1:18080/metrics > $R/metrics_end.json
kill $SRV; wait $SRV 2>/dev/null
cp -r $R $LOOP_OUT/res_$V$([ $PLAN = serve2 ] && echo _b2)
cp $OUT/server.log $LOOP_OUT/res_$V$([ $PLAN = serve2 ] && echo _b2)/server.log
echo "variant $V done"
