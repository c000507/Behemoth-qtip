#!/bin/bash
# Qwen4-35B-A3B benchmark + validation harness (TP2, 2 x R9700, .229). One entry point:
#
#   run.sh OUT [phase ...]
#
# phases (default: gpuinfo prefill decode accept mtpid quality server):
#   gpuinfo  GPU clocks / temps / memory, worker binary md5, git head, switch set
#   prefill  cold prefill tok/s at 1k/4k/8k/32k/128k and 512/2048-row tails, chunk 512/2048/4096 (qwen_eval --bench-tail)
#   profile  rocprofv3 kernel traces: one 2048-row prefill pass at ctx 0 and 32k, decode B=1/16 (tables via
#            qwen4_pf_profile.py / decode_profile.py)
#   decode   step ms for plain and MTP k=1/2/3 at B=1/2/4/8/16, ctx 1k/8k/32k/100k, distinct rows (QBENCH_DISTINCT=64),
#            Q4B_REPS processes (median + spread in results.md), GPU clocks/temps sampled every 5 s
#   accept   real-text MTP acceptance per draft depth (k=3, greedy) for code / prose / json / tool / 32k chat prompts
#   mtpid    MTP greedy == plain greedy at k=1/2/3 for B=2/4/8/16 (distinct 1.5k-6k prompts); plain batch-test B=8/16/24
#   quality  serve-ppl gates, ppl + KLD/top-1 (FULL vs safe stack) on prose / wiki / code / pg19-40k, prefix-cache tests,
#            split test, batch test, kernel unit tests
#   server   test server (prod flags) on Q4B_PORT: e2e agent load at 1/4/8/16/32 streams (TTFT, ITL p50/p95/p99), cold
#            prompts, mixed prefill + decode, single stream, tools / structured outputs / tool streaming / vision / needle
#   kld      the ppl + KLD part of quality alone
#   policy   test server per MTP policy (plain, adaptive k<=2, adaptive k<=3, fixed k=1/2/3): e2e agent load 1/4/8/16
#   e2e      perf-only server run (agent / cold / mixed load, single stream, needle 32k/100k); Q4B_SRV_CHUNK sets --chunk
#   soak     test server, soak.py for Q4B_SOAK_MIN minutes
#
# The GPUs must be free (no server on them). env:
#   Q4B_TREE   source tree with runtime/build-rocm (default: this script's tree)
#   Q4B_MODEL  model dir (default /mnt/nvme/models/Qwen4-35B-A3B-FP8-mtp2)
#   Q4B_DATA   bench data (make_data.py; default /mnt/nvme/q4r2/data)    Q4B_D0  old gate data (default /mnt/nvme/q4/data)
#   Q4B_STACK  full | safe: the switch set exported to every GPU run (full = the prod srv_full.sh set)
#   Q4B_EXTRA_ENV  "VAR=val ..." exported after the stack (A/B of new switches)
#   Q4B_HOT  marker file: no engine / server starts once it exists    Q4B_REPS (5)  Q4B_PY (/mnt/nvme/q4/venv/bin/python)  Q4B_PORT (8031)  Q4B_SOAK_MIN (30)  Q4B_SRV_EXTRA (extra server args)
# Writes OUT/*.log and OUT/results.md (summarize.py OUT).
set -u
OUT=$(realpath -m "$1"); shift
PHASES=${*:-gpuinfo prefill decode accept mtpid quality server}
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=${Q4B_TREE:-$(cd "$HERE/../../.." && pwd)}
B=$TREE/runtime/build-rocm
QE=$B/qwen_eval
WK=$B/qwen_worker
MODEL=${Q4B_MODEL:-/mnt/nvme/models/Qwen4-35B-A3B-FP8-mtp2}
DATA=${Q4B_DATA:-/mnt/nvme/q4r2/data}
D0=${Q4B_D0:-/mnt/nvme/q4/data}
PY=${Q4B_PY:-/mnt/nvme/q4/venv/bin/python}
PORT=${Q4B_PORT:-8031}
REPS=${Q4B_REPS:-5}
STACK=${Q4B_STACK:-full}
FULL="QWEN4_AR_FUSED=1 QWEN4_HC_FUSE=1 QWEN4_MOE_FUSE=1 QWEN4_COMB_FUSE=1 Q4_GU16=1 QWEN4_FP8_LIN=all QWEN4_HC_QUANT=1 QWEN4_HC_FP8=1 QWEN4_AR_LL=1 QWEN4_DRAFT_VOCAB=61440 QWEN4_QKVZ_BA=1"
SAFE=""
mkdir -p "$OUT"
for v in $(env | grep -oE '^(QWEN4?_[A-Z0-9_]+|Q4_[A-Z0-9_]+)='); do unset "${v%=}"; done
if [ "$STACK" = full ]; then export $FULL; fi
[ -n "${Q4B_EXTRA_ENV:-}" ] && export ${Q4B_EXTRA_ENV}
COM="--model $MODEL --gpus 0,1 --tp --kv fp8"
QE_BIN=$QE
# every engine process goes through a launcher: Q4B_COOL idle seconds first (power / thermal cool-down between back-to-back loads),
# and nothing starts once the Q4B_HOT marker file exists (a temperature guard writes it)
printf '#!/bin/bash\n[ -f "%s" ] && { echo "HOT marker: not starting" >&2; exit 99; }\nsleep %s\nexec %s "$@"\n' "${Q4B_HOT:-/nonexistent}" "${Q4B_COOL:-0}" "$QE_BIN" > "$OUT/.qe_launch"
chmod +x "$OUT/.qe_launch"; QE=$OUT/.qe_launch
log() { echo "[$(date +%T)] $*" | tee -a "$OUT/run.log"; }
envline() { env | grep -E '^(QWEN4?_|Q4_|QBENCH)' | sort | tr '\n' ' '; }

gpusample() {  # background sampler: clocks / hotspot temp / power every 5 s (amd-smi)
  while :; do echo "== $(date +%T)"; gpustat; sleep 5; done
}
gpustat() {
  amd-smi metric -c -t -p 2>/dev/null | awk '/^GPU:/{g=$2} /GFX_0:/{f=1} /MEM_0:/{m=1}
    /^ *CLK:/&&f{print "gpu"g" sclk "$2; f=0} /^ *CLK:/&&m{print "gpu"g" mclk "$2; m=0}
    /HOTSPOT:/{print "gpu"g" hotspot "$2} /SOCKET_POWER:/{print "gpu"g" power "$2}'
}

srv_start() {  # srv_start TAG [server args...]: test server with the prod flags (+ args)
  local tag=$1; shift
  [ -f "${Q4B_HOT:-/nonexistent}" ] && { log "HOT marker: server $tag not started"; return 1; }
  sleep "${Q4B_COOL:-0}"
  nohup "$PY" "$TREE/runtime/tools/qwen_openai_server.py" --worker "$WK" --model "$MODEL" --gpus 0,1 --tp --host 0.0.0.0 --port "$PORT" \
    --max-context 200000 --max-seqs 16 --kv fp8 --chunk ${Q4B_SRV_CHUNK:-512} --prefix-cache 1 --prefix-cache-host-gb 64 --decode-prefill-cost 1024 --feed-max 0 \
    --name qwen4-35b-a3b --vision-threads 24 ${Q4B_SRV_EXTRA:-} "$@" > "$OUT/srv_$tag.log" 2>&1 < /dev/null &
  SRV_PID=$!
  for i in $(seq 300); do grep -q -E "serving|Traceback" "$OUT/srv_$tag.log" && break; kill -0 $SRV_PID 2>/dev/null || break; sleep 2; done
  sleep 3
  if ! curl -s -m 5 "http://127.0.0.1:$PORT/health" > /dev/null; then log "server $tag did not come up"; tail -5 "$OUT/srv_$tag.log"; return 1; fi
  log "server $tag up (pid $SRV_PID): $*"
}
srv_stop() {
  [ -z "${SRV_PID:-}" ] && return
  local W; W=$(pgrep -P $SRV_PID | tr '\n' ' ')
  kill $SRV_PID 2>/dev/null; [ -n "$W" ] && kill $W 2>/dev/null
  for i in $(seq 60); do alive=0; for p in $SRV_PID $W; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  for p in $SRV_PID $W; do kill -0 $p 2>/dev/null && kill -9 $p; done
  SRV_PID=""; sleep 3
}
trap 'srv_stop; [ -n "${GS_PID:-}" ] && kill $GS_PID 2>/dev/null' EXIT

csv() { local p=$1; shift; local s=""; for f in "$@"; do s="${s:+$s,}$p$f.i32"; done; echo "$s"; }

for ph in $PHASES; do
log "phase $ph (stack $STACK; $(envline))"
case $ph in
gpuinfo)
  { echo "date $(date)"; echo "host $(hostname)"; echo "tree $TREE"; (cd "$TREE" && git rev-parse HEAD 2>/dev/null; git -C "$TREE" status --short 2>/dev/null | head -5)
    echo "qwen_eval md5 $(md5sum < $QE_BIN | cut -c1-8) qwen_worker md5 $(md5sum < $WK | cut -c1-8)"; echo "stack $STACK: $(envline)"
    gpustat; amd-smi metric -m 2>/dev/null | grep -E 'GPU:|USED_VRAM'
    pgrep -af '[_]worker --model|[q]wen_openai_server' || echo "no server on the GPUs"; } > "$OUT/gpuinfo.log" 2>&1 ;;
prefill)
  for c in ${Q4B_PF_CHUNKS:-512 2048 4096}; do
    timeout 1500 $QE $COM --chunk $c --max-context 140000 --serve-seqs 2 --mtp --mtp-seqs 2 --bench-file $DATA/pg19_40k.i32 \
      --bench-tail 1024,4096,8192,32768,131072 $([ $c -ge 2048 ] && echo 512,2048 || echo 512) > "$OUT/prefill_c$c.log" 2>&1; log "prefill chunk $c rc $?"
  done ;;
profile)
  P=$OUT/prof; mkdir -p "$P"
  rm -rf "$P/pf"; QWEN_BENCH_NOFORK=1 timeout -k 20 900 rocprofv3 --kernel-trace --output-format rocpd -d "$P/pf" -o run -- \
    $QE $COM --chunk 2048 --max-context 40000 --serve-seqs 2 --mtp --mtp-seqs 2 --bench-file $DATA/pg19_40k.i32 --bench-tail 0,32768 2048 > "$OUT/profile_pf.log" 2>&1
  log "profile prefill rc $?"
  DB=$(find "$P/pf" -name '*.db' | head -1); [ -n "$DB" ] && "$PY" "$TREE/runtime/tools/qwen4_pf_profile.py" "$DB" 8 50 > "$OUT/profile_pf_groups.log" 2>&1
  for Bn in 1 16; do
    rm -rf "$P/dec$Bn"; QBENCH_DISTINCT=64 timeout -k 20 400 rocprofv3 --kernel-trace --output-format rocpd -d "$P/dec$Bn" -o run -- \
      $QE $COM --chunk 512 --max-context 36000 --serve-seqs 17 --mtp --mtp-seqs 16 --bench-file $D0/long0.i32 --bench-ks 0 --bench-ctxs 1024 --bench-batch $Bn --bench-steps 30 \
      > "$OUT/profile_dec$Bn.log" 2>&1; log "profile decode B=$Bn rc $?"
    DB=$(find "$P/dec$Bn" -name '*.db' | head -1); [ -n "$DB" ] && "$PY" "$HERE/decode_profile.py" "$DB" > "$OUT/profile_dec${Bn}_table.log" 2>&1
  done ;;
decode)
  gpusample > "$OUT/decode_gpu.log" 2>&1 & GS_PID=$!
  for r in $(seq $REPS); do
    QBENCH_DISTINCT=64 timeout 1800 $QE $COM --chunk 2048 --max-context 104000 --serve-seqs 17 --mtp --mtp-seqs 16 --mtp-k 3 --bench-file $D0/long0.i32 \
      --bench-ks 0,1,2,3 --bench-ctxs 1024,8192,32768,100000 --bench-batch 1,2,4,8,16 --bench-steps 40 > "$OUT/decode_r$r.log" 2>&1
    log "decode rep $r rc $?"
  done
  kill $GS_PID 2>/dev/null; GS_PID="" ;;
accept)
  timeout 2400 $QE $COM --chunk 2048 --max-context 34000 --serve-seqs 5 --mtp --mtp-seqs 4 --mtp-k 3 --batch-test-gen 192 \
    --mtp-test 4 $(csv $DATA/mtp_code 0 1 2 3) --mtp-test 4 $(csv $DATA/mtp_prose 0 1 2 3) --mtp-test 4 $(csv $DATA/mtp_json 0 1 2 3) \
    --mtp-test 4 $(csv $DATA/mtp_tool 0 1 2 3) --mtp-test 2 $(csv $DATA/mtp_chat32k 0 1) > "$OUT/accept_k3.log" 2>&1
  log "accept rc $?" ;;
mtpid)
  for k in 1 2 3; do
    timeout 2400 $QE $COM --chunk 2048 --max-context 8192 --serve-seqs 17 --mtp --mtp-seqs 16 --mtp-k $k --batch-test-gen 96 \
      --mtp-test 2 $(csv $DATA/mixed 0 1) --mtp-test 4 $(csv $DATA/mixed 2 3 4 5) --mtp-test 8 $(csv $DATA/mixed 0 1 2 3 4 5 6 7) \
      --mtp-test 16 $(csv $DATA/mixed 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15) > "$OUT/mtpid_k$k.log" 2>&1
    log "mtpid k=$k rc $?"
  done
  for n in 8 16 24; do
    timeout 900 $QE $COM --chunk 512 --max-context 8192 --serve-seqs 25 --batch-test-gen 64 --batch-test $n $D0/long0.i32 > "$OUT/btest_$n.log" 2>&1
    log "batch-test $n rc $?"
  done ;;
quality)
  timeout 300 $QE $COM --chunk 512 --max-context 8192 --serve-seqs 4 --mtp --mtp-seqs 4 --serve-ppl 16 160 1 $D0/prose0.i32 > "$OUT/q_sp_short.log" 2>&1
  timeout 600 $QE $COM --chunk 512 --max-context 8192 --serve-seqs 4 --mtp --mtp-seqs 4 --serve-ppl 4007 254 1 $D0/long0.i32 > "$OUT/q_sp_long.log" 2>&1
  timeout 900 $QE $COM --chunk 512 --max-context 8192 --serve-seqs 4 --serve-ppl 16 1500 1 $D0/long0.i32 > "$OUT/q_sp_1500.log" 2>&1
  log "serve-ppl done"
  for st in full safe; do
    for f in $D0/prose0 $DATA/wiki16k $DATA/code16k $DATA/pg19_40k; do
      n=$(basename $f)
      if [ $st = full ]; then E="$FULL ${Q4B_EXTRA_ENV:-}"; else E="${Q4B_SAFE_ENV:-}"; fi
      env -u QWEN4_AR_FUSED -u QWEN4_HC_FUSE -u QWEN4_MOE_FUSE -u QWEN4_COMB_FUSE -u Q4_GU16 -u QWEN4_FP8_LIN -u QWEN4_HC_QUANT -u QWEN4_HC_FP8 \
        -u QWEN4_AR_LL -u QWEN4_DRAFT_VOCAB -u QWEN4_QKVZ_BA $E QWEN_DUMP_TOP=$OUT/dump_${st}_$n.bin \
        timeout 1200 $QE $COM --chunk 2048 --max-context 42000 --ppl $f.i32 > "$OUT/q_ppl_${st}_$n.log" 2>&1
      log "ppl $st $n rc $?"
    done
  done
  for f in prose0 wiki16k code16k pg19_40k; do
    [ -f $OUT/dump_safe_$f.bin ] && [ -f $OUT/dump_full_$f.bin ] && "$PY" "$HERE/kld.py" $OUT/dump_safe_$f.bin $OUT/dump_full_$f.bin "full-vs-safe $f" >> "$OUT/q_kld.log" 2>&1
    for st in safe full; do
      [ -f $DATA/ref_$f.bin ] && [ -f $OUT/dump_${st}_$f.bin ] && "$PY" "$HERE/kld.py" $DATA/ref_$f.bin $OUT/dump_${st}_$f.bin "$st-vs-fp32ref $f" >> "$OUT/q_kld.log" 2>&1
    done
  done
  rm -f $OUT/dump_*.bin
  timeout 1500 $QE $COM --chunk 512 --max-context 24000 --serve-seqs 6 --batch-test-gen 24 --mtp --mtp-seqs 8 --mtp-k 2 \
    --prefix-test 1500 700 $D0/long0.i32 --prefix-test 3000 2100 $D0/long0.i32 --prefix-test 20000 13000 $DATA/pg19_40k.i32 > "$OUT/q_prefix.log" 2>&1; log "prefix rc $?"
  timeout 900 $QE $COM --chunk 2048 --max-context 16384 --serve-seqs 4 --bench-file $DATA/wiki16k.i32 --split-test 6000 > "$OUT/q_split.log" 2>&1; log "split rc $?"
  timeout 900 $B/qwen4_kernel_tests > "$OUT/q_ktests.log" 2>&1; log "kernel tests rc $?"
  [ -x $B/qwen4_sparse_tests ] && { timeout 900 $B/qwen4_sparse_tests > "$OUT/q_stests.log" 2>&1; log "sparse tests rc $?"; } ;;
server)
  srv_start main --mtp --mtp-seqs 16 --mtp-max 0 --mtp-k 2 || continue
  SO=$TREE/runtime/tests/qwen4_structured
  "$PY" "$HERE/e2e_load.py" --port $PORT --scenario agent --conc 1,4,8,16,32 --prefix-tokens 8000 --max-tokens 256 --reqs 2 --json "$OUT/e2e_agent.json" > "$OUT/e2e_agent.log" 2>&1
  "$PY" "$HERE/e2e_load.py" --port $PORT --scenario cold --conc 1,4 --prefix-tokens 16000 --max-tokens 64 --reqs 2 > "$OUT/e2e_cold.log" 2>&1
  "$PY" "$HERE/e2e_load.py" --port $PORT --scenario mixed --conc 8 --prefix-tokens 8000 --max-tokens 256 --inject-tokens 16000 --mixed-s 60 > "$OUT/e2e_mixed.log" 2>&1
  "$PY" $SO/decode_rate.py 3 $PORT > "$OUT/s_rate.log" 2>&1
  for n in 1 4 16; do "$PY" /mnt/nvme/q27_fp8/loadtest.py --port $PORT -n $n --max-tokens 256 --model qwen4-35b-a3b --temperature 0 > "$OUT/s_load$n.log" 2>&1; done
  log "server perf done"
  (cd $SO && "$PY" $TREE/runtime/tools/qwen_tool_test.py --url http://127.0.0.1:$PORT/v1 --openai > "$OUT/s_tools.log" 2>&1)
  (cd $SO && "$PY" so_test.py --port $PORT --n 2 > "$OUT/s_so.log" 2>&1)
  (cd $SO && "$PY" tool_stream_test.py --port $PORT --only long,openai,parallel,think,so > "$OUT/s_tstream.log" 2>&1)
  (cd $SO && "$PY" mm_test.py --port $PORT > "$OUT/s_mm.log" 2>&1)
  "$PY" "$HERE/needle.py" --port $PORT --data $DATA --tokens 8000,32000,100000,180000 > "$OUT/s_needle.log" 2>&1
  grep -h "MTP\|accept" "$OUT/srv_main.log" | tail -3 > "$OUT/s_mtp_stats.log"
  log "server tests done"
  srv_stop ;;
e2e)  # perf-only server run (e.g. Q4B_SRV_CHUNK=2048 / switch A/B): agent load, cold prompts, mixed load, single stream
  srv_start e2e --mtp --mtp-seqs 16 --mtp-max 0 --mtp-k 2 || continue
  grep -h "KV pool\|serving" "$OUT/srv_e2e.log" | head -2 > "$OUT/e2e_pool.log"
  "$PY" "$HERE/e2e_load.py" --port $PORT --scenario agent --conc 1,4,8,16,32 --prefix-tokens 8000 --max-tokens 256 --reqs 2 > "$OUT/e2e_agent.log" 2>&1
  "$PY" "$HERE/e2e_load.py" --port $PORT --scenario cold --conc 1,4 --prefix-tokens 16000 --max-tokens 64 --reqs 2 > "$OUT/e2e_cold.log" 2>&1
  "$PY" "$HERE/e2e_load.py" --port $PORT --scenario mixed --conc 8 --prefix-tokens 8000 --max-tokens 256 --inject-tokens 16000 --mixed-s 60 > "$OUT/e2e_mixed.log" 2>&1
  "$PY" $TREE/runtime/tests/qwen4_structured/decode_rate.py 3 $PORT > "$OUT/s_rate.log" 2>&1
  "$PY" "$HERE/needle.py" --port $PORT --data $DATA --tokens 32000,100000 > "$OUT/s_needle.log" 2>&1
  srv_stop; log "e2e done" ;;
kld)  # ppl + KLD / top-1 (FULL vs safe, both vs the CPU fp32 reference where present)
  for st in full safe; do
    for f in $D0/prose0 $DATA/wiki16k $DATA/code16k $DATA/pg19_40k; do
      n=$(basename $f)
      if [ $st = full ]; then E="$FULL ${Q4B_EXTRA_ENV:-}"; else E="${Q4B_SAFE_ENV:-}"; fi
      env -u QWEN4_AR_FUSED -u QWEN4_HC_FUSE -u QWEN4_MOE_FUSE -u QWEN4_COMB_FUSE -u Q4_GU16 -u QWEN4_FP8_LIN -u QWEN4_HC_QUANT -u QWEN4_HC_FP8 \
        -u QWEN4_AR_LL -u QWEN4_DRAFT_VOCAB -u QWEN4_QKVZ_BA $E QWEN_DUMP_TOP=$OUT/dump_${st}_$n.bin \
        timeout 1200 $QE $COM --chunk 2048 --max-context 42000 --ppl $f.i32 > "$OUT/q_ppl_${st}_$n.log" 2>&1
      log "ppl $st $n rc $?"
    done
  done
  for f in prose0 wiki16k code16k pg19_40k; do
    [ -f $OUT/dump_safe_$f.bin ] && [ -f $OUT/dump_full_$f.bin ] && "$PY" "$HERE/kld.py" $OUT/dump_safe_$f.bin $OUT/dump_full_$f.bin "full-vs-safe $f" >> "$OUT/q_kld.log" 2>&1
    for st in safe full; do
      [ -f $DATA/ref_$f.bin ] && [ -f $OUT/dump_${st}_$f.bin ] && "$PY" "$HERE/kld.py" $DATA/ref_$f.bin $OUT/dump_${st}_$f.bin "$st-vs-fp32ref $f" >> "$OUT/q_kld.log" 2>&1
    done
  done
  rm -f $OUT/dump_*.bin
  ;;
policy)
  for pol in plain a2 a3 f1 f2 f3; do
    case $pol in plain) A="";; a2) A="--mtp --mtp-seqs 16 --mtp-max 0 --mtp-k 2";; a3) A="--mtp --mtp-seqs 16 --mtp-max 0 --mtp-k 3";;
      f1) A="--mtp --mtp-seqs 16 --mtp-max 64 --mtp-k 1";; f2) A="--mtp --mtp-seqs 16 --mtp-max 64 --mtp-k 2";; f3) A="--mtp --mtp-seqs 16 --mtp-max 64 --mtp-k 3";; esac
    srv_start pol_$pol $A || continue
    "$PY" "$HERE/e2e_load.py" --port $PORT --scenario agent --conc 1,4,8,16 --prefix-tokens 8000 --max-tokens 256 --reqs 2 > "$OUT/policy_$pol.log" 2>&1
    grep -h "MTP" "$OUT/srv_pol_$pol.log" | tail -1 >> "$OUT/policy_$pol.log"
    srv_stop; log "policy $pol done"
  done ;;
soak)
  srv_start soak --mtp --mtp-seqs 16 --mtp-max 0 --mtp-k 2 || continue
  "$PY" "$HERE/soak.py" --port $PORT --minutes ${Q4B_SOAK_MIN:-30} --workers 20 --log "$OUT/soak.log" > /dev/null 2>&1
  grep -c -i "nan\|error\|fault" "$OUT/srv_soak.log" > "$OUT/soak_srv_errors.log"
  srv_stop; log "soak done" ;;
*) log "unknown phase $ph" ;;
esac
done
"$PY" "$HERE/summarize.py" "$OUT" > "$OUT/results.md" 2>&1
log "results: $OUT/results.md"
