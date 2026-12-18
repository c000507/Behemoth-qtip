#!/bin/bash
# Host-side checks of the Neuron serving code without NeuronCores or the Neuron SDK (g++ only), on the CPU fake model
# (fake_model.cpp) in place of neuron_model.cpp:
#   neuron_engine_test   structured outputs / tool calls through neuron_engine.cpp: validity, speculation, preemption,
#                        prefix cache (runs it)
#   inkling_tools_test   the Inkling 2 tool-call format through the parser and the call grammar (runs it)
#   prefix_state_test    the prefix cache of recurrent models (state snapshots) on the fake model in recurrent mode (runs it)
#   glm_model_test       the GLM-5.3 runtime (glm_model.cpp itself) on a host-only fake Neuron runtime (fake_nrt/): launch
#                        plan, residual ping-pong, page tables, KDA slots / spill / restore / drop, buckets, head rows (runs it)
#   direct_engine_test   the direct-NEFF backend (direct_model.cpp + tools/direct_worker.py --fake) behind the real engine:
#                        row allocation, chunked prompts, greedy device tokens vs the logits path, cancellation, leaks, restart (runs it)
#   neuron_server_fake   the HTTP server (runtime/src/server.cpp + llama_text.cpp) on the fake model, for curl tests
#                        against a real tokenizer:  BEHEMOTH_NEURON_NEFF_DIR=/tmp neuron_server_fake --model DIR
#   structured_bench     mask exactness and per-token constraint cost on a checkpoint's BPE vocabulary:
#                        structured_bench MODEL_DIR [walks]
#   request_metrics_test.sh  the per-request `request_metrics` stderr line and `timings` through neuron_server_fake (runs it)
#   qwen_tools_test.sh   Qwen-format tool calling through neuron_server_fake on a Qwen3.5 tokenizer directory (runs it
#                        when BEHEMOTH_QWEN_TOKENIZER names one; skipped otherwise)
#   neuron/cpp/host_test.sh OUTDIR
set -e
OUT=${1:-build-host}; mkdir -p "$OUT/srv"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
R=$ROOT/runtime
CORE="$R/src/qtip.cpp $R/src/checkpoint.cpp $R/src/attention.cpp $R/src/scheduler.cpp $R/src/cache.cpp $R/src/sampling.cpp $R/src/prefix_cache.cpp"
TEXT="$R/src/reasoning.cpp $R/src/protocol.cpp $R/src/gbnf.cpp $R/src/json_schema.cpp $R/src/constraint.cpp $R/src/tools.cpp"
FLAGS="-std=c++20 -O2 -fopenmp -pthread -Wall -I$R/include -I$ROOT/third_party -I$ROOT/glm53/include -DBOOST_ERROR_CODE_HEADER_ONLY"
for f in $CORE $TEXT "$ROOT/neuron/cpp/neuron_engine.cpp" "$ROOT/neuron/cpp/fake_model.cpp" "$ROOT/neuron/cpp/neuron_engine_test.cpp" "$ROOT/neuron/cpp/prefix_state_test.cpp" "$ROOT/neuron/cpp/inkling_tools_test.cpp" \
         "$R/src/server.cpp" "$R/src/sorted_layout.cpp" "$R/src/reference_block.cpp" "$ROOT/glm53/src/tokenizer.cpp" \
         "$ROOT/glm53/src/config.cpp" "$ROOT/neuron/cpp/llama_text.cpp" "$R/tools/structured_bench.cpp" "$ROOT/neuron/cpp/direct_model.cpp" "$ROOT/neuron/cpp/direct_only_model.cpp" "$ROOT/neuron/cpp/neuron_engine_cli.cpp"; do
  g++ $FLAGS -c "$f" -o "$OUT/srv/$(basename "$f" .cpp).o" &
done
# glm_model.cpp against the fake runtime headers (fake_nrt/nrt/nrt.h), in its own object directory
mkdir -p "$OUT/glm"
for f in "$ROOT/neuron/cpp/glm_model.cpp" "$ROOT/neuron/cpp/fake_nrt/fake_nrt.cpp" "$ROOT/neuron/cpp/glm_model_test.cpp"; do
  g++ $FLAGS -I"$ROOT/neuron/cpp/fake_nrt" -I"$ROOT/neuron/cpp" -c "$f" -o "$OUT/glm/$(basename "$f" .cpp).o" &
done
for job in $(jobs -p); do wait "$job" || { echo "compile failed"; exit 1; }; done
O=$OUT/srv
LIB="$(for f in $CORE $TEXT; do echo "$O/$(basename "$f" .cpp).o"; done)"
g++ $FLAGS $O/neuron_engine_test.o $O/neuron_engine.o $O/fake_model.o $LIB -o "$OUT/neuron_engine_test"
g++ $FLAGS $O/prefix_state_test.o $O/neuron_engine.o $O/fake_model.o $LIB -o "$OUT/prefix_state_test"
g++ $FLAGS $O/inkling_tools_test.o $LIB -o "$OUT/inkling_tools_test"
g++ $FLAGS "$OUT/glm/glm_model_test.o" "$OUT/glm/glm_model.o" "$OUT/glm/fake_nrt.o" -o "$OUT/glm_model_test"
g++ $FLAGS $O/server.o $O/sorted_layout.o $O/reference_block.o $O/tokenizer.o $O/config.o $O/llama_text.o \
    $O/neuron_engine.o $O/fake_model.o $LIB -lpcre2-8 -o "$OUT/neuron_server_fake"
# the direct-NEFF backend (direct_model.cpp) behind the real engine, driven by tools/direct_worker.py --fake (no libnrt)
g++ $FLAGS $O/neuron_engine_cli.o $O/neuron_engine.o $O/direct_model.o $O/direct_only_model.o $LIB -o "$OUT/neuron_engine_cli_direct"
g++ $FLAGS $O/structured_bench.o $O/tokenizer.o $O/config.o $O/llama_text.o $LIB -lpcre2-8 -o "$OUT/structured_bench"
echo built "$OUT/neuron_engine_test" "$OUT/neuron_server_fake" "$OUT/structured_bench"
"$OUT/neuron_engine_test"
"$OUT/prefix_state_test"
"$OUT/inkling_tools_test"
"$OUT/glm_model_test"
python3 "$ROOT/neuron/tests/direct_engine_test.py" "$OUT/neuron_engine_cli_direct"
"$ROOT/neuron/cpp/request_metrics_test.sh" "$OUT"
"$ROOT/neuron/cpp/qwen_tools_test.sh" "$OUT"
