# Qwen4-35B-A3B kernels (branch qwen4-kernels)

API and layouts: `runtime/include/behemoth/qwen4_kernels.hpp`. Sources: `runtime/src/qwen4_moe.hip`, `qwen4_hc.hip`; DeltaNet sigmoid gate:
`q_delta_gate_sigmoid(true)` in qwen_batch (16/32 and TP-shard 8/16 heads validated; 27B silu path bit-identical, hashes via `qwen_delta_hash`).
Tests: `qwen4_kernel_tests [delta|hc|router|moe]` (double-precision CPU references from the same quantised operands, invariance checks).
Bench: `qwen4_kernel_bench [moe|ep|hc|all] [layers]` (env BENCH_T, BENCH_PATH=small|big).

## Correctness (random weights, TP2 shard E=256 Il=256, EP rank E=128 Il=512)
- router logits within 1 bf16 ulp of double; top-8 ids exact vs CPU softmax/top-k of the same logits; weights 1e-7.
- plan = counting sort (as per-expert sets), tiles exact, incl. dropped pairs (EP).
- GEMM stages vs double on the same fp8 operands: gate/up <= 9e-4, down <= 4e-3 of max|ref| (bf16 rounding), rms 1e-5; combine < 1.5e-3.
- end to end vs exact-weight double without activation quantisation: rms 4.0-4.6 % (the cost of dynamic fp8 activations, same as the 27B W8A8).
- token rows bit-identical across batch sizes/tile shapes (T=8 vs rows of T=48); EP rank0+rank1 partials = full result within bf16 rounding.
- HC: xn/mixed/inj/write within 1 bf16 ulp (mixed rms 1e-5).

## Performance (R9700, weights cycled over 4 layers to defeat the MALL, HIP-graph whole layer incl. router/quant/shared/combine)
MoE layer, TP2 shard (per GPU): T=1 48 us, 4 125, 8 198, 16 314, 32 468, 64 640, 128 787, 512 919, 2048 1467, 4096 2066 us.
GateUp+down streaming: 365 GB/s at T=1 (latency bound, 14 MB), 520 at T=8, 565-585 at T=16..128 (HBM peak ~640); prefill 2048/4096:
345/270 GB/s-equivalent = 50/77 TF/s fp8 (still memory + tile bound; the dense 205 TF/s kernel is not reached: Il=256 means K=2 blocks).
EP rank (128 experts Il=512 + shared): equal or slightly slower at every T (T=1 63 vs 48 us) and imbalance-prone.
HC (read + write per module): T=1 28 us, 64 63 us, 2048 523 us (read 356, write 179): the 2048 case is the next target (xn GEMM).

## TP2 vs expert-parallel
Activations are replicated on both GPUs (HC input), so EP needs no dispatch: each rank computes its local experts from replicated x and
one all-reduce of the [T,2048] partial follows - the same communication as TP2. EP only differs in load balance: at B=1 the busier rank
streams max(k, 8-k) experts of full size (~7.7 MB vs 6.3 MB per layer, +25 %), TP2 always streams half of every active expert.
Recommendation: TP2 (shard Il 512 -> 256). EP is supported by the kernels (ep_base/ep_n, with_shared) if ever needed.
