# Qwen4-35B-A3B NVFP4 (routed experts) — checkpoint, error tables, quality, what is missing

2026-12-12/13, .229. CPU only: **0 s of GPU time**, no Qwen server / q4_worker was started.

## Result in one paragraph

`/mnt/nvme/models/Qwen4-35B-A3B-NVFP4` (and the drop-in `-NVFP4-mtp2`, mirroring `Qwen4-35B-A3B-FP8-mtp2`) hold the
Qwen4-35B-A3B checkpoint with the **30,720 routed-expert matrices of the 40 trunk layers in NVFP4** (4.5 bit/weight) and
everything else unchanged. Disk 60.2 GB -> 46.1 GB; expert bytes 30.0 GiB -> 16.9 GiB (TP2: ~15.0 -> ~8.4 GiB per GPU).
Weight error is uniform (rel. RMSE 0.0857, no outlier tensor). End to end on the CPU reference forward (22k tokens):
teacher-forced NLL +1.0 %, top-1 accuracy 65.2 -> 65.0 %, top-1 agreement with FP8 86.7 %, mean KL 0.22 nat — against a
measurement floor (same weights, bf16-rounded activations) of 91.3 % / 0.11 nat. MTP draft acceptance is unchanged.
**The live q4_worker cannot load it yet** (its Qwen4 expert path is FP8-only); a kernel/loader branch (`nvfp4-q4`) is being
written by another agent against this same on-disk format. A GPTQ pilot shows calibrated NVFP4 would roughly halve the
expert output error; the full GPTQ run did not fit the time box.

## What was quantised (and why not more)

Tensor families of the FP8 checkpoint (56.0 GiB of tensors):

| family | tensors | source format | GiB | NVFP4? |
|---|---:|---|---:|---|
| routed experts, 40 trunk layers (256 x gate/up [512,2048], down [2048,512]) | 30,720 | F8_E4M3 + f32 128x128 block scale | 30.00 | **yes -> 16.88 GiB** |
| n-gram (PLE) table, 128 shards [1250028,128] | 128 | F8_E4M3 + one bf16 scale | 19.07 | no (host/page-cache lookup table, never in VRAM; no GEMM) |
| MTP layer routed experts | 768 | F8_E4M3 + block scale | 0.75 | no by default (`--families experts,mtp_experts` does it; measured neutral, see below) |
| lm_head, embed_tokens | 2 | bf16 | 1.89 | no |
| DeltaNet / sparse-attention projections | ~120 | bf16 | ~2.4 | no (small; bf16 source, runtime re-quantises to fp8 at load) |
| hyper-connection mixers, shared experts, router, norms, vision tower, MTP rest | rest | bf16 | ~1.9 | no |

The expected "57 -> 35-40 GB" does not happen because 19 GiB of the checkpoint is the n-gram table, which is not a GPU
tensor. Only the routed experts are FP8 GEMM weights in this checkpoint; they are 100 % of what NVFP4 can usefully shrink.

`Qwen4-35B-A3B-FP8-new` (shards 31-33, used by `-FP8-mtp2`) differs from the original shards **only in `mtp.*` tensors**
(checked tensor by tensor); the trunk is byte-identical, so both NVFP4 dirs share shards 11-30.

## Format (the project's NVFP4 convention, unchanged)

Same tensor triple as `runtime/tools/qwen_nvfp4_quant.py` / `QwenStage::load_fp4` / the `Qwen3.8-27B-NVFP4-*` checkpoints;
`<base>` = `model.language_model.layers.<L>.mlp.experts.<e>.{gate,up,down}_proj`:

- `<base>.weight_packed` U8 `[m][n/2]`: two e2m1 codes per byte, element 2i in the low nibble, code = sign<<3 | index into {0,.5,1,1.5,2,3,4,6}
- `<base>.weight_scale` F8_E4M3 `[m][n/16]`: one scale per 16 consecutive input (K) elements of a row
- `<base>.weight_global_scale` F32 `[]` = amax(W) / (448*6), per expert matrix; `w = level * scale * global`
- `<base>.weight` and `<base>.weight_scale_inv` are removed. gate/up: packed [512][1024], scale [512][128]; down: packed [2048][256], scale [2048][32].

Source = the dequantised FP8 weights (no bf16 original exists). Block scale = MSE search over the +-2 e4m3 neighbours of
amax/6 (`--scale-mode mse`, the 27B "side_mse" rule). `qwen4_nvfp4_quant.py` is bit-identical to `qwen_nvfp4_quant.py`'s
`nvfp4_quantize` (checked on real experts, all three scale modes); it only adds the Qwen4 tensor walk, shard streaming,
resume, stats and an independent checker.

Directory layout: HF layout kept (`model-000NN-of-00033.safetensors`, updated `model.safetensors.index.json`). Shards
without experts (1-10, 32, 33) and all side files are symlinks to the source; shards 11-31 are rewritten (passthrough
tensors byte-identical). `config.json`: `quantization_config.quant_method` stays `"fp8"` (the n-gram table and MTP experts
are still FP8, existing parsers keep working) plus a `quantization_config.nvfp4` block; `hf_quant_config.json`,
`nvfp4_manifest.json`, `nvfp4_stats.json` (per tensor), `nvfp4_check.json`, `crc32.txt`, `nvfp4_work/` (per-shard records).
The FP8 source dirs were not modified.

| dir | on disk | logical | note |
|---|---:|---:|---|
| `/mnt/nvme/models/Qwen4-35B-A3B-NVFP4` | 21.2 GB | 46.1 GB | from `Qwen4-35B-A3B-FP8` |
| `/mnt/nvme/models/Qwen4-35B-A3B-NVFP4-mtp2` | 2.1 GB | 46.1 GB | from `-FP8-mtp2`; own shard 31, shards 11-30 -> symlinks into `-NVFP4`, 32/33 -> `-FP8-new` |

## Checks

**(a) Format** — `qwen4_nvfp4_quant.py check` (independent numpy dequant with its own e4m3 / e2m1 tables, not the
quantiser's torch path): both dirs OK. 30,720 triples with the right dtype/shape, no stale fp8 tensors, no negative-zero
codes, block scales finite >= 0, no zero block scale, index == shard headers, passthrough tensors byte-identical,
rel. RMSE recomputed from the files agrees with the quantiser's to 1.6e-8.

**(b) Weight reconstruction error vs the dequantised FP8 weights**

| | gate | up | down | all |
|---|---:|---:|---:|---:|
| rel. RMSE mean (MSE scales, shipped) | 0.08567 | 0.08570 | 0.08575 | 0.08571 |
| rel. RMSE min / max | 0.0829 / 0.0864 | 0.0837 / 0.0862 | 0.0848 / 0.0862 | 0.0829 / 0.0864 |
| max abs err / tensor amax, mean / max | 0.057 / 0.147 | 0.056 / 0.126 | 0.068 / 0.143 | |
| plain RTN (amax/6 scale), mean / max | | | | 0.0944 / 0.0954 |

Per layer the mean is 0.0855-0.0858 for every layer and kind (sigma over all tensors 0.00014). The ">5 sigma" list has
8 tensors, 7 of them *below* the mean; the single high one is L39 expert 12 gate at 0.0864. No layer or tensor needs
special handling. Up to 5 % of a tensor's elements sit above 6 x block scale (the MSE search clips on purpose).

**(c) End-to-end quality** — `qwen4_nvfp4_eval.py`: the project's CPU reference `qwen4_ref.py` (fp32 math on the stored
weights, the runtime's gold reference; reproduces the recorded prose0 NLL 2.2981) run teacher-forced on the 16 token
files of `/mnt/nvme/q4/data` (agent tool-call transcripts, code, long prose, capped at 1536 tokens; 22,234 scored
positions; no calibration data was used, so all of it is held out). Reference = `Qwen4-35B-A3B-FP8-mtp2`.

| model | KL(FP8‖model) mean | top-1 agreement | NLL (FP8 2.0541) | top-1 acc (FP8 0.6517) | residual rel. err after L39 | MTP greedy accept (FP8 0.7012) |
|---|---:|---:|---:|---:|---:|---:|
| floor: FP8 weights, bf16-rounded activations | 0.114 | 0.913 | 2.0547 (+0.03 %) | 0.6507 | 0.18 | 0.7044 |
| **NVFP4 experts, MSE scales (shipped, read from the checkpoint files)** | **0.223** | **0.867** | **2.0752 (+1.03 %)** | **0.6498** | 0.28 | 0.7043 |
| NVFP4 experts, plain RTN scales | 0.243 | 0.860 | 2.0807 (+1.29 %) | 0.6467 | 0.30 | 0.7022 |
| NVFP4 only layers 20-39 (path point) | 0.114 | 0.900 | 2.0720 (+0.87 %) | 0.6466 | 0.20 | 0.7050 |

By prompt family (shipped model / floor): code KL 0.018 / 0.006, agreement 0.963 / 0.984, NLL +0.6 %; long prose (lp,
8 prompts) KL 0.156 / 0.049, agreement 0.877 / 0.927, NLL +0.3 %; agent transcripts KL 0.58 / 0.40, agreement
0.76 / 0.82, NLL +1.6 %.

How to read it: this model is chaotic under any perturbation — rounding activations to bf16 alone moves 8.7 % of the
argmaxes and changes the routed expert set of 33 % of the (token, layer) pairs (router top-8 sets and the sparse
attention block selection are discrete). KL and agreement therefore mostly measure "a different but equally good
trajectory"; the systematic cost is the NLL / accuracy column: **about +1 % NLL, -0.2 pt top-1 accuracy**. NVFP4 is
about 2x the floor in KL and about 1.5x in argmax flips. The MSE scale search is worth keeping (NLL +1.03 % vs +1.29 %).
Quantising only layers 20-39 does not buy much NLL (+0.87 %), so a partial-layer plan like the 27B A41/G37 is not the
obvious lever here; calibration is (below).

MTP: the draft head reads the trunk state, so its logits move as much as the trunk's (KL 0.22), but **greedy draft
acceptance is unchanged** (0.701 -> 0.704). MTP experts in NVFP4 as well (3 prompts, 2,986 positions): acceptance
0.6651 (FP8 MTP experts) vs 0.6641, MTP KL 0.263 vs 0.265 — neutral, saves 0.33 GiB; left FP8 by default as planned.

Not measured: the real W8A8 runtime path (fp8 activations, TP2) with these weights, sampling-level behaviour (tool-call
tests, long generations, premature EOS), vision inputs, contexts beyond 1536 tokens.

**(d) q4_worker** — cannot load this checkpoint today. `runtime/qwen4/qwen4_pack.cpp::pack_experts` and
`qwen4_spec.cpp` require `<expert>.weight` F8_E4M3 + `weight_scale_inv`; `src/qwen4_moe.hip` has FP8 kernels only. The
existing W4A8 code (`Linear.fp4`, `load_fp4`, `q_w4a8_*`) serves the dense Qwen3.x linears, not the packed Qwen4 expert
blob. Not attempted here (no new GPU kernel in this task, no worker start allowed). The checkpoint was verified through
the CPU reference only.

## GPTQ pilot (calibrated NVFP4): works, not run in full

Calibration set built on the box (`/mnt/nvme/q4nvfp4_work/calib`, 109 windows x 2048 tokens = 223k tokens: 44 wiki,
22 pg19, 18 GM-CoT chat, 15 code, 10 tool-call transcripts; the code file behind the held-out prompts excluded; nothing
copied off the machine). `qwen4_nvfp4_capture.py` records the MoE input rows and router choices on the CPU reference;
`qwen4_nvfp4_gptq_pilot.py` runs the project's solver (`qwen_nvfp4_gptq.gptq_nvfp4`, unmodified) per expert and scores
the **expert output** `down(silu(gate x) * up x)` on held-out windows (every 6th window: 38.9k tokens; calib 184k).

Layers 0, 2, 3, 33 experts spread over the routing-frequency range: held-out expert-output squared error with the
shipped MSE-RTN is 0.7-1.9 % (rel. RMS ~10-14 %); GPTQ / RTN ratio:

| calib rows of the expert | experts | held-out ratio (median, range) |
|---|---:|---|
| < 2,000 | 7 | 0.70 (0.23 - 1.32): overfits, two experts get worse |
| 2,000 - 10,000 | 20 | 0.58 (0.15 - 0.88) |
| > 10,000 | 6 | 0.63 (0.25 - 0.65) |

(GPTQ raises the plain weight rel. RMSE from 0.086 to ~0.11 while lowering the output error, as on the 27B.) So GPTQ roughly halves the per-expert output error once an expert has >= ~2k calibration rows; below that it must fall
back to RTN. With 184k tokens the median expert has only 3.4-4.7k rows (routing is skewed: min 1, max 51k), so a full
run wants >= ~500k calibration tokens. Cost on this box, CPU only: capture ~100-250 s per 2048-token window for 40
layers (the reference re-reads every expert) -> hours; solve ~3-4 s per expert at 6 threads (10,240 experts -> ~1 h on
all cores). That did not fit the 3 h box next to the evaluation, so **no GPTQ checkpoint was written**. The right way is
Hessian capture inside the GPU runtime (the 27B route, `qwen_nvfp4_sweep --hess`), per expert on the routed rows.

## What a q4_worker loader / kernel needs

- Detect per layer: `...experts.0.gate_proj.weight_packed` present -> NVFP4 layer, else FP8 (MTP layer stays FP8 in these
  dirs; `config.quantization_config.nvfp4.families` says which families were converted).
- `qwen4_spec.cpp` expected-tensor list: for NVFP4 layers expect `weight_packed` U8 [I][H/2] / `weight_scale` F8_E4M3
  [I][H/16] / `weight_global_scale` F32 [] for gate/up and [H][I/2] / [H][I/16] / [] for down, instead of `weight` +
  `weight_scale_inv`.
- TP2 sharding as for FP8: gate/up are row slices [r*256, +256) (rows are independent in this format); down is a column
  slice [r*256, +256) = 128 packed bytes and 16 scale bytes per row (256 % 16 == 0, windows stay whole). Global scales are
  per expert and per matrix (gate and up differ: a fused gate|up operand needs two scales per expert).
- Device bytes per layer and rank: 256 experts x (2*256*2048 + 2048*256) x 0.5625 B = 216 MiB instead of 384 MiB;
  40 layers: 8.4 GiB instead of 15.0 GiB per GPU (-6.6 GiB), MTP layer +0.375 GiB FP8 unchanged.
- Arithmetic (no FP4 hardware on gfx1201): the 27B W4A8 scheme applies — e2m1 codes are exact e4m3 values, so the fp8
  WMMA runs on the nibble-expanded codes, the e4m3 window scale (per 16 K columns, per output row) multiplies the fp32
  WMMA result, activation block scale x global scale once per 128-column block. Extra work vs FP8 per weight byte read:
  nibble unpack + one fp32 multiply per 16-column window.
- Expected gain (estimates from `docs/QWEN4_STATUS.md` roofline numbers, not measured): decode B=1 reads 8 experts x
  1.57 MB x 40 layers = ~0.50 GB of expert bytes per GPU per step -> 0.28 GB, i.e. ~0.35 ms of a 6.84 ms step at
  640 GB/s (~5 %) if the kernel stays bandwidth-bound; B=16 (~73 experts per layer) 4.6 -> 2.6 GB, ~3 ms of 16.6 ms
  (~19 %). On the 27B mixed checkpoint (G37, layers >= 37 in NVFP4) the W4A8 kernels ended at about +17-22 % decode and -3 % prefill vs FP8. The certain gain is memory:
  6.6 GiB per GPU for KV / prefix cache / batch.
- Gates to run once it loads: `qwen4_ref_check`-style KLD of the runtime vs the CPU reference on this checkpoint,
  serve-ppl A/B vs FP8, tool test, MTP acceptance, prefix-cache and batch tests (the G37 gate list).

## How to reproduce / use

```
P=/mnt/nvme/q4/venv/bin/python; T=runtime/tools; M=/mnt/nvme/models
$P $T/qwen4_nvfp4_quant.py quantize --src $M/Qwen4-35B-A3B-FP8 --dst $M/Qwen4-35B-A3B-NVFP4 --families experts --scale-mode mse --workers 10 --threads 6
$P $T/qwen4_nvfp4_quant.py quantize --src $M/Qwen4-35B-A3B-FP8-mtp2 --dst $M/Qwen4-35B-A3B-NVFP4-mtp2 --reuse $M/Qwen4-35B-A3B-NVFP4
$P $T/qwen4_nvfp4_quant.py check --src $M/Qwen4-35B-A3B-FP8 --dst $M/Qwen4-35B-A3B-NVFP4
$P $T/qwen4_nvfp4_quant.py crc --dst $M/Qwen4-35B-A3B-NVFP4
$P $T/qwen4_nvfp4_eval.py --ref-tools $T --ref $M/Qwen4-35B-A3B-FP8-mtp2 --cand nvfp4=$M/Qwen4-35B-A3B-NVFP4-mtp2 --cand floor=floor \
   --ids /mnt/nvme/q4/data/*.i32 --max-tokens 1536 --mtp --out res.json;  python3 $T/qwen4_nvfp4_eval_summary.py res.json
```
Quantisation takes ~8 min on .229 (10 workers), check ~10 min under load, eval ~18 min per prompt for 5 forwards (run 4 groups in
parallel; do not oversubscribe the 64 threads). In Python, `qwen4_nvfp4_quant.nvfp4_dequant(packed, scale, global)`
gives the fp32 weights; `qwen4_nvfp4_eval.make_model(qwen4_ref, DIR)` gives a CPU reference model on an NVFP4 dir.

Work dir on .229: `/mnt/nvme/q4nvfp4_work` (tools, logs, `eval/*.json`, `pilot_L*.json`, `calib/` token windows).

## Recommended next steps

1. Land the `nvfp4-q4` loader + kernels, load `Qwen4-35B-A3B-NVFP4-mtp2` on a non-production port, run the gate list.
2. GPTQ with GPU Hessian capture per (layer, expert) on >= 500k mixed tokens, RTN fallback for experts with < 2k rows;
   re-run this evaluation (target: NLL delta < +0.5 %, agreement near the 0.91 floor).
3. Only if VRAM is still short: MTP experts to NVFP4 (measured neutral on 3 prompts, -0.33 GiB in total).
