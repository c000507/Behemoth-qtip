#!/usr/bin/env python3
"""GPTQ pilot for Qwen4 routed experts: is calibrated NVFP4 (the project's solver, qwen_nvfp4_gptq.gptq_nvfp4) better than
the MSE-scale RTN on HELD-OUT activations?  Per sampled expert of a layer: H = X^T X of the calibration rows routed to the
expert (gate / up input), H_d of h = silu(gate x) * (up x) (down input, FP8 gate / up); then on held-out rows the relative
squared error of the gate / up / down outputs and of the whole expert output y = down(silu(gate x) * up x), RTN vs GPTQ.

  qwen4_nvfp4_gptq_pilot.py --tools DIR --model FP8DIR --cap DIR --layer L --experts 24 --heldout-every 6 --out res.json
"""
import argparse, glob, json, os, sys, time
import torch
import torch.nn.functional as F
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument("--tools", required=True); ap.add_argument("--model", required=True); ap.add_argument("--cap", required=True)
ap.add_argument("--layer", type=int, required=True); ap.add_argument("--experts", type=int, default=24)
ap.add_argument("--heldout-every", type=int, default=6); ap.add_argument("--percdamp", type=float, default=0.01)
ap.add_argument("--threads", type=int, default=8); ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(a.threads)
sys.path.insert(0, a.tools)
import qwen_nvfp4_gptq as G
import qwen4_nvfp4_quant as Q4
from safetensors import safe_open
L = a.layer
files = sorted(glob.glob(os.path.join(a.cap, "*.pt")))
Xc, Ic, Xt, It = [], [], [], []
for n, f in enumerate(files):
    d = torch.load(f)
    (Xt if n % a.heldout_every == 0 else Xc).append(d["x"][L].float())
    (It if n % a.heldout_every == 0 else Ic).append(d["idx"][L].long())
Xc, Ic, Xt, It = torch.cat(Xc), torch.cat(Ic), torch.cat(Xt), torch.cat(It)
E = 256
cnt = torch.bincount(Ic.reshape(-1), minlength=E)
cnt_t = torch.bincount(It.reshape(-1), minlength=E)
print(f"layer {L}: calib tokens {Xc.shape[0]}, held-out {Xt.shape[0]}; calib rows per expert: min {cnt.min()} median {cnt.median()} max {cnt.max()}", flush=True)
order = torch.argsort(cnt)
pick = order[torch.linspace(0, E - 1, a.experts).long()].tolist()  # spread over the routing-frequency range
wm = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
def W(name):
    with safe_open(os.path.join(a.model, wm[name]), "pt") as f:
        return Q4.dequant_fp8(f.get_tensor(name), f.get_tensor(name + "_scale_inv"))
def rel(Wo, Qd, X):
    return float(((X @ (Wo - Qd).T).pow(2).sum() / (X @ Wo.T).pow(2).sum()))
res = []
for e in pick:
    t0 = time.time()
    b = f"model.language_model.layers.{L}.mlp.experts.{e}."
    Wg, Wu, Wd = W(b + "gate_proj.weight"), W(b + "up_proj.weight"), W(b + "down_proj.weight")
    xc = Xc[(Ic == e).any(-1)]
    xt = Xt[(It == e).any(-1)]
    if xt.shape[0] < 16 or xc.shape[0] < 16:
        continue
    H = xc.T @ xc / xc.shape[0]
    hc = F.silu(xc @ Wg.T) * (xc @ Wu.T)
    Hd = hc.T @ hc / hc.shape[0]
    r = dict(expert=e, n_cal=int(xc.shape[0]), n_test=int(xt.shape[0]))
    q = {}
    for nm, Wo, Hh in (("gate", Wg, H), ("up", Wu, H), ("down", Wd, Hd)):
        _, _, _, Qr = Q4.nvfp4_quantize(Wo, "mse")
        _, _, _, Qg = G.gptq_nvfp4(Wo, Hh, a.percdamp)
        q[nm] = (Qr, Qg)
        r[nm + "_wrel_rtn"] = float(((Wo - Qr).pow(2).sum() / Wo.pow(2).sum()).sqrt())
        r[nm + "_wrel_gptq"] = float(((Wo - Qg).pow(2).sum() / Wo.pow(2).sum()).sqrt())
    ht = F.silu(xt @ Wg.T) * (xt @ Wu.T)
    y = ht @ Wd.T
    for k in (0, 1):
        tag = ("rtn", "gptq")[k]
        r["gate_out_" + tag] = rel(Wg, q["gate"][k], xt)
        r["up_out_" + tag] = rel(Wu, q["up"][k], xt)
        r["down_out_" + tag] = rel(Wd, q["down"][k], ht)
        yq = (F.silu(xt @ q["gate"][k].T) * (xt @ q["up"][k].T)) @ q["down"][k].T
        r["y_" + tag] = float((y - yq).pow(2).sum() / y.pow(2).sum())
        # the same on the calibration rows (in-sample)
        yc = hc @ Wd.T
        yqc = (F.silu(xc @ q["gate"][k].T) * (xc @ q["up"][k].T)) @ q["down"][k].T
        r["y_cal_" + tag] = float((yc - yqc).pow(2).sum() / yc.pow(2).sum())
    res.append(r)
    print(f"L{L} e{e:3d} n_cal {r['n_cal']:6d} n_test {r['n_test']:5d} | held-out expert output rel sq err rtn {r['y_rtn']:.5f} gptq {r['y_gptq']:.5f} (ratio {r['y_gptq'] / r['y_rtn']:.2f}; in-sample ratio {r['y_cal_gptq'] / r['y_cal_rtn']:.2f}) | gate {r['gate_out_gptq'] / r['gate_out_rtn']:.2f} up {r['up_out_gptq'] / r['up_out_rtn']:.2f} down {r['down_out_gptq'] / r['down_out_rtn']:.2f} | {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(a.out, "w"))
