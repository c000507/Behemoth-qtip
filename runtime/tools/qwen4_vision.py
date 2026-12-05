#!/usr/bin/env python3
"""Qwen4 vision tower on the host CPU (torch, fp32): image preprocessing (smart_resize + bicubic + patchify, the
Qwen2VL processor's math), the 27-layer ViT (Conv3d patch embed as a matmul, bilinear-interpolated learned position
table, axial 2D rope, full attention per image, gelu-tanh MLP, 2x2 patch merger) and the multimodal position helpers
(M-RoPE indices as transformers' Qwen4MoeModel.get_rope_index computes them).

Used by qwen_openai_server.py / qwen4_chat.py; never touches the GPUs (the tower's threads are capped and optionally
pinned to a CPU list so the decode host threads keep their cores).
Reference: transformers.models.qwen4_moe.Qwen4MoeVisionModel (tests/qwen4_structured/vision_ref_test.py).
"""
import base64
import hashlib
import io
import json
import math
import os
import threading
import time
import urllib.request

import numpy as np

IMAGE_PAD, VISION_START, VISION_END = "<|image_pad|>", "<|vision_start|>", "<|vision_end|>"


class ImageError(ValueError):
    """A request-level problem with an image (HTTP 400)."""


def smart_resize(height, width, factor=32, min_pixels=65536, max_pixels=16777216):
    if max(height, width) / min(height, width) > 200:
        raise ImageError(f"image aspect ratio must be below 200, got {max(height, width) / min(height, width):.0f}")
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def load_image_bytes(url, allow_http=True, max_bytes=32 << 20, timeout=10.0):
    """data: URL (base64) or http(s) URL -> raw bytes."""
    if not isinstance(url, str) or not url:
        raise ImageError("image_url.url must be a string")
    if url.startswith("data:"):
        head, sep, data = url.partition(",")
        if not sep or ";base64" not in head:
            raise ImageError("only base64 data URLs are supported")
        try:
            raw = base64.b64decode(data, validate=False)
        except Exception as e:  # noqa: BLE001
            raise ImageError(f"bad base64 image data: {e}") from e
    elif url.startswith(("http://", "https://")):
        if not allow_http:
            raise ImageError("http(s) image URLs are disabled on this server (use a data: URL)")
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "qwen4-server"}), timeout=timeout) as r:
                raw = r.read(max_bytes + 1)
        except Exception as e:  # noqa: BLE001
            raise ImageError(f"cannot fetch image: {e}") from e
    else:
        raise ImageError("image_url.url must be a data: URL or an http(s) URL")
    if len(raw) > max_bytes:
        raise ImageError(f"image larger than {max_bytes >> 20} MiB")
    return raw


def preprocess(raw, min_pixels=65536, max_pixels=16777216, patch=16, merge=2, tpatch=2, max_decode_pixels=1 << 28):
    """bytes -> (pixel_values float32 [N, 3*tpatch*patch*patch] in merge-block order, (t, h, w) grid, hash)"""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = max_decode_pixels
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as e:  # noqa: BLE001
        raise ImageError(f"cannot decode image: {e}") from e
    img = img.convert("RGB")
    w0, h0 = img.size
    h, w = smart_resize(h0, w0, patch * merge, min_pixels, max_pixels)
    img = img.resize((w, h), Image.BICUBIC)
    a = (np.asarray(img, dtype=np.float32) * (1.0 / 255.0) - 0.5) / 0.5  # mean = std = 0.5
    a = a.transpose(2, 0, 1)  # C H W
    gh, gw = h // patch, w // patch
    p = a.reshape(3, gh // merge, merge, patch, gw // merge, merge, patch).transpose(1, 4, 2, 5, 0, 3, 6)
    p = np.broadcast_to(p[:, :, :, :, :, None], (*p.shape[:5], tpatch, patch, patch))
    pix = np.ascontiguousarray(p.reshape(gh * gw, 3 * tpatch * patch * patch))
    return pix, (1, gh, gw), hashlib.sha256(raw).hexdigest()[:32]


# ------------------------------------------------------------------------------------------------ M-RoPE positions
def mrope_positions(types, grids, merge=2):
    """types: per-token 0 text / 1 image (list); grids: (t,h,w) per image run, in order.
    -> (pos int32 [3][n], delta) with transformers' get_rope_index semantics (delta = max pos + 1 - n)."""
    n = len(types)
    pos = np.zeros((3, n), dtype=np.int32)
    cur, i, g = 0, 0, 0
    while i < n:
        j = i
        while j < n and types[j] == types[i]:
            j += 1
        if types[i] == 0:
            pos[:, i:j] = np.arange(cur, cur + (j - i), dtype=np.int32)[None, :]
            cur += j - i
        else:
            t, h, w = grids[g]
            g += 1
            lh, lw = h // merge, w // merge
            assert t == 1 and lh * lw == j - i, "image placeholder count does not match its grid"
            rr, cc = np.meshgrid(np.arange(lh), np.arange(lw), indexing="ij")
            pos[0, i:j] = cur
            pos[1, i:j] = (rr.reshape(-1) + cur).astype(np.int32)
            pos[2, i:j] = (cc.reshape(-1) + cur).astype(np.int32)
            cur += max(lh, lw)
        i = j
    return pos, (int(pos.max()) + 1 - n) if n else 0


# ------------------------------------------------------------------------------------------------ the tower
class VisionTower:
    def __init__(self, model_dir, threads=8, cpus=None, rope_theta=None, log=print, nice=10):
        import concurrent.futures
        import torch
        self.torch = torch
        self.threads = threads

        def init_thread():  # the tower runs on this one thread: its OpenMP team inherits the nice value / CPU list
            if cpus:
                os.sched_setaffinity(0, cpus)
            try:
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), nice)
            except OSError:
                pass
            torch.set_num_threads(max(1, threads))
        self.exec = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="vision", initializer=init_thread)
        with open(os.path.join(model_dir, "config.json")) as f:
            cfg = json.load(f)
        vc = cfg["vision_config"]
        self.vc = vc
        self.dim, self.heads, self.depth = vc["hidden_size"], vc["num_heads"], vc["depth"]
        self.patch, self.merge, self.tpatch = vc["patch_size"], vc["spatial_merge_size"], vc["temporal_patch_size"]
        self.side = int(vc["num_position_embeddings"] ** 0.5)
        self.out_dim = vc["out_hidden_size"]
        self.theta = float((vc.get("rope_parameters") or {}).get("rope_theta", rope_theta or 10000.0))
        pre = {}
        try:
            with open(os.path.join(model_dir, "preprocessor_config.json")) as f:
                pre = json.load(f)
        except OSError:
            pass
        self.min_pixels = pre.get("size", {}).get("shortest_edge", 65536)
        self.max_pixels_cfg = pre.get("size", {}).get("longest_edge", 16777216)
        t0 = time.time()
        self.w = self._load(model_dir)
        hd = self.dim // self.heads
        sp = hd // 2
        self.inv_freq = 1.0 / (self.theta ** (torch.arange(0, sp, 2, dtype=torch.float32) / sp))
        log(f"vision tower loaded in {time.time() - t0:.1f} s ({self.depth} layers, {threads} threads, theta {self.theta})")

    def _load(self, d):
        import torch
        from safetensors import safe_open
        idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        keys = [k for k in idx if k.startswith("model.visual.")]
        files = {}
        w = {}
        for k in keys:
            f = idx[k]
            if f not in files:
                files[f] = safe_open(os.path.join(d, f), "pt")
            w[k[len("model.visual."):]] = files[f].get_tensor(k).to(torch.float32).contiguous()
        return w

    def forward(self, pix, grid):
        """Runs on the tower thread (capped threads, niced, pinned). pix float32 [N, 1536] (merge-block order), grid (t,h,w) -> merged tokens float32 [N/4, out_dim]"""
        return self.exec.submit(self._forward, pix, grid).result()

    def _forward(self, pix, grid):
        torch, F = self.torch, self.torch.nn.functional
        w = self.w
        with torch.inference_mode():
            x = torch.from_numpy(pix)
            pe = w["patch_embed.proj.weight"].reshape(self.dim, -1)
            x = x @ pe.T + w["patch_embed.proj.bias"]
            t, h, wd = grid
            m = self.merge
            tbl = w["pos_embed.weight"].reshape(self.side, self.side, self.dim).permute(2, 0, 1)[None]
            pos = F.interpolate(tbl, size=(h, wd), mode="bilinear", align_corners=True)[0].permute(1, 2, 0)  # h w C
            pos = pos.reshape(h // m, m, wd // m, m, self.dim).permute(0, 2, 1, 3, 4).reshape(-1, self.dim)
            x = x + pos.repeat(t, 1)
            rr, cc = torch.meshgrid(torch.arange(h), torch.arange(wd), indexing="ij")
            shp = (h // m, m, wd // m, m)
            hp = rr.reshape(shp).transpose(1, 2).flatten()
            wp = cc.reshape(shp).transpose(1, 2).flatten()
            pid = torch.stack([hp, wp], -1).repeat(t, 1).float()
            fr = (pid[..., None] * self.inv_freq).flatten(1)
            fr = torch.cat([fr, fr], -1)
            cos, sin = fr.cos()[:, None, :], fr.sin()[:, None, :]
            n, H = x.shape[0], self.heads
            hd = self.dim // H

            def rot(q):
                q1, q2 = q[..., : hd // 2], q[..., hd // 2:]
                return torch.cat([-q2, q1], -1)

            for i in range(self.depth):
                p = f"blocks.{i}."
                y = F.layer_norm(x, (self.dim,), w[p + "norm1.weight"], w[p + "norm1.bias"], 1e-6)
                qkv = (y @ w[p + "attn.qkv.weight"].T + w[p + "attn.qkv.bias"]).reshape(n, 3, H, hd)
                q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
                q = q * cos + rot(q) * sin
                k = k * cos + rot(k) * sin
                a = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
                a = a[0].transpose(0, 1).reshape(n, self.dim)
                x = x + (a @ w[p + "attn.proj.weight"].T + w[p + "attn.proj.bias"])
                y = F.layer_norm(x, (self.dim,), w[p + "norm2.weight"], w[p + "norm2.bias"], 1e-6)
                y = F.gelu(y @ w[p + "mlp.linear_fc1.weight"].T + w[p + "mlp.linear_fc1.bias"], approximate="tanh")
                x = x + (y @ w[p + "mlp.linear_fc2.weight"].T + w[p + "mlp.linear_fc2.bias"])
            x = F.layer_norm(x, (self.dim,), w["merger.norm.weight"], w["merger.norm.bias"], 1e-6).reshape(-1, self.dim * m * m)
            x = F.gelu(x @ w["merger.linear_fc1.weight"].T + w["merger.linear_fc1.bias"])
            x = x @ w["merger.linear_fc2.weight"].T + w["merger.linear_fc2.bias"]
        return x

    def encode(self, raw, max_pixels=None):
        """bytes -> dict(emb bf16-rounded float32 numpy [n, out_dim], grid, hash, ms)"""
        t0 = time.time()
        mp = min(max_pixels or self.max_pixels_cfg, self.max_pixels_cfg)
        pix, grid, hsh = preprocess(raw, self.min_pixels, mp, self.patch, self.merge, self.tpatch)
        t1 = time.time()
        emb = self.forward(pix, grid)
        return {"emb": emb.numpy(), "grid": grid, "hash": hsh, "prep_ms": (t1 - t0) * 1e3, "ms": (time.time() - t0) * 1e3}


# ------------------------------------------------------------------------------------------------ server side
def to_bf16_bits(a):
    """float32 numpy -> uint16 bf16 bits, round to nearest even."""
    x = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    x = x + 0x7FFF + ((x >> 16) & 1)
    return (x >> 16).astype(np.uint16)


class VisionManager:
    """Request-level image handling: collects image parts, prepares (decode / resize / patchify -> grid, token count),
    encodes on the CPU (one at a time, capped threads, LRU cache of the bf16 embeddings by image hash) and writes the
    embeddings to a shared-memory file the worker reads."""

    def __init__(self, model_dir, threads=8, cpus=None, max_images=8, max_pixels=2359296, allow_http=True, cache_mb=1024,
                 shm_dir="/dev/shm/q4mm", log=print):
        import collections
        import threading
        self.tower = VisionTower(model_dir, threads=threads, cpus=cpus, log=log)
        self.max_images, self.allow_http = max_images, allow_http
        self.max_pixels = min(max_pixels, self.tower.max_pixels_cfg)
        self.shm = shm_dir
        os.makedirs(shm_dir, exist_ok=True)
        self.cache = collections.OrderedDict()  # hash -> (grid, uint16 [n, dim])
        self.cache_bytes, self.cache_cap = 0, cache_mb << 20
        self.lock = threading.Lock()  # encodes run one at a time
        self.clock = threading.Lock()
        self.log = log
        self.stats = {"images": 0, "cache_hits": 0, "encode_ms_total": 0.0, "encode_ms_last": 0.0, "tokens_total": 0}

    @staticmethod
    def collect(messages):
        """Image urls of the messages in reading order; ImageError for unsupported media parts."""
        urls = []
        for m in messages if isinstance(messages, list) else []:
            c = m.get("content") if isinstance(m, dict) else None
            if not isinstance(c, list):
                continue
            for part in c:
                if not isinstance(part, dict):
                    continue
                ty = part.get("type")
                if ty in ("image_url", "image"):
                    v = part.get("image_url", part.get("image"))
                    url = v.get("url") if isinstance(v, dict) else v
                    urls.append(url)
                elif ty in ("video", "video_url", "audio", "audio_url", "input_audio"):
                    raise ImageError(f"content part type {ty!r} is not supported (images only)")
        return urls

    def prepare(self, url):
        raw = load_image_bytes(url, self.allow_http)
        hsh = hashlib.sha256(raw).hexdigest()[:32]
        with self.clock:
            hit = self.cache.get(hsh)
        if hit is not None:
            return {"hash": hsh, "grid": hit[0], "n": hit[1].shape[0], "pix": None, "raw": None}
        pix, grid, _ = preprocess(raw, self.tower.min_pixels, self.max_pixels, self.tower.patch, self.tower.merge, self.tower.tpatch)
        return {"hash": hsh, "grid": grid, "n": pix.shape[0] // (self.tower.merge ** 2), "pix": pix}

    def encode(self, prep):
        """-> uint16 [n, dim] (bf16 bits); cached by image hash."""
        with self.clock:
            hit = self.cache.get(prep["hash"])
            if hit is not None:
                self.cache.move_to_end(prep["hash"])
                self.stats["cache_hits"] += 1
                return hit[1]
        with self.lock:
            with self.clock:
                hit = self.cache.get(prep["hash"])
            if hit is not None:
                return hit[1]
            t0 = time.time()
            emb = to_bf16_bits(self.tower.forward(prep["pix"], prep["grid"]).numpy())
            ms = (time.time() - t0) * 1e3
        with self.clock:
            self.stats["images"] += 1
            self.stats["encode_ms_total"] += ms
            self.stats["encode_ms_last"] = ms
            self.stats["tokens_total"] += emb.shape[0]
            self.cache[prep["hash"]] = (prep["grid"], emb)
            self.cache_bytes += emb.nbytes
            while self.cache_bytes > self.cache_cap and len(self.cache) > 1:
                _, (_, old) = self.cache.popitem(last=False)
                self.cache_bytes -= old.nbytes
        self.log(f"vision: encoded {prep['grid'][1] * 16}x{prep['grid'][2] * 16} -> {emb.shape[0]} tokens in {ms:.0f} ms", flush=True)
        return emb

    def write(self, emb):
        import uuid
        path = os.path.join(self.shm, uuid.uuid4().hex + ".bf16")
        with open(path, "wb") as f:
            f.write(emb.tobytes())
        return path
