#!/usr/bin/env python3
"""Soak test: mixed load against the OpenAI server for --minutes, watching for leaks, hangs, NaN/garbage, pool exhaustion
and cancel handling.

Workers (threads) pick random jobs: agent request (shared prefix, cache hit), cold long prompt (4k-64k tokens), streamed
request cancelled after a few tokens (client closes the socket), json_schema request (output must parse and validate),
tool request (tool call expected), image request (if --images), plain chat. A monitor samples /stats, worker RSS and
GPU memory every 30 s. Before and after: a fixed greedy probe (must be identical: no state corruption).
Final line: 'soak: ... FAILS n' (summarize.py)."""
import argparse
import base64
import http.client
import io
import json
import os
import random
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e_load as E  # noqa: E402


def post(a, body, timeout=1800):
    c = http.client.HTTPConnection(a.host, a.port, timeout=timeout)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    d = r.read()
    c.close()
    return r.status, d


def get(a, path):
    c = http.client.HTTPConnection(a.host, a.port, timeout=30)
    c.request("GET", path)
    r = c.getresponse()
    d = r.read()
    c.close()
    return json.loads(d)


def probe(a):
    body = {"model": a.model, "messages": [{"role": "user", "content": "Write the first 12 prime numbers separated by commas, then a haiku about rivers."}],
            "max_tokens": 80, "temperature": 0, "reasoning_effort": "off"}
    st, d = post(a, body)
    return json.loads(d)["choices"][0]["message"]["content"] if st == 200 else "HTTP %d" % st


GARBAGE = re.compile("(\ufffd{3,})|([^\\s\\-=|_*#.]{1,4})\\2{15,}", re.S)  # replacement chars, or a short non-formatting token looping


def png_bytes(seed):
    try:
        from PIL import Image
    except ImportError:
        return None
    rnd = random.Random(seed)
    im = Image.new("RGB", (256 + 32 * (seed % 8), 256), (rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)))
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8031)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--images", type=int, default=1)
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    logf = open(a.log, "a") if a.log else sys.stdout
    fails = []
    stats = {"jobs": 0, "ok": 0, "cancel": 0, "err": 0, "garbage": 0, "schema_bad": 0, "tool_miss": 0}
    lock = threading.Lock()

    def note(k, msg=None):
        with lock:
            stats[k] = stats.get(k, 0) + 1
            if msg:
                fails.append(msg)
                print("FAIL", msg, file=logf, flush=True)

    p0 = probe(a)
    print("probe before:", p0[:120].replace("\n", " "), file=logf, flush=True)
    t_end = time.time() + 60 * a.minutes
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0, "maximum": 120},
                                               "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 4}},
              "required": ["name", "age", "tags"], "additionalProperties": False}

    def job(rnd, wid, n):
        kind = rnd.choices(["agent", "cold", "cancel", "json", "tool", "image", "chat"], [30, 8, 12, 10, 10, 5 if a.images else 0, 25])[0]
        with lock:
            stats["jobs"] += 1
            stats["k_" + kind] = stats.get("k_" + kind, 0) + 1
        if kind in ("agent", "cold"):
            ptok = 8000 if kind == "agent" else rnd.choice([4000, 16000, 32000, 64000])
            salt = 0 if kind == "agent" else 10 ** 6 + wid * 1000 + n
            r = E.stream_req(a.host, a.port, a.model, E.agent_messages(ptok, salt, E.QUESTIONS[n % 8]), rnd.choice([64, 256, 512]),
                             rnd.choice([0.0, 0.7]), tools=E.TOOLS)
            if r.err:
                note("err", "%s: %s" % (kind, r.err))
            else:
                note("ok")
            return
        if kind == "cancel":
            body = {"model": a.model, "messages": [{"role": "user", "content": "Write a very long story about a dragon. [%d]" % n}],
                    "max_tokens": 2000, "stream": True, "temperature": 0.8}
            c = http.client.HTTPConnection(a.host, a.port, timeout=600)
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            resp = c.getresponse()
            want = rnd.randint(1, 60)
            got = 0
            for line in resp:
                if line.startswith(b"data: {"):
                    got += 1
                    if got >= want:
                        break
            if c.sock is not None:
                c.sock.close()  # abort mid-stream (a response that already ended needs nothing)
            c.close()
            note("cancel")
            return
        if kind == "json":
            body = {"model": a.model, "messages": [{"role": "user", "content": "Invent a person. [%d]" % n}], "max_tokens": 200,
                    "temperature": rnd.choice([0.0, 0.8]), "reasoning_effort": "off",
                    "response_format": {"type": "json_schema", "json_schema": {"name": "p", "strict": True, "schema": schema}}}
            st, d = post(a, body)
            if st != 200:
                note("err", "json HTTP %d" % st)
                return
            ch = json.loads(d)["choices"][0]
            if ch["finish_reason"] == "length":
                note("ok")
                return
            try:
                o = json.loads(ch["message"]["content"])
                assert set(o) == {"name", "age", "tags"} and isinstance(o["age"], int) and 0 <= o["age"] <= 120
                note("ok")
            except Exception:  # noqa: BLE001
                note("schema_bad", "json invalid: %r" % ch["message"]["content"][:200])
            return
        if kind == "tool":
            body = {"model": a.model, "messages": [{"role": "user", "content": "Run `ls -la /tmp` using the bash tool. [%d]" % n}],
                    "tools": E.TOOLS, "max_tokens": 200, "temperature": 0, "reasoning_effort": "off"}
            st, d = post(a, body)
            if st != 200:
                note("err", "tool HTTP %d" % st)
                return
            m = json.loads(d)["choices"][0]["message"]
            if not m.get("tool_calls"):
                note("tool_miss", "tool: no call: %r" % (m.get("content") or "")[:200])
            else:
                note("ok")
            return
        if kind == "image":
            pb = png_bytes(n)
            if pb is None:
                return
            url = "data:image/png;base64," + base64.b64encode(pb).decode()
            body = {"model": a.model, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                                                 {"type": "text", "text": "What colour is this image? One word."}]}],
                    "max_tokens": 20, "temperature": 0, "reasoning_effort": "off"}
            st, d = post(a, body)
            note("ok") if st == 200 else note("err", "image HTTP %d %s" % (st, d[:200]))
            return
        body = {"model": a.model, "messages": [{"role": "user", "content": rnd.choice(E.QUESTIONS) + " (about any small program) [%d]" % n}],
                "max_tokens": rnd.choice([32, 128, 400]), "temperature": rnd.choice([0.0, 0.7, 1.0]), "reasoning_effort": "off"}
        st, d = post(a, body)
        if st != 200:
            note("err", "chat HTTP %d" % st)
            return
        txt = json.loads(d)["choices"][0]["message"]["content"] or ""
        if GARBAGE.search(txt):
            note("garbage", "garbage output: %r" % txt[:200])
        else:
            note("ok")

    def worker(wid):
        rnd = random.Random(wid)
        n = 0
        while time.time() < t_end:
            try:
                job(rnd, wid, n)
            except Exception as e:  # noqa: BLE001
                note("err", "worker %d: %r" % (wid, e))
                time.sleep(1)
            n += 1

    samples = []

    def monitor():
        while time.time() < t_end + 5:
            try:
                st = get(a, "/stats")
            except Exception as e:  # noqa: BLE001
                note("err", "stats: %r" % e)
                st = {}
            rss = 0
            try:
                pid = subprocess.run(["pgrep", "-f", "^[^ ]*_worker[^ ]* --model"], capture_output=True, text=True).stdout.split()
                if pid:
                    rss = int(open("/proc/%s/status" % pid[0]).read().split("VmRSS:")[1].split()[0]) // 1024
            except Exception:  # noqa: BLE001
                pass
            vram = ""
            used = []
            try:
                vram = subprocess.run(["amd-smi", "metric", "-m"], capture_output=True, text=True, timeout=20).stdout
                vram = " ".join(re.findall(r"USED_VRAM: (\d+ MB)", vram))
            except Exception:  # noqa: BLE001
                pass
            act = st.get("active") or {}
            pc = st.get("prefix_cache") or {}
            thr = (st.get("throughput") or {}).get("60s") or {}
            s = {"t": time.time(), "running": act.get("decode_streams"), "prefilling": act.get("prefill_streams"), "waiting": act.get("queued"),
                 "kv_free": pc.get("kv_pages_free"), "cached": pc.get("cached_tokens"), "gen_tok_s": thr.get("gen_tok_s"), "rss_mb": rss}
            samples.append(s)
            with lock:
                print("mon %s jobs %d ok %d err %d cancel %d | %s" % (time.strftime("%H:%M:%S"), stats["jobs"], stats["ok"], stats["err"], stats["cancel"],
                                                                     json.dumps(s)), file=logf, flush=True)
                print("    vram %s" % vram[:300], file=logf, flush=True)
            time.sleep(30)

    th = [threading.Thread(target=worker, args=(i,)) for i in range(a.workers)] + [threading.Thread(target=monitor)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    time.sleep(10)  # let cancelled requests drain
    st = get(a, "/stats")
    act = st.get("active") or {}
    pc = st.get("prefix_cache") or {}
    if act.get("decode_streams", 0) or act.get("prefill_streams", 0) or act.get("queued", 0):
        fails.append("after soak: active %s (leaked requests?)" % act)
    if samples and samples[0]["kv_free"] is not None and pc.get("kv_pages_free") is not None:
        print("kv_pages_free start %s end %s (cached tokens %s)" % (samples[0]["kv_free"], pc.get("kv_pages_free"), pc.get("cached_tokens")),
              file=logf, flush=True)
    rss = [s["rss_mb"] for s in samples if s["rss_mb"]]
    p1 = probe(a)
    if p1 != p0:
        fails.append("probe differs after soak: %r vs %r" % (p0[:80], p1[:80]))
    print("probe after: ", p1[:120].replace("\n", " "), file=logf, flush=True)
    print("soak: %.0f min, %s, worker RSS MB first %s last %s max %s, FAILS %d" % (
        a.minutes, json.dumps(stats), rss[0] if rss else "-", rss[-1] if rss else "-", max(rss) if rss else "-", len(fails)), file=logf, flush=True)
    for f in fails[:50]:
        print("  ", f, file=logf, flush=True)


if __name__ == "__main__":
    main()
