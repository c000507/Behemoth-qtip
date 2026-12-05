#!/usr/bin/env python3
"""Minimal OpenAI-compatible HTTP front-end for the Qwen3.5 runtime (tools/qwen_worker).

The HF tokenizer renders the chat template (thinking models: the reasoning before </think> is
returned as `reasoning_content`); generation runs in one qwen_worker process with continuous
batching (concurrent requests share decode steps; a client disconnect cancels its request).
Endpoints: GET /health, GET /v1/models, GET /stats (prefix cache), POST /v1/chat/completions, POST
/v1/completions (both with optional "stream": true; stream_options.include_usage sends a final usage chunk).
usage.prompt_tokens_details.cached_tokens = prompt tokens resumed from the prefix cache.

Tool calling (chat): `tools` are rendered by the chat template; the model answers in the Qwen3-Coder XML format
(<tool_call>\n<function=NAME>\n<parameter=P>\nvalue\n</parameter>\n</function>\n</tool_call>), which is parsed
out of the content part (after </think>) into OpenAI `tool_calls` (parameter values typed by the tool's JSON
schema, like vLLM's qwen3_coder parser); finish_reason "tool_calls". Streaming holds content back from the
first "<tool_call>" on and emits one tool_calls delta (id/type/name, then arguments) per completed block.
History: assistant tool_calls[].function.arguments may be a JSON string (OpenAI) or an object.
tool_choice: "auto" (default); "none" renders the prompt without tools and never parses calls; "required" or
{"type": "function", "function": {"name": X}} is best effort only (no constrained decoding): the tool list is
restricted to X, a system instruction asks for a call, and with thinking disabled the answer is prefilled with
"<tool_call>\n" (+ "<function=X>\n"); with thinking on the model may still answer without a call.
parallel_tool_calls: multiple calls per answer are always returned.

usage: qwen_openai_server.py --worker build-rocm/qwen_worker --model DIR [--gpus 0,1] [--tp]
                             [--host 0.0.0.0] [--port 8027] [--max-context 32768] [--max-seqs 32]
                             [--chunk 2048] [--name NAME]
"""
import argparse
import json
import ast
import queue
import re
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from transformers import AutoTokenizer


class Worker:
    """One qwen_worker process; requests are multiplexed by id over its stdin/stdout."""

    def __init__(self, args):
        cmd = [args.worker, "--model", args.model, "--gpus", args.gpus, "--max-context", str(args.max_context),
               "--chunk", str(args.chunk), "--max-seqs", str(args.max_seqs), "--kv", args.kv] + (["--tp"] if args.tp else [])
        if args.mtp:
            cmd += ["--mtp", "--mtp-seqs", str(args.mtp_seqs), "--mtp-max", str(args.mtp_max), "--mtp-k", str(args.mtp_k)]
        if getattr(args, "worker_mm", False):
            cmd += ["--mm"]
        cmd += ["--prefix-cache", str(args.prefix_cache), "--prefix-cache-host-gb", str(args.prefix_cache_host_gb),
                "--prefix-cache-slots", str(args.prefix_cache_slots), "--prefix-cache-min-tokens", str(args.prefix_cache_min_tokens),
                "--decode-prefill-cost", str(args.decode_prefill_cost),
                "--step-target-ms", str(args.step_target_ms), "--prefill-min-ms", str(args.prefill_min_ms),
                "--prefill-min-rows", str(args.prefill_min_rows), "--feed-max", str(args.feed_max),
                "--feed-cap", str(args.feed_cap), "--feed-min", str(args.feed_min),
                "--feed-row-ms", args.feed_row_ms]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        ready = json.loads(self.p.stdout.readline())
        assert ready.get("ready"), ready
        self.max_context = ready["max_context"]
        self.info = ready
        self.wlock = threading.Lock()
        self.qlock = threading.Lock()
        self.queues = {}
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        for line in self.p.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            with self.qlock:
                q = self.queues.get(msg.get("id"))
            if q is not None:
                q.put(msg)
        with self.qlock:  # worker died: wake everyone
            for q in self.queues.values():
                q.put(None)

    def _send(self, obj):
        with self.wlock:
            self.p.stdin.write(json.dumps(obj) + "\n")
            self.p.stdin.flush()

    def cancel(self, rid):
        self._send({"cancel": rid})

    def stats(self, timeout=5.0):
        """Prefix-cache / scheduler stats from the worker."""
        rid = "stats-" + uuid.uuid4().hex[:12]
        q = queue.Queue()
        with self.qlock:
            self.queues[rid] = q
        try:
            self._send({"stats": rid})
            msg = q.get(timeout=timeout)
            return (msg or {}).get("stats", {})
        except queue.Empty:
            return {"error": "worker did not answer"}
        finally:
            with self.qlock:
                self.queues.pop(rid, None)

    def check_response_format(self, rf, timeout=20.0):
        """Compile a response_format in the worker (schema errors -> message, else None)."""
        rid = "check-" + uuid.uuid4().hex[:12]
        q = queue.Queue()
        with self.qlock:
            self.queues[rid] = q
        try:
            self._send({"check": rid, "response_format": rf})
            msg = q.get(timeout=timeout)
            if msg is None:
                return "worker exited"
            return None if msg.get("check") == "ok" else str(msg.get("error", "invalid response_format"))
        except queue.Empty:
            return "response_format check timed out"
        finally:
            with self.qlock:
                self.queues.pop(rid, None)

    def generate(self, rid, req):
        """Yields ("t", id) per token, then ("done", info)."""
        q = queue.Queue()
        with self.qlock:
            self.queues[rid] = q
        try:
            self._send(dict(req, id=rid))
            while True:
                msg = q.get()
                if msg is None:
                    raise RuntimeError("worker exited")
                if "t" in msg:
                    yield "t", msg["t"]
                else:
                    yield "done", msg
                    return
        finally:
            with self.qlock:
                self.queues.pop(rid, None)


TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
_FUNC_RE = re.compile(r"<function=([^>\n]*)>")
_PARAM_RE = re.compile(r"<parameter=([^>\n]*)>")


def normalize_messages(messages):
    """Copies messages into the shape the chat template expects (raises ValueError on bad input):
    assistant tool_calls[].function.arguments JSON string -> dict, content None -> ''."""
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise ValueError(f"messages[{i}] must be an object")
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        elif m.get("role") == "tool" and not isinstance(m["content"], (str, list)):
            m["content"] = json.dumps(m["content"], ensure_ascii=False)
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tcs = []
            for j, tc in enumerate(m["tool_calls"]):
                tc = dict(tc)
                fn = dict(tc.get("function") or {})
                a = fn.get("arguments")
                if a is None or (isinstance(a, str) and not a.strip()):
                    a = {}
                elif isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except ValueError as e:
                        raise ValueError(f"messages[{i}].tool_calls[{j}].function.arguments is not valid JSON: {e}") from None
                if not isinstance(a, dict):
                    raise ValueError(f"messages[{i}].tool_calls[{j}].function.arguments must be a JSON object")
                fn["arguments"] = a
                tc["function"] = fn
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out


def _param_type(tools, fname, pname):
    for t in tools or []:
        f = t.get("function", t) if isinstance(t, dict) else {}
        if f.get("name") == fname:
            prop = ((f.get("parameters") or {}).get("properties") or {}).get(pname)
            if not isinstance(prop, dict):
                return None
            ty = prop.get("type")
            if isinstance(ty, list):
                ty = next((x for x in ty if x != "null"), "null")
            if ty is None and "enum" in prop:
                ty = "string"
            return ty.lower() if isinstance(ty, str) else None
    return None


def convert_param(value, ty):
    """Parameter text -> JSON value by schema type (string stays raw; fallback: the raw string)."""
    if value.lower() == "null" and ty != "string":
        return None
    if ty is None or ty in ("string", "str", "text", "varchar", "char", "enum"):
        return value
    v = value.strip()
    try:
        if ty.startswith("int") or ty in ("uint", "long", "short"):
            return int(v)
        if ty in ("number", "float", "double") or ty.startswith("float") or ty.startswith("num"):
            f = float(v)
            return int(f) if f.is_integer() and not any(c in v for c in ".eE") else f
        if ty in ("boolean", "bool", "binary"):
            if v.lower() in ("true", "false"):
                return v.lower() == "true"
            return value
        if ty == "null":
            return None
    except ValueError:
        return value
    try:  # object / array / anything else
        return json.loads(v)
    except ValueError:
        pass
    try:
        r = ast.literal_eval(v)
        json.dumps(r)
        return r
    except Exception:  # noqa: BLE001
        return value


def parse_tool_block(block, tools):
    """Body of one <tool_call> block (closing tag optional) -> (name, arguments dict) or None."""
    m = _FUNC_RE.search(block)
    if m is None:  # Hermes-style JSON fallback: {"name": ..., "arguments": {...}}
        try:
            j = json.loads(block.strip())
            if isinstance(j, dict) and isinstance(j.get("name"), str):
                a = j.get("arguments", j.get("parameters", {}))
                return j["name"], a if isinstance(a, dict) else {}
        except ValueError:
            pass
        return None
    name = m.group(1).strip()
    body = block[m.end():]
    k = body.find("</function>")
    if k >= 0:
        body = body[:k]
    tags = list(_PARAM_RE.finditer(body))
    args = {}
    for n, pm in enumerate(tags):
        end = tags[n + 1].start() if n + 1 < len(tags) else len(body)
        c = body.find("</parameter>", pm.end(), end)
        v = body[pm.end():c if c >= 0 else end]
        if c < 0:
            v = v.rstrip()
        if v.startswith("\n"):
            v = v[1:]
        if v.endswith("\n"):
            v = v[:-1]
        pname = pm.group(1).strip()
        args[pname] = convert_param(v, _param_type(tools, name, pname))
    return name, args


def tool_blocks(s):
    """s starts at the first <tool_call>; -> [(body, closed)] for each block (the last may be unclosed)."""
    out, i = [], 0
    while True:
        i = s.find(TOOL_OPEN, i)
        if i < 0:
            return out
        b = i + len(TOOL_OPEN)
        c, nxt = s.find(TOOL_CLOSE, b), s.find(TOOL_OPEN, b)
        if c >= 0 and (nxt < 0 or c < nxt):
            out.append((s[b:c], True))
            i = c + len(TOOL_CLOSE)
        elif nxt >= 0:
            out.append((s[b:nxt], True))
            i = nxt
        else:
            out.append((s[b:], False))
            return out


def tool_call_obj(name, args):
    return {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def split_tool_calls(text, tools):
    """-> (content before the first call or None, [tool_call objects]); ([], text) if there is no call."""
    i = text.find(TOOL_OPEN)
    if i < 0:
        return text, []
    calls = [parse_tool_block(b, tools) for b, _ in tool_blocks(text[i:])]
    calls = [tool_call_obj(*c) for c in calls if c is not None]
    if not calls:
        return text, []
    return text[:i].strip() or None, calls


def _held_suffix(text):
    """Length of the tail that might still become "<tool_call>" (partial tag) plus trailing whitespace."""
    for k in range(min(len(TOOL_OPEN) - 1, len(text)), 0, -1):
        if text.endswith(TOOL_OPEN[:k]):
            return k + len(text[:-k]) - len(text[:-k].rstrip())
    return len(text) - len(text.rstrip())


def apply_tool_choice(body, messages):
    """-> (tools for the template, prefill text for the answer, parse tool calls?)."""
    tools = body.get("tools") or None
    choice = body.get("tool_choice", "auto")
    if tools is not None and not isinstance(tools, list):
        raise ValueError("tools must be a list")
    if choice in (None, "auto"):
        return tools, "", tools is not None
    if choice == "none":
        return None, "", False
    if not tools:
        raise ValueError("tool_choice requires tools")
    if choice == "required":
        fname, nudge = None, "You MUST call one or more of the provided functions in this answer."
    elif isinstance(choice, dict) and isinstance((choice.get("function") or {}).get("name"), str):
        fname = choice["function"]["name"]
        tools = [t for t in tools if (t.get("function") or {}).get("name") == fname]
        if not tools:
            raise ValueError(f"tool_choice names unknown function {fname!r}")
        nudge = f"You MUST call the function {fname} in this answer."
    else:
        raise ValueError(f"unsupported tool_choice {choice!r}")
    if messages and messages[0].get("role") == "system":
        c = messages[0]["content"]
        messages[0] = dict(messages[0], content=(c + "\n\n" + nudge) if isinstance(c, str)
                           else list(c) + [{"type": "text", "text": "\n\n" + nudge}])
    else:
        messages.insert(0, {"role": "system", "content": nudge})
    return tools, TOOL_OPEN + "\n" + (f"<function={fname}>\n" if fname else ""), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8027)
    ap.add_argument("--max-context", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--max-seqs", type=int, default=32, help="concurrent sequences (continuous batching, <= 64)")
    ap.add_argument("--kv", default="fp8", choices=["bf16", "k8v16", "fp8"], help="KV cache element type")
    ap.add_argument("--tp", action="store_true", help="tensor parallel over the 2 GPUs (default: layer pipeline)")
    ap.add_argument("--mtp", action="store_true", help="MTP speculative decoding (checkpoint mtp.* head)")
    ap.add_argument("--mtp-seqs", type=int, default=32, help="max sequences per MTP verify pass")
    ap.add_argument("--mtp-max", type=int, default=0, help="MTP only while <= N sequences decode (0: adaptive)")
    ap.add_argument("--mtp-k", type=int, default=3, help="max chained MTP drafts per step (1..3; adaptive per step)")
    ap.add_argument("--prefix-cache", type=int, default=1, help="prefix cache (KV + DeltaNet snapshots) 1/0")
    ap.add_argument("--prefix-cache-host-gb", type=float, default=96, help="pinned host tier, GB for both GPUs")
    ap.add_argument("--prefix-cache-slots", type=int, default=32, help="cached sequences")
    ap.add_argument("--prefix-cache-min-tokens", type=int, default=512, help="shortest prefix saved / restored")
    ap.add_argument("--decode-prefill-cost", type=int, default=1024,
                    help="--step-target-ms 0 only: while sequences decode, prefill rows per step capped at N row "
                         "equivalents (0: off)")
    ap.add_argument("--step-target-ms", type=float, default=100,
                    help="while sequences decode: prefill pass per step sized to (target - decode time) ms by a "
                         "fitted cost model (0: the --decode-prefill-cost cap)")
    ap.add_argument("--prefill-min-ms", type=float, default=30, help="prefill time per step at least (time mode)")
    ap.add_argument("--prefill-min-rows", type=int, default=256,
                    help="time mode: a prefill pass waits for credit covering this many rows (amortises weight reads)")
    ap.add_argument("--feed-max", type=int, default=256,
                    help="while sequences decode, prompts with <= N uncached tokens are fed through the decode step "
                         "(piggybacked rows, no separate prefill pass); 0: off")
    ap.add_argument("--feed-cap", type=int, default=64, help="rows of a decode pass carrying fed prompt rows")
    ap.add_argument("--feed-row-ms", default="0.95,0.0064",
                    help="fed row cost A,B (A + B ms per 1k context): feed only while cheaper than a prefill pass (A 0: off)")
    ap.add_argument("--feed-min", type=int, default=8, help="fed rows per pass at least")
    ap.add_argument("--vision-threads", type=int, default=0, help="qwen4 images: CPU tower threads (0: no vision support)")
    ap.add_argument("--vision-cpus", default="", help="pin this process (tower threads) to a CPU list, e.g. 32-39,96-103")
    ap.add_argument("--max-images", type=int, default=8, help="images per request")
    ap.add_argument("--max-image-pixels", type=int, default=2359296, help="larger images are downscaled to this many pixels")
    ap.add_argument("--vision-http", type=int, default=1, help="fetch http(s) image URLs (1/0)")
    ap.add_argument("--vision-cache-mb", type=int, default=1024, help="encoded image embedding cache")
    ap.add_argument("--keepalive-s", type=float, default=3.0, help="qwen4 SSE: idle seconds before a keep-alive")
    ap.add_argument("--keepalive-mode", default="comment", choices=["comment", "delta"],
                    help="keep-alive form: SSE comment line, or an empty content delta chunk")
    ap.add_argument("--name", default="qwen3.8-27b-fp8")
    ap.add_argument("--chat-format", default="auto", choices=["auto", "hf", "qwen4"],
                    help="qwen4: prompt building / output parsing of qwen4_chat.py (encoding_qwen4.py from the model dir); "
                         "auto: qwen4 when the model dir is a qwen4 checkpoint")
    args = ap.parse_args()
    q4 = None
    if args.chat_format == "qwen4" or (args.chat_format == "auto" and __import__("qwen4_chat").is_qwen4_dir(args.model)):
        import qwen4_chat
        tok = qwen4_chat.load_tokenizer(args.model)
        q4 = {"chat": qwen4_chat.Qwen4Chat(tok, args.model), "name": args.name,
              "keepalive_s": args.keepalive_s, "keepalive_mode": args.keepalive_mode}
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
    stop_ids = sorted({i for i in [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"),
                                   tok.eos_token_id] if isinstance(i, int) and i >= 0})
    if q4:
        stop_ids = q4["chat"].stop_ids
    think_end = tok.convert_tokens_to_ids("</think>")
    if q4 and args.vision_threads > 0:
        import qwen4_vision
        cpus = None
        if args.vision_cpus:
            cpus = set()
            for part in args.vision_cpus.split(","):
                a, _, b = part.partition("-")
                cpus |= set(range(int(a), int(b or a) + 1))
        q4["vision"] = qwen4_vision.VisionManager(args.model, args.vision_threads, cpus, args.max_images, args.max_image_pixels,
                                                  bool(args.vision_http), args.vision_cache_mb)
        args.worker_mm = True
    worker = Worker(args)
    if q4:
        q4["worker"] = worker
    print(f"serving {args.name} on {args.host}:{args.port} (stop ids {stop_ids})", flush=True)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            print("%s %s" % (self.address_string(), fmt % a), flush=True)

        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {"status": "ok"})
            if self.path == "/v1/models":
                return self._json(200, {"object": "list", "data": [
                    {"id": args.name, "object": "model", "owned_by": "behemoth", "max_model_len": worker.max_context,
                     "max_seqs": worker.info.get("max_seqs"), "kv_tokens": worker.info.get("kv_tokens"),
                     "prefix_cache": worker.info.get("prefix_cache", False)}]})
            if self.path in ("/stats", "/metrics"):
                st = worker.stats()
                # live scheduler state + rolling throughput at the top level (also kept inside prefix_cache)
                out = {"active": st.get("active", {}), "throughput": st.get("throughput", {}), "prefix_cache": st}
                if q4 and q4.get("vision"):
                    out["vision"] = dict(q4["vision"].stats, cache_images=len(q4["vision"].cache), threads=q4["vision"].tower.threads)
                return self._json(200, out)
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except Exception as e:  # noqa: BLE001
                return self._json(400, {"error": {"message": f"bad json: {e}"}})
            chat = self.path == "/v1/chat/completions"
            if not chat and self.path != "/v1/completions":
                return self._json(404, {"error": {"message": "not found"}})
            if chat and q4:
                return qwen4_chat.handle_chat(self, q4, body)
            tools, prefill, parse_tools = None, "", False
            try:
                if chat:
                    messages = normalize_messages(body.get("messages", []))
                    tools, prefill, parse_tools = apply_tool_choice(body, messages)
            except ValueError as e:
                return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            try:
                if chat:
                    kw = {}
                    if body.get("chat_template_kwargs"):
                        kw.update(body["chat_template_kwargs"])
                    prompt = tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                                     add_generation_prompt=True, **kw)
                else:
                    prompt = body.get("prompt", "")
                    if isinstance(prompt, list):
                        prompt = prompt[0]
                ids = tok(prompt, add_special_tokens=False)["input_ids"]
            except Exception as e:  # noqa: BLE001
                return self._json(400, {"error": {"message": f"template/tokenize: {e}"}})
            max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
            req = {"tokens": ids, "max_new": max_new, "temperature": float(body.get("temperature", 0.6 if chat else 0)),
                   "top_p": float(body.get("top_p", 0.95 if chat else 1.0)), "top_k": int(body.get("top_k", 20 if chat else 0)),
                   "stop": stop_ids}
            if "seed" in body and body["seed"] is not None:
                req["seed"] = int(body["seed"])
            # thinking: the template opens <think> in the prompt when the model thinks
            thinking = chat and prompt.rstrip().endswith("<think>")
            if thinking:
                prefill = ""  # cannot prefill the answer before the reasoning (nudge only)
            elif prefill:
                ids = ids + tok(prefill, add_special_tokens=False)["input_ids"]
                req["tokens"] = ids
            stream = bool(body.get("stream"))
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            gen = worker.generate(rid, req)
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

            out_ids, info = [], {}
            in_reason = thinking
            sent_text = ""  # decoded prefix already streamed (reasoning or content part)
            part_start = 0
            tool_at = -1  # stream: offset of the first <tool_call> in the content text (content held from there)
            n_blocks = 0  # stream: <tool_call> blocks handled so far
            n_sent_calls = 0  # stream: tool_calls emitted so far

            def content_text():
                t = prefill + tok.decode(out_ids[part_start:], skip_special_tokens=False)
                return t.lstrip("\n") if thinking else t

            def stream_calls(text, final):
                nonlocal n_blocks, n_sent_calls
                for body_, closed in tool_blocks(text[tool_at:])[n_blocks:]:
                    if not (closed or final):
                        break
                    c = parse_tool_block(body_, tools)
                    if c is not None:
                        tc = tool_call_obj(*c)
                        chunk({"tool_calls": [{"index": n_sent_calls, "id": tc["id"], "type": "function",
                                               "function": {"name": tc["function"]["name"], "arguments": ""}}]})
                        chunk({"tool_calls": [{"index": n_sent_calls,
                                               "function": {"arguments": tc["function"]["arguments"]}}]})
                        n_sent_calls += 1
                    n_blocks += 1

            def chunk(delta, finish=None):
                if chat:
                    obj = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": args.name,
                           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                else:
                    obj = {"id": rid, "object": "text_completion", "created": created, "model": args.name,
                           "choices": [{"index": 0, "text": delta.get("content", ""), "finish_reason": finish}]}
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.flush()

            try:
                if stream and chat:
                    chunk({"role": "assistant", "content": ""})
                for kind, v in gen:
                    if kind == "done":
                        info = v
                        break
                    if v in stop_ids:
                        continue
                    out_ids.append(v)
                    if not stream:
                        continue
                    if in_reason and v == think_end:
                        in_reason = False
                        part_start = len(out_ids)
                        sent_text = ""
                        continue
                    if in_reason:
                        text = tok.decode(out_ids[part_start:], skip_special_tokens=False)
                    else:
                        text = content_text()
                    if text.endswith("�"):
                        continue  # incomplete UTF-8 sequence
                    if not in_reason and parse_tools:
                        if tool_at < 0:
                            tool_at = text.find(TOOL_OPEN)
                        if tool_at >= 0:
                            if tool_at > len(sent_text):
                                if text[len(sent_text):tool_at].rstrip():
                                    chunk({"content": text[len(sent_text):tool_at].rstrip()})
                                sent_text = text[:tool_at]
                            stream_calls(text, False)
                            continue
                        text = text[:len(text) - _held_suffix(text)]
                        if len(text) <= len(sent_text):
                            continue
                    d = text[len(sent_text):]
                    sent_text = text
                    if d:
                        chunk({"reasoning_content": d} if in_reason else {"content": d})
                if stream and chat and not in_reason and parse_tools:  # flush held content / unclosed calls
                    text = content_text()
                    if tool_at >= 0:
                        stream_calls(text, True)
                    elif len(text) > len(sent_text):
                        chunk({"content": text[len(sent_text):]})
            except (BrokenPipeError, ConnectionResetError):
                worker.cancel(rid)  # client went away: free its slot
                for _ in gen:  # until the worker confirms
                    pass
                return
            finish = "stop" if info.get("done") == "stop" else "length"
            content = reasoning = None
            tool_calls = []
            if chat and not stream:
                content_ids = out_ids
                if thinking:
                    if think_end in out_ids:
                        k = out_ids.index(think_end)
                        reasoning = tok.decode(out_ids[:k], skip_special_tokens=True).strip()
                        content_ids = out_ids[k + 1:]
                    else:
                        reasoning, content_ids = tok.decode(out_ids, skip_special_tokens=True).strip(), []
                content = prefill + tok.decode(content_ids, skip_special_tokens=True)
                if thinking:
                    content = content.lstrip("\n")
                if parse_tools and (content_ids or prefill):
                    content, tool_calls = split_tool_calls(content, tools)
            if (tool_calls or n_sent_calls) and finish == "stop":
                finish = "tool_calls"
            usage = {"prompt_tokens": len(ids), "completion_tokens": info.get("completion", len(out_ids)),
                     "total_tokens": len(ids) + info.get("completion", len(out_ids)),
                     "prompt_tokens_details": {"cached_tokens": int(info.get("cached", 0))}}
            dec = info.get("decode_s", 0) or 1e-9
            print(f"{rid}: prompt {len(ids)} tok ttft {info.get('ttft_s', 0):.2f}s, {usage['completion_tokens']} tok "
                  f"in {dec:.2f}s ({usage['completion_tokens'] / dec:.1f} tok/s), {finish}"
                  + (f", mtp accepted {info['mtp'][0]} drafts / {info['mtp'][1]} steps" if "mtp" in info else "")
                  + (f", cached {info.get('cached', 0)} tok ({'gpu' if info['restore'].get('gpu_tier') else 'host'}"
                     f" {info['restore'].get('ms', 0):.0f} ms)" if info.get("cached") else ", cached 0"), flush=True)
            if stream:
                chunk({}, finish)
                if (body.get("stream_options") or {}).get("include_usage"):
                    obj = {"id": rid, "object": "chat.completion.chunk" if chat else "text_completion", "created": created,
                           "model": args.name, "choices": [], "usage": usage}
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            if chat:
                msg = {"role": "assistant", "content": content}
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                if reasoning is not None:
                    msg["reasoning_content"] = reasoning
                obj = {"id": rid, "object": "chat.completion", "created": created, "model": args.name,
                       "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage}
            else:
                obj = {"id": rid, "object": "text_completion", "created": created, "model": args.name,
                       "choices": [{"index": 0, "text": tok.decode(out_ids, skip_special_tokens=True),
                                    "finish_reason": finish}], "usage": usage}
            self._json(200, obj)

    class Server(ThreadingHTTPServer):
        request_queue_size = 256  # many clients connect at once (default backlog 5 resets them)
        daemon_threads = True

    Server((args.host, args.port), H).serve_forever()


if __name__ == "__main__":
    main()
