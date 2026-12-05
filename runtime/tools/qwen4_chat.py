#!/usr/bin/env python3
"""Qwen4 chat layer for qwen_openai_server.py: prompt building, streaming parsing, request handling.

Prompt: the model's own encoder (encoding_qwen4.py, shipped in the checkpoint directory and loaded from there, so
it can never drift from the release) renders OpenAI messages + tools into segments; the tokenizer
(tokenization_qwen4.Qwen4Tokenizer, trust_remote_code, tiktoken) tokenizes each segment with its own allow_special
flag, so user/tool data can never inject control tokens.  The generation prompt is `<|im_start|>assistant\\n<think>`
(adaptive thinking: the model may close the block at once) or `...<think></think>` with reasoning off.

Output: control tokens delimit everything (`<think>` `</think>` `<tool_call>` `</tool_call>` `<|im_end|>` are single
ids), so the parser is a small token state machine - no partial-tag holding as in the Qwen3 text parser:
    REASONING (prompt ended with <think>) --</think>--> CONTENT --<tool_call>--> TOOL --</tool_call>--> CONTENT_AFTER
Reasoning / content are streamed with outer whitespace trimmed (the encoder strips both on history re-render, so the
returned text is what a client sends back); tool calls are emitted once complete (name, arguments).
Argument typing: parameter text is typed by the request's JSON schema when a property is declared (integer, number,
boolean, array, object, null; string stays raw), else json.loads when it parses, else the raw string (this is what
encoding_qwen4.parse_assistant_response_ids does).  Text between/after calls is dropped (as in the reference).
"""
import ast
import os

import numpy as np
import qwen4_vision
import threading
import time
import importlib.util
import json
import os
import re
import sys
import uuid

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_O, THINK_C = "<think>", "</think>"
TOOL_O, TOOL_C = "<tool_call>", "</tool_call>"

_FUNC_RE = re.compile(r"<function=(?P<name>.*?)>\r?\n(?P<body>.*?)(?:</function>|\Z)", re.DOTALL)
_PARAM_RE = re.compile(r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>", re.DOTALL)
_PARAM_OPEN_RE = re.compile(r"(?:^|\r?\n)<parameter=(?P<key>[^>\n]*)>\r?\n")

# OpenAI reasoning_effort values -> Qwen4 values
EFFORT_MAP = {"none": "off", "off": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high",
              "xhigh": "xhigh"}


def load_encoder_module(model_dir):
    """Import encoding_qwen4.py from the checkpoint directory (sys.modules entry 'encoding_qwen4')."""
    if "encoding_qwen4" in sys.modules:
        return sys.modules["encoding_qwen4"]
    p = os.path.join(model_dir, "encoding_qwen4.py")
    spec = importlib.util.spec_from_file_location("encoding_qwen4", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


def load_tokenizer(model_dir):
    """AutoTokenizer (trust_remote_code). tokenization_qwen4.py only imports xgrammar lazily (SGLang hook) but
    transformers' static import check demands it: register an empty stub when it is not installed."""
    import types
    from transformers import AutoTokenizer
    try:
        import xgrammar  # noqa: F401
    except ImportError:
        sys.modules.setdefault("xgrammar", types.ModuleType("xgrammar"))
    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)


def is_qwen4_dir(model_dir):
    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            c = json.load(f)
        return str(c.get("model_type", "")).startswith("qwen4") and os.path.exists(
            os.path.join(model_dir, "encoding_qwen4.py"))
    except (OSError, ValueError):
        return False


# --------------------------------------------------------------------------------------------- argument typing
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
    """Parameter text -> JSON value. ty None (no schema): json.loads if it parses else raw (reference behaviour)."""
    if ty is None:
        try:
            return json.loads(value)
        except ValueError:
            return value
    if ty in ("string", "str", "text", "varchar", "char", "enum"):
        return value
    if value.strip().lower() == "null":
        return None
    v = value.strip()
    try:
        if ty.startswith("int") or ty in ("uint", "long", "short"):
            return int(v)
        if ty in ("number", "float", "double") or ty.startswith("float") or ty.startswith("num"):
            f = float(v)
            return int(f) if f.is_integer() and not any(c in v for c in ".eE") else f
        if ty in ("boolean", "bool"):
            if v.lower() in ("true", "false"):
                return v.lower() == "true"
            return value
        if ty == "null":
            return None
    except ValueError:
        return value
    try:
        return json.loads(v)
    except ValueError:
        pass
    try:
        r = ast.literal_eval(v)
        json.dumps(r)
        return r
    except Exception:  # noqa: BLE001
        return value


def parse_call_text(inner, tools):
    """Text between <tool_call> and </tool_call> -> (name, args dict) or None."""
    m = _FUNC_RE.search(inner)
    if m is None:
        return None
    name, body = m.group("name"), m.group("body")
    args = {}
    ms = [pm for pm in _PARAM_RE.finditer(body)]
    for pm in ms:
        args[pm.group("key")] = convert_param(pm.group("value"), _param_type(tools, name, pm.group("key")))
    if not ms and _PARAM_OPEN_RE.search(body):  # lenient: unterminated final parameter (stop without </parameter>)
        pm = _PARAM_OPEN_RE.search(body)
        args[pm.group("key")] = convert_param(body[pm.end():].rstrip("\n"), _param_type(tools, name, pm.group("key")))
    return name, args


def tool_call_obj(name, args):
    return {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


# --------------------------------------------------------------------------------------------- stream parser
class _TextStream:
    """Incremental detokenizer for one text segment: yields stable deltas with outer whitespace trimmed."""

    def __init__(self, tok, trim=True):
        self.tok = tok
        self.trim = trim
        self.ids = []
        self.prefix = 0  # ids[prefix:read] decoded = context for the next delta
        self.read = 0
        self.held = ""  # trailing whitespace not yet emitted
        self.started = False  # a non-whitespace char has been emitted

    def feed(self, tid):
        self.ids.append(tid)
        prefix_text = self.tok.decode(self.ids[self.prefix:self.read])
        new_text = self.tok.decode(self.ids[self.prefix:])
        if len(new_text) > len(prefix_text) and not new_text.endswith("�"):
            delta = new_text[len(prefix_text):]
            self.prefix, self.read = self.read, len(self.ids)
            return self._trim(delta)
        return ""

    def flush(self):
        """End of segment: leftover undecodable bytes are emitted as-is; held trailing whitespace is dropped."""
        prefix_text = self.tok.decode(self.ids[self.prefix:self.read])
        new_text = self.tok.decode(self.ids[self.prefix:])
        out = self._trim(new_text[len(prefix_text):]) if len(new_text) > len(prefix_text) else ""
        self.held = ""
        return out

    def _trim(self, delta):
        if not self.trim:
            return delta
        if not self.started:
            delta = delta.lstrip()
            if not delta:
                return ""
        s = self.held + delta
        body = s.rstrip()
        self.held = s[len(body):]
        if body:
            self.started = True
        return body


_STRING_TYPES = ("string", "str", "text", "varchar", "char", "enum")
_END_MARKS = ("\r\n</parameter>", "\n</parameter>")


class ToolStreamer:
    """Incremental OpenAI tool-call arguments from the text between <tool_call> and </tool_call>.
    feed(text) / finish() -> list of ("start", name) | ("args", fragment). The fragments concatenate to exactly
    json.dumps(args, ensure_ascii=False) of the call parse_call_text() returns: string parameters stream live as
    JSON-escaped fragments, typed parameters (and parameters without a declared type) are buffered until their
    </parameter> and emitted converted."""

    def __init__(self, tools):
        self.tools = tools
        self.buf = ""
        self.phase = "head"  # head -> between <-> value -> done
        self.name = None
        self.nparams = 0
        self.key = None
        self.live = False

    def _hold(self, text):
        """Length of the tail of `text` that may still become an end marker."""
        for n in range(min(len(text), len(_END_MARKS[0]) - 1), 0, -1):
            tail = text[-n:]
            if any(m.startswith(tail) for m in _END_MARKS):
                return n
        return 0

    def feed(self, text):
        out = []
        self.buf += text
        while True:
            if self.phase == "head":
                m = re.search(r"<function=([^>\n]*)>\r?\n", self.buf)
                if not m:
                    break
                self.name = m.group(1)
                self.buf = self.buf[m.end():]
                self.phase = "between"
                out += [("start", self.name), ("args", "{")]
            elif self.phase == "between":
                m = re.search(r"(?:^|\r?\n)<parameter=([^>\n]*)>\r?\n", self.buf)
                if not m:
                    break
                self.key = m.group(1)
                self.buf = self.buf[m.end():]
                ty = _param_type(self.tools, self.name, self.key)
                self.live = ty in _STRING_TYPES
                frag = (", " if self.nparams else "") + json.dumps(self.key, ensure_ascii=False) + ": "
                self.nparams += 1
                if self.live:
                    frag += '"'
                out.append(("args", frag))
                self.phase = "value"
            elif self.phase == "value":
                idx = -1
                for mk in _END_MARKS:
                    i = self.buf.find(mk)
                    if i >= 0 and (idx < 0 or i < idx or (i == idx and len(mk) > len(endmk))):
                        idx, endmk = i, mk
                if idx >= 0:
                    val, self.buf = self.buf[:idx], self.buf[idx + len(endmk):]
                    if self.live:
                        out.append(("args", json.dumps(val, ensure_ascii=False)[1:-1] + '"'))
                    else:
                        out.append(("args", json.dumps(convert_param(val, _param_type(self.tools, self.name, self.key)),
                                                       ensure_ascii=False)))
                    self.phase = "between"
                    continue
                if self.live:
                    k = len(self.buf) - self._hold(self.buf)
                    if k > 0:
                        out.append(("args", json.dumps(self.buf[:k], ensure_ascii=False)[1:-1]))
                        self.buf = self.buf[k:]
                break
            else:
                break
        return out

    def finish(self):
        """</tool_call> reached: close an unterminated parameter leniently, then the object."""
        out = []
        if self.phase == "value":
            val = self.buf.rstrip("\n")
            if self.live:
                out.append(("args", json.dumps(val, ensure_ascii=False)[1:-1] + '"'))
            else:
                out.append(("args", json.dumps(convert_param(val, _param_type(self.tools, self.name, self.key)),
                                               ensure_ascii=False)))
        if self.phase != "head":
            out.append(("args", "}"))
        self.phase = "done"
        return out


class Qwen4Parser:
    """feed(token_id) -> list of events {"reasoning_content": str} | {"content": str} | {"tool_call": obj}.
    finish(clean_stop) -> remaining events.  result() -> reference-shaped dict {reasoning_content, content, tool_calls}."""

    def __init__(self, tok, ids, tools=None, thinking=False):
        self.tok = tok
        self.tools = tools
        self.id_think_o, self.id_think_c, self.id_tool_o, self.id_tool_c, self.id_im_end = ids
        self.state = "reasoning" if thinking else "content"
        self.seg = _TextStream(tok)
        self.reasoning = "" if thinking else None
        self.content = ""
        self.calls = []
        self.tool_ids = []
        self.dropped_text = False
        self.errors = 0
        self.stream_tools = False  # True: tool calls come as incremental events (tool_start / tool_args / tool_end)
        self.ts = None  # ToolStreamer of the open call
        self.tseg = None  # raw incremental detokenizer of the open call
        self.call_id = None
        self.pending = []

    def _open_tool(self, ids=()):
        """A <tool_call> block starts (ids: already generated tokens, e.g. a forced-function prefill)."""
        self.state, self.tool_ids = "tool", list(ids)
        if self.stream_tools:
            self.call_id = "call_" + uuid.uuid4().hex[:24]
            self.ts, self.tseg = ToolStreamer(self.tools), _TextStream(self.tok, trim=False)
            if ids:
                self.pending += self._tool_events(self.ts.feed(self.tok.decode(list(ids))))

    def _tool_events(self, items):
        evs = []
        for kind, v in items:
            if kind == "start":
                evs.append({"tool_start": {"id": self.call_id, "name": v}})
            else:
                evs.append({"tool_args": v})
        return evs

    def _emit_text(self, t, evs):
        if not t:
            return
        if self.state == "reasoning":
            self.reasoning += t
            evs.append({"reasoning_content": t})
        elif self.state == "content":
            self.content += t
            evs.append({"content": t})

    def feed(self, tid):
        evs = self.pending
        self.pending = []
        st = self.state
        if tid == self.id_im_end:
            return evs
        if st in ("reasoning", "content"):
            if st == "reasoning" and tid == self.id_think_c:
                self._emit_text(self.seg.flush(), evs)
                self.state, self.seg = "content", _TextStream(self.tok)
            elif tid == self.id_tool_o:
                self._emit_text(self.seg.flush(), evs)
                self._open_tool()
            elif tid in (self.id_think_o, self.id_think_c, self.id_tool_c):
                pass  # stray control token: ignore
            else:
                self._emit_text(self.seg.feed(tid), evs)
        elif st == "tool":
            if tid == self.id_tool_c:
                self._finish_call(self.tool_ids, evs, True)
                self.tool_ids, self.state = [], "after"
            elif tid == self.id_tool_o:  # new call opened without closing the previous one
                self._finish_call(self.tool_ids, evs, False)
                self._open_tool()
            else:
                self.tool_ids.append(tid)
                if self.ts is not None:
                    evs += self._tool_events(self.ts.feed(self.tseg.feed(tid)))
        else:  # after a call: only further <tool_call> blocks count
            if tid == self.id_tool_o:
                self._open_tool()
            else:
                self.dropped_text = True
        return evs

    def _finish_call(self, ids, evs, closed):
        c = parse_call_text(self.tok.decode(ids), self.tools)
        if c is None:
            self.errors += 1
            self.ts = None
            return
        tc = tool_call_obj(*c)
        if self.ts is not None:  # incremental: the call's id is the one already sent; close its arguments
            tc["id"] = self.call_id
            evs += self._tool_events(self.ts.feed(self.tseg.flush()))
            evs += self._tool_events(self.ts.finish())
            evs.append({"tool_end": True})
            self.ts = None
            self.calls.append(tc)
            return
        self.calls.append(tc)
        evs.append({"tool_call": tc})

    def finish(self, clean_stop=True):
        """clean_stop: generation ended with a stop token (an unterminated call is parsed leniently);
        otherwise (length cut) an unterminated call is dropped."""
        evs = []
        if self.state in ("reasoning", "content"):
            self._emit_text(self.seg.flush(), evs)
        elif self.state == "tool" and clean_stop and self.tool_ids:
            self._finish_call(self.tool_ids, evs, False)
        self.state = "done"
        return evs

    def result(self):
        return {"reasoning_content": self.reasoning, "content": self.content or None, "tool_calls": self.calls}


# --------------------------------------------------------------------------------------------- prompt building
class Qwen4Chat:
    def __init__(self, tok, model_dir):
        self.tok = tok
        self.enc_mod = load_encoder_module(model_dir)
        self.enc = self.enc_mod.Qwen4ChatEncoder(tok)
        seg = lambda s: tok.tokenize_segment(s, allow_special=True)  # noqa: E731
        self.ids = tuple(seg(t)[0] for t in (THINK_O, THINK_C, TOOL_O, TOOL_C, IM_END))
        self.id_think_o, self.id_think_c, self.id_tool_o, self.id_tool_c, self.id_im_end = self.ids
        self.id_eos = tok.tokenize_segment("<|endoftext|>", allow_special=True)[0]
        self.stop_ids = sorted({self.id_im_end, self.id_eos})

    @staticmethod
    def normalize(messages):
        """Server-side tidy-up before the encoder (it takes JSON-string or dict arguments itself)."""
        if not isinstance(messages, list):
            raise ValueError("messages must be a list")
        out = []
        for i, m in enumerate(messages):
            if not isinstance(m, dict):
                raise ValueError(f"messages[{i}] must be an object")
            m = dict(m)
            if m.get("role") == "tool" and m.get("content") is not None and not isinstance(m["content"], (str, list)):
                m["content"] = json.dumps(m["content"], ensure_ascii=False)
            out.append(m)
        return out

    def controls(self, body):
        """(enable_thinking, reasoning_effort, preserve_thinking) from an OpenAI request body."""
        kw = dict(body.get("chat_template_kwargs") or {})
        et = kw.get("enable_thinking", body.get("enable_thinking"))
        eff = kw.get("reasoning_effort", body.get("reasoning_effort"))
        if isinstance(eff, str):
            eff = EFFORT_MAP.get(eff.lower())
            if eff is None:
                raise ValueError("unsupported reasoning_effort")
        pt = kw.get("preserve_thinking", body.get("preserve_thinking", True))
        return et, eff, pt

    def render(self, messages, tools=None, *, enable_thinking=None, reasoning_effort=None, preserve_thinking=True,
               prefill_call=None):
        """-> (ids, thinking).  thinking: the prompt ends in an open <think> (the answer starts with reasoning).
        prefill_call: None | "" (open a <tool_call>) | function name (open <tool_call> + <function=NAME>); only
        valid with thinking off (reasoning_effort "off")."""
        segs = self.enc.encode(self.normalize(messages), tools, add_generation_prompt=True,
                               enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
                               preserve_thinking=preserve_thinking)
        ids = self.enc.to_tokens(segs)
        thinking = bool(ids) and ids[-1] == self.id_think_o
        if prefill_call is not None and not thinking:
            ids = ids + [self.id_tool_o] + self.tok.tokenize_segment(
                "\n" + (f"<function={prefill_call}>\n" if prefill_call else ""), allow_special=False)
        return ids, thinking

    def parser(self, tools, thinking):
        return Qwen4Parser(self.tok, self.ids, tools, thinking)

    def parse_ids(self, out_ids, tools=None, thinking=False, clean_stop=True):
        p = self.parser(tools, thinking)
        evs = []
        for t in out_ids:
            evs += p.feed(t)
        evs += p.finish(clean_stop)
        return p.result()


# --------------------------------------------------------------------------------------------- request handling
def _tool_choice(body, messages):
    """-> (tools, prefill_call or None, parse_tools). Mirrors qwen_openai_server.apply_tool_choice."""
    tools = body.get("tools") or None
    choice = body.get("tool_choice", "auto")
    if tools is not None and not isinstance(tools, list):
        raise ValueError("tools must be a list")
    if choice in (None, "auto"):
        return tools, None, tools is not None
    if choice == "none":
        return None, None, False
    if not tools:
        raise ValueError("tool_choice requires tools")
    if choice == "required":
        fname, nudge = "", "You MUST call one or more of the provided functions in this answer."
    elif isinstance(choice, dict) and isinstance((choice.get("function") or {}).get("name"), str):
        fname = choice["function"]["name"]
        tools = [t for t in tools if (t.get("function") or {}).get("name") == fname]
        if not tools:
            raise ValueError(f"tool_choice names unknown function {fname!r}")
        nudge = f"You MUST call the function {fname} in this answer."
    else:
        raise ValueError(f"unsupported tool_choice {choice!r}")
    if messages and messages[0].get("role") in ("system", "developer"):
        c = messages[0].get("content") or ""
        messages[0] = dict(messages[0], content=(c + "\n\n" + nudge) if isinstance(c, str)
                           else list(c) + [{"type": "text", "text": "\n\n" + nudge}])
    else:
        messages.insert(0, {"role": "system", "content": nudge})
    return tools, fname, True


def build_request(chat, body):
    """OpenAI chat body -> (ids, thinking, tools, parse_tools, prefill_text).  Raises ValueError (HTTP 400)."""
    messages = chat.normalize(body.get("messages", []))
    tools, prefill_fn, parse_tools = _tool_choice(body, messages)
    et, eff, pt = chat.controls(body)
    ids, thinking = chat.render(messages, tools, enable_thinking=et, reasoning_effort=eff, preserve_thinking=pt)
    prefill = None
    if prefill_fn is not None and not thinking:
        ids, thinking = chat.render(messages, tools, enable_thinking=et, reasoning_effort=eff, preserve_thinking=pt,
                                    prefill_call=prefill_fn)
        prefill = "<tool_call>\n" + (f"<function={prefill_fn}>\n" if prefill_fn else "")
    return ids, thinking, tools, parse_tools, prefill


def parse_response_format(rf):
    """OpenAI response_format -> the worker's form, or None (text / absent). Raises ValueError (HTTP 400)."""
    if rf is None:
        return None
    if not isinstance(rf, dict):
        raise ValueError("response_format must be an object")
    ty = rf.get("type")
    if ty in (None, "text"):
        return None
    if ty == "json_object":
        return {"type": "json_object"}
    if ty == "json_schema":
        js = rf.get("json_schema")
        if not isinstance(js, dict) or not isinstance(js.get("schema"), (dict, bool)):
            raise ValueError("json_schema.schema (an object) is required")
        return {"type": "json_schema", "json_schema": {"name": js.get("name", "schema"), "schema": js["schema"]}}
    raise ValueError(f"unsupported response_format type {ty!r}")


def handle_chat(h, ctx, body):
    """Serve one /v1/chat/completions request for a Qwen4 checkpoint.
    h: the BaseHTTPRequestHandler (uses h._json, h.wfile, h.send_*); ctx: dict(chat, worker, name, ...)."""
    chat, worker, name = ctx["chat"], ctx["worker"], ctx["name"]
    vis = ctx.get("vision")
    preps, urls = [], []
    try:
        urls = qwen4_vision.VisionManager.collect(body.get("messages"))
        if urls and vis is None:
            raise qwen4_vision.ImageError("this server was started without vision support (--vision-threads)")
        if len(urls) > (vis.max_images if vis else 0) and urls:
            raise qwen4_vision.ImageError(f"too many images: {len(urls)} (max {vis.max_images} per request)")
        preps = [vis.prepare(u) for u in urls]
    except qwen4_vision.ImageError as e:
        return h._json(400, {"error": {"message": f"image: {e}", "type": "invalid_request_error", "param": "messages"}})
    try:
        ids, thinking, tools, parse_tools, prefill = build_request(chat, body)
    except Exception as e:  # noqa: BLE001
        return h._json(400, {"error": {"message": f"template/tokenize: {e}", "type": "invalid_request_error"}})
    mm = []
    if preps:  # expand every <|image_pad|> to its token count; spans for the worker
        pad = chat.tok.tokenize_segment(qwen4_vision.IMAGE_PAD, allow_special=True)[0]
        if sum(1 for t in ids if t == pad) != len(preps):
            return h._json(400, {"error": {"message": "image placeholders do not match the image parts", "type": "invalid_request_error"}})
        out, k = [], 0
        for t in ids:
            if t == pad:
                pr = preps[k]
                mm.append({"start": len(out), "n": pr["n"], "gh": pr["grid"][1] // 2, "gw": pr["grid"][2] // 2, "hash": pr["hash"]})
                out.extend([pad] * pr["n"])
                k += 1
            else:
                out.append(t)
        ids = out
        if len(ids) + 16 >= worker.max_context:
            return h._json(400, {"error": {"message": f"prompt of {len(ids)} tokens (images included) exceeds the context {worker.max_context}",
                                           "type": "invalid_request_error"}})
    max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
    req = {"tokens": ids, "max_new": max_new, "temperature": float(body.get("temperature", 0.6)),
           "top_p": float(body.get("top_p", 0.95)), "top_k": int(body.get("top_k", 20)), "stop": chat.stop_ids}
    if body.get("seed") is not None:
        req["seed"] = int(body["seed"])
    try:
        rf = parse_response_format(body.get("response_format"))
        if rf is not None:
            err = worker.check_response_format(rf)
            if err:
                raise ValueError(err)
    except ValueError as e:
        return h._json(400, {"error": {"message": f"invalid response_format: {e}", "type": "invalid_request_error",
                                       "param": "response_format"}})
    if rf is not None:
        # constrain only the final answer: reasoning (prompt ended inside <think>) runs free until </think>
        req["response_format"] = rf
        req["gate"] = "wait" if thinking else "open"
        req["think_close"] = chat.id_think_c
    stream = bool(body.get("stream"))
    rid = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(__import__("time").time())
    parser = chat.parser(tools if parse_tools else None, thinking)
    parser.stream_tools = stream
    if prefill:  # tokens continue inside an open <tool_call>
        pre_ids = chat.tok.tokenize_segment("\n" + prefill.split("\n", 1)[1], allow_special=False)
        parser._open_tool(pre_ids)
    if not parse_tools and not prefill:
        parser.id_tool_o = -1  # tool_choice none: a stray <tool_call> token is plain (ignored) control
    gen = worker.generate(rid, req)
    n_sent = 0

    wlock = threading.Lock()
    last_write = [time.time()]
    gone = threading.Event()  # the client went away (seen by a write)
    done_ev = threading.Event()

    def write(b):
        with wlock:
            h.wfile.write(b)
            h.wfile.flush()
            last_write[0] = time.time()

    def chunk(delta, finish=None):
        obj = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": name,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        write(b"data: " + json.dumps(obj).encode() + b"\n\n")

    def keepalive():
        """No data for KEEPALIVE_S seconds (queueing, prefill, a long silent stretch): send a comment line
        (default; SSE parsers ignore it) or an empty content delta (keepalive_mode 'delta')."""
        every = float(ctx.get("keepalive_s", 3.0))
        mode = ctx.get("keepalive_mode", "comment")
        while not done_ev.wait(0.5):
            if time.time() - last_write[0] < every:
                continue
            try:
                if mode == "delta":
                    chunk({"content": ""})
                else:
                    write(b": keep-alive\n\n")
            except (BrokenPipeError, ConnectionResetError, OSError):
                gone.set()
                worker.cancel(rid)
                return

    def emit(evs):
        nonlocal n_sent
        for ev in evs:
            if "tool_start" in ev:
                chunk({"tool_calls": [{"index": n_sent, "id": ev["tool_start"]["id"], "type": "function",
                                       "function": {"name": ev["tool_start"]["name"], "arguments": ""}}]})
            elif "tool_args" in ev:
                chunk({"tool_calls": [{"index": n_sent, "function": {"arguments": ev["tool_args"]}}]})
            elif "tool_end" in ev:
                n_sent += 1
            elif "tool_call" in ev:
                tc = ev["tool_call"]
                chunk({"tool_calls": [{"index": n_sent, "id": tc["id"], "type": "function",
                                       "function": {"name": tc["function"]["name"], "arguments": ""}}]})
                chunk({"tool_calls": [{"index": n_sent, "function": {"arguments": tc["function"]["arguments"]}}]})
                n_sent += 1
            else:
                chunk(ev)

    if stream:
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Cache-Control", "no-cache")
        h.send_header("Connection", "close")
        h.end_headers()
        h.close_connection = True
        threading.Thread(target=keepalive, daemon=True).start()
    info = {}
    if mm:  # CPU vision tower (cached by image hash); the keep-alive thread covers a long encode
        t_enc = time.time()
        try:
            for ent, pr in zip(mm, preps):
                ent["file"] = vis.write(vis.encode(pr))
        except Exception as e:  # noqa: BLE001
            done_ev.set()
            if stream:
                chunk({}, "error")
                write(b"data: [DONE]\n\n")
                return
            return h._json(500, {"error": {"message": f"vision encode failed: {e}", "type": "server_error"}})
        req["mm"] = mm
        types = np.zeros(len(ids), dtype=np.int8)
        for ent in mm:
            types[ent["start"]: ent["start"] + ent["n"]] = 1
        pos3, delta = qwen4_vision.mrope_positions(types.tolist(), [(1, e["gh"] * 2, e["gw"] * 2) for e in mm])
        pf = os.path.join(vis.shm, "pos_" + rid + ".i32")
        with open(pf, "wb") as f:
            f.write(np.ascontiguousarray(pos3.T).astype(np.int32).tobytes())
        req["mm_pos"], req["mm_delta"] = pf, int(delta)
        print(f"{rid}: {len(mm)} image(s), {sum(e['n'] for e in mm)} visual tokens, vision {1e3 * (time.time() - t_enc):.0f} ms", flush=True)
    try:
        if stream:
            chunk({"role": "assistant", "content": ""})
        for kind, v in gen:
            if kind == "done":
                info = v
                break
            if v in chat.stop_ids:
                continue
            evs = parser.feed(v)
            if stream:
                emit(evs)
        clean = info.get("done") == "stop"
        evs = parser.finish(clean)
        if stream:
            emit(evs)
    except (BrokenPipeError, ConnectionResetError):
        done_ev.set()
        worker.cancel(rid)
        for _ in gen:
            pass
        return
    done_ev.set()
    if gone.is_set():
        for _ in gen:
            pass
        return
    finish = "stop" if info.get("done") == "stop" else "length"
    res = parser.result()
    if res["tool_calls"] and finish == "stop":
        finish = "tool_calls"
    usage = {"prompt_tokens": len(ids), "completion_tokens": info.get("completion", 0),
             "total_tokens": len(ids) + info.get("completion", 0),
             "prompt_tokens_details": {"cached_tokens": int(info.get("cached", 0))}}
    dec = info.get("decode_s", 0) or 1e-9
    print(f"{rid}: prompt {len(ids)} tok ttft {info.get('ttft_s', 0):.2f}s, {usage['completion_tokens']} tok in "
          f"{dec:.2f}s ({usage['completion_tokens'] / dec:.1f} tok/s), {finish}, cached {info.get('cached', 0)}", flush=True)
    if stream:
        chunk({}, finish)
        if (body.get("stream_options") or {}).get("include_usage"):
            obj = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": name, "choices": [],
                   "usage": usage}
            write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        write(b"data: [DONE]\n\n")
        return
    msg = {"role": "assistant", "content": res["content"]}
    if res["tool_calls"]:
        msg["tool_calls"] = res["tool_calls"]
    if res["reasoning_content"] is not None:
        msg["reasoning_content"] = res["reasoning_content"]
    h._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": name,
                  "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})
