#!/usr/bin/env python3
"""Step 2 (runtime venv): calib_text.jsonl + code / tool-call transcripts from a source tree -> fixed windows of token ids
(<out>/cNNN_<kind>.i32, int32). Code files named in --exclude are skipped (they feed the held-out prompts)."""
import argparse, array, glob, json, os, random, sys
ap = argparse.ArgumentParser()
ap.add_argument("--tools", required=True); ap.add_argument("--model", required=True); ap.add_argument("--text", required=True)
ap.add_argument("--code-root", required=True); ap.add_argument("--exclude", default="qwen_openai_server.py")
ap.add_argument("--out", required=True); ap.add_argument("--win", type=int, default=2048)
ap.add_argument("--n-code", type=int, default=15); ap.add_argument("--n-tool", type=int, default=10)
a = ap.parse_args()
sys.dont_write_bytecode = True
sys.path.insert(0, a.tools)
import qwen4_chat as q
tok = q.load_tokenizer(a.model); chat = q.Qwen4Chat(tok, a.model)
os.makedirs(a.out, exist_ok=True)
random.seed(4321)
n = 0
def save(kind, ids):
    global n
    ids = list(ids)[: a.win]
    if len(ids) < a.win // 2: return
    open(os.path.join(a.out, "c%03d_%s.i32" % (n, kind)), "wb").write(array.array("i", ids).tobytes()); n += 1
for l in open(a.text):
    r = json.loads(l)
    if r["kind"] == "chat":
        msgs = [{"role": m["role"], "content": m.get("content") or ""} for m in r["messages"] if m["role"] in ("system", "user", "assistant")]
        try:
            ids, _ = chat.render(msgs, None, enable_thinking=False)
        except Exception as ex:
            print("chat render failed:", ex); continue
        save("chat", ids)
    else:
        save(r["kind"], tok.tokenize_segment(r["text"], allow_special=False))
files = [f for pat in ("*.cpp", "*.hip", "*.py", "*.hpp", "*.md") for f in glob.glob(os.path.join(a.code_root, "**", pat), recursive=True)
         if os.path.basename(f) not in a.exclude.split(",") and "third_party" not in f and os.path.getsize(f) > 20000]
random.shuffle(files)
tools = [{"type": "function", "function": {"name": nm, "description": d, "parameters": {"type": "object", "properties": p, "required": rq}}} for nm, d, p, rq in [
    ("bash", "Run a shell command", {"command": {"type": "string"}}, ["command"]),
    ("read", "Read a file", {"path": {"type": "string"}, "offset": {"type": "integer"}}, ["path"]),
    ("grep", "Search files", {"pattern": {"type": "string"}, "path": {"type": "string"}}, ["pattern"])]]
for f in files[: a.n_code]:
    src = open(f, errors="replace").read().splitlines()
    s = random.randrange(max(1, len(src) - 260))
    lang = {"py": "python", "md": "markdown"}.get(f.rsplit(".", 1)[1], "cpp")
    save("code", tok.tokenize_segment("```" + lang + "\n" + "\n".join(src[s:s + 260]) + "\n", allow_special=False))
for f in files[a.n_code: a.n_code + a.n_tool]:
    src = open(f, errors="replace").read().splitlines()
    rel = os.path.relpath(f, a.code_root)
    s = random.randrange(max(1, len(src) - 200))
    hits = [f"{rel}:{i + 1}: {l}" for i, l in enumerate(src) if "return" in l][:25]
    msgs = [{"role": "system", "content": "You are a coding agent working in /repo. Use the tools to inspect and modify files. Be concise."},
            {"role": "user", "content": f"Explain what {os.path.basename(f)} does and point out anything fragile around line {s + 60}."},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "grep", "arguments": {"pattern": "return", "path": rel}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "\n".join(hits)},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read", "arguments": {"path": rel, "offset": s}}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "\n".join(f"{i + 1:4d}  {l}" for i, l in enumerate(src[s:s + 200], s))}]
    ids, _ = chat.render(msgs, tools, enable_thinking=False)
    save("tool", ids)
print(n, "windows")
