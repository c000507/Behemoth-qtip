import json, sys, os, array
sys.path.insert(0, "/mnt/nvme/q4/src_tree/runtime/tools")
import qwen4_chat as q
md = "/mnt/nvme/models/Qwen4-35B-A3B-FP8"
tok = q.load_tokenizer(md); chat = q.Qwen4Chat(tok, md)
def save(name, ids):
    open(f"/mnt/nvme/q4/data/{name}.i32", "wb").write(array.array("i", ids).tobytes()); print(name, len(ids))
tools = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": r}}} for n, d, p, r in [
  ("bash", "Run a shell command", {"command": {"type": "string"}}, ["command"]),
  ("read", "Read a file", {"path": {"type": "string"}, "offset": {"type": "integer"}}, ["path"]),
  ("write", "Write a file", {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
  ("edit", "Replace text in a file", {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, ["path", "old", "new"]),
  ("grep", "Search files", {"pattern": {"type": "string"}, "path": {"type": "string"}}, ["pattern"])]]
src = open("/mnt/nvme/q4/src_tree/runtime/tools/qwen_openai_server.py").read().splitlines()
def code_chunk(a, b): return "\n".join(f"{i+1:4d}  {l}" for i, l in enumerate(src[a:b], a))
def conv(k):
    msgs = [{"role": "system", "content": "You are a coding agent working in /repo. Use the tools to inspect and modify files. Be concise."},
            {"role": "user", "content": ["Add a --log-level option to the server CLI and use it for the startup message.", "Add a --max-body-mb option that rejects larger request bodies with HTTP 413."][k % 2]},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "grep", "arguments": {"pattern": "add_argument", "path": "runtime/tools"}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "runtime/tools/qwen_openai_server.py:  ap.add_argument(\"--worker\", required=True)\nruntime/tools/qwen_openai_server.py:  ap.add_argument(\"--model\", required=True)\nruntime/tools/qwen_openai_server.py:  ap.add_argument(\"--port\", type=int, default=8027)"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read", "arguments": {"path": "runtime/tools/qwen_openai_server.py"}}}]},
            {"role": "tool", "tool_call_id": "c2", "content": code_chunk(300 + 40 * k, 380 + 40 * k)}]
    ids, _ = chat.render(msgs, tools, enable_thinking=False)
    return ids
for k in range(3): save(f"agent{k}", conv(k))
for k in range(3):
    a = 20 + 90 * k
    save(f"code{k}", tok.tokenize_segment("```python\n" + "\n".join(src[a:a + 90 + 30 * k]) + "\n", allow_special=False))
