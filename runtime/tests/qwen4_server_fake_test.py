#!/usr/bin/env python3
"""End-to-end test of qwen_openai_server.py (Qwen4 path) with a fake worker that replays a canned token stream.
usage: qwen4_server_fake_test.py MODEL_DIR   (needs transformers + tiktoken)"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import qwen4_chat as q  # noqa: E402

FAKE = r'''
import json, os, sys
canned = json.load(open(os.environ["CANNED"]))
print(json.dumps({"ready": True, "max_context": 32768, "max_seqs": 4}), flush=True)
for line in sys.stdin:
    r = json.loads(line)
    if "tokens" not in r:
        continue
    open(os.environ["PROMPT_OUT"], "w").write(json.dumps(r))
    for t in canned:
        print(json.dumps({"id": r["id"], "t": t}), flush=True)
    print(json.dumps({"id": r["id"], "done": "stop", "completion": len(canned)}), flush=True)
'''


def main():
    md = sys.argv[1]
    tok = q.load_tokenizer(md)
    chat = q.Qwen4Chat(tok, md)
    seg = lambda s, sp=False: tok.tokenize_segment(s, allow_special=sp)  # noqa: E731
    canned = (seg(" Let me look it up.\n") + [chat.id_think_c] + seg("\n\nChecking.\n\n") + [chat.id_tool_o] +
              seg("\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n") +
              [chat.id_tool_c] + [chat.id_im_end])
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}}}}}]
    d = tempfile.mkdtemp()
    json.dump(canned, open(f"{d}/canned.json", "w"))
    open(f"{d}/fake.py", "w").write(FAKE)
    env = dict(os.environ, CANNED=f"{d}/canned.json", PROMPT_OUT=f"{d}/prompt.json")
    port = 18427
    wrapper = f"{d}/worker.sh"
    open(wrapper, "w").write(f"#!/bin/sh\nexec {sys.executable} {d}/fake.py\n")
    os.chmod(wrapper, 0o755)
    srv = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "tools", "qwen_openai_server.py"), "--worker", wrapper,
                            "--model", md, "--port", str(port), "--host", "127.0.0.1"], env=env)
    ok = True
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except Exception:  # noqa: BLE001
                time.sleep(1)

        def post(b, stream=False):
            rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                        json.dumps(dict(b, stream=stream)).encode(), {"Content-Type": "application/json"})
            resp = urllib.request.urlopen(rq, timeout=60)
            if not stream:
                return json.load(resp)
            return [json.loads(l.decode()[6:]) for l in resp if l.startswith(b"data: ") and b"[DONE]" not in l]

        body = {"messages": [{"role": "user", "content": "weather in Paris?"}], "tools": tools}
        r = post(body)["choices"][0]
        m = r["message"]
        call = m["tool_calls"][0]["function"]
        print(json.dumps(m)[:300])
        good = (r["finish_reason"] == "tool_calls" and m["reasoning_content"] == "Let me look it up." and
                m["content"] == "Checking." and call["name"] == "get_weather" and
                json.loads(call["arguments"]) == {"city": "Paris", "days": 3})
        sent = json.load(open(f"{d}/prompt.json"))
        good &= sent["tokens"] == chat.render(body["messages"], tools)[0] and sent["stop"] == chat.stop_ids
        chunks = post(body, True)
        content = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content") or "" for c in chunks if c["choices"])
        tcs = [t for c in chunks if c["choices"] for t in c["choices"][0]["delta"].get("tool_calls") or []]
        good &= content == "Checking." and reasoning == "Let me look it up." and len(tcs) == 2
        good &= tcs[0]["function"]["name"] == "get_weather" and json.loads(tcs[1]["function"]["arguments"]) == {
            "city": "Paris", "days": 3}
        good &= chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
        # tool_choice none: the prompt carries no tools
        post(dict(body, tool_choice="none"))
        sent = json.load(open(f"{d}/prompt.json"))
        good &= sent["tokens"] == chat.render(body["messages"], None)[0]
        print("PASSED" if good else "FAILED")
        ok = good
    finally:
        srv.terminate()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
