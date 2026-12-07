#!/usr/bin/env python3
"""/v1/responses (serve/responses.py + the server's handler) without an engine: request translation, output items,
the stream's events, previous_response_id, GET/DELETE. The handler runs on a real HTTP server with run() and
chat_prompt() replaced by fakes, so no model, GPU or tokenizer is needed.
    .venv/bin/python tests/test_responses.py"""
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import serve.server as server  # noqa: E402
from serve import responses as R  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  {detail}"))
    if not cond:
        FAILS.append(name)


# ------------------------------------------------------------------------------------------- translation
CODEX_TOOLS = [
    {"type": "function", "name": "exec_command", "description": "Run a command.", "strict": False,
     "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}},
    {"type": "namespace", "name": "multi_agent_v1", "description": "Sub-agents.",
     "tools": [{"type": "function", "name": "close_agent", "parameters": {"type": "object", "properties": {}}}]},
    {"type": "custom", "name": "apply_patch", "description": "Edit files.",
     "format": {"type": "grammar", "syntax": "lark", "definition": "start: patch"}},
    {"type": "local_shell"},
    {"type": "web_search", "external_web_access": False},
]
tr = R.translate({"instructions": "Be brief.", "tools": CODEX_TOOLS, "reasoning": {"effort": "high"},
                  "max_output_tokens": 100, "input": [
    {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "dev 1"}]},
    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "look"},
                                                   {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]},
    {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "thinking"}]},
    {"type": "function_call", "call_id": "c1", "name": "exec_command", "arguments": "{\"cmd\": \"ls\"}"},
    {"type": "function_call", "call_id": "c2", "name": "close_agent", "namespace": "multi_agent_v1", "arguments": "{}"},
    {"type": "function_call_output", "call_id": "c1", "output": "a.py"},
    {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "closed"}]},
    {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": R._enc("more thinking")},
    {"type": "custom_tool_call", "call_id": "c3", "name": "apply_patch", "input": "*** Begin Patch"},
    {"type": "custom_tool_call_output", "call_id": "c3", "output": "done"},
    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "All done."}]},
    {"type": "web_search_call", "id": "ws_1"},
    {"role": "user", "content": "thanks"},
]})
m = tr.chat["messages"]
check("instructions -> leading system", m[0] == {"role": "system", "content": "Be brief."}, m[0])
check("developer kept as its own message", m[1] == {"role": "developer", "content": "dev 1"}, m[1])
check("image part", isinstance(m[2]["content"], list) and m[2]["content"][1]["type"] == "image_url", m[2])
a = m[3]
check("reasoning + calls -> one assistant message", a["role"] == "assistant" and a["reasoning_content"] == "thinking"
      and [c["function"]["name"] for c in a["tool_calls"]] == ["exec_command", "multi_agent_v1.close_agent"]
      and a["content"] is None, a)
check("tool outputs", m[4] == {"role": "tool", "tool_call_id": "c1", "content": "a.py"}
      and m[5]["content"] == "closed", (m[4], m[5]))
check("encrypted reasoning read back + custom call", m[6]["reasoning_content"] == "more thinking" and
      json.loads(m[6]["tool_calls"][0]["function"]["arguments"]) == {"input": "*** Begin Patch"}, m[6])
check("assistant text after a tool result is a new turn", m[8] == {"role": "assistant", "content": "All done."}, m[8:])
check("plain role item", m[-1] == {"role": "user", "content": "thanks"}, m[-1])
names = [t["function"]["name"] for t in tr.chat["tools"]]
check("tools flattened, hosted dropped", names == ["exec_command", "multi_agent_v1.close_agent", "apply_patch",
                                                   "local_shell"], names)
check("grammar in the custom tool's description", "start: patch" in tr.chat["tools"][2]["function"]["description"])
check("effort + max tokens", tr.chat["reasoning_effort"] == "high" and tr.max_tokens == 100)
check("history has no instructions", tr.history[0]["role"] == "developer")
check("tool_choice none drops tools", R.translate({"input": "x", "tools": CODEX_TOOLS[:1],
                                                   "tool_choice": "none"}).chat["tools"] is None)
for bad, param in [({"input": 5}, "input"), ({"input": [{"type": "item_reference", "id": "x"}]}, "input[0]"),
                   ({"input": "x", "tools": [{"type": "weird"}]}, "tools[0].type"),
                   ({"input": "x", "background": True}, "background"),
                   ({"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]},
                    "input[0].content[0]")]:
    try:
        R.translate(bad)
        check(f"400 for {param}", False, "accepted")
    except R.RequestError as e:
        check(f"400 for {param}", e.param == param, e.param)

# call items back
calls = [{"id": "call_1", "type": "function", "function": {"name": "multi_agent_v1.close_agent", "arguments": "{}"}},
         {"id": "call_2", "type": "function", "function": {"name": "apply_patch", "arguments": "{\"input\": \"P\"}"}},
         {"id": "call_3", "type": "function", "function": {"name": "local_shell", "arguments": "{\"command\": \"ls\"}"}}]
items = [tr.tools.output_item(c) for c in calls]
check("namespaced call", items[0]["type"] == "function_call" and items[0]["name"] == "close_agent"
      and items[0]["namespace"] == "multi_agent_v1", items[0])
check("custom call", items[1]["type"] == "custom_tool_call" and items[1]["input"] == "P", items[1])
check("local shell call", items[2]["type"] == "local_shell_call" and
      items[2]["action"]["command"] == ["bash", "-lc", "ls"], items[2])


# ------------------------------------------------------------------------------------------- the handler
class FakeTok:
    def encode(self, s):
        return list(range(len(s.split())))


SCRIPT = {}   # what the fake run() decodes next: pieces, and its return values


def fake_run(prompt, params, max_tokens, stops, thinking, emit, tools=None, key=None):
    SCRIPT["seen"] = {"params": params, "max_tokens": max_tokens, "tools": tools}
    for k, t in SCRIPT["pieces"]:
        emit(k, t)
    content, reasoning, calls, finish = SCRIPT["ret"]
    usage = {"prompt_tokens": len(prompt), "completion_tokens": 7, "total_tokens": len(prompt) + 7}
    return content, reasoning, calls, finish, usage, {"reused": 2}


def fake_chat_prompt(body):
    SCRIPT["chat"] = body
    server.REQ.images = []   # thread-local, set by the real chat_prompt
    return [0] * 10, True


server.S = SimpleNamespace(responses=R.ResponseStore(), engine=SimpleNamespace(info={"n_ctx": 1 << 20}),
                           args=SimpleNamespace(max_tokens=8192, verbose=False, log_level="quiet"),
                           defaults={"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 0.0, "repetition_penalty": 1.0},
                           draft_defaults={}, model_id="test-model", tok=FakeTok())
server.run = fake_run
server.chat_prompt = fake_chat_prompt
server.REQ.images = []
server.Handler._gate = lambda self, admin=False, dashboard=False: True
server.Handler._usage_key = lambda self: None
server.S.security = SimpleNamespace(origins=lambda: [])
srv = server.Server(("127.0.0.1", 0), server.Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}"


def post(body, raw=False):
    req = urllib.request.Request(BASE + "/v1/responses", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=10)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    data = r.read().decode()
    return r.status, (data if raw else json.loads(data))


def events(sse: str):
    out = []
    for block in sse.split("\n\n"):
        ev = data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if data is not None:
            assert ev == data["type"], (ev, data["type"])
            out.append(data)
    return out


CALL = {"id": "call_9", "type": "function", "function": {"name": "exec_command", "arguments": "{\"cmd\": \"ls\"}"}}
SCRIPT.update(pieces=[], ret=("Hello.", "Let me think.", [], "stop"))
code, r = post({"model": "x", "input": "hi", "reasoning": {"effort": "low"}, "max_output_tokens": 50,
                "include": ["reasoning.encrypted_content"], "temperature": 0.3})
check("whole: 200 + completed", code == 200 and r["status"] == "completed", r)
check("whole: reasoning then message", [i["type"] for i in r["output"]] == ["reasoning", "message"]
      and r["output"][1]["content"][0]["text"] == "Hello."
      and R._dec(r["output"][0]["encrypted_content"]) == "Let me think.", r["output"])
check("whole: usage", r["usage"]["input_tokens"] == 10 and r["usage"]["output_tokens"] == 7
      and r["usage"]["input_tokens_details"]["cached_tokens"] == 2
      and r["usage"]["output_tokens_details"]["reasoning_tokens"] == 3, r["usage"])
check("whole: sampling + budget", SCRIPT["seen"]["params"]["temperature"] == 0.3 and SCRIPT["seen"]["max_tokens"] == 50)
first = r["id"]

SCRIPT.update(pieces=[("reasoning", "Need "), ("reasoning", "ls."), ("content", "Running ")],
              ret=("Running it.", "Need ls.", [CALL], "tool_calls"))
code, sse = post({"model": "x", "input": "list files", "stream": True, "tools": CODEX_TOOLS[:1],
                  "previous_response_id": first}, raw=True)
ev = events(sse)
types = [e["type"] for e in ev]
check("stream: event order", types == [
    "response.created", "response.in_progress",
    "response.output_item.added", "response.content_part.added", "response.reasoning_text.delta",
    "response.reasoning_text.delta",
    "response.reasoning_text.done", "response.content_part.done", "response.output_item.done",
    "response.output_item.added", "response.content_part.added", "response.output_text.delta",
    "response.output_text.done", "response.content_part.done", "response.output_item.done",
    "response.output_item.added", "response.function_call_arguments.delta", "response.function_call_arguments.done",
    "response.output_item.done", "response.completed"], types)
check("stream: sequence numbers", [e["sequence_number"] for e in ev] == list(range(len(ev))))
done = ev[-1]["response"]
check("stream: final text is run()'s", done["output"][1]["content"][0]["text"] == "Running it.", done["output"][1])
check("stream: function call item", done["output"][2]["type"] == "function_call" and
      done["output"][2]["call_id"] == "call_9" and done["output"][2]["name"] == "exec_command", done["output"][2])
hist = SCRIPT["chat"]["messages"]
check("previous_response_id: history prepended", [x["role"] for x in hist] == ["user", "assistant", "user"]
      and hist[1]["content"] == "Hello." and hist[1]["reasoning_content"] == "Let me think.", hist)
second = done["id"]

SCRIPT.update(pieces=[], ret=("ok", "", [], "stop"))
code, r = post({"model": "x", "previous_response_id": second, "input": [
    {"type": "function_call_output", "call_id": "call_9", "output": "a.py"}]})
hist = SCRIPT["chat"]["messages"]
check("chain: tool call then its output", hist[3]["tool_calls"][0]["id"] == "call_9" and hist[4]["role"] == "tool",
      hist)

SCRIPT.update(pieces=[("content", "partial")], ret=("partial", "", [], "length"))
code, sse = post({"model": "x", "input": "go", "stream": True, "store": False}, raw=True)
ev = events(sse)
check("length -> incomplete", ev[-1]["type"] == "response.incomplete" and
      ev[-1]["response"]["incomplete_details"] == {"reason": "max_output_tokens"}, ev[-1])
code, r = post({"model": "x", "previous_response_id": ev[-1]["response"]["id"], "input": "x"})
check("store false: not kept", code == 400 and r["error"]["param"] == "previous_response_id", r)

code, r = post({"model": "x", "previous_response_id": "resp_nope", "input": "x"})
check("unknown previous id: 400", code == 400, r)
code, r = post({"model": "x", "input": [{"type": "bogus"}]})
check("bad item: 400 with param", code == 400 and r["error"]["param"] == "input[0].type", r)

got = json.loads(urllib.request.urlopen(BASE + "/v1/responses/" + first).read())
check("GET stored response", got["id"] == first and got["status"] == "completed")
req = urllib.request.Request(BASE + "/v1/responses/" + first, method="DELETE")
check("DELETE", json.loads(urllib.request.urlopen(req).read())["deleted"] is True)
try:
    urllib.request.urlopen(BASE + "/v1/responses/" + first)
    check("GET after DELETE: 404", False)
except urllib.error.HTTPError as e:
    check("GET after DELETE: 404", e.code == 404)

store = R.ResponseStore(max_items=2)
for i in range(3):
    store.put({"id": f"r{i}"}, [])
check("store bounded", store.get("r0") is None and store.get("r2") is not None)

srv.shutdown()
print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
