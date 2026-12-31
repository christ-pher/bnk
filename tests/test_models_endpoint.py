#!/usr/bin/env python3
"""GET /v1/models advertises the active context window (max_model_len, context_length, context_window)
from the engine's reported n_ctx, falling back to the configured --ctx / --split-ctx before ready.
    .venv/bin/python tests/test_models_endpoint.py"""
import json
import sys
import threading
import urllib.request
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serve import server  # noqa: E402


def make_state(n_ctx=None, ctx=262144, split_ctx=131072, ink_split=False, inkling=False,
               mistral=False, muse=False, qwen4=False, native_system=False, chat_template="", config=None):
    return SimpleNamespace(
        model_id="Qwen4-35B-A3B",
        engine=SimpleNamespace(info=({} if n_ctx is None else {"n_ctx": n_ctx})),
        args=SimpleNamespace(ctx=ctx, split_ctx=split_ctx, ink_split_gpu=ink_split, verbose=False, log_level="info"),
        template=SimpleNamespace(inkling=inkling, mistral=mistral, muse=muse, qwen4=qwen4, native_system=native_system),
        tok=SimpleNamespace(chat_template=chat_template),
        config=config or {},
        security=SimpleNamespace(active=lambda: False, origins=lambda: []),
    )


# 1. Engine reported n_ctx wins over CLI --ctx
server.S = make_state(n_ctx=393216, ctx=262144)
m = server.model_info()
assert m["id"] == "Qwen4-35B-A3B"
assert m["owned_by"] == "bnk"
assert m["max_model_len"] == 393216
assert m["context_length"] == 393216
assert m["context_window"] == 393216
assert m["reasoning"] == {"supported": False, "can_disable": False, "default": None, "levels": []}

# 2. Before ready: falls back to --ctx
server.S = make_state(n_ctx=None, ctx=786432)
m = server.model_info()
assert m["max_model_len"] == 786432
assert m["context_length"] == 786432
assert m["context_window"] == 786432

# 3. Before ready with --ink-split-gpu on Inkling: falls back to min(ctx, split_ctx) and exposes Inkling levels
server.S = make_state(n_ctx=None, ctx=262144, split_ctx=131072, ink_split=True, inkling=True)
m = server.model_info()
assert m["max_model_len"] == 131072
assert m["context_length"] == 131072
assert m["context_window"] == 131072
assert m["reasoning"]["supported"] is True
assert [l["id"] for l in m["reasoning"]["levels"]] == ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
assert m["reasoning"]["range"] == {"min": 0, "max": 99}
assert m["reasoning"]["default"] == "high"

# 4. Dynamic reasoning capabilities per model family & config default overrides
# 4a. DeepSeek-V4.1
server.S = make_state(n_ctx=262144, native_system=True, chat_template="DSML")
r = server.model_info()["reasoning"]
assert r == {
    "supported": True,
    "can_disable": True,
    "default": "high",
    "levels": [
        {"id": "none", "label": "Off"},
        {"id": "low", "label": "Low", "budget": 50},
        {"id": "high", "label": "High", "budget": 75},
        {"id": "max", "label": "Max", "budget": 100},
    ],
    "range": {"min": 1, "max": 100},
}
# DeepSeek with --effort medium (maps to "62") and --effort 30
server.S = make_state(n_ctx=262144, native_system=True, chat_template="DSML",
                      config={"chat_template_kwargs": {"reasoning_effort": "medium"}})
assert server.model_info()["reasoning"]["default"] == "62"
server.S = make_state(n_ctx=262144, native_system=True, chat_template="DSML",
                      config={"chat_template_kwargs": {"enable_thinking": False}})
assert server.model_info()["reasoning"]["default"] == "none"

# 4b. Qwen4 (native off / low / high / xhigh)
server.S = make_state(n_ctx=393216, qwen4=True)
r = server.model_info()["reasoning"]
assert r["supported"] is True and r["can_disable"] is True and r["default"] == "high"
assert [l["id"] for l in r["levels"]] == ["off", "low", "high", "xhigh"]
assert "range" not in r
server.S = make_state(n_ctx=393216, qwen4=True, config={"chat_template_kwargs": {"enable_thinking": False}})
assert server.model_info()["reasoning"]["default"] == "off"

# 4c. Mistral 5 (always reasons: low / high / max)
server.S = make_state(n_ctx=262144, mistral=True, config={"chat_template_kwargs": {"reasoning_effort": "none"}})
r = server.model_info()["reasoning"]
assert r["supported"] is True and r["can_disable"] is False and r["default"] == "low"
assert [l["id"] for l in r["levels"]] == ["low", "high", "max"]

# 4d. Muse-Glimmer 1.5 (always reasons: low / medium / high / xhigh)
server.S = make_state(n_ctx=262144, muse=True)
r = server.model_info()["reasoning"]
assert r["supported"] is True and r["can_disable"] is False and r["default"] == "xhigh"
assert [l["id"] for l in r["levels"]] == ["low", "medium", "high", "xhigh"]

# 4e. Qwen3.8 (reasoning_effort in template: none / low / medium / xhigh)
server.S = make_state(n_ctx=262144, chat_template="{% if reasoning_effort %}...{% endif %}")
r = server.model_info()["reasoning"]
assert r["supported"] is True and r["can_disable"] is True and r["default"] == "xhigh"
assert [l["id"] for l in r["levels"]] == ["none", "low", "medium", "xhigh"]

# 4f. Toggle-only thinking template (enable_thinking only)
server.S = make_state(n_ctx=262144, chat_template="{% if enable_thinking %}<think>{% endif %}")
r = server.model_info()["reasoning"]
assert r["supported"] is True and r["can_disable"] is True and r["default"] == "on"
assert [l["id"] for l in r["levels"]] == ["none", "on"]

# 5. Real HTTP GET /v1/models
server.S = make_state(n_ctx=393216, native_system=True, chat_template="DSML")
httpd = HTTPServer(("127.0.0.1", 0), server.Handler)
port = httpd.server_address[1]
t = threading.Thread(target=httpd.serve_forever, daemon=True)
t.start()
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
        assert r.status == 200
        body = json.loads(r.read())
    assert body["object"] == "list"
    assert len(body["data"]) == 1
    entry = body["data"][0]
    assert entry["id"] == "Qwen4-35B-A3B"
    assert entry["max_model_len"] == 393216
    assert entry["context_length"] == 393216
    assert entry["context_window"] == 393216
    assert [l["id"] for l in entry["reasoning"]["levels"]] == ["none", "low", "high", "max"]
    assert entry["reasoning"]["range"] == {"min": 1, "max": 100}
finally:
    httpd.shutdown()
    httpd.server_close()

print("all passed")
