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


def make_state(n_ctx=None, ctx=262144, split_ctx=131072, ink_split=False, inkling=False):
    return SimpleNamespace(
        model_id="Qwen4-35B-A3B",
        engine=SimpleNamespace(info=({} if n_ctx is None else {"n_ctx": n_ctx})),
        args=SimpleNamespace(ctx=ctx, split_ctx=split_ctx, ink_split_gpu=ink_split, verbose=False, log_level="info"),
        template=SimpleNamespace(inkling=inkling),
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

# 2. Before ready: falls back to --ctx
server.S = make_state(n_ctx=None, ctx=786432)
m = server.model_info()
assert m["max_model_len"] == 786432
assert m["context_length"] == 786432
assert m["context_window"] == 786432

# 3. Before ready with --ink-split-gpu on Inkling: falls back to min(ctx, split_ctx)
server.S = make_state(n_ctx=None, ctx=262144, split_ctx=131072, ink_split=True, inkling=True)
m = server.model_info()
assert m["max_model_len"] == 131072
assert m["context_length"] == 131072
assert m["context_window"] == 131072

# 4. Real HTTP GET /v1/models
server.S = make_state(n_ctx=393216)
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
finally:
    httpd.shutdown()
    httpd.server_close()

print("all passed")
