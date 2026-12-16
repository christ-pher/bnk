#!/usr/bin/env python3
"""Tests hot-loadable abliterated Qwen4 routing, lazy hot-loading, /v1/models, /api/ablit/{load,unload},
and conversation variant isolation in serve/server.py without needing a GPU.
    .venv/bin/python tests/test_ablit_hotload.py"""
import json
import struct
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serve import server  # noqa: E402
from serve.conversations import Conversations  # noqa: E402
from serve.responses import ResponseStore  # noqa: E402


class FakeTok:
    special: dict = {}
    token_bytes = [b"x"] * 256

    def encode(self, s):
        return [ord(c) % 100 + 10 for c in s] or [10]

    def encode_chat(self, s):
        return self.encode(s)

    def decode(self, ids, skip_special=False):
        return "".join("x" for _ in ids)


class FakeTemplate:
    inkling = False
    qwen4 = True
    native_system = False

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        return "|".join(f"{m.get('role')}:{m.get('content')}" for m in messages)


class FakeEngine:
    def __init__(self):
        self.info = {"n_ctx": 393216, "ablit_supported": True, "ablit_loaded": False}
        self.load_calls = []
        self.unload_calls = 0
        self.gen_calls = []

    def alive(self):
        return True

    def waiters(self):
        return 0

    def load_ablit(self, path):
        self.load_calls.append(path)
        self.info["ablit_loaded"] = True
        return {"type": "ablit", "loaded": True, "path": path, "layer_lo": 3, "layer_hi": 31, "default_alpha": 1.6, "generation": len(self.load_calls)}

    def unload_ablit(self):
        self.unload_calls += 1
        self.info["ablit_loaded"] = False
        return {"type": "ablit", "loaded": False}

    def generate(self, prompt, params, on_start=None):
        self.gen_calls.append((list(prompt), dict(params)))
        if on_start:
            on_start("r1")
        yield {"type": "prefill", "_rid": "r1", "ms": 1.0, "reused": 0}
        yield {"type": "tokens", "_rid": "r1", "ids": [42, 43]}
        yield {"type": "done", "_rid": "r1", "reason": "stop", "gen_ms": 2.0}

    def cancel(self, rid):
        pass


def write_fake_bnka(path: Path, n_embd: int = 8, layer_lo: int = 3, layer_hi: int = 31, alpha: float = 1.6):
    hdr = struct.pack("<4sIIIIIf", b"BNKA", 1, n_embd, layer_lo, layer_hi, 1, alpha)
    vec = struct.pack(f"<{n_embd}f", *([1.0] + [0.0] * (n_embd - 1)))
    path.write_bytes(hdr + vec)


def make_state(bnka_path: str | None):
    eng = FakeEngine()
    tok = FakeTok()
    convs = Conversations(tok, None, lambda *a: None, parking=True)
    return SimpleNamespace(
        model_id="Qwen4-35B-A3B",
        engine=eng,
        tok=tok,
        template=FakeTemplate(),
        config={},
        defaults={"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
        draft_defaults={},
        stop_ids=[1],
        im_start=None,
        ds_user=None,
        ds_assistant=None,
        ink_user=None,
        images=None,
        recent=[],
        started=0.0,
        active=None,
        waiting=0,
        lock=threading.Lock(),
        ablit_lock=threading.Lock(),
        ablit={
            "path": bnka_path,
            "model_id": "Qwen4-35B-A3B-abliterated",
            "aliases": ["qwen4-abl", "qwen4-huihui"],
            "alpha": None,
            "preload": False,
            "enabled": bool(bnka_path),
            "loaded": False,
            "layer_lo": None,
            "layer_hi": None,
            "default_alpha": None,
            "default_active": False,
        },
        convs=convs,
        responses=ResponseStore(),
        usage=SimpleNamespace(add=lambda **k: None),
        console=SimpleNamespace(line=lambda s: None, _c=lambda c, s: s),
        telemetry=SimpleNamespace(bus=SimpleNamespace(publish=lambda *a: None), prompt_read=lambda *a: None, live=lambda: {}, history=[], gpu=SimpleNamespace(static={})),
        security=SimpleNamespace(active=lambda: False, origins=lambda: [], public=lambda: {"keys": [], "sessions": []}, forced=False),
        args=SimpleNamespace(ctx=393216, split_ctx=131072, ink_split_gpu=False, verbose=False, log_level="quiet",
                             max_tokens=128, slice=0, think_guard=False, content_guard=False, cache_dir="/tmp"),
    )


def req_json(port, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data is not None else {})
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.status, json.loads(r.read())


with tempfile.TemporaryDirectory() as td:
    bnka = Path(td) / "ablit-qwen4.bnka"
    write_fake_bnka(bnka)

    server.S = make_state(str(bnka))
    httpd = HTTPServer(("127.0.0.1", 0), server.Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Startup state: regular model loaded, abliterated advertised as hot-loadable (loaded=False)
        code, models = req_json(port, "GET", "/v1/models")
        assert code == 200
        ids = [m["id"] for m in models["data"]]
        assert ids == ["Qwen4-35B-A3B", "Qwen4-35B-A3B-abliterated"], ids
        assert models["data"][1]["hot_loaded"] is False

        code, st = req_json(port, "GET", "/api/ablit")
        assert code == 200 and st["loaded"] is False and st["enabled"] is True and st["default_active"] is False

        # 2. Regular request keeps abliteration unloaded and sends NO ablit param
        code, resp = req_json(port, "POST", "/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "hello"}],
        })
        assert code == 200 and resp["model"] == "Qwen4-35B-A3B"
        assert len(server.S.engine.load_calls) == 0
        assert "ablit" not in server.S.engine.gen_calls[-1][1]

        # 3. Unknown / omitted model still defaults to regular Qwen4
        code, resp = req_json(port, "POST", "/v1/chat/completions", {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hello"}],
        })
        assert code == 200 and resp["model"] == "Qwen4-35B-A3B"
        assert len(server.S.engine.load_calls) == 0

        # 4. Requesting Qwen4-35B-A3B-abliterated lazily hot-loads the vector ONCE and runs with ablit=1.6
        code, resp = req_json(port, "POST", "/v1/chat/completions", {
            "model": "Qwen4-35B-A3B-abliterated",
            "messages": [{"role": "user", "content": "hello"}],
        })
        assert code == 200 and resp["model"] == "Qwen4-35B-A3B-abliterated"
        assert len(server.S.engine.load_calls) == 1
        assert abs(server.S.engine.gen_calls[-1][1]["ablit"] - 1.6) < 1e-6

        # Conversations with the exact same prompt stay separated by variant!
        assert len(server.S.convs.items) == 2

        # 5. Alias works too (without reloading), and Anthropic + Responses endpoints also route properly
        code, resp = req_json(port, "POST", "/v1/messages", {
            "model": "qwen4-abl",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert code == 200 and resp["model"] == "Qwen4-35B-A3B-abliterated"
        assert len(server.S.engine.load_calls) == 1
        assert abs(server.S.engine.gen_calls[-1][1]["ablit"] - 1.6) < 1e-6

        code, resp = req_json(port, "POST", "/v1/responses", {
            "model": "Qwen4-35B-A3B-abliterated",
            "input": "hi",
        })
        assert code == 200 and resp["model"] == "Qwen4-35B-A3B-abliterated"
        assert abs(server.S.engine.gen_calls[-1][1]["ablit"] - 1.6) < 1e-6

        # 6. Regular request still runs regular (no ablit param) even while abliteration is hot-loaded
        code, resp = req_json(port, "POST", "/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "hello again"}],
        })
        assert code == 200 and resp["model"] == "Qwen4-35B-A3B"
        assert "ablit" not in server.S.engine.gen_calls[-1][1]

        # 7. Unload via /api/ablit/unload hides it from /v1/models and unloads from engine
        code, st = req_json(port, "POST", "/api/ablit/unload", {})
        assert code == 200 and st["loaded"] is False and st["enabled"] is False
        assert server.S.engine.unload_calls == 1
        code, models = req_json(port, "GET", "/v1/models")
        assert [m["id"] for m in models["data"]] == ["Qwen4-35B-A3B"]

        # 8. Hot-load back via /api/ablit/load with custom alpha
        code, st = req_json(port, "POST", "/api/ablit/load", {"path": str(bnka), "alpha": 1.25})
        assert code == 200 and st["loaded"] is True and st["enabled"] is True and abs(st["alpha"] - 1.25) < 1e-6
        assert len(server.S.engine.load_calls) == 2
        code, resp = req_json(port, "POST", "/v1/chat/completions", {
            "model": "Qwen4-35B-A3B-abliterated",
            "messages": [{"role": "user", "content": "test alpha"}],
        })
        assert code == 200 and abs(server.S.engine.gen_calls[-1][1]["ablit"] - 1.25) < 1e-6

        print("all passed")
    finally:
        httpd.shutdown()
        httpd.server_close()
