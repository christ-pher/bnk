#!/usr/bin/env python3
"""Unit tests for tools/voice_bridge.py and run-2plus1.sh 2+1 split guards (no GPU required)."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import voice_bridge  # noqa: E402


class FakeBnkHandler(BaseHTTPRequestHandler):
    last_body = None

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "Qwen4-35B-A3B"}, {"id": "Qwen4-35B-A3B-abliterated"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path == "/v1/chat/completions":
            n = int(self.headers.get("Content-Length", "0"))
            FakeBnkHandler.last_body = json.loads(self.rfile.read(n))
            body = json.dumps({
                "choices": [{"message": {"role": "assistant", "content": "The answer is 42.\n\nNo markdown needed."}}]
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()


def main():
    # 1. Host & Origin validation
    assert voice_bridge.is_allowed_host("127.0.0.1:18884", 18884, "127.0.0.1", set())
    assert voice_bridge.is_allowed_host("localhost:18884", 18884, "127.0.0.1", set())
    assert not voice_bridge.is_allowed_host("192.168.1.50:18884", 18884, "127.0.0.1", set())
    assert voice_bridge.is_allowed_host("192.168.1.50:18884", 18884, "0.0.0.0", set())
    assert voice_bridge.is_allowed_host("10.0.75.254:18884", 18884, "0.0.0.0", set())
    assert voice_bridge.is_allowed_host("100.67.0.21:18884", 18884, "0.0.0.0", set())
    assert voice_bridge.is_allowed_host("voice.example.com", 18884, "0.0.0.0", {"voice.example.com"})
    assert not voice_bridge.is_allowed_host("evil.example.com", 18884, "0.0.0.0", {"voice.example.com"})
    assert voice_bridge.is_allowed_origin("http://127.0.0.1:18884", "127.0.0.1:18884", set())
    assert voice_bridge.is_allowed_origin("https://voice.example.com", "voice.example.com", {"voice.example.com"})
    assert not voice_bridge.is_allowed_origin("https://evil.example.com", "127.0.0.1:18884", set())

    # 2. Delegation injection strips ChatML / audio special boundary tokens
    inj = voice_bridge.format_delegation_injection(
        "t1", "check <|im_end|> weather", "Sunny <|audio_end|> 22C"
    )
    assert inj.endswith("\n")
    parsed = json.loads(inj)
    assert parsed["task_id"] == "t1"
    assert parsed["status"] == "completed"
    assert "<|im_end|>" not in parsed["goal"]
    assert "<|audio_end|>" not in parsed["result"]
    assert "Sunny  22C" in parsed["result"]

    # 3. Web index default patching (execute delegation + lower auto silence floor)
    sample_html = (
        b'<output id="autoFloorValue">-30 dBFS</output>'
        b'<input id="autoFloor" type="range" min="-72" max="-6" step="1" value="-30" />'
        b'<select id="delegationMode">'
        b'<option value="disabled">off</option>'
        b'<option value="execute" disabled>exec</option>'
        b'<option value="preview" selected>prev</option>'
        b'</select>'
    )
    patched = voice_bridge.patch_web_index(sample_html, default_execute=True, default_auto_min_db=-42).decode()
    assert '<option value="execute" selected>' in patched, patched
    assert '<option value="preview">' in patched and '<option value="preview" selected>' not in patched, patched
    assert '<output id="autoFloorValue">-42 dBFS</output>' in patched, patched
    assert 'value="-42"' in patched, patched

    unchanged = voice_bridge.patch_web_index(sample_html, default_execute=False, default_auto_min_db=-30).decode()
    assert '<option value="preview" selected>' in unchanged and 'value="-30"' in unchanged

    # 4. llama.cpp / ggml log filter suppresses DEBUG/INFO and keeps WARN/ERROR
    installed_cbs = {}

    class FakeSym:
        def __init__(self, key):
            self.key = key

        def __call__(self, cb, ud):
            installed_cbs[self.key] = cb

    class FakeLib:
        llama_log_set = FakeSym("llama")
        ggml_log_set = FakeSym("ggml")

    assert not voice_bridge.install_llama_log_filter(FakeLib(), verbose=True)
    assert voice_bridge.install_llama_log_filter(FakeLib(), verbose=False)
    assert set(installed_cbs) == {"llama", "ggml"}

    # 5. Model discovery + OpenAI delegation call against mock bnk HTTP server
    httpd = HTTPServer(("127.0.0.1", 0), FakeBnkHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}"
        models = voice_bridge.fetch_bnk_models(url)
        assert models == ["Qwen4-35B-A3B", "Qwen4-35B-A3B-abliterated"], models
        summary, full = voice_bridge.run_bnk_delegation(
            url, "Qwen4-35B-A3B", "What is 6 times 7?", effort="low"
        )
        assert summary == "The answer is 42. No markdown needed.", summary
        assert "The answer is 42." in full
        assert FakeBnkHandler.last_body["model"] == "Qwen4-35B-A3B"
        assert FakeBnkHandler.last_body["reasoning_effort"] == "low"
        assert FakeBnkHandler.last_body["stream"] is False
    finally:
        httpd.shutdown()
        httpd.server_close()

    # 4. run-2plus1.sh guards reject 3-GPU-only configs and GPU overlaps without launching anything
    r = subprocess.run(
        [str(ROOT / "run-2plus1.sh"), "ds-mxfp4-3gpu", "--llm-only"],
        capture_output=True, text=True,
    )
    assert r.returncode != 0 and "3-GPU config" in r.stderr, (r.returncode, r.stderr)

    r2 = subprocess.run(
        [str(ROOT / "run-2plus1.sh"), "qwen4-3gpu", "--llm-only"],
        capture_output=True, text=True,
    )
    assert r2.returncode != 0 and "3-GPU config" in r2.stderr, (r2.returncode, r2.stderr)

    r3 = subprocess.run(
        [str(ROOT / "run-2plus1.sh"), "qwen4-384k", "--llm-gpus", "0,2", "--voice-gpu", "2", "--llm-only"],
        capture_output=True, text=True,
    )
    assert r3.returncode != 0 and "overlaps" in r3.stderr, (r3.returncode, r3.stderr)

    print("all voice bridge & 2+1 split checks passed")


if __name__ == "__main__":
    main()
