#!/usr/bin/env python3
# Agent-style follow-up turns: a cold ~10K prefix, then turns that append N new tokens; prints the server's TTFT.
import _auth  # noqa: F401  (the test server's API key)
import os
import json, sys, time, urllib.request, random
HERE = os.path.dirname(os.path.abspath(__file__))   # bench/ ; the repo is its parent
base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8091"
model = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
import glob, os
TEXT = "".join(open(f, errors="replace").read() for f in sorted(glob.glob(os.path.join(HERE, "..", "docs", "*.md"))) +
               sorted(glob.glob(os.path.join(HERE, "..", "src", "engine", "*.cpp"))))
pos = [random.Random(int(os.environ.get("FOLLOWUP_SEED", os.getpid()))).randrange(len(TEXT) // 2)]
def words(n):   # ~n tokens of real text (docs and C++), consecutive slices
    a = pos[0]; pos[0] += int(n * 3.6); return TEXT[a:pos[0]]
def chat(msgs, mt=1):
    body = {"model": model, "messages": msgs, "max_tokens": mt, "stream": True, "temperature": 0,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.monotonic(); first = None; u = {}
    with urllib.request.urlopen(req) as r:
        for raw in r:
            l = raw.decode().strip()
            if not l.startswith("data:") or l[5:].strip() == "[DONE]": continue
            ev = json.loads(l[5:]); u = ev.get("usage") or u
            if first is None and ev.get("choices"): first = time.monotonic()
    return time.monotonic() - t0, u.get("prompt_tokens")
msgs = [{"role": "user", "content": f"[{os.environ.get('FOLLOWUP_TAG', os.getpid())} {time.time()}] Read this and wait for questions.\n" + words(7000)}]
t, pt = chat(msgs); print(f"cold   {pt:6d} tokens  ttft {t:6.2f} s")
for n in [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "30,300,1000,3000").split(",")]:
    msgs = msgs + [{"role": "assistant", "content": "Okay."}, {"role": "user", "content": words(int(n * 0.75))}]
    t, pt2 = chat(msgs); print(f"follow +{pt2 - pt:5d} tokens  ttft {t:6.2f} s  ({(pt2 - pt) / t:6.0f} tok/s)"); pt = pt2
