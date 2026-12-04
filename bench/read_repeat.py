#!/usr/bin/env python3
# N cold reads of about L tokens each through the test server (each with a new random tag up front, so no prefix
# is reused), 1 token generated; prints every read's prefill ms and the median / max. Shows stalls a median hides.
#   .venv/bin/python bench/read_repeat.py [N] [L]
import _auth  # noqa: F401
import json, os, random, statistics, sys, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
L = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
src = "".join(open(os.path.join(HERE, "..", "docs", f)).read() for f in sorted(os.listdir(os.path.join(HERE, "..", "docs")))
              if f.endswith(".md"))
def ask(text):
    body = {"model": "x", "messages": [{"role": "user", "content": text}], "max_tokens": 1, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
ask("warm up " + src[:4000])
ms = []
for i in range(n):
    off = random.randrange(0, len(src) - int(L * 3.4))
    d = ask(f"[{random.getrandbits(64):016x}] Summarise:\n" + src[off:off + int(L * 3.3)])
    ms.append(d["timings"]["prefill_ms"])
print(f"{d['usage']['prompt_tokens']} tokens: median {statistics.median(ms):.0f} ms, max {max(ms):.0f}, "
      f"min {min(ms):.0f}; all: {' '.join(f'{x:.0f}' for x in ms)}")
