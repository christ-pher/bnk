#!/usr/bin/env python3
# Cold prompt reads at fixed lengths through the test server (port 8091): each prompt is new text (a random tag up
# front, so no cached prefix is reused), 1 token generated; prints the server's own prefill timing per length.
#   .venv/bin/python bench/prefill_curve.py [LEN ...]      (default 1K 2K 4K 8K 16K 32K 64K 128K)
import _auth  # noqa: F401  (the test server's API key)
import json, os, random, sys, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
base = "http://127.0.0.1:8091"
lens = [int(x) for x in sys.argv[1:]] or [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
src = "".join(open(os.path.join(HERE, "..", "docs", f)).read() for f in sorted(os.listdir(os.path.join(HERE, "..", "docs")))
              if f.endswith(".md"))
def ask(text):
    body = {"model": "x", "messages": [{"role": "user", "content": text}], "max_tokens": 1, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=7200))
ask("warm up " + src[:2000])
for n in lens:
    # ~3.3 characters a token in these docs: take enough text, the server tokenizes; repeat the corpus if needed
    chars = int(n * 3.3)
    text = (src * (chars // len(src) + 1))[:chars]
    d = ask(f"[{random.getrandbits(64):016x}] Summarise:\n" + text)
    t = d["timings"]
    print(f"{d['usage']['prompt_tokens']:>8,} tokens  prefill {t['prefill_ms'] / 1e3:7.2f} s  {t['prefill_tps']:7.0f} tok/s"
          f"  (reused {t['reused']})", flush=True)
