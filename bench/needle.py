#!/usr/bin/env python3
# Long-context retrieval through the test server (8091): a document of about L tokens (the repo's docs, repeated)
# with one unique fact at depth D (0..1), then a question about it; greedy, thinking off. Prints whether the answer
# holds the fact, the prompt size and the read time. Exit 1 when not found.
#   .venv/bin/python bench/needle.py L D [--slots-parallel N]
import _auth  # noqa: F401
import json, os, random, sys, threading, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
L, D = int(sys.argv[1]), float(sys.argv[2])
par = int(sys.argv[sys.argv.index("--slots-parallel") + 1]) if "--slots-parallel" in sys.argv else 1
src = "".join(open(os.path.join(HERE, "..", "docs", f)).read() for f in sorted(os.listdir(os.path.join(HERE, "..", "docs")))
              if f.endswith(".md"))
def one(k, out):
    rng = random.Random(1000 + k)
    code = f"{rng.randrange(10**7, 10**8)}"
    city = rng.choice(["Tromso", "Valparaiso", "Ushuaia", "Hobart", "Reykjavik", "Windhoek", "Ulaanbaatar"])
    fact = f"\n\nIMPORTANT NOTE {k}: the vault code for the {city} archive is {code}.\n\n"
    chars = int(L * 3.3)
    body = (src * (chars // len(src) + 1))[:chars]
    at = int(len(body) * D)
    doc = body[:at] + fact + body[at:]
    q = f"\n\nQuestion: what is the vault code for the {city} archive? Answer with the code only."
    req = {"model": "x", "messages": [{"role": "user", "content": doc + q}], "max_tokens": 24, "temperature": 0,
           "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    r = urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions", json.dumps(req).encode(),
                               {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=7200))
    ans = d["choices"][0]["message"]["content"].strip()
    out[k] = (code in ans, d["usage"]["prompt_tokens"], d["timings"]["prefill_ms"] / 1e3, time.time() - t0, ans[:40], code)
out = {}
th = [threading.Thread(target=one, args=(k, out)) for k in range(par)]
for t in th: t.start()
for t in th: t.join()
ok = True
for k in sorted(out):
    f, n, pf, wall, ans, code = out[k]
    ok &= f
    print(f"slot-req {k}: {'FOUND' if f else 'MISSED'}  {n:,} tokens  depth {D:.2f}  read {pf:.1f} s  wall {wall:.1f} s  "
          f"answer {ans!r} (want {code})", flush=True)
sys.exit(0 if ok else 1)
