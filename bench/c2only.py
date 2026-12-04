#!/usr/bin/env python3
# N rounds of two concurrent 512-token requests (temperature 1, fixed seeds, the bench's prompts in rotation):
# aggregate tok/s per round from server usage
import _auth  # noqa: F401  (the test server's API key)
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
P = ["Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
     "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
     "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
     "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
     "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
     "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs."]
base = "http://127.0.0.1:8091"; model = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
def chat(p, seed):
    body = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 512, "temperature": 1.0, "seed": seed}
    r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
    return r["usage"]["completion_tokens"]
out = []
for k in range(int(sys.argv[2])):
    t0 = time.monotonic()
    with ThreadPoolExecutor(2) as ex:
        toks = list(ex.map(lambda i: chat(P[(2 * k + i) % len(P)], 1 + i), range(2)))
    out.append(round(sum(toks) / (time.monotonic() - t0), 1))
print(sys.argv[1], "c2 rounds:", out, "mean", round(sum(out) / len(out), 1), flush=True)
