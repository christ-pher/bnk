#!/usr/bin/env python3
# Greedy decode A/B through the server: 8 fixed prompts x 512 tokens (temperature 0: identical tokens, so identical
# drafting, across variants); the median tok/s from the server's own per-request line, its CPU miss %, then the
# follow-up turns (followup.py). Appends one JSON line to ledger.jsonl.
import _auth  # noqa: F401  (the test server's API key)
import os
import json, re, statistics, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))   # bench/ ; the repo is its parent
name, log = sys.argv[1], sys.argv[2]
base = "http://127.0.0.1:8091"
model = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
P = ["Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
     "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
     "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
     "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
     "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
     "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
     "Implement Dijkstra's algorithm in C++ with a binary heap and explain its complexity.",
     "Describe how a CPU cache hierarchy works and why false sharing hurts multithreaded code.",
     "Write a Rust function that parses an INI file into a HashMap, with error handling and unit tests.",
     "Explain the differences between TCP and QUIC, and why HTTP/3 moved to QUIC.",
     "Write a SQL schema for a library system (books, members, loans) and five example queries.",
     "Give a detailed recipe for sourdough bread, including the starter schedule and baking temperatures.",
     "Explain how gradient descent with momentum and Adam differ, with the update equations.",
     "Write a JavaScript debounce and throttle implementation and explain when to use each.",
     "Describe the main causes of the French Revolution and its effects on Europe in the following decades.",
     "Write a Go HTTP server with graceful shutdown, a health endpoint and structured logging."]
def chat(p, mt):
    body = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": mt, "temperature": 0}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
chat("Say hello.", 16)
tps, miss, tpr = [], [], []
for p in P:   # one request at a time: its server line is the last "✓" line once it returns
    n_before = sum("✓" in x for x in open(log).read().splitlines())
    chat(p, 512)
    for _ in range(50):   # the server prints the request's line as it finishes: wait for it
        lines = [x for x in open(log).read().splitlines() if "✓" in x]
        if len(lines) > n_before: break
        time.sleep(0.1)
    l = lines[-1]
    m = re.search(r"(\d+) tokens at ([\d.]+) tok/s", l)
    ok = m and int(m[1]) >= 256   # short answers (an early end) say little about speed
    tps.append(float(m[2]) if ok else None)
    mm = re.search(r"([\d.]+)% CPU misses", l); miss.append(float(mm[1]) if mm else None)
    mt = re.search(r"([\d.]+) tok/round", l); tpr.append(float(mt[1]) if mt else None)
med = lambda v: statistics.median([x for x in v if x is not None])
fu = subprocess.run([sys.executable, os.path.join(HERE, "followup.py")], capture_output=True, text=True).stdout
res = {"name": name, "time": time.strftime("%H:%M:%S"), "decode_median": med(tps), "decode": tps,
       "miss_median": med(miss), "miss": miss, "tok_round": med(tpr), "tok_rounds": tpr,
       "followup": re.findall(r"ttft +([\d.]+) s", fu)}
print(json.dumps(res)); print(fu)
open(os.path.join(HERE, "ledger.jsonl"), "a").write(json.dumps(res) + "\n")
