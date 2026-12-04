#!/usr/bin/env python3
# Draft length x cutoff sweep through the test server (8091): per setting, the median of the server's own decode
# tok/s (timings.tps) over the prompts, with thinking off, fixed seeds. The control setting repeats between the
# others (control, a, b, control, c, d, ..., control).
#   .venv/bin/python bench/draft_sweep.py --temp 1.0 --settings 3/0.5 2/0.5 4/0.5 ... [--control 3/0.5]
import _auth  # noqa: F401
import argparse, json, statistics, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--tokens", type=int, default=384)
ap.add_argument("--control", default="3/0.5")
ap.add_argument("--settings", nargs="+", required=True)
ap.add_argument("--every", type=int, default=2, help="a control run after every N settings")
a = ap.parse_args()
P = ["Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
     "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
     "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
     "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
     "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
     "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
     "Implement Dijkstra's algorithm in C++ with a binary heap and explain its complexity.",
     "Write a Go HTTP server with graceful shutdown, a health endpoint and structured logging."]
def chat(p, d, mp, seed):
    body = {"model": "x", "messages": [{"role": "user", "content": p}], "max_tokens": a.tokens, "temperature": a.temp,
            "seed": seed, "draft": d, "draft_min_p": mp, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))["timings"]
def run(s):
    d, mp = s.split("/"); d, mp = int(d), float(mp)
    tps, tpr = [], []
    for i, p in enumerate(P):
        t = chat(p, d, mp, 1000 + i)
        tps.append(t["tps"]); tpr.append(t["tokens_per_round"])
    print(f"{s:>8}  median {statistics.median(tps):6.1f} tok/s  mean {statistics.mean(tps):6.1f}  "
          f"tok/round {statistics.median(tpr):.2f}   {' '.join(f'{x:.0f}' for x in tps)}", flush=True)
chat("Say hi.", 3, 0.5, 1)
order = [a.control]
for i, s in enumerate(a.settings):
    order.append(s)
    if (i + 1) % a.every == 0: order.append(a.control)
if order[-1] != a.control: order.append(a.control)
for s in order: run(s)
