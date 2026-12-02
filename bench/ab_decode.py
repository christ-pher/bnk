#!/usr/bin/env python3
# Greedy decode A/B through the server: 8 fixed prompts x 512 tokens (temperature 0: identical tokens, so identical
# drafting, across variants); the median tok/s from the server's own per-request line, its CPU miss %, then the
# follow-up turns (followup.py). Appends one JSON line to ledger.jsonl.
import json, re, statistics, subprocess, sys, time, urllib.request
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
     "Describe how a CPU cache hierarchy works and why false sharing hurts multithreaded code."]
def chat(p, mt):
    body = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": mt, "temperature": 0}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
chat("Say hello.", 16)
n0 = len(open(log).read().splitlines())
for p in P: chat(p, 512)
lines = [l for l in open(log).read().splitlines()[n0:] if "✓" in l and "512 tokens" in l]
tps = [float(re.search(r"at ([\d.]+) tok/s", l)[1]) for l in lines]
miss = [float(re.search(r"([\d.]+)% CPU misses", l)[1]) for l in lines]
tpr = [float(re.search(r"([\d.]+) tok/round", l)[1]) for l in lines]
fu = subprocess.run([sys.executable, "/opt/engines/bnk-ceilings/bench/followup.py"], capture_output=True, text=True).stdout
res = {"name": name, "time": time.strftime("%H:%M:%S"), "decode_median": statistics.median(tps), "decode": tps,
       "miss_median": statistics.median(miss), "tok_round": statistics.median(tpr),
       "followup": re.findall(r"ttft +([\d.]+) s", fu)}
print(json.dumps(res)); print(fu)
open("/opt/engines/bnk-ceilings/bench/ledger.jsonl", "a").write(json.dumps(res) + "\n")
