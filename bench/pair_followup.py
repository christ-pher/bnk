#!/usr/bin/env python3
# Paired comparison of sweep4-style logs: "<leg> seed N: cold ... ttft X s|follow + n tokens ttft Y s|..."
import math, re, sys
legs = {}
for line in open(sys.argv[1]):
    m = re.match(r"(\S+) seed (\d+): (.*)", line)
    if not m: continue
    t = [float(x) for x in re.findall(r"ttft +([\d.]+) s", m[3])]
    n = [int(x) for x in re.findall(r"(?:cold|\+) +(\d+) tokens", m[3])]
    legs.setdefault(m[1], {})[int(m[2])] = (t, n)
names = ["cold ~8K", "+~40", "+~250", "+~800", "+~2.5K"]
gm = lambda r: math.exp(sum(map(math.log, r)) / len(r))
def ratios(a, b, i):
    r = []
    for s in legs[a]:
        if s in legs[b] and len(legs[a][s][0]) > i and len(legs[b][s][0]) > i: r.append(legs[b][s][0][i] / legs[a][s][0][i])
    return r
for i, nm in enumerate(names):
    ctl = [ (legs["ctl-A"][s][0][i] + legs["ctl-B"][s][0][i]) / 2 for s in legs["ctl-A"] if s in legs["ctl-B"]]
    shr = [ (legs["share-A"][s][0][i] + legs["share-B"][s][0][i]) / 2 for s in legs["share-A"] if s in legs["share-B"]]
    r = [y / x for x, y in zip(ctl, shr)]
    cc = ratios("ctl-A", "ctl-B", i)
    print(f"{nm:9s} control {sum(ctl)/len(ctl):6.2f} s  share {sum(shr)/len(shr):6.2f} s  time ratio {gm(r):.3f} (faster on {sum(x < 1 for x in r)}/{len(r)}; control vs control {gm(cc):.3f})")
