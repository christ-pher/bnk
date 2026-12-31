#!/usr/bin/env python3
"""Summarize BNK_MTP_DIAG=1 stderr output by draft position (pos 0..4).

Usage:
    BNK_MTP_DIAG=1 BNK_DS_SPARK_TEMP_SCALE=1 ./build/bnk run ... 2>&1 | python3 tools/dspark_diag_summary.py
    python3 tools/dspark_diag_summary.py /path/to/diag.log
"""
import re
import sys
from collections import defaultdict

LINE_RE = re.compile(
    r"mtp-diag:\s+pos=(\d+)\s+acc=(\d+)\s+pd=([\d.]+)\s+qd=([\d.]+)\s+qmax=([\d.]+)\s+pmax=([\d.]+)\s+qn=(\d+)"
)


def main() -> int:
    src = open(sys.argv[1]) if len(sys.argv) > 1 else sys.stdin
    stats = defaultdict(lambda: {"n": 0, "acc": 0, "pd": 0.0, "qd": 0.0, "qmax": 0.0, "pmax": 0.0, "qn": 0})
    for line in src:
        m = LINE_RE.search(line)
        if not m:
            continue
        pos = int(m.group(1))
        s = stats[pos]
        s["n"] += 1
        s["acc"] += int(m.group(2))
        s["pd"] += float(m.group(3))
        s["qd"] += float(m.group(4))
        s["qmax"] += float(m.group(5))
        s["pmax"] += float(m.group(6))
        s["qn"] += int(m.group(7))

    if not stats:
        print("No mtp-diag lines found. Run with BNK_MTP_DIAG=1.", file=sys.stderr)
        return 1

    print(f"{'pos':>3} {'n':>6} {'acc%':>7} {'qmax':>7} {'pmax':>7} {'qmax-pmax':>10} {'pd':>7} {'qd':>7} {'qn':>6}")
    tot_n = tot_acc = 0
    for pos in sorted(stats):
        s = stats[pos]
        n = s["n"]
        tot_n += n
        tot_acc += s["acc"]
        qm = s["qmax"] / n
        pm = s["pmax"] / n
        print(
            f"{pos:3d} {n:6d} {100.0 * s['acc'] / n:6.2f}% {qm:7.4f} {pm:7.4f} {qm - pm:+10.4f} "
            f"{s['pd'] / n:7.4f} {s['qd'] / n:7.4f} {s['qn'] / n:6.1f}"
        )
    print(f"\nTotal drafted={tot_n}, accepted={tot_acc} ({100.0 * tot_acc / tot_n:.2f}%)")
    print("Hint: positions where qmax < pmax are flatter than target and benefit from scale < 1.0 in BNK_DS_SPARK_TEMP_SCALE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
