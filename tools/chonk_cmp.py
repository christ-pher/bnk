"""Compares tests/test_chonk's output with the CPU reference (tools/chonk_ref.py --out).

    python3 tools/chonk_cmp.py REF.npz OURS.bin [--streams OURS_STREAMS.bin]
    python3 tools/chonk_cmp.py REF.npz --ids-out REF_IDS.bin      (the reference's top-64 ids for test_chonk)

Prints the top-1 agreement, a KL estimate over the reference's 64 most likely tokens (the rest of its mass is
negligible for a peaked model; the estimate is a lower bound), the mean next-token NLL of both, and with --streams
the relative RMS difference of the residual streams after every block.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("ours", nargs="?")
    ap.add_argument("--ids-out", default="")
    ap.add_argument("--streams", default="")
    a = ap.parse_args()
    r = np.load(a.ref)
    ids = r["ids"]
    N = len(ids)
    if a.ids_out:
        r["top_ids"].astype(np.int32).tofile(a.ids_out)
        np.savetxt(a.ids_out + ".tokens", ids[None, :], fmt="%d", delimiter=",")
        print(f"{a.ids_out}: {N} rows")
        return 0
    raw = np.fromfile(a.ours, dtype=np.uint8)
    lp = raw[: N * 64 * 4].view(np.float32).reshape(N, 64)
    am = raw[N * 64 * 4: N * 65 * 4].view(np.int32)
    nll = raw[N * 65 * 4: N * 66 * 4].view(np.float32)
    ref_lp = r["top_logits"] - r["lse"][:, None]
    top1 = (am == r["top_ids"][:, 0]).mean()
    pr = np.exp(ref_lp)
    kl = (pr * (ref_lp - lp)).sum(-1)
    print(f"{N} rows: top-1 agreement {100 * top1:.2f}%, KL (top-64) mean {kl.mean():.5f} max {kl.max():.4f} "
          f"(row {int(kl.argmax())}); next-token NLL ours {nll[:-1].mean():.4f} ref {r['nll'].mean():.4f}")
    if a.streams and "streams" in r:
        rs = r["streams"]                           # [blocks][T][3][E]
        ours = np.fromfile(a.streams, dtype=np.float32).reshape(rs.shape)
        for b in range(rs.shape[0]):
            d = np.sqrt(((ours[b] - rs[b]) ** 2).sum() / (rs[b] ** 2).sum())
            print(f"block {b:2d}: streams rel. RMS diff {d:.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
