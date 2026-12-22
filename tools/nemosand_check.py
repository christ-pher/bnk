#!/usr/bin/env python3
"""NemoSand PLE spike real-artifact checker (Task 6), driving tests/test_chonk directly.

    python3 tools/nemosand_check.py --check run    --model M --tokens T --manifest X --mode prefill|decode --streams OUT
    python3 tools/nemosand_check.py --check noop   --model M --tokens T --mode prefill|decode [--blocks 2]
    python3 tools/nemosand_check.py --check hash-ab --model M --tokens T --manifest-true A --manifest-shuffled B [--mode ...]

Modes:
  run     one spike-driver run (the driver's own constraints apply: one GPU, one slot, eager,
          no MTP/parking, no Generator). Exits with the driver's status.
  noop    Step 2 no-op controls: stream dumps from a no-manifest baseline, a disabled manifest
          and an alpha=0 manifest must be byte-for-byte identical. The disabled/alpha=0 manifests
          are generated here (the loader returns before opening any artifact, and the engine
          keeps the original fused path) unless --manifest-disabled/--manifest-alpha0 are given.
          No completion/performance claim is made from these runs.
  hash-ab Step 4 comparison (only after the real artifacts pass validation): true-hash and
          shuffled-hash manifests with the real adapter must both run and produce different
          stream dumps. Generator/server reuse is not claimed or exercised.

--blocks N sets BNK_CHONK_BLOCKS for the residual-only runs (stream dumps, no head expected).
Manifests and artifact paths are user-supplied; nothing is downloaded here. The gated active
runs (table/adapters) are the caller's responsibility and must only start once the table shard
is complete (exact byte size plus loader bounds validation) and adapter acquisition is approved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(path: Path, runtime: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "layer": 1, "runtime": runtime}) + "\n")
    return path


def run_driver(
    *,
    test_chonk: Path,
    model: Path,
    tokens: Path,
    mode: str,
    prompt: int | None,
    manifest: Path | None,
    streams: Path,
    log: Path,
    blocks: int | None,
    strip_manifest_env: bool = False,
) -> int:
    cmd = [
        str(test_chonk),
        "--model",
        str(model),
        "--tokens",
        str(tokens),
        "--mode",
        mode,
        "--streams",
        str(streams),
    ]
    if manifest is not None:
        cmd += ["--manifest", str(manifest)]
    if mode == "decode" and prompt is not None:
        cmd += ["--prompt", str(prompt)]
    env = dict(os.environ)
    if strip_manifest_env:
        env.pop("BNK_NEMOSAND_MANIFEST", None)
    if blocks is not None:
        env["BNK_CHONK_BLOCKS"] = str(blocks)
    streams.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    print("+ " + " ".join(cmd), flush=True)
    with open(log, "wb") as logf:
        rc = subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT).returncode
    print(f"  -> rc={rc} streams={streams} log={log}", flush=True)
    return rc


def compare_pair(label_a: str, path_a: Path, label_b: str, path_b: Path, *, expect_equal: bool) -> bool:
    if not (path_a.exists() and path_b.exists()):
        print(f"FAIL {label_a}/{label_b}: missing stream dump ({path_a}, {path_b})")
        return False
    ha, hb = sha256_of(path_a), sha256_of(path_b)
    same = ha == hb
    print(f"  {label_a}: sha256={ha} bytes={path_a.stat().st_size}")
    print(f"  {label_b}: sha256={hb} bytes={path_b.stat().st_size}")
    if expect_equal and not same:
        print(f"FAIL: {label_a} and {label_b} stream dumps differ, want byte-identical")
        return False
    if not expect_equal and same:
        print(f"FAIL: {label_a} and {label_b} stream dumps are identical, want different (hash mode had no effect?)")
        return False
    print(f"OK: {label_a} vs {label_b} are {'byte-identical' if same else 'different'} as required")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", choices=("run", "noop", "hash-ab"), default="run")
    ap.add_argument("--model", required=True, help="recipient NemoChonk GGUF")
    ap.add_argument("--tokens", required=True, help="token ids file (comma/whitespace separated)")
    ap.add_argument("--test-chonk", default=str(REPO / "build" / "test_chonk"), help="direct spike driver binary")
    ap.add_argument("--mode", choices=("prefill", "decode"), default="prefill")
    ap.add_argument("--prompt", type=int, default=None, help="decode: tokens fed as the prompt first (driver default otherwise)")
    ap.add_argument("--blocks", type=int, default=None, help="set BNK_CHONK_BLOCKS (residual-only runs)")
    ap.add_argument("--out-dir", default=None, help="streams/logs directory (default handled per check)")
    ap.add_argument("--manifest", default=None, help="run mode: manifest passed to the driver")
    ap.add_argument("--manifest-disabled", default=None, help="noop: disabled manifest (generated if omitted)")
    ap.add_argument("--manifest-alpha0", default=None, help="noop: alpha=0 manifest (generated if omitted)")
    ap.add_argument("--manifest-true", "--manifest-a", dest="manifest_true", default=None)
    ap.add_argument("--manifest-shuffled", "--manifest-b", dest="manifest_shuffled", default=None)
    ap.add_argument("--streams", default=None, help="run mode: stream dump output path")
    args = ap.parse_args()

    test_chonk = Path(args.test_chonk)
    model, tokens = Path(args.model), Path(args.tokens)
    if not test_chonk.is_file():
        print(f"driver not found: {test_chonk} (build it: cmake --build build --target test_chonk)")
        return 2
    if not model.is_file() or not tokens.is_file():
        print(f"model/tokens missing: {model} / {tokens}")
        return 2

    out_dir = Path(args.out_dir) if args.out_dir else Path("/tmp/opencode/nemosand-check")
    out_dir.mkdir(parents=True, exist_ok=True)

    def drive(label: str, manifest: Path | None, *, strip_env: bool = False) -> tuple[int, Path]:
        streams = out_dir / f"streams-{label}.bin"
        log = out_dir / f"log-{label}.txt"
        rc = run_driver(test_chonk=test_chonk, model=model, tokens=tokens, mode=args.mode, prompt=args.prompt,
                        manifest=manifest, streams=streams, log=log, blocks=args.blocks,
                        strip_manifest_env=strip_env)
        return rc, streams

    if args.check == "run":
        if not args.streams:
            ap.error("--streams is required for --check run")
        manifest = Path(args.manifest) if args.manifest else None
        log = out_dir / "log-run.txt"
        return run_driver(test_chonk=test_chonk, model=model, tokens=tokens, mode=args.mode,
                          prompt=args.prompt, manifest=manifest, streams=Path(args.streams), log=log,
                          blocks=args.blocks)

    if args.check == "noop":
        disabled = Path(args.manifest_disabled) if args.manifest_disabled else write_manifest(
            out_dir / "manifest-disabled.json", {"enabled": False, "alpha": 0.8})
        alpha0 = Path(args.manifest_alpha0) if args.manifest_alpha0 else write_manifest(
            out_dir / "manifest-alpha0.json", {"enabled": True, "alpha": 0.0})
        print(f"disabled manifest: {disabled}\nalpha0 manifest:   {alpha0}")
        rc_base, s_base = drive("baseline", None, strip_env=True)
        rc_dis, s_dis = drive("disabled", disabled)
        rc_alp, s_alp = drive("alpha0", alpha0)
        ok = rc_base == rc_dis == rc_alp == 0
        if not ok:
            print(f"FAIL: a no-op control run failed (baseline={rc_base} disabled={rc_dis} alpha0={rc_alp}); logs in {out_dir}")
            return 1
        ok &= compare_pair("baseline", s_base, "disabled", s_dis, expect_equal=True)
        ok &= compare_pair("baseline", s_base, "alpha0", s_alp, expect_equal=True)
        ok &= compare_pair("disabled", s_dis, "alpha0", s_alp, expect_equal=True)
        print("noop controls: " + ("PASS (byte-identical stream dumps; no performance claim)" if ok else "FAIL"))
        return 0 if ok else 1

    # hash-ab
    if not (args.manifest_true and args.manifest_shuffled):
        ap.error("--manifest-true and --manifest-shuffled are required for --check hash-ab")
    rc_true, s_true = drive("true", Path(args.manifest_true))
    rc_shuf, s_shuf = drive("shuffled", Path(args.manifest_shuffled))
    if rc_true != 0 or rc_shuf != 0:
        print(f"FAIL: a hash-ab run failed (true={rc_true} shuffled={rc_shuf}); logs in {out_dir}")
        return 1
    ok = compare_pair("true", s_true, "shuffled", s_shuf, expect_equal=False)
    print("hash-ab: " + ("PASS (true/shuffled outputs differ)" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
