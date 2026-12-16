#!/usr/bin/env python3
"""Extract a rank-1 abliteration direction (BNKA) from a base GGUF and its abliterated GGUF.

    .venv/bin/python tools/extract_ablit.py \\
        --base BASE-00001-of-0000N.gguf \\
        --abl  ABL-00001-of-0000N.gguf \\
        --out  ~/.cache/bnk/ablit-qwen4-35b-a3b.bnka

Supports both Qwen4 (attn_output / ssm_out / ffn_down_shexp / ffn_down_exps, BF16+Q8_0) and DeepSeek-V4.1
(attn_output_b, Q5_K across multi-shard GGUFs). In both models Huihui's abliteration obeys the rank-1 output
projection W' = (I - alpha * u u^T) W with a single shared unit vector u in R^{n_embd} across the patched
layers. Storing (u, alpha, layer_lo, layer_hi) in an 8-20 KiB BNKA file lets bnk hot-load and apply the
abliteration at run time per request / per slot with zero weight duplication, zero VRAM overhead, and zero
cost for regular requests.

BNKA v1 layout (little-endian):
    char     magic[4] = "BNKA"
    uint32_t version  = 1
    uint32_t n_embd
    uint32_t layer_lo  (inclusive)
    uint32_t layer_hi  (inclusive)
    uint32_t n_vecs    (1 = shared across [layer_lo, layer_hi], or layer_hi - layer_lo + 1 = per-layer)
    float    alpha     (default projection strength, e.g. 1.6 for Qwen4, ~4.59 for DeepSeek-V4.1)
    float    vecs[n_vecs][n_embd]  (unit-norm float32 directions)
"""
from __future__ import annotations

import argparse
import mmap
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q5_K = 13
GGML_BF16 = 30

_SCALAR_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _shard_paths(first: Path) -> list[Path]:
    m = re.match(r"^(.*)-00001-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    stem, total = m.group(1), int(m.group(2))
    out = [first.with_name(f"{stem}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]
    return [p for p in out if p.exists()]


def _read_gguf_index(path: Path):
    """Minimal mmap GGUF tensor table reader (skips materializing vocab string arrays)."""
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    pos = 0
    magic, _ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", mm, pos)
    pos += 24
    if magic != b"GGUF":
        mm.close()
        f.close()
        raise ValueError(f"{path}: not a GGUF file")

    def skip_val(vtype: int, p: int) -> int:
        if vtype in _SCALAR_SZ:
            return p + _SCALAR_SZ[vtype]
        if vtype == 8:
            (slen,) = struct.unpack_from("<Q", mm, p)
            return p + 8 + slen
        if vtype == 9:
            etype, cnt = struct.unpack_from("<IQ", mm, p)
            p += 12
            if etype in _SCALAR_SZ:
                return p + cnt * _SCALAR_SZ[etype]
            for _ in range(cnt):
                p = skip_val(etype, p)
            return p
        raise ValueError(f"{path}: unsupported GGUF value type {vtype}")

    align = 32
    for _ in range(n_kv):
        (klen,) = struct.unpack_from("<Q", mm, pos)
        pos += 8
        key = mm[pos : pos + klen]
        pos += klen
        (vtype,) = struct.unpack_from("<I", mm, pos)
        pos += 4
        if key == b"general.alignment" and vtype == 4:
            (align,) = struct.unpack_from("<I", mm, pos)
        pos = skip_val(vtype, pos)

    tensors = {}
    for _ in range(n_tensors):
        (nlen,) = struct.unpack_from("<Q", mm, pos)
        pos += 8
        name = mm[pos : pos + nlen].decode("utf-8")
        pos += nlen
        (nd,) = struct.unpack_from("<I", mm, pos)
        pos += 4
        dims = struct.unpack_from(f"<{nd}Q", mm, pos)
        pos += 8 * nd
        ttype, off = struct.unpack_from("<IQ", mm, pos)
        pos += 12
        tensors[name] = (dims, ttype, off)

    data_off = (pos + align - 1) // align * align
    return f, mm, data_off, tensors


class _ShardedGguf:
    """Opens every shard of a GGUF model and exposes a unified tensor lookup."""

    def __init__(self, first: Path):
        self._handles = []
        self.tensors: dict[str, tuple[mmap.mmap, int, tuple, int, int]] = {}
        for p in _shard_paths(first):
            f, mm, do, ts = _read_gguf_index(p)
            self._handles.append((f, mm))
            for name, (dims, ttype, off) in ts.items():
                self.tensors[name] = (mm, do, dims, ttype, off)

    def close(self):
        for f, mm in self._handles:
            mm.close()
            f.close()
        self._handles.clear()


def _tensor_nbytes(dims, ttype: int) -> int:
    ne0 = dims[0]
    rows = 1
    for d in dims[1:]:
        rows *= d
    if ttype == GGML_F32:
        return rows * ne0 * 4
    if ttype in (GGML_F16, GGML_BF16):
        return rows * ne0 * 2
    if ttype == GGML_Q8_0:
        return rows * (ne0 // 32) * 34
    if ttype == GGML_Q5_K:
        return rows * (ne0 // 256) * 176
    import gguf
    qtype = gguf.GGMLQuantizationType(ttype)
    bs, ts = gguf.GGML_QUANT_SIZES[qtype]
    return rows * (ne0 // bs) * ts


def _bytes_equal(eb, ea) -> bool:
    mmb, dob, db, tb, ob = eb
    mma, doa, da, ta, oa = ea
    if db != da or tb != ta:
        return False
    n = _tensor_nbytes(db, tb)
    if n <= 0:
        return True
    return mmb[dob + ob : dob + ob + n] == mma[doa + oa : doa + oa + n]


def _read_2d_f32(entry) -> np.ndarray:
    mm, data_off, dims, ttype, off = entry
    if len(dims) != 2:
        raise ValueError(f"expected 2D tensor, got shape {dims}")
    ne0, ne1 = dims
    base = data_off + off
    if ttype == GGML_BF16:
        u16 = np.frombuffer(mm, dtype=np.uint16, count=ne0 * ne1, offset=base)
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(ne1, ne0)
    if ttype == GGML_F16:
        return np.frombuffer(mm, dtype=np.float16, count=ne0 * ne1, offset=base).astype(np.float32).reshape(ne1, ne0)
    if ttype == GGML_F32:
        return np.frombuffer(mm, dtype=np.float32, count=ne0 * ne1, offset=base).copy().reshape(ne1, ne0)
    if ttype == GGML_Q8_0:
        nb = ne0 // 32
        raw = np.frombuffer(mm, dtype=np.uint8, count=ne1 * nb * 34, offset=base).reshape(ne1, nb, 34)
        scales = raw[:, :, :2].copy().view(np.float16).astype(np.float32)
        qs = raw[:, :, 2:].view(np.int8).astype(np.float32)
        return (qs * scales).reshape(ne1, ne0)
    import gguf
    qtype = gguf.GGMLQuantizationType(ttype)
    nbytes = _tensor_nbytes(dims, ttype)
    raw = np.frombuffer(mm, dtype=np.uint8, count=nbytes, offset=base).reshape(ne1, nbytes // ne1)
    return gguf.dequantize(raw, qtype).astype(np.float32).reshape(ne1, ne0)


def _read_q8_0_expert(entry, e: int) -> np.ndarray:
    mm, data_off, dims, ttype, off = entry
    if ttype != GGML_Q8_0 or len(dims) != 3:
        raise ValueError(f"expected 3D Q8_0 expert tensor, got type {ttype} shape {dims}")
    ne0, ne1, _nexp = dims
    nb = ne0 // 32
    exp_bytes = ne1 * nb * 34
    raw = np.frombuffer(mm, dtype=np.uint8, count=exp_bytes, offset=data_off + off + e * exp_bytes).reshape(ne1, nb, 34)
    scales = raw[:, :, :2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, :, 2:].view(np.int8).astype(np.float32)
    return (qs * scales).reshape(ne1, ne0)


def _top_left_singular_vec(dw: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Fast top-2 singular values & top-1 left singular vector of dw [E, K] via randomized subspace iteration."""
    rng = np.random.default_rng(0)
    Q = rng.standard_normal((dw.shape[1], 8)).astype(np.float32)
    for _ in range(4):
        Y = dw @ Q
        Q, _ = np.linalg.qr(dw.T @ Y)
    Y = dw @ Q
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ dw
    ub, s, _ = np.linalg.svd(B, full_matrices=False)
    u = (Q @ ub[:, 0]).astype(np.float64)
    u /= np.linalg.norm(u)
    return u, float(s[0]), float(s[1]) if len(s) > 1 else 0.0


def extract_bnka(base_path: Path, abl_path: Path, out_path: Path, per_layer: bool = False, quiet: bool = False) -> dict:
    gb = _ShardedGguf(base_path)
    ga = _ShardedGguf(abl_path)
    try:
        layer_re = re.compile(r"^blk\.(\d+)\.(attn_output|attn_output_b|ssm_out|ffn_down_shexp)\.weight$")
        by_layer: dict[int, list[str]] = {}
        for name, eb in gb.tensors.items():
            m = layer_re.match(name)
            if not m or name not in ga.tensors:
                continue
            if not _bytes_equal(eb, ga.tensors[name]):
                by_layer.setdefault(int(m.group(1)), []).append(name)

        if not by_layer:
            raise RuntimeError("no differing attn_output / attn_output_b / ssm_out / ffn_down_shexp tensors found between base and abliterated GGUF")

        layers = sorted(by_layer)
        layer_lo, layer_hi = layers[0], layers[-1]
        if layers != list(range(layer_lo, layer_hi + 1)):
            raise RuntimeError(f"patched layers are not contiguous: {layers}")

        n_embd = None
        vecs = []
        alphas = []
        worst_rel_dense = 0.0
        worst_rel_exp = 0.0
        min_s_ratio = float("inf")

        for il in layers:
            wbs = []
            dws = []
            for name in sorted(by_layer[il]):
                wb = _read_2d_f32(gb.tensors[name])
                wa = _read_2d_f32(ga.tensors[name])
                if n_embd is None:
                    n_embd = wb.shape[0]
                elif wb.shape[0] != n_embd:
                    raise RuntimeError(f"{name}: output dim {wb.shape[0]} != {n_embd}")
                wbs.append(wb)
                dws.append(wa - wb)
            wb_cat = np.concatenate(wbs, axis=1)
            dw_cat = np.concatenate(dws, axis=1)
            u, s1, s2 = _top_left_singular_vec(dw_cat)
            if vecs and float(np.dot(u, vecs[0])) < 0:
                u = -u
            elif not vecs and u[int(np.argmax(np.abs(u)))] < 0:
                u = -u
            v = u @ wb_cat
            alpha = -float(np.dot((u @ dw_cat), v) / (np.dot(v, v) + 1e-12))
            pred_dw = -alpha * np.outer(u, v)
            rel_dense = float(np.linalg.norm(dw_cat - pred_dw) / (np.linalg.norm(wb_cat) + 1e-12))
            worst_rel_dense = max(worst_rel_dense, rel_dense)
            min_s_ratio = min(min_s_ratio, s1 / (s2 + 1e-12))
            vecs.append(u)
            alphas.append(alpha)

            # Spot-check expert 0 if ffn_down_exps is Q8_0 and modified
            exp_name = f"blk.{il}.ffn_down_exps.weight"
            if (exp_name in gb.tensors and exp_name in ga.tensors
                    and gb.tensors[exp_name][3] == GGML_Q8_0
                    and not _bytes_equal(gb.tensors[exp_name], ga.tensors[exp_name])):
                wbe = _read_q8_0_expert(gb.tensors[exp_name], 0)
                wae = _read_q8_0_expert(ga.tensors[exp_name], 0)
                dwe = wae - wbe
                ve = u @ wbe
                rel_exp = float(np.linalg.norm(dwe + alpha * np.outer(u, ve)) / (np.linalg.norm(wbe) + 1e-12))
                worst_rel_exp = max(worst_rel_exp, rel_exp)

        U = np.stack(vecs, axis=0)  # [L, n_embd]
        cos_mat = np.abs(U @ U.T)
        min_cos = float(cos_mat.min())
        alpha_mean = float(np.mean(alphas))
        alpha_spread = float(np.max(alphas) - np.min(alphas))

        shared = (not per_layer) and min_cos >= 0.999
        if shared:
            _, _, vt = np.linalg.svd(U, full_matrices=False)
            u_glob = vt[0]
            if float(np.dot(u_glob, vecs[0])) < 0:
                u_glob = -u_glob
            u_glob = (u_glob / np.linalg.norm(u_glob)).astype(np.float32)
            out_vecs = u_glob.reshape(1, n_embd)
        else:
            out_vecs = (U / np.linalg.norm(U, axis=1, keepdims=True)).astype(np.float32)

        alpha_round = round(alpha_mean * 20.0) / 20.0
        alpha_out = alpha_round if abs(alpha_mean - alpha_round) < 1e-3 and alpha_spread < 2e-3 else alpha_mean

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + ".tmp")
        header = struct.pack("<4sIIIIIf", b"BNKA", 1, n_embd, layer_lo, layer_hi, out_vecs.shape[0], float(alpha_out))
        with open(tmp, "wb") as w:
            w.write(header)
            w.write(np.ascontiguousarray(out_vecs, dtype="<f4").tobytes())
        os.replace(tmp, out_path)

        info = {
            "path": str(out_path),
            "bytes": out_path.stat().st_size,
            "n_embd": n_embd,
            "layer_lo": layer_lo,
            "layer_hi": layer_hi,
            "n_vecs": int(out_vecs.shape[0]),
            "shared": shared,
            "alpha": float(alpha_out),
            "alpha_mean": alpha_mean,
            "alpha_spread": alpha_spread,
            "min_cos": min_cos,
            "min_s1_s2": min_s_ratio,
            "worst_rel_dense": worst_rel_dense,
            "worst_rel_exp": worst_rel_exp,
        }
        if not quiet:
            exp_s = f" exp<={worst_rel_exp:.5f}" if worst_rel_exp > 0 else ""
            print(
                f"wrote {out_path} ({info['bytes']:,} bytes): layers {layer_lo}-{layer_hi}, "
                f"n_embd={n_embd}, {'shared' if shared else 'per-layer'} ({info['n_vecs']} vec), "
                f"alpha={alpha_out:.4f} (measured {alpha_mean:.4f} +/- {alpha_spread/2:.4f}), "
                f"min|cos|={min_cos:.6f}, s1/s2>={min_s_ratio:.1f}, "
                f"err/W dense<={worst_rel_dense:.5f}{exp_s}"
            )
        return info
    finally:
        gb.close()
        ga.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="base model first GGUF shard")
    ap.add_argument("--abl", required=True, help="abliterated model first GGUF shard")
    ap.add_argument("--out", required=True, help="output .bnka path")
    ap.add_argument("--per-layer", action="store_true", help="store one direction per layer even when layers share one")
    a = ap.parse_args()
    extract_bnka(Path(a.base).expanduser(), Path(a.abl).expanduser(), Path(a.out).expanduser(), per_layer=a.per_layer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
