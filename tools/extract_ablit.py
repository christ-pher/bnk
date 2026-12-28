#!/usr/bin/env python3
"""Extract a rank-1 abliteration direction (BNKA) from a base GGUF and an abliterated GGUF or Huihui XOR patch.

    .venv/bin/python tools/extract_ablit.py \\
        --base BASE-00001-of-0000N.gguf \\
        --abl  ABL-00001-of-0000N.gguf \\
        --out  ~/.cache/bnk/ablit-qwen4-35b-a3b.bnka

    .venv/bin/python tools/extract_ablit.py \\
        --base BASE-00001-of-0000N.gguf \\
        --abl  ~/.cache/bnk/huihui/deepseek-1214-patch/patch-unsloth/patch-unsloth-Q8 \\
        --start-layer 8 --end-layer 28 \\
        --out  ~/.cache/bnk/huihui/ablit-deepseek-v4.1-flash-1214.bnka

Supports both Qwen4 (attn_output / ssm_out / ffn_down_shexp / ffn_down_exps, BF16+Q8_0) and DeepSeek-V4.1
(attn_output_b / ffn_down_shexp, Q8_0/Q5_K across multi-shard GGUFs or Huihui XOR-encoded patch directories).
In both models Huihui's abliteration obeys the rank-1 output projection W' = (I - alpha * u u^T) W with a
single shared unit vector u in R^{n_embd} across the patched layers. Storing (u, alpha, layer_lo, layer_hi)
in an 8-20 KiB BNKA file lets bnk hot-load and apply the abliteration at run time per request / per slot
with zero weight duplication, zero VRAM overhead, and zero cost for regular requests.

BNKA v1 layout (little-endian):
    char     magic[4] = "BNKA"
    uint32_t version  = 1
    uint32_t n_embd
    uint32_t layer_lo  (inclusive)
    uint32_t layer_hi  (inclusive)
    uint32_t n_vecs    (1 = shared across [layer_lo, layer_hi], or layer_hi - layer_lo + 1 = per-layer)
    float    alpha     (default projection strength, e.g. 1.6 for Qwen4, ~4.30 for DeepSeek-V4.1-1214)
    float    vecs[n_vecs][n_embd]  (unit-norm float32 directions)
"""
from __future__ import annotations

import argparse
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
    if first.is_dir():
        return sorted(first.glob("*.gguf"))
    m = re.match(r"^(.*)-00001-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    stem, total = m.group(1), int(m.group(2))
    out = [first.with_name(f"{stem}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]
    return [p for p in out if p.exists()]


def _detect_xor_key(abl_path: Path) -> bytes | None:
    """Detect a Huihui XOR patch .key file next to abl_path (file or directory)."""
    if abl_path.is_dir():
        keys = sorted(abl_path.glob("*.key"))
        if len(keys) == 1:
            return keys[0].read_text(encoding="utf-8").strip().encode("utf-8")
        return None
    direct = abl_path.with_name(abl_path.name + ".key")
    if direct.is_file():
        return direct.read_text(encoding="utf-8").strip().encode("utf-8")
    keys = sorted(abl_path.parent.glob("*.key"))
    if len(keys) == 1:
        return keys[0].read_text(encoding="utf-8").strip().encode("utf-8")
    return None


def _read_gguf_header(path: Path):
    """Read only the GGUF header without mmap'ing tensor payloads (avoids page-cache pressure on loaded servers)."""
    f = open(path, "rb")
    # Grow buffer if a GGUF has unusually large metadata (e.g. huge vocab)
    fsize = os.fstat(f.fileno()).st_size
    cap = min(fsize, 16 * 1024 * 1024)
    buf = f.read(cap)

    def ensure(need: int):
        nonlocal buf, cap
        if need <= len(buf):
            return
        while cap < need:
            cap = min(fsize, cap * 2)
        f.seek(len(buf))
        buf += f.read(cap - len(buf))

    pos = 0
    ensure(24)
    magic, _ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", buf, pos)
    pos += 24
    if magic != b"GGUF":
        f.close()
        raise ValueError(f"{path}: not a GGUF file")

    def skip_val(vtype: int, p: int) -> int:
        if vtype in _SCALAR_SZ:
            p += _SCALAR_SZ[vtype]
            ensure(p)
            return p
        if vtype == 8:
            ensure(p + 8)
            (slen,) = struct.unpack_from("<Q", buf, p)
            p += 8 + slen
            ensure(p)
            return p
        if vtype == 9:
            ensure(p + 12)
            etype, cnt = struct.unpack_from("<IQ", buf, p)
            p += 12
            if etype in _SCALAR_SZ:
                p += cnt * _SCALAR_SZ[etype]
                ensure(p)
                return p
            for _ in range(cnt):
                p = skip_val(etype, p)
            return p
        raise ValueError(f"{path}: unsupported GGUF value type {vtype}")

    align = 32
    for _ in range(n_kv):
        ensure(pos + 8)
        (klen,) = struct.unpack_from("<Q", buf, pos)
        pos += 8
        ensure(pos + klen + 4)
        key = buf[pos : pos + klen]
        pos += klen
        (vtype,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        if key == b"general.alignment" and vtype == 4:
            ensure(pos + 4)
            (align,) = struct.unpack_from("<I", buf, pos)
        pos = skip_val(vtype, pos)

    tensors = {}
    for _ in range(n_tensors):
        ensure(pos + 8)
        (nlen,) = struct.unpack_from("<Q", buf, pos)
        pos += 8
        ensure(pos + nlen + 4)
        name = buf[pos : pos + nlen].decode("utf-8")
        pos += nlen
        (nd,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        ensure(pos + 8 * nd + 12)
        dims = struct.unpack_from(f"<{nd}Q", buf, pos)
        pos += 8 * nd
        ttype, off = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        tensors[name] = (dims, ttype, off)

    data_off = (pos + align - 1) // align * align
    return f, data_off, tensors


class _ShardedGguf:
    """Opens every shard of a GGUF model (or patch directory) and exposes a unified tensor lookup."""

    def __init__(self, first: Path, xor_key: bytes | None = None):
        self._handles = []
        self.xor_key = np.frombuffer(xor_key, dtype=np.uint8) if xor_key else None
        self.tensors: dict[str, tuple[object, int, tuple, int, int]] = {}
        paths = _shard_paths(first)
        if not paths:
            raise FileNotFoundError(f"no .gguf files found for {first}")
        for p in paths:
            f, do, ts = _read_gguf_header(p)
            self._handles.append(f)
            for name, (dims, ttype, off) in ts.items():
                self.tensors[name] = (f, do, dims, ttype, off)

    def resolve(self, base_name: str, base_ttype: int) -> str | None:
        """Resolve a tensor name directly or via Huihui's '<name>_<ggml_type>' patch naming."""
        if base_name in self.tensors:
            return base_name
        typed = f"{base_name}_{base_ttype}"
        if typed in self.tensors:
            return typed
        q8 = f"{base_name}_{GGML_Q8_0}"
        if q8 in self.tensors:
            return q8
        return None

    def close(self):
        for f in self._handles:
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


def _pread_bytes(f, pos: int, nbytes: int) -> bytearray:
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    fd = f.fileno()
    got = 0
    while got < nbytes:
        chunk = os.pread(fd, nbytes - got, pos + got)
        if not chunk:
            raise EOFError(f"short pread at offset {pos + got}")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return buf


def _xor_inplace(u8: np.ndarray, key_u8: np.ndarray | None):
    if key_u8 is None or key_u8.size == 0:
        return
    n, k = u8.size, key_u8.size
    m, r = divmod(n, k)
    if m > 0:
        head = u8[: m * k].reshape(m, k)
        np.bitwise_xor(head, key_u8, out=head)
    if r > 0:
        np.bitwise_xor(u8[m * k :], key_u8[:r], out=u8[m * k :])


def _dims_2d(dims) -> tuple[int, int]:
    """Collapse trailing singleton dimensions (e.g. (8192, 5120, 1, 1) -> (8192, 5120))."""
    eff = [d for d in dims if d != 1]
    if len(eff) == 2:
        return eff[0], eff[1]
    if len(dims) == 2:
        return dims[0], dims[1]
    raise ValueError(f"expected 2D tensor, got shape {dims}")


def _bytes_equal(eb, ea, xor_key: np.ndarray | None = None) -> bool:
    fb, dob, db, tb, ob = eb
    fa, doa, da, ta, oa = ea
    if tb != ta:
        return False
    try:
        if _dims_2d(db) != _dims_2d(da):
            return False
    except ValueError:
        if db != da:
            return False
    n = _tensor_nbytes(db, tb)
    if n <= 0:
        return True
    rb = _pread_bytes(fb, dob + ob, n)
    ra = _pread_bytes(fa, doa + oa, n)
    if xor_key is not None:
        _xor_inplace(np.frombuffer(ra, dtype=np.uint8), xor_key)
    return rb == ra


def _read_2d_f32_into(entry, out_pool: np.ndarray, xor_key: np.ndarray | None = None) -> np.ndarray:
    f, data_off, dims, ttype, off = entry
    ne0, ne1 = _dims_2d(dims)
    nbytes = _tensor_nbytes((ne0, ne1), ttype)
    raw_buf = _pread_bytes(f, data_off + off, nbytes)
    u8 = np.frombuffer(raw_buf, dtype=np.uint8)
    _xor_inplace(u8, xor_key)
    out = out_pool[: ne1 * ne0].reshape(ne1, ne0)
    if ttype == GGML_BF16:
        u16 = np.frombuffer(raw_buf, dtype=np.uint16, count=ne0 * ne1)
        out_u32 = out.view(np.uint32).ravel()
        out_u32[:] = u16
        np.left_shift(out_u32, 16, out=out_u32)
        return out
    if ttype == GGML_F16:
        np.copyto(out, np.frombuffer(raw_buf, dtype=np.float16, count=ne0 * ne1).reshape(ne1, ne0))
        return out
    if ttype == GGML_F32:
        np.copyto(out, np.frombuffer(raw_buf, dtype=np.float32, count=ne0 * ne1).reshape(ne1, ne0))
        return out
    if ttype == GGML_Q8_0:
        nb = ne0 // 32
        dec = u8.reshape(ne1, nb, 34)
        sc = dec[:, :, :2].copy().view(np.float16).astype(np.float32)
        out_3d = out.reshape(ne1, nb, 32)
        np.copyto(out_3d, dec[:, :, 2:].view(np.int8))
        out_3d *= sc
        return out
    import gguf
    qtype = gguf.GGMLQuantizationType(ttype)
    raw = u8.reshape(ne1, nbytes // ne1)
    np.copyto(out, gguf.dequantize(raw, qtype).reshape(ne1, ne0))
    return out


def _read_q8_0_expert(entry, e: int, xor_key: np.ndarray | None = None) -> np.ndarray:
    f, data_off, dims, ttype, off = entry
    if ttype != GGML_Q8_0 or len(dims) != 3:
        raise ValueError(f"expected 3D Q8_0 expert tensor, got type {ttype} shape {dims}")
    ne0, ne1, _nexp = dims
    nb = ne0 // 32
    exp_bytes = ne1 * nb * 34
    raw_buf = _pread_bytes(f, data_off + off + e * exp_bytes, exp_bytes)
    u8 = np.frombuffer(raw_buf, dtype=np.uint8)
    _xor_inplace(u8, xor_key)
    dec = u8.reshape(ne1, nb, 34)
    sc = dec[:, :, :2].copy().view(np.float16).astype(np.float32)
    out = np.empty((ne1, nb, 32), dtype=np.float32)
    np.copyto(out, dec[:, :, 2:].view(np.int8))
    out *= sc
    return out.reshape(ne1, ne0)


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


def extract_bnka(
    base_path: Path,
    abl_path: Path,
    out_path: Path,
    per_layer: bool = False,
    start_layer: int | None = None,
    end_layer: int | None = None,
    quiet: bool = False,
) -> dict:
    xor_key = _detect_xor_key(abl_path)
    gb = _ShardedGguf(base_path)
    ga = _ShardedGguf(abl_path, xor_key=xor_key)
    try:
        layer_re = re.compile(r"^blk\.(\d+)\.(attn_output|attn_output_b|ssm_out|ffn_down_shexp)\.weight$")
        by_layer: dict[int, list[tuple[str, str]]] = {}
        for name, eb in gb.tensors.items():
            m = layer_re.match(name)
            if not m:
                continue
            il = int(m.group(1))
            if start_layer is not None and il < start_layer:
                continue
            if end_layer is not None and il > end_layer:
                continue
            aname = ga.resolve(name, eb[3])
            if aname is None:
                continue
            if not _bytes_equal(eb, ga.tensors[aname], ga.xor_key):
                by_layer.setdefault(il, []).append((name, aname))

        if not by_layer:
            raise RuntimeError(
                "no differing attn_output / attn_output_b / ssm_out / ffn_down_shexp tensors found between base and abliterated GGUF"
            )

        layers = sorted(by_layer)
        layer_lo, layer_hi = layers[0], layers[-1]
        if layers != list(range(layer_lo, layer_hi + 1)):
            raise RuntimeError(f"patched layers are not contiguous: {layers}")

        n_embd = None
        max_elems = 0
        for il in layers:
            for bname, _aname in by_layer[il]:
                ne0, ne1 = _dims_2d(gb.tensors[bname][2])
                if n_embd is None:
                    n_embd = ne1
                elif ne1 != n_embd:
                    raise RuntimeError(f"{bname}: output dim {ne1} != {n_embd}")
                max_elems = max(max_elems, ne0 * ne1)

        # Allocate two reusable float32 scratch pools once (avoids per-layer THP compaction stalls)
        wb_pool = np.empty(max_elems, dtype=np.float32)
        dw_pool = np.empty(max_elems, dtype=np.float32)

        vecs = []
        alphas = []
        worst_rel_dense = 0.0
        worst_rel_exp = 0.0
        min_s_ratio = float("inf")
        u_ref = None

        for il in layers:
            layer_us = []
            layer_num = 0.0
            layer_den = 0.0
            for bname, aname in sorted(by_layer[il]):
                wb = _read_2d_f32_into(gb.tensors[bname], wb_pool)
                dw = _read_2d_f32_into(ga.tensors[aname], dw_pool, ga.xor_key)
                dw -= wb
                u, s1, s2 = _top_left_singular_vec(dw)
                if u_ref is None:
                    u_ref = u.copy()
                    if u_ref[int(np.argmax(np.abs(u_ref)))] < 0:
                        u_ref = -u_ref
                if float(np.dot(u, u_ref)) < 0:
                    u = -u
                u32 = u.astype(np.float32)
                v = (u32 @ wb).astype(np.float64)
                udw = (u32 @ dw).astype(np.float64)
                vv = float(np.dot(v, v))
                uv = float(np.dot(udw, v))
                n_wb = float(np.linalg.norm(wb))
                n_dw = float(np.linalg.norm(dw))
                a_t = -uv / (vv + 1e-12)
                res2 = max(0.0, n_dw * n_dw + 2.0 * a_t * uv + a_t * a_t * vv)
                rel_dense = float(np.sqrt(res2)) / (n_wb + 1e-12)
                worst_rel_dense = max(worst_rel_dense, rel_dense)
                min_s_ratio = min(min_s_ratio, s1 / (s2 + 1e-12))
                layer_us.append(u)
                layer_num += -uv
                layer_den += vv
            u_layer = np.mean(layer_us, axis=0)
            u_layer /= np.linalg.norm(u_layer)
            alpha = float(layer_num / (layer_den + 1e-12))
            vecs.append(u_layer)
            alphas.append(alpha)

            # Spot-check expert 0 if ffn_down_exps is Q8_0 and modified
            exp_name = f"blk.{il}.ffn_down_exps.weight"
            if (
                exp_name in gb.tensors
                and exp_name in ga.tensors
                and gb.tensors[exp_name][3] == GGML_Q8_0
                and not _bytes_equal(gb.tensors[exp_name], ga.tensors[exp_name], ga.xor_key)
            ):
                u32 = u_layer.astype(np.float32)
                wbe = _read_q8_0_expert(gb.tensors[exp_name], 0)
                wae = _read_q8_0_expert(ga.tensors[exp_name], 0, ga.xor_key)
                wae -= wbe
                ve = (u32 @ wbe).astype(np.float64)
                udwe = (u32 @ wae).astype(np.float64)
                n_wbe = float(np.linalg.norm(wbe))
                n_dwe = float(np.linalg.norm(wae))
                res2e = max(0.0, n_dwe * n_dwe + 2.0 * alpha * float(np.dot(udwe, ve)) + alpha * alpha * float(np.dot(ve, ve)))
                rel_exp = float(np.sqrt(res2e)) / (n_wbe + 1e-12)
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
            mode_s = " (XOR patch)" if xor_key is not None else ""
            print(
                f"wrote {out_path} ({info['bytes']:,} bytes){mode_s}: layers {layer_lo}-{layer_hi}, "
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
    ap.add_argument("--abl", required=True, help="abliterated model first GGUF shard, or Huihui XOR patch file/directory")
    ap.add_argument("--out", required=True, help="output .bnka path")
    ap.add_argument("--start-layer", type=int, default=None, help="first layer index to include (inclusive)")
    ap.add_argument("--end-layer", type=int, default=None, help="last layer index to include (inclusive)")
    ap.add_argument("--per-layer", action="store_true", help="store one direction per layer even when layers share one")
    a = ap.parse_args()
    extract_bnka(
        Path(a.base).expanduser(),
        Path(a.abl).expanduser(),
        Path(a.out).expanduser(),
        per_layer=a.per_layer,
        start_layer=a.start_layer,
        end_layer=a.end_layer,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
