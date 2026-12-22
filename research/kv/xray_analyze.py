#!/usr/bin/env python3
"""KV Physics X-Ray: Empirically tests all 4 universal KV compression paradigms on real
captured K, V, Q tensors from Muse-Glimmer (NoPE GQA), Inkling-2 (Looped NoPE+RelBias),
and Qwen4-35B-A3B (Partial RoPE 64/256)."""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np


def fwht_last_axis(x: np.ndarray) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform along the last axis (power-of-2 D)."""
    d = x.shape[-1]
    assert d & (d - 1) == 0
    y = x.astype(np.float32, copy=True)
    h = 1
    while h < d:
        y = y.reshape(*x.shape[:-1], d // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :].copy()
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        h *= 2
    return y.reshape(x.shape) / math.sqrt(d)


def deterministic_rht_signs(d: int, seed: int = 1337) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=d)


def rht(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    return fwht_last_axis(x * signs)


def irht(y: np.ndarray, signs: np.ndarray) -> np.ndarray:
    return fwht_last_axis(y) * signs


def quant_sym_group(x: np.ndarray, bits: int, group: int = 32) -> np.ndarray:
    """Symmetric group-wise uniform quantization (matches q8_0 when bits=8, group=32)."""
    orig_shape = x.shape
    d = orig_shape[-1]
    xg = x.reshape(-1, d // group, group)
    qmax = (1 << (bits - 1)) - 1  # 127 for 8-bit, 7 for 4-bit, 3 for 3-bit, 1 for 2-bit
    if bits == 2:
        # 2-bit symmetric Lloyd-Max-like 4-level grid: {-1.5, -0.5, +0.5, +1.5} * scale
        rms = np.sqrt(np.mean(xg * xg, axis=-1, keepdims=True) + 1e-12)
        s = rms * 0.9957
        q = np.clip(np.round(xg / s - 0.5), -2, 1) + 0.5
        return (q * s).reshape(orig_shape)
    if bits == 3:
        # 3-bit 8-level optimal Gaussian Lloyd-Max levels (unit variance)
        levels = np.array([-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519], dtype=np.float32)
        rms = np.sqrt(np.mean(xg * xg, axis=-1, keepdims=True) + 1e-12)
        xn = xg / rms
        idx = np.argmin(np.abs(xn[..., None] - levels), axis=-1)
        return (levels[idx] * rms).reshape(orig_shape)
    if bits == 4:
        # 4-bit 16-level optimal Gaussian Lloyd-Max (or absmax)
        amax = np.max(np.abs(xg), axis=-1, keepdims=True) + 1e-12
        s = amax / 7.5
        q = np.clip(np.round(xg / s - 0.5), -8, 7) + 0.5
        return (q * s).reshape(orig_shape)
    amax = np.max(np.abs(xg), axis=-1, keepdims=True) + 1e-12
    s = amax / float(qmax)
    q = np.clip(np.round(xg / s), -qmax, qmax)
    return (q * s).reshape(orig_shape)


def quant_nvfp4(x: np.ndarray) -> np.ndarray:
    """Exact NVFP4 E2M1 with block size 16 (matching src/kernels/kvq.cuh)."""
    grid = np.array([-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    orig_shape = x.shape
    d = orig_shape[-1]
    xg = x.reshape(-1, d // 16, 16)
    s = np.max(np.abs(xg), axis=-1, keepdims=True) / 6.0 + 1e-12
    xn = xg / s
    idx = np.argmin(np.abs(xn[..., None] - grid), axis=-1)
    return (grid[idx] * s).reshape(orig_shape)


def softmax_exact(scores: np.ndarray, sink_zero: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Stable softmax over last axis. If sink_zero (Inkling), includes a virtual 0.0 logit in denominator."""
    mx = np.max(scores, axis=-1, keepdims=True)
    if sink_zero:
        mx = np.maximum(mx, 0.0)
    ex = np.exp(scores - mx)
    z = np.sum(ex, axis=-1, keepdims=True)
    if sink_zero:
        z = z + np.exp(-mx)
    return ex / z, mx[..., 0]


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    an = np.linalg.norm(a, axis=-1) + 1e-12
    bn = np.linalg.norm(b, axis=-1) + 1e-12
    return float(np.mean(np.sum(a * b, axis=-1) / (an * bn)))


def load_layer(dump_dir: str, m: dict):
    base = os.path.join(dump_dir, f"{m['tag']}_L{m['layer']:02d}_R{m['rank']}")
    pos0, steps, H, Hkv, D = m["pos0"], m["steps"], m["H"], m["Hkv"], m["D"]
    N_tot = pos0 + steps
    K = np.fromfile(base + "_K.f16", dtype=np.float16).reshape(N_tot, Hkv, D).astype(np.float32)
    V = np.fromfile(base + "_V.f16", dtype=np.float16).reshape(N_tot, Hkv, D).astype(np.float32)
    Q = np.fromfile(base + "_Q.f32", dtype=np.float32).reshape(steps, H, D)
    O = np.fromfile(base + "_O.f32", dtype=np.float32).reshape(steps, H, D) if m["has_o"] else None
    R = S = RB = None
    if m["n_rel"] > 0 and os.path.exists(base + "_R.f32"):
        R = np.fromfile(base + "_R.f32", dtype=np.float32).reshape(steps, H, m["n_rel"])
        S = np.fromfile(base + "_sink.f32", dtype=np.float32).reshape(steps, H)
        RB = np.fromfile(base + "_relbias.f32", dtype=np.float32).reshape(m["extent"], m["n_rel"])
    return K, V, Q, O, R, S, RB


def compute_scores(Q_step, K_ctx, scale, G, pos_cur, R_step=None, S_step=None, RB=None):
    """Q_step: [H, D], K_ctx: [L, Hkv, D] -> scores [H, L]."""
    H, D = Q_step.shape
    L, Hkv, _ = K_ctx.shape
    scores = np.empty((H, L), dtype=np.float32)
    for hk in range(Hkv):
        qh = Q_step[hk * G : (hk + 1) * G]  # [G, D]
        kh = K_ctx[:, hk, :]  # [L, D]
        sc = (qh @ kh.T) * scale  # [G, L]
        if R_step is not None:
            # Inkling relative bias: R . rel_bias[d] - sink for d < extent, else -sink
            extent = RB.shape[0]
            dists = pos_cur - np.arange(L, dtype=np.int32)
            # Only recent `extent` positions have non-zero rel_bias
            rb_h = R_step[hk * G : (hk + 1) * G] @ RB.T  # [G, extent]
            bias = -S_step[hk * G : (hk + 1) * G, None]  # [G, 1]
            sc = sc + bias
            mask = dists < extent
            if np.any(mask):
                sc[:, mask] += rb_h[:, dists[mask]]
        scores[hk * G : (hk + 1) * G] = sc
    return scores


def analyze_model(dump_dir: str, tag: str, metas: list[dict]):
    print(f"\n{'=' * 90}")
    print(f"MODEL X-RAY: {tag.upper()}  ({len(metas)} global/full layers, pos0={metas[0]['pos0']}, steps={metas[0]['steps']})")
    print(f"  H={metas[0]['H']}, Hkv={metas[0]['Hkv']}, D={metas[0]['D']}, n_rot={metas[0]['n_rot']}, n_rel={metas[0]['n_rel']}")
    print(f"{'=' * 90}")

    # Pick 4 representative layers (early, mid-early, mid-late, late) for deep per-step sim,
    # and use ALL layers for cross-layer redundancy!
    nL = len(metas)
    sample_idx = sorted(set([0, nL // 3, (2 * nL) // 3, nL - 1]))
    scale = 1.0 / math.sqrt(metas[0]["D"])
    sink_zero = metas[0]["n_rel"] > 0
    n_rot = metas[0]["n_rot"]
    D = metas[0]["D"]
    H = metas[0]["H"]
    Hkv = metas[0]["Hkv"]
    G = H // Hkv
    signs = deterministic_rht_signs(D)

    # Accumulators across sampled layers
    mass_tok_pct = {0.99: [], 0.999: [], 0.9999: [], 0.99999: []}
    page_hit_rate = {32: [], 64: []}
    beha_cont_kept = {1e-3: [], 1e-4: [], 1e-5: []}
    beha_cont_err = {1e-3: [], 1e-4: [], 1e-5: []}
    beha_clust_kept = {1e-3: [], 1e-4: [], 1e-5: []}
    beha_clust_err = {1e-3: [], 1e-4: [], 1e-5: []}

    quant_errs = defaultdict(list)  # method -> list of rel_l2
    quant_cos = defaultdict(list)
    split_plane_errs = defaultdict(list)
    rank_k_99, rank_k_999, rank_v_99, rank_v_999, rank_qwk_999 = [], [], [], [], []
    verify_errs = []
    bit_ent = []

    eval_steps = 16  # 16 consecutive decode steps for exact sim

    for li in sample_idx:
        m = metas[li]
        K, V, Q, O_real, R, S, RB = load_layer(dump_dir, m)
        pos0 = m["pos0"]
        L0 = pos0  # prefix length

        # 1) Verify exact match against engine's real attn_o if available
        if O_real is not None:
            for st in range(min(4, eval_steps)):
                cur_len = pos0 + st + 1
                sc = compute_scores(Q[st], K[:cur_len], scale, G, pos0 + st,
                                    R[st] if R is not None else None,
                                    S[st] if S is not None else None, RB)
                P, _ = softmax_exact(sc, sink_zero=sink_zero)
                O_sim = np.empty_like(Q[st])
                for hk in range(Hkv):
                    O_sim[hk * G : (hk + 1) * G] = P[hk * G : (hk + 1) * G] @ V[:cur_len, hk, :]
                verify_errs.append(rel_l2(O_sim, O_real[st]))

        # 2) Intrinsic rank of K, V, and Sigma_Q^{1/2} K (using prefix K[:L0], V[:L0])
        # Compute per-KV-head SVD on K[:L0] and V[:L0]
        for hk in range(Hkv):
            kh = K[:L0, hk, :]
            vh = V[:L0, hk, :]
            sk = np.linalg.svd(kh - kh.mean(0, keepdims=True), compute_uv=False) ** 2
            sv = np.linalg.svd(vh - vh.mean(0, keepdims=True), compute_uv=False) ** 2
            ck = np.cumsum(sk) / np.sum(sk)
            cv = np.cumsum(sv) / np.sum(sv)
            rank_k_99.append(int(np.searchsorted(ck, 0.99) + 1))
            rank_k_999.append(int(np.searchsorted(ck, 0.999) + 1))
            rank_v_99.append(int(np.searchsorted(cv, 0.99) + 1))
            rank_v_999.append(int(np.searchsorted(cv, 0.999) + 1))

            # Query-weighted K: Sigma_Q^{1/2} K using Q[:, hk*G:(hk+1)*G, :]
            qh_all = Q[:, hk * G : (hk + 1) * G, :].reshape(-1, D)
            cov_q = (qh_all.T @ qh_all) / max(1, len(qh_all))
            evals, evecs = np.linalg.eigh(cov_q)
            evals = np.maximum(evals, 1e-8)
            sqrt_q = (evecs * np.sqrt(evals)) @ evecs.T
            kw = kh @ sqrt_q
            skw = np.linalg.svd(kw, compute_uv=False) ** 2
            ckw = np.cumsum(skw) / np.sum(skw)
            rank_qwk_999.append(int(np.searchsorted(ckw, 0.999) + 1))

        # 3) FP16 bit-level entropy on K[:L0, 0, :]
        u16 = K[:L0, 0, :].astype(np.float16).view(np.uint16).ravel()
        exp_bits = (u16 >> 10) & 0x1F
        mant_bits = u16 & 0x3FF
        def shannon_bits(arr, nbins):
            c = np.bincount(arr, minlength=nbins)
            p = c[c > 0] / len(arr)
            return float(-np.sum(p * np.log2(p)))
        bit_ent.append((shannon_bits(exp_bits, 32), shannon_bits(mant_bits, 1024)))

        # 4) Precompute Quantized / Whitened-WHT / NVFP4 caches on K[:L0+eval_steps], V[:L0+eval_steps]
        N_ev = pos0 + eval_steps
        Ke, Ve = K[:N_ev], V[:N_ev]
        K_q8 = quant_sym_group(Ke, 8, 32)
        V_q8 = quant_sym_group(Ve, 8, 32)
        K_nv4 = quant_nvfp4(Ke)
        V_nv4 = quant_nvfp4(Ve)
        K_wht4 = irht(quant_sym_group(rht(Ke, signs), 4, 32), signs)
        V_wht4 = irht(quant_sym_group(rht(Ve, signs), 4, 32), signs)
        K_wht3 = irht(quant_sym_group(rht(Ke, signs), 3, 32), signs)
        V_wht3 = irht(quant_sym_group(rht(Ve, signs), 3, 32), signs)
        K_wht2 = irht(quant_sym_group(rht(Ke, signs), 2, 32), signs)
        V_wht2 = irht(quant_sym_group(rht(Ve, signs), 2, 32), signs)

        # Sigma_Q whitened + WHT 3-bit and 2-bit on K (exact for NoPE; on NoPE dims for partial RoPE)
        # Strictly out-of-sample: fit Sigma_Q on held-out steps [eval_steps:], evaluate on [:eval_steps]
        K_qwhit3 = Ke.copy()
        K_qwhit2 = Ke.copy()
        for hk in range(Hkv):
            qh_fit = Q[eval_steps:, hk * G : (hk + 1) * G, :].reshape(-1, D)
            s0 = n_rot
            if D - s0 >= 64 and len(qh_fit) > 0:
                qs = qh_fit[:, s0:]
                cov = (qs.T @ qs) / len(qs) + 1e-4 * np.eye(D - s0, dtype=np.float32)
                ev, U = np.linalg.eigh(cov)
                ev = np.maximum(ev, 1e-6)
                W_fwd = U @ np.diag(np.sqrt(ev)) @ U.T
                W_inv = U @ np.diag(1.0 / np.sqrt(ev)) @ U.T
                Kw = Ke[:, hk, :].copy()
                Kw[:, s0:] = Kw[:, s0:] @ W_fwd
                Kw3 = irht(quant_sym_group(rht(Kw, signs), 3, 32), signs)
                Kw3[:, s0:] = Kw3[:, s0:] @ W_inv
                K_qwhit3[:, hk, :] = Kw3
                Kw2 = irht(quant_sym_group(rht(Kw, signs), 2, 32), signs)
                Kw2[:, s0:] = Kw2[:, s0:] @ W_inv
                K_qwhit2[:, hk, :] = Kw2

        # 5) BEHA Track 1: Precompute Contiguous Page Envelopes (B=32) AND Similarity-Clustered Envelopes (B=32)
        # Keep any Inkling relative-bias local window (`extent`) in the exact local tail so clustered pages have
        # zero distance-dependent bias and strictly exact upper bounds!
        B = 32
        local_tail = m["extent"] if R is not None else 0
        L_idx = max(B, ((L0 - local_tail) // B) * B)
        n_pages = L_idx // B
        Kp = K[: n_pages * B].reshape(n_pages, B, Hkv, D)
        lo_p = np.min(Kp, axis=1)  # [n_pages, Hkv, D]
        hi_p = np.max(Kp, axis=1)
        c_p = 0.5 * (lo_p + hi_p)
        r_p = 0.5 * (hi_p - lo_p)
        if n_rot > 0:
            hr = n_rot // 2
            rad_p = np.max(np.sqrt(Kp[..., :hr] ** 2 + Kp[..., hr:n_rot] ** 2), axis=1)  # [n_pages, Hkv, hr]

        clust_c = np.empty_like(c_p)
        clust_r = np.empty_like(r_p)
        clust_rad = np.empty((n_pages, Hkv, n_rot // 2), dtype=np.float32) if n_rot > 0 else None
        clust_idx = np.empty((Hkv, n_pages * B), dtype=np.int32)
        for hk in range(Hkv):
            kh = K[: n_pages * B, hk, :]
            order = np.arange(n_pages * B, dtype=np.int32)
            Xsub = kh[:, n_rot:] if D - n_rot >= 32 else kh
            buckets = [order]
            while len(buckets) < n_pages:
                new_b = []
                for b in buckets:
                    Xb = Xsub[b]
                    mu = Xb.mean(axis=0, keepdims=True)
                    Xc = Xb - mu
                    v = Xc[0] + 1e-6
                    for _ in range(3):
                        v = Xc.T @ (Xc @ v)
                        vn = np.linalg.norm(v) + 1e-12
                        v /= vn
                    proj = Xc @ v
                    mid = len(b) // 2
                    part = np.argpartition(proj, mid)
                    new_b.append(b[part[:mid]])
                    new_b.append(b[part[mid:]])
                buckets = new_b
            perm = np.concatenate(buckets)
            clust_idx[hk] = perm
            Kc = kh[perm].reshape(n_pages, B, D)
            lo_c, hi_c = np.min(Kc, axis=1), np.max(Kc, axis=1)
            clust_c[:, hk, :] = 0.5 * (lo_c + hi_c)
            clust_r[:, hk, :] = 0.5 * (hi_c - lo_c)
            if n_rot > 0:
                hr = n_rot // 2
                clust_rad[:, hk, :] = np.max(np.sqrt(Kc[..., :hr] ** 2 + Kc[..., hr:n_rot] ** 2), axis=1)

        # Track active pages across steps for temporal locality
        prev_active = {32: None, 64: None}
        # Track running attention mass per token across steps (for Heavy-Hitter Residual simulation)
        hh_mass = np.zeros((Hkv, L0), dtype=np.float32)

        for st in range(eval_steps):
            cur_len = pos0 + st + 1
            sc_ref = compute_scores(Q[st], K[:cur_len], scale, G, pos0 + st,
                                    R[st] if R is not None else None,
                                    S[st] if S is not None else None, RB)
            P_ref, mx_ref = softmax_exact(sc_ref, sink_zero=sink_zero)
            O_ref = np.empty_like(Q[st])
            for hk in range(Hkv):
                O_ref[hk * G : (hk + 1) * G] = P_ref[hk * G : (hk + 1) * G] @ V[:cur_len, hk, :]

            # (A) Sparsity curve: fraction of tokens needed for 99/99.9/99.99/99.999% mass
            P_sorted = np.sort(P_ref, axis=-1)[:, ::-1]
            P_csum = np.cumsum(P_sorted, axis=-1)
            for thr in mass_tok_pct:
                # Normalize by total non-sink mass (for Inkling sink holds some mass)
                tot = np.maximum(P_csum[:, -1:], 1e-9)
                k_needed = np.argmax(P_csum >= thr * tot, axis=-1) + 1
                mass_tok_pct[thr].append(float(np.mean(k_needed) / cur_len * 100.0))

            # (B) Temporal locality of pages holding 99.9% mass (for B=32, 64)
            for pb in (32, 64):
                np_b = L0 // pb
                pmass = P_ref[:, : np_b * pb].reshape(H, np_b, pb).sum(axis=-1)  # [H, np_b]
                # Active pages per head: those contributing > 1e-4
                act = pmass > 1e-4
                if prev_active[pb] is not None:
                    inter = np.sum(act & prev_active[pb], axis=-1)
                    curr_cnt = np.maximum(np.sum(act, axis=-1), 1)
                    page_hit_rate[pb].append(float(np.mean(inter / curr_cnt) * 100.0))
                prev_active[pb] = act

            # (C) Track 1 BEHA: Exact provable upper-bound pruning (contiguous vs similarity-clustered)
            # Always keep tail [n_pages*B .. cur_len) exact (tiny local tail)
            for mode_name, cp, rp, radp, idx_map, kept_dict, err_dict in [
                ("cont", c_p, r_p, rad_p if n_rot > 0 else None, None, beha_cont_kept, beha_cont_err),
                ("clust", clust_c, clust_r, clust_rad, clust_idx, beha_clust_kept, beha_clust_err),
            ]:
                # Compute exact upper bound U_p(q) for every head h and page p
                U = np.empty((H, n_pages), dtype=np.float32)
                for hk in range(Hkv):
                    qh = Q[st, hk * G : (hk + 1) * G]  # [G, D]
                    # Axis-aligned box bound on [n_rot..D)
                    u_nope = qh[:, n_rot:] @ cp[:, hk, n_rot:].T + np.abs(qh[:, n_rot:]) @ rp[:, hk, n_rot:].T
                    if n_rot > 0:
                        hr = n_rot // 2
                        q_rad = np.sqrt(qh[:, :hr] ** 2 + qh[:, hr:n_rot] ** 2)  # [G, hr]
                        u_rope_rad = q_rad @ radp[:, hk, :].T
                        # Also check direct axis-aligned box on RoPE dims and take tightest min!
                        u_rope_box = qh[:, :n_rot] @ cp[:, hk, :n_rot].T + np.abs(qh[:, :n_rot]) @ rp[:, hk, :n_rot].T
                        u_tot = (u_nope + np.minimum(u_rope_rad, u_rope_box)) * scale
                    else:
                        u_tot = u_nope * scale
                    if R is not None:
                        # All indexed pages are at distance >= extent, so their rel_bias is identically -sink!
                        u_tot = u_tot - S[st, hk * G : (hk + 1) * G, None]
                    U[hk * G : (hk + 1) * G] = u_tot

                # Provable pruning threshold: given observed max logit s_max (we know s_max >= max over top-16 pages
                # or local window; here use exact lower bound from top-8 U_p pages' actual scores!).
                # Sort pages descending by U_p; include pages until remaining worst-case tail sum:
                #   sum_{p pruned} B * exp(U_p - s_max) / Z_known < eps
                # Since we evaluate active pages in exact FP16, Z_known >= exp(0) = 1 (normalized by s_max).
                for eps in (1e-3, 1e-4, 1e-5):
                    # Exact lower bound on s_max from the real scores of top-8 pages + local tail
                    # (using mx_ref here as tightest achievable online s_max; exact online achieves identical s_max
                    # as soon as the highest-scoring page is visited first since U_p >= true_max_p!)
                    w_bound = B * np.exp(np.clip(U - mx_ref[:, None], -80.0, 20.0))  # [H, n_pages]
                    # Sort ascending by w_bound so we greedily prune the smallest pages while sum(pruned) <= eps
                    ord_p = np.argsort(w_bound, axis=-1)
                    wb_sorted = np.take_along_axis(w_bound, ord_p, axis=-1)
                    cs_prune = np.cumsum(wb_sorted, axis=-1)
                    # Pages with cs_prune <= eps are PROVABLY safe to skip!
                    pruned_mask_sorted = cs_prune <= eps
                    n_kept_per_head = n_pages - np.sum(pruned_mask_sorted, axis=-1)
                    kept_dict[eps].append(float(np.mean(n_kept_per_head) / n_pages * 100.0))

                    # Verify actual output error when dropping those provably pruned pages!
                    if st < 4:
                        O_beha = np.empty_like(O_ref)
                        for hk in range(Hkv):
                            for g in range(G):
                                h = hk * G + g
                                keep_pages = ord_p[h, ~pruned_mask_sorted[h]]
                                if idx_map is None:
                                    # Contiguous pages
                                    if len(keep_pages) == 0:
                                        tok_idx = np.arange(n_pages * B, cur_len)
                                    else:
                                        pg_toks = (keep_pages[:, None] * B + np.arange(B)[None, :]).ravel()
                                        tok_idx = np.concatenate([pg_toks, np.arange(n_pages * B, cur_len)])
                                else:
                                    if len(keep_pages) == 0:
                                        tok_idx = np.arange(n_pages * B, cur_len)
                                    else:
                                        pg_pos = (keep_pages[:, None] * B + np.arange(B)[None, :]).ravel()
                                        tok_idx = np.concatenate([idx_map[hk, pg_pos], np.arange(n_pages * B, cur_len)])
                                sc_sub = sc_ref[h, tok_idx]
                                P_sub, _ = softmax_exact(sc_sub[None, :], sink_zero=sink_zero)
                                O_beha[h] = P_sub[0] @ V[tok_idx, hk, :]
                        err_dict[eps].append(rel_l2(O_beha, O_ref))

            # (D) Track 3 (Pure VRAM quantization) & Track 2 (Split-Plane Progressive FP16) on first 8 steps
            if st < 8:
                def eval_kv(Kq, Vq, name):
                    sc_q = compute_scores(Q[st], Kq[:cur_len], scale, G, pos0 + st,
                                          R[st] if R is not None else None,
                                          S[st] if S is not None else None, RB)
                    Pq, _ = softmax_exact(sc_q, sink_zero=sink_zero)
                    Oq = np.empty_like(O_ref)
                    for hk in range(Hkv):
                        Oq[hk * G : (hk + 1) * G] = Pq[hk * G : (hk + 1) * G] @ Vq[:cur_len, hk, :]
                    quant_errs[name].append(rel_l2(Oq, O_ref))
                    quant_cos[name].append(cos_sim(Oq, O_ref))
                    return sc_q

                eval_kv(K_q8, V_q8, "Q8 (8.5b)")
                eval_kv(K_nv4, V_nv4, "NVFP4 (4.5b)")
                eval_kv(K_wht4, V_wht4, "WHT-4b (4.5b)")
                sc_wht3 = eval_kv(K_wht3, V_wht3, "WHT-3b (3.5b)")
                sc_wht2 = eval_kv(K_wht2, V_wht2, "WHT-2b (2.5b)")
                eval_kv(K_qwhit3, V_wht3, "QWhit+WHT-3b (3.5b)")
                eval_kv(K_qwhit2, V_wht2, "QWhit+WHT-2b (2.5b)")

                # Track 3C: Heavy-Hitter Residual (FP16 for sinks[0:16] + local[cur-256:cur] + top-2% HH; WHT-2b/3b rest)
                if st >= 2:
                    for b_cold, K_cold, V_cold, label in [
                        (3, K_wht3, V_wht3, "HH(2%)+WHT-3b"),
                        (2, K_wht2, V_wht2, "HH(2%)+WHT-2b"),
                    ]:
                        K_mix = K_cold[:cur_len].copy()
                        V_mix = V_cold[:cur_len].copy()
                        k_hh = max(32, int(0.02 * L0))
                        for hk in range(Hkv):
                            top_hh = np.argpartition(hh_mass[hk], -k_hh)[-k_hh:]
                            K_mix[top_hh, hk] = K[top_hh, hk]
                            V_mix[top_hh, hk] = V[top_hh, hk]
                        K_mix[:16] = K[:16]
                        V_mix[:16] = V[:16]
                        K_mix[max(0, cur_len - 256) : cur_len] = K[max(0, cur_len - 256) : cur_len]
                        V_mix[max(0, cur_len - 256) : cur_len] = V[max(0, cur_len - 256) : cur_len]
                        eval_kv(K_mix, V_mix, label)

                # Track 2: Split-Plane Progressive FP16!
                # Score ALL tokens with WHT-2b or WHT-3b in VRAM; fetch EXACT FP16 K & V ONLY for top-K% tokens!
                for name_sp, sc_coarse in [("SplitPlane WHT-2b->FP16", sc_wht2), ("SplitPlane WHT-3b->FP16", sc_wht3)]:
                    for pct in (0.01, 0.02, 0.05):
                        top_k = max(64, int(pct * cur_len))
                        O_sp = np.empty_like(O_ref)
                        for hk in range(Hkv):
                            for g in range(G):
                                h = hk * G + g
                                idx = np.argpartition(sc_coarse[h], -top_k)[-top_k:]
                                # Recompute EXACT FP16 logits on selected tokens + exact FP16 V!
                                sc_ex = sc_ref[h, idx]
                                # Combine exact scores for top_k with coarse scores for the rest (or just top_k exact!)
                                sc_full = sc_coarse[h].copy()
                                sc_full[idx] = sc_ex
                                P_full, _ = softmax_exact(sc_full[None, :], sink_zero=sink_zero)
                                # Exact V on idx, coarse V on rest
                                Vc = V_wht2 if "2b" in name_sp else V_wht3
                                v_out = P_full[0, idx] @ V[idx, hk, :]
                                # Add tail contribution from coarse V (fast in VRAM!)
                                mask = np.ones(cur_len, dtype=bool)
                                mask[idx] = False
                                v_out = v_out + P_full[0, mask] @ Vc[:cur_len][mask, hk, :]
                                O_sp[h] = v_out
                        split_plane_errs[f"{name_sp} top-{int(pct*100)}%"].append(rel_l2(O_sp, O_ref))

            # Strictly causal update of heavy-hitter running mass AFTER evaluating step st!
            for hk in range(Hkv):
                hh_mass[hk] += np.sum(P_ref[hk * G : (hk + 1) * G, :L0], axis=0)

    # 6) Track 4: Cross-Layer Predictability R^2(K_l | K_{l-1}) and Joint Cross-Layer SVD across ALL layers!
    r2_k_adj, r2_v_adj = [], []
    r2_k_loop, r2_v_loop = [], []
    # Load 4096 subsample tokens across all layers (fast & exact!)
    sub_n = 4096
    all_K, all_V = [], []
    for m in metas:
        base = os.path.join(dump_dir, f"{m['tag']}_L{m['layer']:02d}_R{m['rank']}")
        pos0, steps, Hkv, D = m["pos0"], m["steps"], m["Hkv"], m["D"]
        K_l = np.fromfile(base + "_K.f16", dtype=np.float16, count=sub_n * Hkv * D).reshape(sub_n, Hkv * D).astype(np.float32)
        V_l = np.fromfile(base + "_V.f16", dtype=np.float16, count=sub_n * Hkv * D).reshape(sub_n, Hkv * D).astype(np.float32)
        all_K.append(K_l)
        all_V.append(V_l)

    def linear_r2(X_src, Y_tgt):
        # Train on first 3072 tokens, evaluate held-out R^2 on last 1024 tokens!
        n_tr = 3072
        Xtr, Xte = X_src[:n_tr], X_src[n_tr:]
        Ytr, Yte = Y_tgt[:n_tr], Y_tgt[n_tr:]
        # Ridge regression A = (X^T X + lam I)^{-1} X^T Y
        d_in = Xtr.shape[1]
        A = np.linalg.solve(Xtr.T @ Xtr + 1e-2 * np.eye(d_in, dtype=np.float32), Xtr.T @ Ytr)
        pred = Xte @ A
        ss_res = np.sum((Yte - pred) ** 2)
        ss_tot = np.sum((Yte - Yte.mean(0, keepdims=True)) ** 2) + 1e-12
        return float(1.0 - ss_res / ss_tot)

    for i in range(1, len(all_K)):
        r2_k_adj.append(linear_r2(all_K[i - 1], all_K[i]))
        r2_v_adj.append(linear_r2(all_V[i - 1], all_V[i]))

    # Joint multi-layer SVD: stack all layers' K [sub_n, nL * Hkv * D] and V
    K_stack = np.concatenate(all_K, axis=1)
    V_stack = np.concatenate(all_V, axis=1)
    sk_all = np.linalg.svd(K_stack - K_stack.mean(0, keepdims=True), compute_uv=False) ** 2
    sv_all = np.linalg.svd(V_stack - V_stack.mean(0, keepdims=True), compute_uv=False) ** 2
    rk_all_99 = int(np.searchsorted(np.cumsum(sk_all) / np.sum(sk_all), 0.99) + 1)
    rk_all_999 = int(np.searchsorted(np.cumsum(sk_all) / np.sum(sk_all), 0.999) + 1)
    rv_all_99 = int(np.searchsorted(np.cumsum(sv_all) / np.sum(sv_all), 0.99) + 1)
    rv_all_999 = int(np.searchsorted(np.cumsum(sv_all) / np.sum(sv_all), 0.999) + 1)

    # PRINT REPORT
    if verify_errs:
        print(f"  [Verify vs live CUDA attn_o] mean rel L2 = {np.mean(verify_errs):.6f} (max {np.max(verify_errs):.6f})")

    print("\n  [PHYSICS 0] Attention Sparsity & Temporal Locality (16K context):")
    for thr in (0.99, 0.999, 0.9999, 0.99999):
        print(f"    Tokens holding {thr*100:7.3f}% softmax mass: {np.mean(mass_tok_pct[thr]):6.3f}% of context")
    print(f"    Consecutive-token active-page hit rate (>1e-4 mass): B=32 -> {np.mean(page_hit_rate[32]):5.1f}%, B=64 -> {np.mean(page_hit_rate[64]):5.1f}%")
    print(f"    FP16 Shannon entropy: exponent = {np.mean([e[0] for e in bit_ent]):.2f}/5 bits, mantissa = {np.mean([e[1] for e in bit_ent]):.2f}/10 bits")

    print("\n  [TRACK 1: BEHA] Provable Exact Upper-Bound Page Pruning (B=32, ZERO false negatives):")
    print("    Mode               | eps=1e-3 (kept% / relL2) | eps=1e-4 (kept% / relL2) | eps=1e-5 (kept% / relL2)")
    print(
        f"    Contiguous pages   | {np.mean(beha_cont_kept[1e-3]):6.2f}% / {np.mean(beha_cont_err[1e-3]):.2e}  | "
        f"{np.mean(beha_cont_kept[1e-4]):6.2f}% / {np.mean(beha_cont_err[1e-4]):.2e}  | "
        f"{np.mean(beha_cont_kept[1e-5]):6.2f}% / {np.mean(beha_cont_err[1e-5]):.2e}"
    )
    print(
        f"    Clustered pages    | {np.mean(beha_clust_kept[1e-3]):6.2f}% / {np.mean(beha_clust_err[1e-3]):.2e}  | "
        f"{np.mean(beha_clust_kept[1e-4]):6.2f}% / {np.mean(beha_clust_err[1e-4]):.2e}  | "
        f"{np.mean(beha_clust_kept[1e-5]):6.2f}% / {np.mean(beha_clust_err[1e-5]):.2e}"
    )

    print("\n  [TRACK 2: SPLIT-PLANE PROGRESSIVE FP16] Coarse VRAM Scoring + Exact FP16 on Top-K%:")
    for k in sorted(split_plane_errs):
        print(f"    {k:<32s}  rel L2 = {np.mean(split_plane_errs[k]):.6f}  (max {np.max(split_plane_errs[k]):.6f})")

    print("\n  [TRACK 3: PURE-VRAM QUANT / WHT / WHITENING / HEAVY-HITTER RESIDUAL]:")
    for name in [
        "Q8 (8.5b)", "NVFP4 (4.5b)", "WHT-4b (4.5b)", "WHT-3b (3.5b)", "QWhit+WHT-3b (3.5b)",
        "HH(2%)+WHT-3b", "WHT-2b (2.5b)", "QWhit+WHT-2b (2.5b)", "HH(2%)+WHT-2b"
    ]:
        if name in quant_errs:
            print(f"    {name:<24s}  rel L2 = {np.mean(quant_errs[name]):.6f}   cos = {np.mean(quant_cos[name]):.6f}")

    print("\n  [TRACK 4: INTRINSIC RANK & CROSS-LAYER REDUNDANCY (Post-Hoc MLA)]:")
    print(f"    Per-head K rank (of D={D}): 99%={np.mean(rank_k_99):.1f}, 99.9%={np.mean(rank_k_999):.1f}; Q-whitened K 99.9%={np.mean(rank_qwk_999):.1f}")
    print(f"    Per-head V rank (of D={D}): 99%={np.mean(rank_v_99):.1f}, 99.9%={np.mean(rank_v_999):.1f}")
    if r2_k_adj:
        print(f"    Held-out Cross-Layer linear R^2(L | L-1):  K mean={np.mean(r2_k_adj):.3f} (max {np.max(r2_k_adj):.3f}),  V mean={np.mean(r2_v_adj):.3f} (max {np.max(r2_v_adj):.3f})")
    tot_dim = K_stack.shape[1]
    print(f"    Joint ALL-layers SVD (total dim={tot_dim}): K 99%={rk_all_99} ({tot_dim/rk_all_99:.2f}x), 99.9%={rk_all_999} ({tot_dim/rk_all_999:.2f}x) | "
          f"V 99%={rv_all_99} ({tot_dim/rv_all_99:.2f}x), 99.9%={rv_all_999} ({tot_dim/rv_all_999:.2f}x)")


def main():
    dump_dir = sys.argv[1]
    meta_path = os.path.join(dump_dir, "meta.jsonl")
    by_tag = defaultdict(list)
    with open(meta_path) as f:
        for line in f:
            m = json.loads(line)
            by_tag[m["tag"]].append(m)
    for tag, metas in by_tag.items():
        metas.sort(key=lambda x: (x["layer"], x["rank"]))
        analyze_model(dump_dir, tag, metas)


if __name__ == "__main__":
    main()
