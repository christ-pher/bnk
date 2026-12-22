#!/usr/bin/env python3
"""KV Physics X-Ray Round 2: Testing the Dual-Regime Exact Attention (DREA) hypotheses!
Tests 4 new mathematical levers individually and combined on real 16K tensors from Muse, Inkling, Qwen4:
  - K-only vs V-only sensitivity decomposition
  - Lever B: Exact Mean-Centering (mu_K, mu_V) [0 extra bytes/tok]
  - Lever C: Residual-Basis Decomposition (mu + U_r c_t + WHT_q(e_t)) [online PCA/SVD basis]
  - Lever A: Unbiased Scale + Exact Jensen Convexity Correction (-0.5 * sigma_eta^2)
  - Lever D: Adaptive Mass-Threshold Split-Plane Refinement (refine ONLY tokens with p_i > tau!)
"""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np


def fwht_last_axis(x: np.ndarray) -> np.ndarray:
    d = x.shape[-1]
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


def rht_signs(d: int, seed: int = 1337) -> np.ndarray:
    return np.random.default_rng(seed).choice(np.array([-1.0, 1.0], dtype=np.float32), size=d)


def rht(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    return fwht_last_axis(x * signs)


def irht(y: np.ndarray, signs: np.ndarray) -> np.ndarray:
    return fwht_last_axis(y) * signs


# Optimal Gaussian Lloyd-Max centroids & unbiased rescaling factors (so E[x * x_hat] = E[x^2] or E[x_hat | x])
# For standard normal Z ~ N(0,1):
#   2-bit: levels = [-1.5104, -0.4528, 0.4528, 1.5104], E[Q^2] = 0.8825 -> distortion D2 = 0.1175
#   3-bit: levels = [-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519], E[Q^2] = 0.9655 -> D3 = 0.0345
#   4-bit: 16-level Lloyd-Max, E[Q^2] = 0.9905 -> D4 = 0.0095
LM_LEVELS = {
    2: np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32),
    3: np.array([-2.1519457, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519457], dtype=np.float32),
    4: np.array([
        -2.732578, -2.069015, -1.618049, -1.256157, -0.942337, -0.656756, -0.388049, -0.128397,
         0.128397,  0.388049,  0.656756,  0.942337,  1.256157,  1.618049,  2.069015,  2.732578,
    ], dtype=np.float32),
}
LM_BOUNDS = {b: 0.5 * (lv[:-1] + lv[1:]) for b, lv in LM_LEVELS.items()}


def quant_lloyd_max(x: np.ndarray, bits: int, group: int = 128, unbiased_norm: bool = False):
    """Per-group Lloyd-Max quantization (after WHT, coordinates are i.i.d. Gaussian -> group=D needs ONLY 1 fp16 scale!).
    Returns (x_hat, per_row_err_var) where per_row_err_var is exact ||x - x_hat||^2 per vector [..., 1]."""
    orig = x.shape
    d = orig[-1]
    xg = x.reshape(-1, d // group, group)
    rms = np.sqrt(np.mean(xg * xg, axis=-1, keepdims=True) + 1e-12)
    if bits == 8:
        amax = np.max(np.abs(xg), axis=-1, keepdims=True) + 1e-12
        s = amax / 127.0
        xh = np.clip(np.round(xg / s), -127, 127) * s
    else:
        xn = xg / rms
        idx = np.searchsorted(LM_BOUNDS[bits], xn)
        xh = LM_LEVELS[bits][idx] * rms
        if unbiased_norm:
            # Rescale each vector so <x_hat, x> / ||x||^2 = 1 (eliminates Lloyd-Max shrinkage bias E[Q] = (1-D)x!)
            # Note: optimal linear debiasing alpha = <x, xh> / <xh, xh> (just folded into the 1 stored scale!)
            num = np.sum(xg * xh, axis=-1, keepdims=True)
            den = np.sum(xh * xh, axis=-1, keepdims=True) + 1e-12
            alpha = np.clip(num / den, 0.5, 2.0)
            xh = xh * alpha
    err2 = np.sum((xg - xh) ** 2, axis=(-2, -1)).reshape(orig[:-1])
    return xh.reshape(orig), err2


def quant_wht_lm(x: np.ndarray, bits: int, signs: np.ndarray, group: int = 128, unbiased_norm: bool = True):
    xr = rht(x, signs)
    xh, err2 = quant_lloyd_max(xr, bits, group=group, unbiased_norm=unbiased_norm)
    return irht(xh, signs), err2


def quant_centered_basis_wht(X: np.ndarray, bits: int, signs: np.ndarray, rank_r: int,
                             fit_n: int, group: int = 128, unbiased_norm: bool = True):
    """Exact Mean-Centering + Top-r Principal Subspace (Q8) + WHT Lloyd-Max residual!
    X: [N, Hkv, D]. Fits mu & U_r on X[:fit_n] (no future leakage!).
    Returns (X_hat, err2 [N, Hkv])."""
    N, Hkv, D = X.shape
    X_hat = np.empty_like(X)
    err2_all = np.empty((N, Hkv), dtype=np.float32)
    for hk in range(Hkv):
        xh = X[:, hk, :]
        mu = xh[:fit_n].mean(axis=0, keepdims=True)  # [1, D] exact FP32 (0 B/tok)
        xc = xh - mu
        if rank_r > 0:
            # SVD on centered prefix
            _, _, Vt = np.linalg.svd(xc[:fit_n], full_matrices=False)
            U = Vt[:rank_r]  # [r, D] orthonormal rows
            coords = xc @ U.T  # [N, r]
            # Quantize coords to Q8 (per-row absmax -> r bytes + 2B scale)
            c_amax = np.max(np.abs(coords), axis=-1, keepdims=True) + 1e-12
            c_s = c_amax / 127.0
            coords_q = np.clip(np.round(coords / c_s), -127, 127) * c_s
            base_rec = coords_q @ U
            res = xc - base_rec
        else:
            base_rec = 0.0
            res = xc
        if bits > 0:
            res_q, err2 = quant_wht_lm(res, bits, signs, group=group, unbiased_norm=unbiased_norm)
        else:
            res_q = 0.0
            err2 = np.sum(res * res, axis=-1)
        X_hat[:, hk, :] = mu + base_rec + res_q
        err2_all[:, hk] = err2
    return X_hat, err2_all


def softmax_exact(scores: np.ndarray, sink_zero: bool = False):
    mx = np.max(scores, axis=-1, keepdims=True)
    if sink_zero:
        mx = np.maximum(mx, 0.0)
    ex = np.exp(scores - mx)
    z = np.sum(ex, axis=-1, keepdims=True)
    if sink_zero:
        z = z + np.exp(-mx)
    return ex / z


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
    R = S = RB = None
    if m["n_rel"] > 0 and os.path.exists(base + "_R.f32"):
        R = np.fromfile(base + "_R.f32", dtype=np.float32).reshape(steps, H, m["n_rel"])
        S = np.fromfile(base + "_sink.f32", dtype=np.float32).reshape(steps, H)
        RB = np.fromfile(base + "_relbias.f32", dtype=np.float32).reshape(m["extent"], m["n_rel"])
    return K, V, Q, R, S, RB


def compute_scores(Q_step, K_ctx, scale, G, pos_cur, R_step=None, S_step=None, RB=None,
                   jensen_err2=None):
    """If jensen_err2 [L, Hkv] is provided, subtracts exact 2nd-order Jensen convexity correction:
      0.5 * Var(scale * q^T e_i) = 0.5 * scale^2 * ||q||^2 * ||e_i||^2 / D
    """
    H, D = Q_step.shape
    L, Hkv, _ = K_ctx.shape
    scores = np.empty((H, L), dtype=np.float32)
    for hk in range(Hkv):
        qh = Q_step[hk * G : (hk + 1) * G]  # [G, D]
        kh = K_ctx[:, hk, :]  # [L, D]
        sc = (qh @ kh.T) * scale
        if jensen_err2 is not None:
            qnorm2 = np.sum(qh * qh, axis=-1, keepdims=True)  # [G, 1]
            # Var(scale * q . e) ≈ scale^2 * ||q||^2 * ||e||^2 / D  (isotropic WHT residual!)
            var_s = (scale * scale / float(D)) * qnorm2 * jensen_err2[:L, hk][None, :]
            sc = sc - 0.5 * var_s
        if R_step is not None:
            extent = RB.shape[0]
            dists = pos_cur - np.arange(L, dtype=np.int32)
            rb_h = R_step[hk * G : (hk + 1) * G] @ RB.T
            sc = sc - S_step[hk * G : (hk + 1) * G, None]
            mask = dists < extent
            if np.any(mask):
                sc[:, mask] += rb_h[:, dists[mask]]
        scores[hk * G : (hk + 1) * G] = sc
    return scores


def eval_model_r2(dump_dir: str, tag: str, metas: list[dict]):
    print(f"\n{'=' * 95}")
    print(f"ROUND 2 DEEP X-RAY (DREA): {tag.upper()}  (H={metas[0]['H']}, Hkv={metas[0]['Hkv']}, D={metas[0]['D']}, n_rot={metas[0]['n_rot']})")
    print(f"{'=' * 95}")
    nL = len(metas)
    sample_idx = sorted(set([0, nL // 3, (2 * nL) // 3, nL - 1]))
    D = metas[0]["D"]
    H = metas[0]["H"]
    Hkv = metas[0]["Hkv"]
    G = H // Hkv
    scale = 1.0 / math.sqrt(D)
    sink_zero = metas[0]["n_rel"] > 0
    signs = rht_signs(D)
    eval_steps = 8

    res_l2 = defaultdict(list)
    res_cos = defaultdict(list)
    res_ref_pct = defaultdict(list)

    for li in sample_idx:
        m = metas[li]
        K, V, Q, R, S, RB = load_layer(dump_dir, m)
        pos0 = m["pos0"]
        N_ev = pos0 + eval_steps
        Ke, Ve = K[:N_ev], V[:N_ev]

        # Fit mu & basis on first 8192 tokens of prefix (strictly causal — second half of prefix + all decode steps are unseen!)
        fit_n = 8192
        grp = D  # 1 FP16 scale per vector after WHT! (ultra-compact: only 16/D bits overhead = 0.125b at D=128!)

        # Build variants
        # 0) Baselines (raw WHT without centering, with D-group Lloyd-Max)
        K_w3_raw, eK_w3_raw = quant_wht_lm(Ke, 3, signs, group=grp, unbiased_norm=False)
        V_w3_raw, _ = quant_wht_lm(Ve, 3, signs, group=grp, unbiased_norm=False)
        K_w4_raw, eK_w4_raw = quant_wht_lm(Ke, 4, signs, group=grp, unbiased_norm=False)
        V_w4_raw, _ = quant_wht_lm(Ve, 4, signs, group=grp, unbiased_norm=False)

        # 1) Lever B: Centered + Unbiased Lloyd-Max WHT (0 extra bytes/tok!)
        K_c4, eK_c4 = quant_centered_basis_wht(Ke, 4, signs, rank_r=0, fit_n=fit_n, group=grp, unbiased_norm=True)
        V_c4, _ = quant_centered_basis_wht(Ve, 4, signs, rank_r=0, fit_n=fit_n, group=grp, unbiased_norm=True)
        K_c3, eK_c3 = quant_centered_basis_wht(Ke, 3, signs, rank_r=0, fit_n=fit_n, group=grp, unbiased_norm=True)
        V_c3, _ = quant_centered_basis_wht(Ve, 3, signs, rank_r=0, fit_n=fit_n, group=grp, unbiased_norm=True)
        K_c2, eK_c2 = quant_centered_basis_wht(Ke, 2, signs, rank_r=0, fit_n=fit_n, group=grp, unbiased_norm=True)
        V_c2, _ = quant_centered_basis_wht(Ve, 2, signs, rank_r=0, fit_n=fit_n, group=grp, unbiased_norm=True)

        # 2) Lever C: Centered + Residual-Basis (r=16 for D=128, r=32 for D=256 -> +1.0 bit/dim) + WHT-2b/3b
        r_sub = D // 8  # 16 for D=128, 32 for D=256 -> 1.0 bit/dim in Q8!
        K_r2, eK_r2 = quant_centered_basis_wht(Ke, 2, signs, rank_r=r_sub, fit_n=fit_n, group=grp, unbiased_norm=True)
        V_r2, _ = quant_centered_basis_wht(Ve, 2, signs, rank_r=r_sub, fit_n=fit_n, group=grp, unbiased_norm=True)
        K_r3, eK_r3 = quant_centered_basis_wht(Ke, 3, signs, rank_r=r_sub, fit_n=fit_n, group=grp, unbiased_norm=True)
        V_r3, _ = quant_centered_basis_wht(Ve, 3, signs, rank_r=r_sub, fit_n=fit_n, group=grp, unbiased_norm=True)

        for st in range(eval_steps):
            cur_len = pos0 + st + 1
            sc_ref = compute_scores(Q[st], K[:cur_len], scale, G, pos0 + st,
                                    R[st] if R is not None else None,
                                    S[st] if S is not None else None, RB)
            P_ref = softmax_exact(sc_ref, sink_zero=sink_zero)
            O_ref = np.empty_like(Q[st])
            for hk in range(Hkv):
                O_ref[hk * G : (hk + 1) * G] = P_ref[hk * G : (hk + 1) * G] @ V[:cur_len, hk, :]

            def run_eval(name, Kq, Vq, jerr=None):
                sc = compute_scores(Q[st], Kq[:cur_len], scale, G, pos0 + st,
                                    R[st] if R is not None else None,
                                    S[st] if S is not None else None, RB, jensen_err2=jerr)
                P = softmax_exact(sc, sink_zero=sink_zero)
                O = np.empty_like(O_ref)
                for hk in range(Hkv):
                    O[hk * G : (hk + 1) * G] = P[hk * G : (hk + 1) * G] @ Vq[:cur_len, hk, :]
                res_l2[name].append(rel_l2(O, O_ref))
                res_cos[name].append(cos_sim(O, O_ref))
                return sc, P

            # (1) K-only vs V-only sensitivity at 3-bit!
            run_eval("A0. Raw WHT-3b (K+V)         [3.1b]", K_w3_raw, V_w3_raw)
            run_eval("A1. Raw WHT-3b (K only, V=16)[9.6b]", K_w3_raw, Ve)
            run_eval("A2. Raw WHT-3b (V only, K=16)[9.6b]", Ke, V_w3_raw)

            # (2) Lever B (Centering + Unbiased) & Lever A (Jensen correction) — PURE VRAM!
            run_eval("B1. Centered+Unb WHT-4b      [4.1b]", K_c4, V_c4)
            run_eval("B2. Centered+Unb+Jen WHT-4b  [4.1b]", K_c4, V_c4, jerr=eK_c4)
            run_eval("B3. Centered+Unb WHT-3b      [3.1b]", K_c3, V_c3)
            sc_c3j, P_c3j = run_eval("B4. Centered+Unb+Jen WHT-3b  [3.1b]", K_c3, V_c3, jerr=eK_c3)
            run_eval("B5. Asymmetric K4b/V3b C+U+J [3.6b]", K_c4, V_c3, jerr=eK_c4)
            run_eval("B6. Asymmetric K4b/V2b C+U+J [3.1b]", K_c4, V_c2, jerr=eK_c4)
            sc_c2j, P_c2j = run_eval("B7. Centered+Unb+Jen WHT-2b  [2.1b]", K_c2, V_c2, jerr=eK_c2)

            # (3) Lever C (Residual-Basis r=D/8 + WHT) — PURE VRAM!
            sc_r3j, P_r3j = run_eval("C1. Basis+WHT-3b+Jen         [4.1b]", K_r3, V_r3, jerr=eK_r3)
            sc_r2j, P_r2j = run_eval("C2. Basis+WHT-2b+Jen         [3.1b]", K_r2, V_r2, jerr=eK_r2)

            # (4) Lever D (DREA: Dual-Regime Exact Attention — Split-Plane Adaptive Mass-Threshold Refinement!)
            # Refine ONLY tokens whose coarse probability p_i > tau to EXACT FP16 (K AND V), keeping the Jensen-corrected
            # centered+unbiased cold tail!
            for base_label, sc_base, P_base, V_base in [
                ("DREA(WHT-3b+C+U+J)", sc_c3j, P_c3j, V_c3),
                ("DREA(Basis+2b+J)  ", sc_r2j, P_r2j, V_r2),
                ("DREA(WHT-4b+C+U+J)", compute_scores(Q[st], K_c4[:cur_len], scale, G, pos0 + st,
                                                      R[st] if R is not None else None,
                                                      S[st] if S is not None else None, RB, jensen_err2=eK_c4),
                 None, V_c4),
            ]:
                if P_base is None:
                    P_base = softmax_exact(sc_base, sink_zero=sink_zero)
                for tau in (1e-2, 3e-3, 1e-3, 3e-4):
                    O_drea = np.empty_like(O_ref)
                    tot_ref = 0
                    for hk in range(Hkv):
                        for g in range(G):
                            h = hk * G + g
                            # Always include exact local window (last 64) + tokens with coarse p_i > tau!
                            mask_ref = P_base[h] > tau
                            mask_ref[max(0, cur_len - 64) :] = True
                            idx = np.flatnonzero(mask_ref)
                            tot_ref += len(idx)
                            # Exact FP16 logits for refined set, Jensen-corrected coarse logits for cold tail!
                            sc_comb = sc_base[h].copy()
                            sc_comb[idx] = sc_ref[h, idx]
                            P_comb = softmax_exact(sc_comb[None, :], sink_zero=sink_zero)[0]
                            # Exact FP16 V for refined set, centered unbiased coarse V for cold tail!
                            v_out = P_comb[idx] @ V[idx, hk, :]
                            cold = ~mask_ref
                            if np.any(cold):
                                v_out = v_out + P_comb[cold] @ V_base[:cur_len][cold, hk, :]
                            O_drea[h] = v_out
                    key = f"D. {base_label} tau={tau:.0e}"
                    res_l2[key].append(rel_l2(O_drea, O_ref))
                    res_cos[key].append(cos_sim(O_drea, O_ref))
                    res_ref_pct[key].append(tot_ref / float(H * cur_len) * 100.0)

    print(f"  {'Method':<44s} | {'rel L2':>9s} | {'cos sim':>9s} | {'refined%':>8s}")
    print("  " + "-" * 80)
    for k in res_l2:
        rp = f"{np.mean(res_ref_pct[k]):6.2f}%" if k in res_ref_pct else "    -   "
        print(f"  {k:<44s} | {np.mean(res_l2[k]):9.6f} | {np.mean(res_cos[k]):9.6f} | {rp}")


def main():
    dump_dir = sys.argv[1]
    by_tag = defaultdict(list)
    with open(os.path.join(dump_dir, "meta.jsonl")) as f:
        for line in f:
            m = json.loads(line)
            by_tag[m["tag"]].append(m)
    for tag, metas in by_tag.items():
        metas.sort(key=lambda x: (x["layer"], x["rank"]))
        eval_model_r2(dump_dir, tag, metas)


if __name__ == "__main__":
    main()
