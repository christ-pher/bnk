# Lossless MTP Speculative Decoding Overhaul (`mtp-spec`)

Branch: `mtp-spec` (branched from `master` `a83afd1`)
Hardware: 2× Tesla V100-PCIE-32GB (`sm_70`, CUDA 12.8)
Target model: `Qwen4-35B-A3B-UD-Q8_K_XL` + `mtp-qwen4-35b-a3b-q8_0.gguf`, `BNK_HCQ8=none`

## Motivation

At `temperature = 1.0, top_p = 0.95, top_k = 20` (Qwen4's standard serving parameters), `MtpLayer` previously emitted only **greedy point-mass drafts** (`draft_dist() == nullptr`). Under speculative verification, a point-mass draft $d$ is accepted only with probability $p(d)$, which caps acceptance on multi-modal/high-entropy tokens even when MTP predicts the exact target distribution. Meanwhile, each MTP `step()` took `~1.00–1.06 ms` (dominated by the 248K `Q8_0` output head), lookahead misfired on ~87–96% of sampled rounds, and draft stopping ignored Volta's measured verify cost curve (`T=3 → T=4` is only `+0.46 ms`).

## Changes (All 100% Lossless)

1. **Stochastic Speculative Sampling (`draft_dist`) with Per-Step Draft Temperature Calibration (`src/engine/mtp.h`, `src/engine/mtp.cpp`, `src/engine/engine_api.h`, `src/engine/generate.cpp`):**
   - Added `Drafter::set_sampling(const SamplingParams &)` and `Drafter::last_dist(int slot)`.
   - Per-slot `SamplingParams` + `Sampler` in `MtpLayer::Slot` (safe for concurrent mixed-temperature requests in `bnk serve`).
   - GPU `topk_rows(K=64)` in dedicated stochastic CUDA graphs (`graphs[n][2]`, `step_graphs[1]`, and multi-slot `mgraphs_`), building exact `q` matching `top_k` / `top_p` / `min_p` via `Sampler::distribution_topk`, and returning `q` via `draft_dist()` so `Generator::verify_window()` runs exact Leviathan/Chen rejection sampling ($\min(1, p/q)$ + residual $\max(0, p - q)$).
   - **Per-step temperature calibration (`0.85, 0.65, 0.50`, configurable via `BNK_MTP_TEMP_SCALE`):** Diagnostic profiling (`BNK_MTP_DIAG=1`) showed MTP logits become progressively flatter than the 40-layer main model on self-residual steps (`qmax = 0.55` vs `pmax = 0.78` at `pos 1`, `qmax = 0.43–0.49` vs `pmax = 0.71–0.76` at `pos 2`). Sharpening `q` per step matches `qmax ≈ pmax`, lifting pure-MTP `pos 0` acceptance by `+7–10 pp`, `pos 1` by `+4 pp`, and `pos 2` by `+2–8 pp` while remaining **100% mathematically lossless** (verifier uses the exact sharpened `q`).
   - **Lookahead exactness (`la_dists_`):** Saved `chain()`'s exact draft distributions across lookahead hits so `la_hit`'s KV-rebuild pass never overwrites the `q` that sampled `la_spec_[1..]`. For `spec_tokens[0]` (which must equal the independently sampled `bonus` token verbatim), picking `argmax(q)` strictly maximizes $P(\text{spec\_tokens}[0] = \text{bonus})$ with zero bias.

2. **Full-Vocabulary `Q4_K` Draft Head (`src/engine/mtp.cpp`):**
   - When `--draft-vocab` is not passed and GPU VRAM headroom exceeds 4 GiB (`BNK_MTP_Q4_HEAD=1` default, `=0` to disable), re-quantizes all 248,320 rows of `output.weight` into an R-layout `Q4_K` draft head (`+0.27 GiB` VRAM, zero vocabulary truncation, ~1.5 s parallel CPU load).
   - Cuts `MtpLayer::run()` from `~0.98 → 0.80 ms` and `MtpLayer::step()` from `~0.94–1.06 → 0.71–0.74 ms` (`-25% to -32%`) while the main model's full `output.weight` verifies every token.

3. **MTP Layer Execution Micro-Optimizations (`src/engine/mtp.h`, `src/engine/mtp.cpp`):**
   - Direct `R_` read (`from_R = true`) in dedicated `step_graphs[2]`, eliminating `cudaMemcpyAsync(Rin_, R_)` on every `step()`.
   - Fused `hc_combine + hc_norm_q` / `hc_norm_comb` into `MtpLayer::hc_pre` for `hc_mlp_` and `hc_mix_` (single-slot and multi-slot).
   - Side stream `sb_` inside captured MTP CUDA graphs overlapping `fc_emb`/`fc_hid`, QSA indexer/`wq+wkv+attn_prep`, and shared expert/routed MoE (`BNK_MTP_NO_SIDE_STREAM=1` to disable).
   - Skip unused MTP draft pass (`draft = false`) on high-context lookup rounds (`lookup_ctx_ >= opt_.lookup_agree`) and run `!draft` MTP KV updates asynchronously on `st_` (guarded via `main_ev_` before `main_st_` overwrites `R_rows` and synced at the start of the next MTP call).

4. **Volta Cost-Aware Adaptive Continuation & Smart Lookahead Gating (`src/engine/generate.h`, `src/engine/generate.cpp`):**
   - Calibrated survival estimate `step_accept_est(step_idx, qmax)` fitted to measured Qwen4 acceptance buckets (`pos 0: 0.15 + 0.80*qmax`, `pos 1: 0.08 + 0.65*qmax`, `pos 2+: 0.03 + 0.50*qmax`).
   - Cost-aware continuation (`want_more_draft`, `BNK_MTP_ADAPT=1` default) leveraging Volta's `T=3 → T=4` verify sweet spot (`+0.46 ms` verify + `0.72 ms` step) while gating `T >= 5` on high cumulative survival (`>= 0.60`).
   - Under `T > 0`, restricts lookup lookahead to verbatim copy streaks / long context matches (`lookup_streak_ || lookup_ctx_ >= 16`) and uses calibrated survival for MTP `la_conf_`, eliminating ~90% of wasted GPU-0 lookahead misses (`2/39 → 2/4` on `eval_2048`).

5. **CLI `--top-k` and `--sample-min-p` Flags (`tools/bnk_main.cpp`):**
   - Added `--top-k` and `--sample-min-p` to `bnk run` for benchmarking exact serving configurations.

## Verification

### Unit Tests & Statistical Exactness (`tests/test_sampler.cpp`)
All 8 C++ unit tests (`test_sampler`, `test_sampler_gpu`, `test_topk`, `test_dequant`, `test_lora`, `test_ds_ops`, `test_ds_gemv`, `test_expert_counts`) pass.
Added a 250K-draw Monte Carlo verification across `scale ∈ {0.00, 0.50, 0.65, 0.85, 1.00, 1.25}` confirming:
- Every scale produces the exact target distribution `p` (`TV = 0.0014–0.0027`, empirical acceptance matches $\sum_v \min(p(v), q(v))$ within `0.002`).
- On under-confident drafter logits, `scale = 0.65` achieves `92.2%` acceptance vs `66.5%` (`scale = 1.0`) and `48.8%` (greedy) with identical output distribution.

## Paired Benchmark Results (512 new tokens, 2× V100, `BNK_HCQ8=none`)

### 1. Exact Qwen4 Serving Config (`--temp 1.0 --top-p 0.95 --top-k 20 --draft 3 --min-p 0.8`, 2-seed mean `42, 43`)

| Prompt | Baseline (old greedy draft) | `mtp-spec` | Speedup | MTP acc/round | MTP step latency |
|---|---:|---:|---:|---:|---:|
| `eval_2048` | `150.25 tok/s` (`2.43 t/rd`) | **`157.76 tok/s`** (`2.62 t/rd`) | **`+5.0%`** | `1.13 → 1.40` (`+24%`) | `1.23 → 0.83 ms` |
| `prose` | `130.53 tok/s` (`1.83 t/rd`) | **`136.03 tok/s`** (`1.96 t/rd`) | **`+4.2%`** | `0.80 → 0.93` (`+16%`) | `0.97 → 0.72 ms` |
| `code` | `138.13 tok/s` (`1.98 t/rd`) | **`149.66 tok/s`** (`2.24 t/rd`) | **`+8.3%`** | `0.96 → 1.22` (`+27%`) | `0.91 → 0.72 ms` |
| `math` | `159.89 tok/s` (`2.46 t/rd`) | **`166.50 tok/s`** (`2.60 t/rd`) | **`+4.1%`** | `1.28 → 1.46` (`+14%`) | `0.99 → 0.74 ms` |
| **4-Prompt Mean** | **`144.70 tok/s`** | **`152.49 tok/s`** | **`+5.4%`** | **`1.04 → 1.25` (`+20%`)** | **`1.03 → 0.75 ms` (`-27%`)** |

### 2. Direct `master` (`a83afd1`) vs `mtp-spec` at `--temp 1.0 --top-p 0.95 --draft 3 --min-p 0.8` (2-seed mean)

| Prompt | `master` (`a83afd1`) | `mtp-spec` | Speedup | MTP acc/round |
|---|---:|---:|---:|---:|
| `eval_2048` | `139.91 tok/s` | **`142.99 tok/s`** | `+2.2%` | `1.08 → 1.20` |
| `prose` | `119.72 tok/s` | **`127.28 tok/s`** | `+6.3%` | `0.72 → 0.87` |
| `code` | `127.11 tok/s` | **`140.62 tok/s`** | **`+10.6%`** | `0.85 → 1.16` |
| `math` | `158.63 tok/s` | `156.70 tok/s` | `-1.2%` | `1.34 → 1.39` |
| **4-Prompt Mean** | **`136.34 tok/s`** | **`141.90 tok/s`** | **`+4.1%`** | **`1.00 → 1.16` (`+16%`)** |

### 3. Greedy (`--temp 0 --draft 3 --min-p 0.8`): Direct `master` (`a83afd1`) vs `mtp-spec`

| Prompt | `master` (`a83afd1`) | `mtp-spec` | Speedup | Draft ms/rd | Exact Token Match |
|---|---:|---:|---:|---:|:---:|
| `eval_2048` | `196.93 tok/s` | **`201.72 tok/s`** | `+2.4%` | `2.49 → 1.85 ms` | `True` |
| `prose` | `127.17 tok/s` | **`128.23 tok/s`** | `+0.8%` | `1.32 → 1.03 ms` | `True` |
| `code` | `147.83 tok/s` | **`152.20 tok/s`** | `+3.0%` | `1.60 → 1.22 ms` | `True` |
| `math` | `157.33 tok/s` | **`158.79 tok/s`** | `+0.9%` | `1.75 → 1.33 ms` | `True` |
| **4-Prompt Mean** | **`157.31 tok/s`** | **`160.23 tok/s`** | **`+1.9%`** | **`1.79 → 1.36 ms` (`-24%`)** | **4/4 Exact** |

## Tuning & Diagnostic Knobs

- `BNK_MTP_TEMP_SCALE`: comma-separated per-step draft temperature scales (default `0.85,0.65,0.50`; `0.0` forces greedy point-mass for that step).
- `BNK_MTP_Q4_HEAD`: `1` (default) builds full-vocab `Q4_K` draft head when > 4 GiB VRAM is free; `0` uses `main.output`.
- `BNK_MTP_ADAPT`: `1` (default) enables Volta `T=3 → T=4` cost-aware continuation; `0` uses plain `pr >= min_p`.
- `BNK_MTP_GREEDY_DRAFT=1`: reverts to point-mass greedy drafts for A/B comparison.
- `BNK_MTP_OLD_LA=1`: reverts to unconditional lookup lookahead at `T > 0`.
- `BNK_MTP_NO_SIDE_STREAM=1`: disables side-stream overlap inside `MtpLayer`.
- `BNK_MTP_DIAG=1`: prints per-position `(pos, acc, pd, qd, qmax, pmax, qn)` diagnostics on stderr.
