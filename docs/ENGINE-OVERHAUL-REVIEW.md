# bnk Engine Quality & Performance Overhaul Review (2026-12-05)

**Hardware:** 2x NVIDIA Tesla V100 PCIe 32 GB (`PG500-216`, `sm_70`, 72 SMs/card, 96 KiB SMEM/SM, 65,536 regs/SM, 1,062 GB/s HBM2/card, ~75 TFLOPS FP16 TC/card @ 150 W, PCIe 3.0 x16 13.1/11.8 GB/s H2D/D2H, 13.2 GB/s P2P), AMD EPYC 7402 (24C/48T, 101.8 GB/s host DRAM), 192 GB DDR4, CUDA 12.8.
**Baseline commit:** `0045840` (`master`).
**Scope:** Complete code-level quality, correctness, and performance audit across all four engines (`src/engine/` Flash-Next & Qwen4, `src/dense/` Qwen3.8-27B, `src/deepseek/` DeepSeek-V4.1-Flash, `src/inkling/` Inkling 2 Mini), shared kernels (`src/kernels/`, `src/cpu/`), vision (`src/vision/`), server (`src/server/`, `serve/`), and all 20 config files (`configs/`).

---

## 1. Executive Summary & Measured Overhaul Results

All measurements below are paired **Control (`master` `0045840`) vs Candidate (`engine-overhaul` Waves 0–4)** runs on both V100 PCIe 32 GB GPUs:

### Qwen4-35B-A3B (`UD-Q8_K_XL`, `BNK_HCQ8=none`)
| Workload | `master` | `engine-overhaul` (Waves 0–4) | Delta | Equivalence |
|---|---:|---:|---:|---|
| **Decode `T=1`** (2,047 tok) | `10.54 ms` (`94.9 tok/s`) | **`10.17 ms` (`98.3 tok/s`)** | **`-0.37 ms` (`+3.6%`)** | NLL `1.5147` vs `1.5157` (`10.28 ms` bit-exact w/ `NO_GQA=1`) |
| **Decode `T=4`** (2,047 tok) | `15.57 ms` | **`14.64 ms`** (`14.74 ms` bit-exact) | **`-0.93 ms` (`+6.4%`)** | `qsa_attn_partial_gqa_k` rel RMS `2e-8..2e-7`; `KL = 0.00000` w/ `NO_GQA=1` |
| **MTP Greedy (`--draft 3`, 2K ctx)** | `142.1 tok/s` (`run 1.10 ms`, wait `20.2 ms`) | **`150.5 tok/s` (`run 1.00 ms`, wait `0.00 ms`)** | **`+5.9%` (`run -9.1%`)** | Matches `master` plain greedy on tie-break tok 100 |
| **16K `pdump` Cold Prefill (lossless)** | `2,879 ms` (`5,690 tok/s`) | **`2,772 ms` (`5,911 tok/s`)** | **`-108 ms` (`+3.9%`)** | **Bit-identical** (`max|diff| = 0.00`, `KL = 0.00e+00`) |
| **64K `pdump` Cold Prefill (lossless)** | `10,364 ms` (`6,323 tok/s`) | **`10,178 ms` (`6,439 tok/s`)** | **`-186 ms` (`+1.8%`)** | **Bit-identical** (`max|diff| = 0.00`, `KL = 0.00e+00`) |
| **64K `pdump` Cold Prefill (`BNK_QSA_SCORE_TC=1`)** | `10,364 ms` (`6,323 tok/s`) | **`9,896 ms` (`6,623 tok/s`)** | **`-468 ms` (`+4.7%`)** | Opt-in TC scorer (argmax match `1032 == 1032`) |
| **16K + MTP Served Prefill (lossless)** | `3,221 ms` (`5,087 tok/s`) | **`2,965 ms` (`5,526 tok/s`)** | **`-256 ms` (`+8.6%`)** | Exact 12 rds / 19/27 MTP accepts; decode `126.3 → 129.7 tok/s` |
| **64K + MTP Served Prefill (lossless)** | `11,427 ms` (`5,735 tok/s`) | **`10,619 ms` (`6,172 tok/s`)** | **`-808 ms` (`+7.6–8.0%`)** | **100% exact token-for-token match** |
| **64K Plain Decode (132 tok)** | `273.1 tok/s` (S0 `7.97` / S1 `8.54 ms`) | **`287.2 tok/s` (S0 `7.60` / S1 `8.18 ms`)** | **`+5.1%`** | **100% exact token-for-token match** |
| **64K MTP Decode (259 tok)** | `299.2 tok/s` (verify `15.67 ms`) | **`315.3 tok/s` (verify `15.00 ms`)** | **`+5.4%`** | **100% exact token-for-token match** |

### Multi-Engine Verification (`Inkling 2 Mini` & `Qwen3.8-27B Dense`)
| Engine & Workload | `master` | `engine-overhaul` | Delta | Equivalence |
|---|---:|---:|---:|---|
| **Inkling 2 Mini 8K `pdump`** | `3,541 ms` (`2,313 tok/s`) | **`3,298 ms` (`2,484 tok/s`)** | **`-244 ms` (`+7.4%`)** | `KL = 1.13e-3`, exact argmax `99 == 99` |
| **Inkling 2 Mini 8K + DSpark Prefill** | `3,973 ms` (`2,062 tok/s`) | **`3,724 ms` (`2,200 tok/s`)** | **`-249 ms` (`+6.7%`)** | Exact same 127 tok / 37 rds / 90/96 accepts |
| **Inkling 2 Mini Decode + Commit** | `138.8 tok/s` (commit `0.31 ms`) | **`141.1 tok/s` (commit `0.02 ms`)** | **`+1.6%` (commit 15.5x)** | Exact same 127 tok / 37 rds / 90/96 accepts |
| **Qwen3.8-27B TP 16K + DFlash2 Prefill** | `11,916 ms` (`1,375 tok/s`) | **`11,684 ms` (`1,402 tok/s`)** | **`-232 ms` (`+2.0%`)** | **100% exact token-for-token match** (commit `0.38 → 0.30 ms`) |

*(All 8 GPU/CPU unit tests verified passing: `test_sampler`, `test_sampler_gpu`, `test_topk`, `test_dequant`, `test_lora`, `test_ds_ops`, `test_ds_gemv`, `test_expert_counts`, plus `test_ds_cpu`, `test_moe_tc`, and Python suite tests.)*

### Implemented in this branch (`engine-overhaul`)

#### A. High-Severity Correctness, Memory-Safety & Reliability Fixes
1. **Uninitialized Host Mailboxes for Looped Passes (`src/engine/engine.cpp:515`):** `mail_` was allocated for `n_state_` slots (`cudaHostAlloc`), but `memset` only zeroed `c.n_layer` slots. Extra passes (`BNK_LOOP > 1`) had uninitialized `seq_req`/`seq_done`/`n_miss`. Fixed to `memset(mail_, 0, mail_stride_ * n_state_)`.
2. **Missing PCIe Memory Fence in `moe_plan_body` (`src/kernels/moe.cu:149-160`):** When `s_nm == 0` (all experts resident), thread 0 wrote `msg->n_miss = 0` then `msg->seq_req = *seq` with only `__syncthreads()` and no `__threadfence_system()`, allowing WC/PCIe reordering to expose stale `n_miss > 0` to `service_cpu()`. Fixed by moving `__threadfence_system()` outside `if (s_nm > 0)`.
3. **24-Thread Data Race in CPU NVFP4 Scale Table (`src/cpu/mdot.cpp:473-481`):** `ue4m3h_table()` used non-atomic `static bool init = false`, racing across 24 `SpinPool` worker threads. Replaced with C++11 thread-safe function-local `static const Tab`.
4. **`gdn_rec4_k` Out-of-Bounds / Uninitialized Smem at `NW=2` (`src/kernels/ops.cu:456-459, 560`):** `PF = true` with `NW = 2` (`blockDim.x = 64 < S = 128`) only loaded half of `qs`/`ks`. Fixed by forcing `PF = false` when `nw == 2`.
5. **DeepSeek Multi-Slot Shutdown Data Loss (`src/deepseek/ds_park.cpp:811-821`):** `DsEngine::persist()` only parked `cur_` (1 slot), silently discarding all other active slots on graceful shutdown. Fixed to iterate all `seqs_.size()` slots.
6. **Inkling Vision Permanent 400–600 MiB VRAM Leak (`src/vision/vision.cu:375-377`):** `VisionEncoder::release_scratch()` only freed `arena_` (Qwen3VL with budget) and never freed `plain_` (used by Inkling, which passes `budget = nullptr`). Catastrophic on `inkling-1m` (only 0.8 GiB headroom). Fixed to `cudaFree(plain_)` on release.
7. **Multi-Slot VRAM & Split Accounting (`src/engine/engine.cpp:280-297, 1935-1940`, `src/dense/dense_engine.cpp:532-537`):**
   - `Engine::plan_split` ignored `opt.slots` when sizing KV cache per GPU (underestimating 2x–4x on multi-slot loop/Qwen4 configs). Fixed.
   - `Engine::kv_bytes_mapped()` and `DenseEngine::kv_bytes_mapped()` summed only `cur_` instead of all `seqs_`. Fixed.
8. **Server Metadata & Telemetry (`serve/server.py:86, 194`):**
   - Added missing `"clip.vision.spatial_merge_size"` to `read_metadata()` for Inkling vision.
   - Reported all active `BNK_*` env overrides (not just `BNK_LOOP*`) in `/api/stats` `engine.env`.

#### B. Performance Upgrades Implemented & Verified
1. **Qwen4 / Flash-Next Prefill — Opt-In Tensor-Core QSA Indexer (`src/kernels/qsa.cu` `qsa_score_tiled_tc_k`, `BNK_QSA_SCORE_TC=1`):**
   - Previous `qsa_score_tiled_k` (~7% of 64K Qwen4 prompt time) ran FP32 CUDA cores (~12 TFLOPS) and streamed `pooled` from HBM **4 separate times** (`for (int h = 0; h < ih; ++h)` outer loop).
   - New `qsa_score_tiled_tc_k` (`BNK_QSA_SCORE_TC=1`, opt-in mirroring DeepSeek's `BNK_DS_INDEX_TC=1`) loads each `64 x 128` tile of `pooled` **once** into FP16 SMEM, loops `h = 0..ih-1` using `wmma` 16x16x16 FP16->FP32 tensor cores across 8 warps, applies ReLU, and sums across heads in registers (**+3.3–5.2% on 64K cold prefill**). Default `0` preserves bit-identical FP32 top-K selection.
2. **Qwen4 / Flash-Next Decode — Restore Fused `hc_combine + hc_norm` under `BNK_HCQ8=none` (`src/engine/engine.cpp:1000`, `src/kernels/ops.cu` `hc_norm_comb`):**
   - Commit E6 (`BNK_HCQ8=none`) switched HC `down`/`inject` to F16, causing `Engine::hc_pre()` to fall back to separate `hc_combine` + `hc_norm` kernels (79 extra launches + 79 HBM round-trips of `res_` per decode forward).
   - Added `hc_norm_comb` dispatching `rmsnorm_rows_v_k<PP, false, true>` (bit-identical).
3. **Qwen4 / Flash-Next Decode — Eliminate Periodic `cache_.adapt()` Stalls & 120 MiB Wasted VRAM on 100%-Resident Stages (`src/engine/engine.cpp:1909`):**
   - Skips `cache_.adapt()` whenever `cache_.resident() == total_exp` (100% resident on Qwen4 and IQ3_S), avoiding a D2H copy + `cudaStreamSynchronize` every 4 forwards and ~60 MiB/GPU of unused `swap_stage_`.
4. **Qwen4 / Flash-Next Decode — Side-Stream Overlap, Head Reuse, QSA Empty-Split Exit, GDN Commit & MTP Trimming:**
   - `Engine::gdn`: moves `L.wgate` onto `fork(1)` and joins before `gated_rmsnorm`, overlapping `wgate` with `gdn_conv` + `gdn_prep` + `gdn_recurrence`.
   - `Engine::attn`: overlaps `qsa_store_keys` + `qsa_queries` + `qsa_pool` + `qsa_select` on `fork(0)` with `wq` + `wkv` + `attn_prep` for single-window decode.
   - `Engine::head`: reuses `mixact_` from `hc_pre` instead of re-quantizing `mixed_`.
   - `qsa_attn_partial_k`: early-exits empty splits (`k0 >= k1`) while keeping `kQsaSplits = 64` for bit-identical reduction order.
   - `gdn_rec4_k<OUT>`: skips `qs` loads and `o` accumulation during state-only commits (`out == nullptr`, preserving the inter-iteration `__syncthreads()`).
   - `MtpLayer::enqueue`: writes `fc_hid_` directly to `R_` (removes `copy_f32`) and for `n > 1` computes `wq_` + Q-prep **only on row `n - 1`** when drafting (while keeping the single fused `attn_prep` for `n == 1`).
5. **Qwen3.8-27B Dense — DFlash2 Prefill Windowing (`src/dense/dense_prefill.cpp`, `dense_engine.cpp`), Empty-Split Early Exit (`dense_attn.cu`), and Volta `mma884_rr` Primitive (`src/kernels/mma.cuh`):**
   - Skipped `DenseDFlash::feed` on prompt tokens earlier than the last `win_ = 2,048` tokens (eliminates up to 4,096 host syncs and ~40K wasted GEMVs on 64K prefill).
   - Added early-exit on empty splits (`kbeg >= kend`) in `dense_attn.cu` and added Volta native `mma884_rr` (`mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32`) in `src/kernels/mma.cuh` ready for the Phase-2 key-split attention rewrite.
6. **DeepSeek-V4.1-Flash — Reclaim 512 MiB Wasted Commit-Graph Reserve on GPU 1 (`src/deepseek/ds_engine.cpp:463`):**
   - GPU 1 (layers 20–39) has **zero** ratio-2 layers yet reserved 512 MiB for commit graphs. Reclaiming this immediately adds **~50+ hot resident experts** on GPU 1.
7. **Inkling 2 Mini — FP16 TP P2P Prompt All-Reduce, Batched Commit, Half-Warp MoE Down, & Long-Prefill Split-K (`src/inkling/`):**
   - Sets `ns = 1` on prefill attention when `Ts >= 512` (`ink_engine.cpp:621`).
   - Added FP16 TP P2P prompt all-reduce (`BNK_INK_FP16_TP=1`, default on; uses `f32_to_f16` + `f16_to_f32` in `gemm.cu`), halving PCIe exchange traffic (**+7.4% 8K `pdump`, +6.7% 8K + DSpark prefill**).
   - Replaced `commit_here`'s 48 serial `ink_conv_advance` launches + blocking sync with 1 batched `ink_conv_advance_multi` launch (`commit 0.31 → 0.02 ms`).
   - Added half-warp (`LPR = 16`, 2 rows/warp) path in `k_egemv_q` when `cols / 32 <= 24`, eliminating 44% idle lanes on Inkling `down` (`nsb = 18`).
8. **Qwen4 / Flash-Next Decode Waves 1 & 3 — 1-Warp Resident `moe_route_plan`, MTP Overhaul, Fused `gdn_conv_prep`, Multi-Block `argmax_rows`, & Long-Context QSA Decode (`src/kernels/moe.cu`, `ops.cu`, `qsa.cu`, `src/engine/engine.cpp`, `mtp.cpp`):**
   - **1-warp `__match_any_sync` `moe_route_plan_res_k` + zero host mailbox on 100%-resident stages:** skips PCIe mailbox writes, `__threadfence_system()`, `counts` atomics, `g_moe_ts`, and `service_cpu()` CPU polling (`mailbox wait 20.23 → 0.00 ms`, with automatic graph invalidation if KV growth later evicts an expert).
   - **MTP Drafter overhaul:** repacks MTP experts to R-layout (`moe_.rlay = 1`), stacks `wk+wv`/`sh_gate+sh_up`/`idx_qk`, adds `mixact_` + `hc_norm_q`/`hc_mix_q`/`quantize_act_silu_mul` (eliminating 6+ redundant `quantize_act` per draft), and uses resident `moe_route_plan(..., msg=nullptr)` (`run 1.10 → 1.00 ms`).
   - **Fused `gdn_conv_prep` (`ops.cu`):** combines `gdn_conv` + `gdn_prep` (-30 launches/fwd + eliminates Q/K HBM round-trip on decode & prefill, bit-identical).
   - **Multi-block `argmax_rows` (`ops.cu`):** 96-block vocab reduction instead of 1 block leaving 71/72 SMs idle.
   - **Long-context QSA decode (`qsa.cu`):** coalesced 1-warp-per-pooled-block `qsa_score_win_warp_k` (eliminates 512B-strided loads over `pooled`) + GQA-packed `qsa_attn_partial_gqa_k` (loads K/V ONCE across all `G=8` Q heads via 8 KiB SMEM, 8x less KV HBM traffic, rel RMS `2e-8..2e-7`).
9. **Qwen4 / Flash-Next Prefill Wave 2 — Batched cuBLAS `MtpLayer::feed_prompt`, Device-Side `moe_tc_plan`, Direct `p.xg`, Stacked `L.sh_gu`, Non-Final `head(1)` Skip, & Flash-Next PCIe Overlap (`src/engine/mtp.cpp`, `engine.cpp`, `prefill.cpp`, `src/kernels/moe_tc.cu`):**
   - **Batched cuBLAS `MtpLayer::feed_prompt`:** replaces the 8-row sync loop (8,192 syncs & 15.3 GB weight re-reads/4K chunk on GPU 1!) with 15 cuBLAS/kernel launches reusing `pf_` scratch (**zero extra VRAM**, **+8.6% 16K+MTP / +8.0% 64K+MTP served prefill**).
   - **Device-side `moe_tc_plan` (`moe_tc.cu`):** eliminates 640 full GPU stalls, D2H `h_ids`, CPU sorts, and H2D uploads on 64K 100%-resident layers (**bit-identical `KL = 0.00e+00`**).
   - **Direct `hc_mix_h → p.xg` + stacked `L.sh_gu` (`silu_mul_interleaved`) + skip non-final `head(1)` + Flash-Next resident-before-PCIe-wait reordering.**
10. **DeepSeek-V4.1-Flash DSpark & Dense 27B Budget (`src/deepseek/ds_spark.cpp`, `src/dense/dense_engine.cpp`):**
    - Pinned DSpark DMA buffers (`h_xp_`, `h_outp_`, `h_rwp_`, `h_ridsp_`), skipped H2D copy when `on_cpu.empty()`, fixed `getenv` parsing; fixed `DenseEngine` `VramBudget` charging after `load_dflash()` and `prefill_alloc()`.

#### C. Prototyped & Reverted (Empirical Negative Results — Do Not Repeat)
1. **`moe_tc_v2_k` SMEM-staged warp-tiled grouped GEMM (`BK=32`, 256T & 128T):** Passed `test_moe_tc` (`rel rms 2.07e-4`), **but measured slower than `v1`** on Volta (`24.8 / 20.8` vs `28.6 TFLOPS` on Qwen4 Q8_0 4096; `14.8` vs `22.5 TFLOPS` on IQ3_S 4096) because Volta lacks `cp.async`/`ldmatrix` and 4x more barriers + loss of `g8 < ngrp` early skip outweigh register savings. Reverted.
2. **`moe_tc_k` split `xs[2][4][Tile * 40]` SMEM layout:** Passed `test_moe_tc`, **but measured slower** (`8.14` vs `7.76 ms` on Qwen4 4096) due to split stores and larger SMEM (`40.9` vs `34.8 KiB`). Reverted.
3. **Drop-in `mma884_rr` in `dense_attn.cu` without warp/key-split redesign:** Bit-identical hash (`203d78bcb7ffddc2`) and -1.5 KiB SMEM, **but slower** (`14.00 / 71.85 / 149.71 ms` vs `12.51 / 67.46 / 140.54 ms`) due to 2-way `LDS.64` bank conflicts on `vrow + n * 32`. Reverted in `dense_attn.cu` (kept `mma884_rr` in `mma.cuh`).
4. **2-term Ozaki FP16-split `qsa_score_tiled_ozaki_k` (`77.8 KiB` SMEM, 1 block/SM):** Cut 16K KL 7.3x (`2.97e-5 -> 4.07e-6`) but was only `+0.6%` faster on 64K (`10,377` vs `10,435 ms`) while still flipping a boundary block on 64K hard top-512 (`KL = 6.60e-2`). Reverted in favor of opt-in single-pass `BNK_QSA_SCORE_TC=1` (`+3.3–5.2%` on 64K) and bit-identical FP32 default.

---

## 2. Full Engine-by-Engine Bottleneck Audit & Remaining Overhaul Roadmap

### 2.1 Qwen4-35B-A3B & Flash-Next (`src/engine/`, `src/kernels/`)

#### Remaining Decode Levers (Target: 145 -> 175–190+ tok/s MTP)
| Priority | Bottleneck & Location | Root Cause | Fix & Est. Payoff |
|---|---|---|---|
| **P0** | **`moe_route_plan` + PCIe host mailbox on 100%-resident stages** (`src/kernels/moe.cu:29-160`, `engine.cpp:1550-1589, 1681-1708`) | 12.6 us/layer (~0.50 ms/fwd): 6 barriers, `O(n)` dedup, PCIe writes to host `msg_`, unconditional `counts` atomics & `g_moe_ts` even when `unmapped == 0`. | Pass `msg = nullptr` on 100%-resident stages + 1-warp `__match_any_sync` dedup for `T*k <= 32` (covers all plain & draft-3 verify windows). **-0.35–0.40 ms/fwd (~3.5% decode)**. |
| **P0** | **MTP Drafter remaining waste** (`src/engine/mtp.cpp:178-210, 440-457`, `generate.cpp:635-643`) | MTP experts not repacked to R-layout (`rlay=0`); 6 redundant `quantize_act` per draft; host `msg_` PCIe write; unstacked `wk+wv`/`idx_k+idx_q`/`sh_gate+sh_up`; `next_lookahead` runs `mtp_->step()` even on `spec_from_lookup` hits. | Repack MTP experts to R-layout, reuse `act_`, skip `msg_`, skip `step()` on lookup hits. **-0.3–0.5 ms/MTP round**. |
| **P1** | **Fused decode MoE (`moe_gu+act`, `moe_down+reduce`) & `gdn_conv+prep`** (`src/kernels/moe.cu`, `ops.cu`) | 4 MoE launches + 2 GDN launches per layer = 230 launches/fwd touching HBM intermediates `s.gu`, `s.part`, `co`. | Fuse gate+up+silu+quant and down+reduce (in routing order); fuse `gdn_conv` + `gdn_prep`. **-0.4–0.5 ms/fwd**. |
| **P1** | **Long-context QSA decode (`qsa_score_win_k`, `qsa_attn_partial_k`)** (`src/kernels/qsa.cu:318-364, 406-475`) | `qsa_score_win_k` does 512B-strided uncoalesced loads of `pooled` (160–960 MB at 128K–768K); `qsa_attn_partial_k` loads KV 8x redundantly across the `G=8` Q heads per KV head (12x Flash-Next). | 1 warp/pooled-block coalesced `qsa_score_win_k` + GQA-packed `qsa_attn_partial_k` + FP16 `pooled` option. Major decode gain at 128K–768K. |
| **P2** | **`gemv_mma_k` register pressure (`RG=2` at 47% occupancy)** (`src/kernels/gemv_r.cu:218-363`) | Loads all 4 `uint4`s of `xw` + both `w[0]` & `w[1]` simultaneously (~80+ regs). | Stream `w[0]` -> MMAs -> `w[1]` -> MMAs (or 1 `uint4` at a time) -> 62–75% occupancy. **-0.2–0.4 ms/MTP round**. |
| **P2** | **`argmax_rows` / `row_expsum` single-block launch** (`src/kernels/ops.cu:830-852, 1005-1034`) | `<<<T, 1024>>>` leaves 71/72 SMs idle at `T=1` (~40 us). | Port `argmax_prob`'s 96-block reduction. |

#### Remaining Prefill Levers (Target: 64K `pdump` 6.3K -> 8.5–10K tok/s; served 5.5K -> 8–9K tok/s)
| Priority | Bottleneck & Location | Root Cause | Fix & Est. Payoff |
|---|---|---|---|
| **P0** | **Served `Engine::mtp_feed` 8-row sync loop** (`src/engine/engine.cpp:1927-1930`) | Runs `mtp_.run(..., rr <= 8)` with `cudaStreamSynchronize` every 8 tokens -> **8,192 syncs & 15.3 GB weight re-reads/4K chunk** on GPU 1! Explains ~15% served vs `pdump` gap. | Add batched cuBLAS prefill path to `MtpLayer` (reads MTP weights once per chunk). **+10–15% served Qwen4 prefill**. |
| **P0** | **`pf_moe` per-layer host sync + CPU sort** (`src/engine/prefill.cpp:443-444`) | 640 full GPU stalls on 64K prompt even when 100% resident. | Port `ink_tc_plan` device-side planner to `pf_moe`. **+2–6% prefill** (bigger on 1K–8K). |
| **P1** | **Unstacked GEMMs & redundant `f32_to_f16` in `prefill.cpp`** (`prefill.cpp:269-440`) | Calls separate M=1 (`shexp_gate_inp`), M=4 (`w.inject`), M=32 (`beta`/`alpha`), `wk`/`wv`, `idx_k`/`idx_q`, `sh_gate`/`sh_up` GEMMs, re-reading `xn` & `mixed` 4–5x (~8 GB/chunk); redundant `f32_to_f16(p.mixed, p.xg)`. | Use stacked weights + write `hc_mix_h` directly to `p.xg` + direct fp16 output from `gated_rmsnorm`/`qsa_attn`/`silu_mul` + vectorize elementwise kernels (`float4`). **+5–8% prefill**. |
| **P1** | **`qsa_attn_prefill_multi_k` `mma884` rewrite (`R=4` at 2 blocks/SM)** (`src/kernels/qsa.cu:703-1070`) | `R=4` needed 60.9 KB SMEM (> 48 KB -> 1 block/SM); WMMA rescale round-trips through SMEM `scr[8][256]` (8 KB). | Switch to `mma884` (in-register rescale, drop `scr`, pack `ent_mask` to `uint16_t`) -> `R=4` fits <= 44 KB = **2 blocks/SM**. **+6–9% at 64K**. |
| **P1** | **Flash-Next Q8_0 PCIe streaming bubble** (`src/engine/prefill.cpp:596-602`) | Waits on `p.copied` before running resident `moe_tc_down` and cold resident bands (`kind >= 2`). | Run `moe_tc_gu` + `moe_tc_down` for all resident kinds before waiting on `p.copied`. Doubles PCIe overlap on `flash-q8`. |
| **P2** | **Chunked WY DeltaNet with Ozaki FP16-split state (`S_hi + S_lo`)** (`src/kernels/ops.cu:437-538`) | Sequential `gdn_rec4_k` is 9.5% of 64K prompt (~3.2 ms/4K layer); `grid=(32,4)=128` blocks has tail imbalance on 72 SMs. | Split FP32 state into `S_hi + S_lo` (~22-bit mantissa) for V100 TC intra/inter-chunk GEMMs (~0.6 ms/4K layer, **+7% at 64K**) with near-FP32 precision. |
| **P2** | **2-GPU P2P transfer & intermediate `head(1)`** (`src/engine/prefill.cpp:748, 774-778`) | `p.res` (128 MB/chunk) bounces through host RAM instead of `cudaMemcpyPeerAsync`; runs 248K `head(1)` on non-final chunks. | Direct P2P copy + skip `head(1)` on non-final chunks. **+1–2% prefill**. |

### 2.2 Qwen3.8-27B Dense (`src/dense/`)
1. **Rewrite `attn_tc_k` occupancy & key-split (`src/dense/dense_attn.cu`):** Using the `mma884_rr` primitive added to `mma.cuh` here together with bank-conflict-free V layout, Inkling's key-split warp pattern (eliminating 4x redundant softmax/`exp2f`), and splitting 256 output dims across 2 warps (halving `o[8][8]` -> `o[4][8]`, ~100 regs -> 3–4 blocks/SM) targets **40–55 TFLOPS (+15–35% on 64K–250K prefill)**.
2. **Shard `output.weight` across both GPUs + FP16 decode TP all-reduce (`dense_engine.cpp:871-891, 967`, `dense_model.cpp:586`):** Eliminates **675 MiB duplicate** head on GPU 1, halves target head time, and removes 128 `add_rows` launches/forward (**+4–7% decode**).
3. **Fix `VramBudget` undercounting (~2.6 GiB GPU 0 / ~1.8 GiB GPU 1) & graph LRU leak (`dense_engine.cpp:391-418, 1043-1050`):** `budget_.set_limit` runs *before* `load_dflash()` and `prefill_alloc()`. Also fix `~DenseEngine()` stream/event/`mtp_R` leaks and `dflash_merge_topk_k` `K > 16` bug.
4. **Fix `configs/Qwen3.8-27B-Q8_0.json`:** Notes claim `--kv8 1` while `engine_args` has no `--kv8 1` (2x262K FP16 + DFlash2 = 32.7 GiB > 32 GiB V100 -> OOM!).
5. **RAM Parking (`dense_engine.h:74`):** Prevents 8-minute re-prefills when a 3rd conversation evicts a 250K slot.

### 2.3 DeepSeek-V4.1-Flash (`src/deepseek/`)
1. **Promote proven speedups to production `ds-xs` config (`configs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS.json`):** `BNK_DS_INDEX_TC=1` (**-25% 84K cold prefill**) and `BNK_DS_INDEX_MASK_SCORES=1` (**-9..15% appends**) are already in `ds-xs-v100` but off in `ds-xs`.
2. **DSpark low-hanging fixes (`src/deepseek/ds_spark.cpp`):** Port `GemvSplit` to `o_a` (-42 launches/draft block), stack `sh_gu`, pin `h_x_`/`h_out_`/`h_vw_` buffers. *(Do NOT port Inkling's full device-side DSpark: prior measurement showed host Markov is only 0.83 ms of a 112 ms round.)*
3. **Fix `~DsEngine()` leaks & `disk_worker_` join (`ds_engine.cpp:84-98`)**, graph LRU `graph_bytes_` accounting (`1307`), `getenv != nullptr` bugs (`ds_spark.cpp:295, 418, 419`), and `BNK_DS_ATTN_ILP` in `compute_disk_identity()` (`ds_park.cpp:551`).

### 2.4 Inkling 2 Mini (`src/inkling/`)
1. **Layer 23 BF16 MoE device-side plan (`ink_engine.cpp:448-530`):** Currently falls back to host sync + CPU sort + up to 384 serial launches + **208–415 MiB/GPU permanent scratch** on every prompt chunk. Convert L23 to F16/device-planned grouped GEMM.
2. **FP16 TP P2P all-reduce (`ink_engine.cpp:360-372`):** Currently FP32 (~16% of 8K prompt time). Packing FP16 halves PCIe traffic (**+7–8% 8K prefill**).
3. **Decode launch consolidation (~240–280 fewer launches/forward -> +8–14% decode):** Fuse `ink_post_proj + ink_kv_store` (-48), `ink_attention_tc + ink_mul_sigmoid_rows` (-48), `k_situ_slots + quantize_act` (-46), `k_ctrl_up + k_ctrl_combine_norm` (-48), batch `commit_here`'s 48 `ink_conv_advance` launches + remove host sync, and fix 44% idle lanes in `k_egemv_q` (`down` has `nsb = 18` across 32 lanes).
4. **Fix `~InkSpark()` event leak & missing `DeviceScope` (`ink_spark.cu:202, 385`)** and adopt `mma884_rr` in `k_attn_tc_keys` (`ink_attn.cu:380`).

### 2.5 Config & Server Cleanup Checklist
- `configs/Qwen3.8-27B-Q8_0.json`: reconcile FP16 vs `--kv8 1` OOM risk & stale notes.
- `configs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS.json`: move `--draft 5` into `"speculation"`, update DSpark-in-VRAM notes, evaluate promoting `BNK_DS_INDEX_TC=1` / `BNK_DS_INDEX_MASK_SCORES=1`.
- `configs/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S.json`: reconcile notes ("draft 4") vs `"speculation": {"draft": 7}`.
- `configs/Inkling-2-Mini-UD-Q8_K_XL*.json`: update stale batched-decode & DSpark split-VRAM notes.
- `configs/examples/Qwen4-35B-A3B-UD-Q8_K_XL-Loop*.json`: add `"counts_from"` and document in `configs/examples/README.md`.
- `src/server/serve.cpp:397, 524, 781`: fix multi-slot `cpu_experts_ms` double-counting, `la_drain` exception cleanup, and `reader.detach()` shutdown UAF.
- `serve/engine.py:47`: close log file descriptor on engine exit.
