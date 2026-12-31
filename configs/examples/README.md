# Example configs

Variants of the default configs in `configs/`: 3×V100 (96 GB) layouts, other slot counts and context sizes, native 1M
contexts, `bnkv` / Q8 / FP8 / NVFP4 KV-cache presets, and 2×16 GB offload configs. They ship with bnk and follow its
updates like the defaults, and run by name or alias the same way:

| `./run.sh` | config | what it changes |
|---|---|---|
| `ds-mxfp4-3gpu` | DeepSeek-V4.1-Flash-1214-MXFP4-3xV100-FP16 | **3×V100:** native MXFP4, 14/14/12 split, 2 × 256K FP16 KV, 2-block DSpark (`--draft 7`) |
| `nano-3gpu-fp16` | Mistral-5-Nano-MXFP4-Q8_0-3xV100-FP16 | **3×V100:** 4 slots × 256K (FP16 KV), full chunk=2048, MTP |
| `nano-3gpu` | Mistral-5-Nano-MXFP4-Q8_0-3xV100 | **3×V100:** 4 slots × 512K (`bnkv`), full chunk=2048, MTP |
| `flash-q8-3gpu` | Qwen3.8-Flash-Next-Q8_0-3xV100 | **3×V100:** ~75% Q8_0 resident, 3-PCIe prefill, `bnkv6` |
| `qwen4-fp16-4x384k` | Qwen4-35B-A3B-UD-Q8_K_XL-3xV100-FP16-384Kx4 | **3×V100:** 4 slots × 384K (FP16 KV, 15/13/12 split), 100% resident, MTP |
| `qwen4-3gpu-fp16` | Qwen4-35B-A3B-UD-Q8_K_XL-3xV100-FP16-512Kx2 | **3×V100:** 2 slots × 512K (FP16 KV), 100% resident, MTP |
| `qwen4-3gpu-q8kv` | Qwen4-35B-A3B-UD-Q8_K_XL-3xV100-Q8KV-1Mx2 | **3×V100:** 2 slots × 1M (Q8 KV), 100% resident, MTP |
| `qwen4-3gpu` | Qwen4-35B-A3B-UD-Q8_K_XL-3xV100-1Mx2 | **3×V100:** 2 slots × 1M (`bnkv`), 100% resident, MTP |
| `qwen4-384k` | Qwen4-35B-A3B-UD-Q8_K_XL-384Kx2 | 2×V100: 2 slots × 393,216 (FP16 KV) |
| `qwen4-256k3` | Qwen4-35B-A3B-UD-Q8_K_XL-256Kx3 | 2×V100: 3 slots × 262,144 (FP16 KV) |
| `qwen4-196k` | Qwen4-35B-A3B-UD-Q8_K_XL-196Kx4 | 2×V100: 4 slots × 196,608 (FP16 KV) |
| `qwen4-128k` | Qwen4-35B-A3B-UD-Q8_K_XL-128Kx6 | 2×V100: 6 slots × 131,072 (FP16 KV) |
| `qwen4-bnkv-768k` | Qwen4-35B-A3B-UD-Q8_K_XL-BNKV-768Kx2 | 2×V100: 2 slots × 768K (`bnkv`) |
| `qwen4-bnkv` | Qwen4-35B-A3B-UD-Q8_K_XL-BNKV-1M | 2×V100: 1 slot × 1M (`bnkv`) |
| `qwen4-q8kv-608k` | Qwen4-35B-A3B-UD-Q8_K_XL-Q8KV-608Kx2 | 2×V100: 2 slots × 608K (Q8 KV) |
| `qwen4-fp8kv-640k` | Qwen4-35B-A3B-UD-Q8_K_XL-FP8KV-640Kx2 | 2×V100: 2 slots × 640K (FP8 KV) |
| `qwen4-fp4kv-896k` / `448k` / `384k` / `1m` | Qwen4-35B-A3B-UD-Q8_K_XL-NVFP4KV-* | 2×V100: NVFP4 KV layouts (2×896K, 4×448K, 2×384K, 1×1M) |
| `qwen4-loop2*` / `qwen4-loop3` | Qwen4-35B-A3B-UD-Q8_K_XL-Loop* | experimental layer loop (layers 20–23 ×2 or ×3, `docs/LOOP.md`) |
| `nano-q8` | Mistral-5-Nano-MXFP4-Q8_0-KVQ8-3x256K | 2×V100: 3 slots × 256K (Q8 KV) |
| `nano-400k` | Mistral-5-Nano-MXFP4-Q8_0-400K | 2×V100: 1 slot × 400K (FP16 KV) |
| `nano-bnkv` | Mistral-5-Nano-MXFP4-Q8_0-BNKV-512Kx2 | 2×V100: 2 slots × 512K (`bnkv`) |
| `nano-16gb` | Mistral-5-Nano-MXFP4-Q8_0-2x16GB | 2×16 GB V100: 2 slots × 256K, hybrid VRAM/RAM MXFP4 offload |
| `inkling-1m` | Inkling-2-Mini-UD-Q8_K_XL-1M | 2×V100 (TP=2): 1 slot × 1M (FP16 KV) |
| `inkling-bnkv` | Inkling-2-Mini-UD-Q8_K_XL-BNKV-1Mx2 | 2×V100 (TP=2): 2 slots × 1M (`bnkv`) |
| `muse-1m` | Muse-Glimmer-1.5-30B-Q8_0-1M | 2×V100 (TP=2): 2 slots × 1M (FP16 KV) |
| `muse-512k` | Muse-Glimmer-1.5-30B-Q8_0-512Kx4 | 2×V100 (TP=2): 4 slots × 512K (FP16 KV) |
| `muse-1m4` | Muse-Glimmer-1.5-30B-Q8_0-KV8-1Mx4 | 2×V100 (TP=2): 4 slots × 1M (Q8 KV) |
| `qwen27b-kv8` | Qwen3.8-27B-Q8_0-kv8 | 2×V100 (TP=2): 8-bit KV, 4 slots |

On two 32 GB cards, FP16 Qwen4 layouts share a 786,432-token KV pool (default `qwen4` is 1 × 786,432); on three 32 GB
cards (`3×V100`), FP16 scales to `4 × 384K` (1.5M total) and Q8/`bnkv` to `2 × 1M`.

`./run.sh` with no argument lists the models; picking one with several configs shows them (slots x context, or a
config's `"variant"` text). To change one, put the
keys you change in `configs/local/<config name>.json` (merged over it), or copy it there under a new name to start
your own: `configs/local/` is yours, and git never touches it.
