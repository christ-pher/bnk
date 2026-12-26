# Example configs

Variants of the default configs in `configs/`: other slot layouts and context sizes, the native 1M context, presets
for one card. They ship with bnk and follow its updates like the defaults, and run by name or alias the same way:

| `./run.sh` | config | what it changes |
|---|---|---|
| `qwen4-384k` | Qwen4-35B-A3B-UD-Q8_K_XL-384Kx2 | 2 slots of 393,216 tokens |
| `qwen4-256k3` | Qwen4-35B-A3B-UD-Q8_K_XL-256Kx3 | 3 slots of 262,144 |
| `qwen4-196k` | Qwen4-35B-A3B-UD-Q8_K_XL-196Kx4 | 4 slots of 196,608 |
| `qwen4-128k` | Qwen4-35B-A3B-UD-Q8_K_XL-128Kx6 | 6 slots of 131,072 |
| `inkling-1m` | Inkling-2-Mini-UD-Q8_K_XL-1M | one slot, the native 1,048,576-token context |
| `qwen27b-kv8` | Qwen3.8-27B-Q8_0-kv8 | 8-bit KV, four slots |
| `ds-xs-v100` | DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-V100 | a preset tuned for the V100s |
| `inkling-bnkv` | Inkling-2-Mini-UD-Q8_K_XL-BNKV-1Mx2 | bnkv KV, 2 slots x 1M (4x FP16) |
| `ds-xs-bnkv` | DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-BNKV-1Mx2 | bnkv MLA KV + V100 preset, 2 slots x 1M (4x FP16) |
| `nano-bnkv` | Mistral-5-Nano-MXFP4-Q8_0-BNKV-512Kx2 | bnkv KV, 2 slots x 512K (2x FP16) |
| `qwen4-bnkv-768k` | Qwen4-35B-A3B-UD-Q8_K_XL-BNKV-768Kx2 | bnkv KV, 2 slots x 768K (2x FP16) |
| `qwen4-bnkv` | Qwen4-35B-A3B-UD-Q8_K_XL-BNKV-1M | bnkv KV, 1 slot x 1M (native max) |
| `ds-mxfp4-3gpu` | DeepSeek-V4.1-Flash-1214-MXFP4-3xV100 | 3xV100: native MXFP4, 14/14/12 split, bnkv6, DSpark |
| `ds-mxfp4-3gpu-fp16` | DeepSeek-V4.1-Flash-1214-MXFP4-3xV100-FP16 | 3xV100: native MXFP4, 14/14/12 split, FP16 KV (non-bnkv), DSpark |
| `ds-xs-3gpu` | DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-3xV100 | 3xV100: IQ2_XS, 14/14/12 split, bnkv6, DSpark |
| `ds-xs-3gpu-fp16` | DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-3xV100-FP16 | 3xV100: IQ2_XS, 14/14/12 split, FP16 KV (non-bnkv), DSpark |
| `nano-3gpu` | Mistral-5-Nano-MXFP4-Q8_0-3xV100 | 3xV100: 4 slots x 512K (bnkv), full chunk=2048, MTP |
| `nano-3gpu-fp16` | Mistral-5-Nano-MXFP4-Q8_0-3xV100-FP16 | 3xV100: 4 slots x 256K (FP16 KV, non-bnkv), full chunk=2048, MTP |
| `flash-q8-3gpu` | Qwen3.8-Flash-Next-Q8_0-3xV100 | 3xV100: ~75% Q8_0 resident, 3-PCIe prefill, bnkv6 |
| `qwen4-3gpu` | Qwen4-35B-A3B-UD-Q8_K_XL-3xV100-1Mx2 | 3xV100: 2 slots x 1M (bnkv), 100% resident, MTP |
| `qwen4-3gpu-fp16` | Qwen4-35B-A3B-UD-Q8_K_XL-3xV100-FP16-512Kx2 | 3xV100: 2 slots x 512K (FP16 KV, non-bnkv), 100% resident, MTP |
| `qwen4-3gpu-q8kv` | Qwen4-35B-A3B-UD-Q8_K_XL-3xV100-Q8KV-1Mx2 | 3xV100: 2 slots x 1M (Q8 KV, non-bnkv), 100% resident, MTP |

Every Qwen4 layout holds at most 786,432 tokens in all (its KV pool on two 32 GB cards); the default, `qwen4`, is
one slot of 786,432.

`./run.sh` with no argument lists the models; picking one with several configs shows them (slots x context, or a
config's `"variant"` text). To change one, put the
keys you change in `configs/local/<config name>.json` (merged over it), or copy it there under a new name to start
your own: `configs/local/` is yours, and git never touches it.
