"""A plain fp32 CPU reference of Mistral 5 Nano's vision encoder (mmproj from tools/convert_nemochonk.py), written
from the Mistral vLLM fork's pixtral.py (VisionTransformer, PatchMerger, VisionLanguageAdapter) for
tests/test_chonk_vision.

    ~/.cache/bnk/convert-venv/bin/python -I tools/chonk_vision_ref.py MMPROJ IMAGE.rgb H W OUT.bin

IMAGE.rgb: H x W x 3 bytes (sides multiples of 28, as the server writes them). OUT: the merged cells' embeddings,
float32 [H/28 * W/28][3072], row-major over the merged grid.
"""
from __future__ import annotations

import sys

import gguf
import numpy as np
import torch
import torch.nn.functional as F

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def main() -> int:
    mmproj, path, H, W, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    torch.set_grad_enabled(False)
    torch.set_num_threads(32)
    r = gguf.GGUFReader(mmproj)
    T = {t.name: torch.from_numpy(np.array(t.data).astype(np.float32)).reshape(list(reversed([int(x) for x in t.shape])))
         for t in r.tensors}
    md = {f.name: f for f in r.fields.values()}
    val = lambda k: int(md[k].parts[md[k].data[0]][0])
    E, Fd, L, NH, P, MS = (val("clip.vision." + k) for k in ("hidden_size", "intermediate_size", "num_hidden_layers",
                                                               "num_attention_heads", "patch_size", "spatial_merge_size"))
    D = E // NH
    rms = lambda x, w: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w
    img = torch.from_numpy(np.fromfile(path, dtype=np.uint8).reshape(H, W, 3).astype(np.float32) / 255.0)
    img = ((img - torch.tensor(MEAN)) / torch.tensor(STD)).permute(2, 0, 1)            # C, H, W
    V = "v.vision_encoder."
    x = F.conv2d(img[None], T[V + "patch_conv.weight"], stride=P)[0]                   # E, gh, gw
    gh, gw = x.shape[1], x.shape[2]
    x = x.flatten(1).t()                                                                 # N, E (row-major)
    x = rms(x, T[V + "ln_pre.weight"])
    # precompute_freqs_cis_2d (rows on freqs[::2], columns on freqs[1::2]), indexed by each patch's (row, col)
    freqs = 1.0 / (10000.0 ** (torch.arange(0, D, 2).float() / D))
    rr = torch.arange(gh).repeat_interleave(gw)
    cc = torch.arange(gw).repeat(gh)
    ang = torch.cat([torch.outer(rr.float(), freqs[::2]), torch.outer(cc.float(), freqs[1::2])], dim=-1)   # N, D/2
    fc = torch.polar(torch.ones_like(ang), ang)[:, None, :]
    rope = lambda t: torch.view_as_real(torch.view_as_complex(t.reshape(*t.shape[:-1], -1, 2)) * fc).flatten(-2)
    N = x.shape[0]
    for i in range(L):
        b = f"{V}transformer.layers.{i}."
        h = rms(x, T[b + "attention_norm.weight"])
        q = (h @ T[b + "attention.wq.weight"].t()).view(N, NH, D)
        k = (h @ T[b + "attention.wk.weight"].t()).view(N, NH, D)
        v = (h @ T[b + "attention.wv.weight"].t()).view(N, NH, D)
        q, k = rope(q), rope(k)
        att = torch.einsum("qhd,khd->hqk", q, k) / D ** 0.5
        o = torch.einsum("hqk,khd->qhd", att.softmax(-1), v).reshape(N, E)
        x = x + o @ T[b + "attention.wo.weight"].t()
        h = rms(x, T[b + "ffn_norm.weight"])
        x = x + (F.silu(h @ T[b + "feed_forward.w1.weight"].t()) * (h @ T[b + "feed_forward.w3.weight"].t())) @ T[b + "feed_forward.w2.weight"].t()
        print(f"layer {i}: |x| {x.abs().mean():.4f}", file=sys.stderr, flush=True)
    x = rms(x, T["v.pre_mm_projector_norm.weight"])
    grid = x.view(gh, gw, E).permute(2, 0, 1)[None]                                      # 1, E, gh, gw
    sub = F.unfold(grid, kernel_size=MS, stride=MS)[0].t()                               # M, E * MS * MS
    x = sub @ T["v.patch_merger.merging_layer.weight"].t()
    x = F.gelu(x @ T["v.vision_language_adapter.w_in.weight"].t(), approximate="tanh") @ T["v.vision_language_adapter.w_out.weight"].t()
    x.numpy().astype(np.float32).tofile(out)
    print(f"{out}: {x.shape[0]} cells x {x.shape[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
