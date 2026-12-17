"""A plain CPU reference of Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) straight from its consolidated
safetensors, in fp32 torch: the engine's check (docs/NEMOCHONK.md). Written from the Mistral vLLM fork's
`vllm/models/mistral/mistral_large5/nvidia` (model.py, wide_residual.py, moe.py, gdp.py, sparse_mqa.py, indexer.py).

    ~/.cache/bnk/convert-venv/bin/python -I tools/chonk_ref.py --src ~/.cache/bnk/nemochonk/src \
        --ids 1,3,... [--out ref.npz] [--layers N] [--top 10]

--ids: the prompt's token ids (comma-separated) or --text with --tokenizer (tekken.json, needs mistral_common).
The output (--out) holds the final logits of every position ([T][vocab], fp32) and the residual streams after
every block ([blocks][T][3][dim]), for tests/test_chonk's comparison.

The model, per block (a mixer M = Gated DeltaProduct or * = sparse MQA, then optionally - = dense FFN or E = MoE):
  three residual streams S_0..2 (all = the embedding at the start);
  read(logits, w) = rms_norm(sum_s sigmoid(logit_s) S_s) * w;
  write(u): S_s = S_s (1 - 0.1 sigmoid(-retention_s)) + 2 sigmoid(write_s) u;
  h = read(attention reader); for E blocks also sc = read(shortcut reader) (the routed experts' input, taken
  before the mixer); S = write(mixer(h)); g = read(ffn reader); S = write(ffn(g, sc)).
The head reads the streams with wide_residual_readout and the final norm.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class Weights:
    def __init__(self, src: str):
        idx = json.load(open(os.path.join(src, "consolidated.safetensors.index.json")))
        self.where = idx["weight_map"]
        self.src = src
        self.files: dict[str, object] = {}

    def has(self, name: str) -> bool:
        return name in self.where

    def raw(self, name: str) -> torch.Tensor:
        f = self.where[name]
        if f not in self.files:
            self.files[f] = safe_open(os.path.join(self.src, f), framework="pt")
        return self.files[f].get_tensor(name)

    def f32(self, name: str) -> torch.Tensor:
        return self.raw(name).float()

    def mxfp4(self, name: str) -> torch.Tensor:
        """An expert matrix: packed e2m1 [rows][cols/2] (even element in the low nibble), E8M0 scales per 32."""
        w = self.raw(name + ".weight")
        s = self.raw(name + ".weight_scale")
        lo = E2M1[(w & 0xF).long()]
        hi = E2M1[(w >> 4).long()]
        vals = torch.stack((lo, hi), dim=-1).reshape(w.shape[0], -1)
        scale = torch.pow(2.0, s.float() - 127.0)
        return (vals.view(w.shape[0], -1, 32) * scale.unsqueeze(-1)).reshape(w.shape[0], -1)


def rms(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


def layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def relu2c(x: torch.Tensor, c: float) -> torch.Tensor:
    return torch.relu(c * torch.tanh(x / c)).square()


class Ref:
    def __init__(self, src: str):
        self.W = Weights(src)
        self.p = json.load(open(os.path.join(src, "params.json")))
        p = self.p
        self.dim = p["dim"]
        self.eps = p["norm_eps"]
        self.pattern = p["hybrid_layer_pattern"]
        self.clamp = p["squared_relu_tanh_clamp_scale"]
        moe = p["moe"]
        self.topk, self.routed_scale = moe["num_experts_per_tok"], moe["routed_scale"]
        gdp = p["gdp"]
        self.gh, self.gk, self.gv, self.nh = gdp["n_qk_heads"], gdp["qk_head_dim"], gdp["v_head_dim"], gdp["num_householder"]
        self.max_forget = p["residual"]["wide_residual"]["retention"]["max_forget"]
        self.n_heads, self.head_dim = p["n_heads"], p["head_dim"]
        dsa = p["dsa"]
        self.idx_topk, self.idx_heads, self.idx_dim, self.idx_eps = dsa["topk"], dsa["n_heads"], dsa["head_dim"], dsa["norm_eps"]
        # blocks: (mixer sublayer, ffn sublayer or None, mixer kind, ffn kind)
        self.blocks = []
        for i, c in enumerate(self.pattern):
            if c in "M*":
                self.blocks.append([i, None, c, None])
            else:
                self.blocks[-1][1] = i
                self.blocks[-1][3] = c

    # ---- wide residual
    def read(self, S: torch.Tensor, logit: str, norm: str) -> torch.Tensor:
        f = torch.sigmoid(self.W.f32(logit))
        mix = (S * f.view(-1, 1, 1)).sum(0)
        return rms(mix, self.W.f32(norm), self.eps)

    def write(self, S: torch.Tensor, u: torch.Tensor, pre: str) -> torch.Tensor:
        write = 2 * torch.sigmoid(self.W.f32(pre + ".writer.write_logit"))
        ret = 1 - self.max_forget * torch.sigmoid(-self.W.f32(pre + ".writer.discount.retention_logit"))
        return S * ret.view(-1, 1, 1) + u.unsqueeze(0) * write.view(-1, 1, 1)

    def lin(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W.f32(name).T

    # ---- mixers
    def gdp(self, m: int, h: torch.Tensor) -> torch.Tensor:
        pre = f"layers.{m}.attention."
        T = h.shape[0]
        H, K, V, NH = self.gh, self.gk, self.gv, self.nh
        q = self.lin(pre + "wq.weight", h)
        k = self.lin(pre + "wk.weight", h)
        v = self.lin(pre + "wv.weight", h)
        z = self.lin(pre + "wo_gate.weight", h)
        decay = self.lin(pre + "w_decay.weight", h)
        beta = torch.sigmoid(self.lin(pre + "w_beta.weight", h)).view(T, H, NH)
        qkv = torch.cat([q, k, v], -1)                                     # [T][C]
        w = torch.cat([self.W.f32(pre + n + "_conv1d.weight") for n in ("q", "k", "v")], 0)   # [C][4]
        xp = torch.cat([torch.zeros(3, qkv.shape[1]), qkv], 0)
        conv = sum(xp[i:i + T] * w[:, i] for i in range(4))
        conv = F.silu(conv)
        q, k, v = conv.split([H * K, H * NH * K, H * NH * V], -1)
        q = q.view(T, H, K)
        k = k.view(T, H, NH, K)
        v = v.view(T, H, NH, V)
        q = q / torch.sqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        g = -torch.exp(self.W.f32(pre + "decay.A_log")) * F.softplus(decay + self.W.f32(pre + "decay.dt_bias"))
        state = torch.zeros(H, K, V)
        out = torch.zeros(T, H, V)
        scale = K ** -0.5
        for t in range(T):
            state = state * torch.exp(g[t]).view(H, 1, 1)
            for j in range(NH):
                kj, vj, bj = k[t, :, j], v[t, :, j], beta[t, :, j]
                pred = torch.einsum("hk,hkv->hv", kj, state)
                state = state + torch.einsum("hk,hv->hkv", kj, (vj - pred) * bj.view(H, 1))
            out[t] = torch.einsum("hk,hkv->hv", q[t] * scale, state)
        # gated RMS norm per head: norm(x * silu(z)) * w (norm after the gate)
        z = z.view(T, H, V)
        y = rms(out * F.silu(z), None, self.eps).reshape(T, H * V) * self.W.f32(pre + "o_norm.weight")
        return self.lin(pre + "wo.weight", y)

    def mqa(self, m: int, h: torch.Tensor) -> torch.Tensor:
        pre = f"layers.{m}.attention."
        T = h.shape[0]
        q = self.lin(pre + "wq.weight", h).view(T, self.n_heads, self.head_dim)
        k = self.lin(pre + "wk.weight", h)
        v = self.lin(pre + "wv.weight", h)
        att = torch.einsum("thd,sd->hts", q, k) * self.head_dim ** -0.5
        mask = torch.ones(T, T, dtype=torch.bool).tril()
        if T > self.idx_topk:   # DSA: each query attends to its indexer's top tokens
            ip = pre + "indexer."
            qi = self.lin(ip + "wq_b.weight", layer_norm(h, self.W.f32(ip + "q_input_norm.weight"),
                                                       self.W.f32(ip + "q_input_norm.bias"), self.idx_eps))
            qi = qi.view(T, self.idx_heads, self.idx_dim)
            ki = layer_norm(self.lin(ip + "wk.weight", h), self.W.f32(ip + "k_norm.weight"),
                            self.W.f32(ip + "k_norm.bias"), self.idx_eps)
            wts = self.lin(ip + "weights_proj.weight", h) * (self.idx_dim ** -0.5 * self.idx_heads ** -0.5)
            score = torch.einsum("th,ths->ts", wts, torch.relu(torch.einsum("thd,sd->ths", qi, ki)))
            score = score.masked_fill(~mask, float("-inf"))
            top = score.topk(self.idx_topk, dim=-1).indices
            sel = torch.zeros(T, T, dtype=torch.bool)
            sel.scatter_(1, top, True)
            mask = mask & sel
        att = att.masked_fill(~mask.unsqueeze(0), float("-inf")).softmax(-1)
        o = torch.einsum("hts,sd->thd", att, v).reshape(T, -1)
        return self.lin(pre + "wo.weight", o)

    # ---- FFNs
    def dense(self, f: int, g: torch.Tensor) -> torch.Tensor:
        pre = f"layers.{f}.ffn.ffn."
        return self.lin(pre + "w2.weight", relu2c(self.lin(pre + "w1.weight", g), self.clamp))

    def moe(self, f: int, g: torch.Tensor, sc: torch.Tensor, stats: list | None = None) -> torch.Tensor:
        pre = f"layers.{f}."
        shared = self.lin(pre + "shared_experts.w2.weight", relu2c(self.lin(pre + "shared_experts.w1.weight", g), self.clamp))
        logits = self.lin(pre + "gate.weight", sc)
        scores = torch.sigmoid(logits)
        keys = scores + self.W.f32(pre + "router_biases")
        ids = keys.topk(self.topk, dim=-1).indices
        w = scores.gather(1, ids)
        w = w / w.sum(-1, keepdim=True) * self.routed_scale
        lat = self.lin(pre + "routed_expert_down_proj.weight", sc)       # [T][768]
        y = torch.zeros_like(lat)
        for e in ids.unique().tolist():
            rows, cols = (ids == e).nonzero(as_tuple=True)
            w1 = self.W.mxfp4(f"{pre}experts.{e}.w1")
            w2 = self.W.mxfp4(f"{pre}experts.{e}.w2")
            out = relu2c(lat[rows] @ w1.T, self.clamp) @ w2.T
            y.index_add_(0, rows, out * w[rows, cols].unsqueeze(-1))
        if stats is not None:
            stats.append(ids)
        routed = self.lin(pre + "routed_expert_up_proj.weight", rms(y, self.W.f32(pre + "routed_expert_norm.weight"), self.eps))
        return routed + shared

    def forward(self, ids: list[int], n_blocks: int | None = None, dump: list | None = None) -> torch.Tensor:
        x = self.W.f32("tok_embeddings.weight")[torch.tensor(ids)]
        S = x.unsqueeze(0).repeat(3, 1, 1)
        for bi, (m, f0, mk, fk) in enumerate(self.blocks[:n_blocks]):
            # a block's FFN tensors: a dense FFN's under its own sublayer index, a MoE's under the mixer's
            f = f0 if f0 is not None and self.W.has(f"layers.{f0}.ffn_norm.weight") else m
            h = self.read(S, f"layers.{m}.attention_connection.reader.read_logit", f"layers.{m}.attention_norm.weight")
            sc = None
            if fk == "E":
                sc = self.read(S, f"layers.{f}.shortcut_moe_reader.read_logit", f"layers.{f}.shortcut_moe_pre_norm.weight")
            u = self.gdp(m, h) if mk == "M" else self.mqa(m, h)
            S = self.write(S, u, f"layers.{m}.attention_connection")
            if fk is not None:
                g = self.read(S, f"layers.{f}.ffn_connection.reader.read_logit", f"layers.{f}.ffn_norm.weight")
                u = self.dense(f, g) if fk == "-" else self.moe(f, g, sc)
                S = self.write(S, u, f"layers.{f}.ffn_connection")
            if dump is not None:
                dump.append(S.permute(1, 0, 2).clone())
            print(f"block {bi:2d} ({mk}{fk or ''}) |S| {S.abs().mean():.4f}", file=sys.stderr, flush=True)
        h = self.read(S, "wide_residual_readout.read_logit", "norm.weight")
        return h @ self.W.f32("output.weight").T


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/.cache/bnk/nemochonk/src"))
    ap.add_argument("--ids", default="")
    ap.add_argument("--ids-file", default="", help="token ids, comma- or whitespace-separated")
    ap.add_argument("--text", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--blocks", type=int, default=None, help="only the first N blocks (no head)")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--gen", type=int, default=0, help="greedy tokens to generate after the prompt (re-runs the prefix)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    ref = Ref(a.src)
    if a.ids_file:
        ids = [int(x) for x in open(a.ids_file).read().replace(",", " ").split()]
    elif a.ids:
        ids = [int(x) for x in a.ids.split(",")]
    else:
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer
        tk = Tekkenizer.from_file(os.path.join(a.src, "tekken.json"))
        ids = [1] + tk.encode(a.text, bos=False, eos=False)
    if a.gen:
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer
        dec = Tekkenizer.from_file(os.path.join(a.src, "tekken.json"))
        out = []
        for _ in range(a.gen):
            nxt = int(ref.forward(ids + out)[-1].argmax())
            out.append(nxt)
            print(f"gen {nxt:7d} {dec.id_to_piece(nxt)!r}", flush=True)
        print("generated:", repr("".join(dec.id_to_piece(i) for i in out)))
        return 0
    dump: list = []
    logits = ref.forward(ids, a.blocks, dump)
    if a.blocks is None:
        top = logits.topk(a.top, dim=-1)
        dec = None
        try:
            from mistral_common.tokens.tokenizers.tekken import Tekkenizer
            dec = Tekkenizer.from_file(os.path.join(a.src, "tekken.json"))
        except Exception:
            pass
        for t in range(len(ids)) if len(ids) <= 64 else range(len(ids) - 3, len(ids)):
            cand = ", ".join(f"{i}:{v:.2f}" + (f" {dec.id_to_piece(i)!r}" if dec else "")
                             for i, v in zip(top.indices[t].tolist(), top.values[t].tolist()))
            print(f"{t:4d} {ids[t]:7d} -> {cand}")
        lp = logits.log_softmax(-1)
        nll = -lp[torch.arange(len(ids) - 1), torch.tensor(ids[1:])]
        print(f"mean next-token NLL {nll.mean():.4f} over {len(ids) - 1} tokens")
    if a.out:   # compact: each position's top 64 logits, the log-sum-exp; the streams of short prompts
        res = {"ids": np.array(ids, dtype=np.int32)}
        if len(ids) <= 64 or a.blocks is not None:
            res["streams"] = torch.stack(dump).numpy()
        if a.blocks is None:
            top = logits.topk(64, dim=-1)
            res["top_ids"] = top.indices.numpy().astype(np.int32)
            res["top_logits"] = top.values.numpy()
            res["lse"] = torch.logsumexp(logits, -1).numpy()
            res["nll"] = (-logits.log_softmax(-1)[torch.arange(len(ids) - 1), torch.tensor(ids[1:])]).numpy()
        np.savez(a.out, **res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
