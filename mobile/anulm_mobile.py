"""AnuLM for phones: the same network as anulm.model.AnuLM, rewritten for export.

Why a second copy of the forward pass? anulm.model is written for training and
GPU serving, and three of its habits do not survive torch.export -> ExecuTorch:

  * its KV cache grows with torch.cat, so tensor shapes change every token;
    here the cache is a fixed (layers, kv heads, max_len, head_dim) buffer that
    each call writes into at `input_pos`;
  * its MoE runs 24 small expert GEMMs (or a bf16 grouped_mm, CUDA-only);
    here the experts are fused into three big Linear layers and the router's
    choice becomes a per-expert weight. Mathematically this is the "dense"
    route of anulm.model.MoE: same top-4, same weights, same output;
  * the multimodal rows of the embedding and head (ids >= 32768, speech and
    image codes) are never produced by a text chat, so they are dropped.

The router stays fp32 in every build (export_pte.py never quantizes it):
anulm.model's comments record that 16-bit routing flips about 3% of the
expert choices and breaks the model.

check_parity.py proves this module equals anulm.model.AnuLM on real text.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return x32.to(x.dtype) * self.weight


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Attention(nn.Module):
    """GQA with QK-norm, NeoX RoPE, an optional sliding window, and a static cache."""

    def __init__(self, cfg, max_len: int, window, fast: bool = False):
        super().__init__()
        self.fast = fast
        self.H, self.Hkv, self.Dh = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        self.window = window
        self.query_key_value = nn.Linear(cfg.hidden_size, (self.H + 2 * self.Hkv) * self.Dh, bias=False)
        self.dense = nn.Linear(self.H * self.Dh, cfg.hidden_size, bias=False)
        self.use_qk_norm = cfg.use_qk_norm
        if self.use_qk_norm:
            self.query_layernorm = RMSNorm(self.Dh, cfg.rms_norm_eps)
            self.key_layernorm = RMSNorm(self.Dh, cfg.rms_norm_eps)
        self.scale = self.Dh ** -0.5
        # fast: ExecuTorch's (B, T, Hkv, D) layout for llama::update_cache / custom_sdpa
        shape = (1, max_len, self.Hkv, self.Dh) if fast else (1, self.Hkv, max_len, self.Dh)
        self.register_buffer("k_cache", torch.zeros(shape), persistent=False)
        self.register_buffer("v_cache", torch.zeros(shape), persistent=False)

    def forward(self, x, cos, sin, pos, mask_full, mask_win, start=None):
        if self.fast:
            return self._forward_fast(x, cos, sin, start, mask_win)
        B, S, _ = x.shape
        qkv = self.query_key_value(x).view(B, S, self.H + 2 * self.Hkv, self.Dh)
        q, k, v = qkv.split([self.H, self.Hkv, self.Hkv], dim=-2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.use_qk_norm:
            q = self.query_layernorm(q)
            k = self.key_layernorm(k)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin

        # Write this call's keys/values at their absolute positions.
        self.k_cache.index_copy_(2, pos, k)
        self.v_cache.index_copy_(2, pos, v)

        # (1, Hkv, rep, S, Dh) against (1, Hkv, 1, T, Dh): no repeat of the cache.
        rep = self.H // self.Hkv
        qg = q.view(B, self.Hkv, rep, S, self.Dh)
        kc = self.k_cache.unsqueeze(2)
        vc = self.v_cache.unsqueeze(2)
        att = torch.matmul(qg, kc.transpose(-1, -2)) * self.scale     # (1, Hkv, rep, S, T)
        att = att + (mask_win if self.window is not None else mask_full)
        att = torch.softmax(att.float(), dim=-1).to(q.dtype)
        y = torch.matmul(att, vc)                                     # (1, Hkv, rep, S, Dh)
        y = y.reshape(B, self.H, S, self.Dh).transpose(1, 2).reshape(B, S, self.H * self.Dh)
        return self.dense(y)

    def _forward_fast(self, x, cos, sin, start, mask_win):
        """Same maths through the phone runtime's optimised kernels. The causal
        (full-attention) layers read only positions < start+S; the sliding-window
        layers pass their (S, T) window mask, which the kernel applies over the cache."""
        B, S, _ = x.shape
        qkv = self.query_key_value(x).view(B, S, self.H + 2 * self.Hkv, self.Dh)
        q, k, v = qkv.split([self.H, self.Hkv, self.Hkv], dim=-2)      # (B, S, h, D)
        if self.use_qk_norm:
            q = self.query_layernorm(q)
            k = self.key_layernorm(k)
        c, s_ = cos.view(1, S, 1, -1), sin.view(1, S, 1, -1)
        q = q * c + rotate_half(q) * s_
        k = k * c + rotate_half(k) * s_
        torch.ops.llama.update_cache(k, self.k_cache, start)
        torch.ops.llama.update_cache(v, self.v_cache, start)
        if self.window is not None:
            y = torch.ops.llama.custom_sdpa(q, self.k_cache, self.v_cache, 0, mask_win, 0.0, False, self.scale)
        else:
            y = torch.ops.llama.custom_sdpa(q, self.k_cache, self.v_cache, start, None, 0.0, True, self.scale)
        return self.dense(y.reshape(B, S, self.H * self.Dh))


class SwiGLU(nn.Module):
    def __init__(self, d: int, i: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, i, bias=False)
        self.up_proj = nn.Linear(d, i, bias=False)
        self.down_proj = nn.Linear(i, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Router(nn.Module):
    """Sigmoid scores, bias-steered top-k, weights from the unbiased scores."""

    def __init__(self, cfg):
        super().__init__()
        self.E, self.k = cfg.num_experts, cfg.num_experts_per_tok
        self.scale = cfg.routed_scaling_factor
        self.gate = nn.Linear(cfg.hidden_size, self.E, bias=False)
        self.register_buffer("expert_bias", torch.zeros(self.E))

    def forward(self, x):                                   # (N, D) -> (N, E) combine weights
        scores = torch.sigmoid(self.gate(x.float()))
        idx = torch.topk(scores + self.expert_bias, self.k, dim=-1).indices      # (N, k)
        w = torch.gather(scores, 1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * self.scale
        onehot = (idx.unsqueeze(-1) == torch.arange(self.E).view(1, 1, -1)).to(w.dtype)
        return (onehot * w.unsqueeze(-1)).sum(1)                                  # (N, E)


class FusedMoE(nn.Module):
    """All experts as three Linear layers. down(concat_e(w_e * h_e)) is exactly
    sum_e w_e * down_e(h_e), so the unselected experts (weight 0) add nothing."""

    def __init__(self, cfg):
        super().__init__()
        self.E, self.I = cfg.num_experts, cfg.moe_intermediate_size
        self.router = Router(cfg)
        self.gate_all = nn.Linear(cfg.hidden_size, self.E * self.I, bias=False)
        self.up_all = nn.Linear(cfg.hidden_size, self.E * self.I, bias=False)
        self.down_all = nn.Linear(self.E * self.I, cfg.hidden_size, bias=False)

    def forward(self, x):
        B, S, D = x.shape
        xf = x.reshape(B * S, D)
        w = self.router(xf).to(x.dtype)                                    # (N, E)
        h = F.silu(self.gate_all(xf)) * self.up_all(xf)                    # (N, E*I)
        h = (h.view(-1, self.E, self.I) * w.unsqueeze(-1)).reshape(-1, self.E * self.I)
        return self.down_all(h).view(B, S, D)


class Block(nn.Module):
    def __init__(self, cfg, i: int, max_len: int, fast: bool = False):
        super().__init__()
        window = cfg.sliding_window if i < cfg.max_window_layers else None
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = Attention(cfg, max_len, window, fast)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = FusedMoE(cfg) if i >= cfg.first_k_dense_replace else SwiGLU(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x, cos, sin, pos, mask_full, mask_win, start=None):
        x = x + self.attn(self.input_layernorm(x), cos, sin, pos, mask_full, mask_win, start)
        return x + self.mlp(self.post_attention_layernorm(x))


class MobileAnuLM(nn.Module):
    """forward(tokens (1, S) int64, input_pos (1,) int64) -> logits (1, vocab)
    for the LAST of the S tokens. input_pos is where tokens[0] sits; the
    caller feeds the prompt (in one or several chunks) then one token at a time.

    With embeds_in=True the first input is embeddings (1, S, hidden) instead: the
    caller looks up token rows itself (the app keeps the int8 table), and audio or
    image positions arrive the same way, so text, speech and images share one
    decoder and one KV cache."""

    def __init__(self, cfg, vocab: int, max_len: int, fast: bool = False, embeds_in: bool = False):
        super().__init__()
        self.cfg, self.vocab, self.max_len, self.fast = cfg, vocab, max_len, fast
        self.embeds_in = embeds_in
        if fast:
            import et_llama_ops
            et_llama_ops.register()
        self.window = cfg.sliding_window
        self.embed_tokens = nn.Embedding(vocab, cfg.hidden_size)
        self.layers = nn.ModuleList([Block(cfg, i, max_len, fast) for i in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, vocab, bias=False)
        dim = cfg.head_dim
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        f = torch.outer(torch.arange(max_len, dtype=torch.float32), inv)
        emb = torch.cat((f, f), dim=-1)
        self.register_buffer("cos_t", emb.cos(), persistent=False)
        self.register_buffer("sin_t", emb.sin(), persistent=False)

    def forward(self, tokens, input_pos):
        S = tokens.shape[1]
        pos = input_pos + torch.arange(S, dtype=torch.long)                    # (S,)
        x = tokens if self.embeds_in else self.embed_tokens(tokens)
        cos = self.cos_t.index_select(0, pos).view(1, 1, S, -1)
        sin = self.sin_t.index_select(0, pos).view(1, 1, S, -1)
        kpos = torch.arange(self.max_len, dtype=torch.long).view(1, -1)        # (1, T)
        qpos = pos.view(-1, 1)                                                  # (S, 1)
        causal = kpos <= qpos
        neg = torch.full((), float("-inf"))
        zero = torch.zeros(())
        mask_full = torch.where(causal, zero, neg)
        mask_win = torch.where(causal & (kpos > qpos - self.window), zero, neg) if self.window else mask_full
        start = None
        if self.fast:
            start = input_pos[0].item()
            torch._check_is_size(start)
            torch._check(start + S <= self.max_len)
        for layer in self.layers:
            x = layer(x, cos, sin, pos, mask_full, mask_win, start)
        x = self.norm(x[:, -1, :])
        return self.lm_head(x)

    @torch.no_grad()
    def reset(self):
        for l in self.layers:
            if hasattr(l.attn, "k_cache"):
                l.attn.k_cache.zero_()
                l.attn.v_cache.zero_()

    @classmethod
    def from_anulm_state(cls, cfg, sd: dict, vocab: int, max_len: int = 1024, fast: bool = False,
                         embeds_in: bool = False) -> "MobileAnuLM":
        """Build from an anulm.model.AnuLM state dict (training .pt or export_hf folder)."""
        assert cfg.attn == "gqa" and not cfg.yarn and cfg.num_shared_experts == 0 and cfg.n_group == 1
        assert not cfg.merge_tree and not cfg.tie_word_embeddings
        m = cls(cfg, vocab, max_len, fast, embeds_in)
        new = {}
        for k, v in sd.items():
            v = v.float()
            if k == "embed_tokens.weight" or k == "lm_head.weight":
                new[k] = v[:vocab]
            elif ".mlp.experts." in k or ".mlp.router." in k or ".mlp.shared" in k:
                continue                                              # handled below
            elif k.endswith(("load_counts", "inv_freq", "cos_cached", "sin_cached")):
                continue
            else:
                new[k] = v
        for i in range(cfg.first_k_dense_replace, cfg.n_layer):
            p = f"layers.{i}.mlp."
            E = cfg.num_experts
            g = [sd[f"{p}experts.{e}.gate_proj.weight"].float() for e in range(E)]
            u = [sd[f"{p}experts.{e}.up_proj.weight"].float() for e in range(E)]
            d = [sd[f"{p}experts.{e}.down_proj.weight"].float() for e in range(E)]
            new[f"{p}gate_all.weight"] = torch.cat(g, 0)              # (E*I, D)
            new[f"{p}up_all.weight"] = torch.cat(u, 0)
            new[f"{p}down_all.weight"] = torch.cat(d, 1)              # (D, E*I)
            new[f"{p}router.gate.weight"] = sd[f"{p}router.weight"].float()
            new[f"{p}router.expert_bias"] = sd[f"{p}router.expert_bias"].float()
        missing, unexpected = m.load_state_dict(new, strict=False)
        missing = [k for k in missing if not k.endswith(("k_cache", "v_cache", "cos_t", "sin_t"))]
        if missing or unexpected:
            raise ValueError(f"state dict mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
        return m.eval()
