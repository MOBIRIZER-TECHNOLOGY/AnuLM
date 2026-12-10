"""ExecuTorch's `llama::update_cache` and `llama::custom_sdpa`, usable from Python.

The phone runtime (executorch-android's libexecutorch.so) has optimised kernels
for both. Exporting a graph that calls them only needs their schemas and a
shape function on the PC. ExecuTorch normally gets those by loading
custom_ops_aot_lib.dll, which Windows Smart App Control blocks on this machine,
so this file defines them itself:

  * the schema strings are copied verbatim from that DLL (the runtime matches
    ops by name and signature, so they must be identical);
  * the CPU implementations are plain-PyTorch references of the documented
    semantics, used only to check parity on the PC; the phone never runs them.

If the real library can be loaded, it is used instead.
"""

from __future__ import annotations

import torch

_SCHEMAS = [
    "update_cache(Tensor value, Tensor(a!) cache, SymInt start_pos) -> Tensor",
    "update_cache.out(Tensor value, Tensor(a!) cache, SymInt start_pos, *, Tensor(b!) out) -> Tensor(b!)",
    "custom_sdpa(Tensor query, Tensor key, Tensor value, SymInt start_pos, Tensor? attn_mask=None, "
    "float drpout_p=0.0, bool is_causal=False, float? scale=None) -> Tensor",
    "custom_sdpa.out(Tensor query, Tensor key, Tensor value, SymInt start_pos, Tensor? attn_mask=None, "
    "float drpout_p=0.0, bool is_causal=False, float? scale=None, *, Tensor(a!) out) -> Tensor(a!)",
]


def _update_cache_ref(value, cache, start_pos):
    """cache[:, start_pos:start_pos+S] = value. value/cache are (B, S|T, H, D)."""
    cache[:, start_pos: start_pos + value.shape[1]] = value
    return torch.empty((1,), dtype=value.dtype)


def _custom_sdpa_ref(q, k_cache, v_cache, start_pos, attn_mask=None, drpout_p=0.0,
                     is_causal=False, scale=None):
    """q (B, S, H, D); caches (B, T, Hkv, D). With attn_mask (S, T, additive) the whole
    cache is attended under the mask; otherwise causal over positions < start_pos+S."""
    B, S, H, D = q.shape
    Hkv = k_cache.shape[2]
    if attn_mask is None:
        T = start_pos + S
        k, v = k_cache[:, :T], v_cache[:, :T]
        qpos = start_pos + torch.arange(S).view(S, 1)
        mask = torch.where(torch.arange(T).view(1, T) <= qpos, 0.0, float("-inf"))
    else:
        k, v, mask = k_cache, v_cache, attn_mask
    k = k.repeat_interleave(H // Hkv, dim=2).transpose(1, 2)          # (B, H, T, D)
    v = v.repeat_interleave(H // Hkv, dim=2).transpose(1, 2)
    s = (q.transpose(1, 2) @ k.transpose(-1, -2)) * (scale if scale is not None else D ** -0.5)
    p = torch.softmax(s.float() + mask, dim=-1).to(q.dtype)
    return (p @ v).transpose(1, 2).contiguous()                       # (B, S, H, D)


def register() -> str:
    if hasattr(torch.ops, "llama") and hasattr(torch.ops.llama, "custom_sdpa"):
        return "already registered"
    try:
        from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401
        return "executorch library"
    except Exception:
        pass
    # FRAGMENT: executorch's op_fallback.py already owns a "llama" DEF block.
    lib = torch.library.Library("llama", "FRAGMENT")
    for s in _SCHEMAS:
        lib.define(s)

    @torch.library.impl(lib, "update_cache", "CompositeExplicitAutograd")
    def _uc(value, cache, start_pos):
        return _update_cache_ref(value, cache, start_pos)

    @torch.library.impl(lib, "update_cache", "Meta")
    def _uc_meta(value, cache, start_pos):
        return torch.empty((1,), dtype=value.dtype, device="meta")

    @torch.library.impl(lib, "update_cache.out", "CompositeExplicitAutograd")
    def _uc_out(value, cache, start_pos, *, out):
        _update_cache_ref(value, cache, start_pos)
        return out

    @torch.library.impl(lib, "custom_sdpa", "CompositeExplicitAutograd")
    def _sdpa(q, k, v, start_pos, attn_mask=None, drpout_p=0.0, is_causal=False, scale=None):
        return _custom_sdpa_ref(q, k, v, start_pos, attn_mask, drpout_p, is_causal, scale)

    @torch.library.impl(lib, "custom_sdpa", "Meta")
    def _sdpa_meta(q, k, v, start_pos, attn_mask=None, drpout_p=0.0, is_causal=False, scale=None):
        return torch.empty(q.shape, dtype=q.dtype, device="meta")

    @torch.library.impl(lib, "custom_sdpa.out", "CompositeExplicitAutograd")
    def _sdpa_out(q, k, v, start_pos, attn_mask=None, drpout_p=0.0, is_causal=False, scale=None, *, out):
        out.copy_(_custom_sdpa_ref(q, k, v, start_pos, attn_mask, drpout_p, is_causal, scale))
        return out

    register._lib = lib            # keep the Library alive
    return "python reference"
