"""Ergo serving decoder: the `DecoderForCausalLM` interface for Amazon Ergo.

Duck-types the engine's model contract (trnrt/models/decoder.py + trnrt/engine/model_runner.py).
Ergo is structurally simpler than GLM-5.3-Flash: no hyper-connections, no MLA/DSA/linear-attn,
no recurrent state, no MTP. The cache contract is a plain paged GQA KV cache — at TP=64 each
rank holds 1 Q head and 1 replicated KV head (rank//8) of dim 128, so `kv_shapes()` is
((1, 128), (1, 128)) per layer.

This first cut is a torch-native CPU reference: it implements the cache contract and
`forward_logits` by reusing the validated `ErgoForCausalLM` (ergo_causal.py). The decode/prefill
layer loop is the next fill-in, ported to the NKI kernels (ergo_gqa.py, ergo_moe_mxfp4.py).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .ergo import ErgoConfig, ErgoBlock, ErgoRMSNorm

# 64 Q heads over TP=64 -> 1 Q head per rank; 8 KV heads replicated across 8 ranks each -> 1 per rank.
_NKV_PER_RANK = 1
_HEAD_DIM = 128


class ErgoDecoder(nn.Module):
    def __init__(self, cfg: ErgoConfig, dtype: torch.dtype, max_positions: int,
                 tp_rank: int = 0, tp_size: int = 64, tp_group=None):
        super().__init__()
        self.cfg = cfg
        self.dtype = dtype
        self.max_positions = max_positions
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.page_size = 1
        # Vocabulary shard (vocab-parallel LM head, like GLM's): one rank's rows.
        v = cfg.vocab_size
        rows = -(-v // tp_size)
        self.vocab_start = tp_rank * rows
        self.vocab_rows = min(rows, v - self.vocab_start)

        self.embed = nn.Embedding(v, cfg.hidden_size, dtype=torch.float32)
        self.layers = nn.ModuleList([ErgoBlock(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = ErgoRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, v, bias=False, dtype=torch.bfloat16)

    # ---- cache contract -------------------------------------------------

    def kv_layers(self) -> list:
        """Every layer holds a KV cache (Ergo: all of them; no linear attention)."""
        return list(self.layers)

    def state_layers(self) -> list:
        return []  # no recurrent state

    def state_shapes(self) -> list:
        return []

    def kv_shapes(self) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        return [((_NKV_PER_RANK, _HEAD_DIM), (_NKV_PER_RANK, _HEAD_DIM)) for _ in self.layers]

    def token_state_shapes(self) -> list[dict[str, tuple[int, ...]]]:
        return [{} for _ in self.layers]

    def aux_kv_shapes(self) -> list:
        return []

    def bind_state(self, conv_states, rec_states) -> None:
        if conv_states or rec_states:
            raise ValueError("Ergo has no recurrent state")

    def bind_aux_kv(self, caches) -> None:
        if caches:
            raise ValueError(f"Ergo has no per-token caches beside K and V; got {len(caches)}")

    def bind_token_states(self, caches) -> None:
        pass  # empty dicts

    def bind_kv_cache(self, k_caches, v_caches, page_size: int, fp8_max=None,
                      max_rows: int = 1, max_keys=None) -> None:
        for layer, k, v in zip(self.layers, k_caches, v_caches):
            layer.k_cache = k
            layer.v_cache = v
        self.page_size = page_size
        self.fp8_max = fp8_max

    # ---- head / embed / final (torch-native reference) ------------------

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.embed.weight)  # F32

    def _final(self, h: torch.Tensor) -> torch.Tensor:
        return self.norm(h)  # F32 RMSNorm

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h.to(torch.bfloat16), self.lm_head.weight).float()

    def _sample(self, hn, temperature, top_p, top_k, min_p, noise, bitmask, penalties):
        from ..engine.sampler import sample

        return sample(self._head(hn), temperature, top_p, top_k, min_p, noise, bitmask, penalties)

    # ---- forward --------------------------------------------------------

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self._embed(input_ids)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        for layer in self.layers:
            x = layer(x, positions)
        return self._head(self._final(x))

    # The decode/prefill layer loop (attention + FFN + residual over the paged KV cache) is the
    # next fill-in; it reuses ErgoBlock.forward per layer and the NKI decode kernels for speed.
