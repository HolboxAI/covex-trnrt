"""Ergo serving decoder (per-rank, TP=64) — the class the engine runs.

Holds one rank's sharded layers (attention + MoE/dense) and the replicated embeddings, final
norm and LM head, plus the paged-KV cache contract the engine expects. forward_decode /
forward_prefill run the torch-native reference loops from ergo_rank_decode; the `reduce` callable
is the TP AllReduce (funcol.all_reduce) in the real engine, identity for a single-rank reference.

This is the bridge between the validated serving math (ergo_rank_decode) and the trnrt engine.
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F
from torch import nn

from .ergo import ErgoConfig, ErgoRotaryTable, apply_gptj_rope, route_ergo_topk
from .ergo_loader import load_rank
from .ergo_rank_decode import (decode_forward, prefill_forward, serving_decode_step, prefill_step,
                               gather_kv, rank_decode_attention, rank_decode_moe, rank_decode_moe_batch,
                               _residual_gate, _rope_table, HEAD_DIM)


class ErgoLayer:
    """One rank's per-layer shard + replicated norms, with the attributes the engine inspects
    (model_runner._piecewise reads `.moe_blob` and `.moe`)."""

    __slots__ = ("attn", "moe", "dense", "norms", "moe_blob", "moe_packed", "k_cache", "v_cache")

    def __init__(self, attn, moe, dense, norms):
        self.attn = attn
        self.moe = moe            # MoE shard dict (truthy) or None (dense layer)
        self.dense = dense        # dense shard dict (truthy) or None (MoE layer)
        self.norms = norms
        self.moe_blob = False     # no packed expert blob; MXFP4 dequants in-graph
        self.moe_packed = None    # NKI kernel's packed buffers (up_u8/up_sc/dn_u8/dn_sc)
        self.k_cache = None
        self.v_cache = None


class ErgoServingDecoder(nn.Module):
    def __init__(self, path: str, cfg: ErgoConfig, rank: int = 0, tp_size: int = 64, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.cfg = cfg
        self.dtype = dtype
        self.rank = rank
        self.tp_size = tp_size
        self.page_size = 1
        wm = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]

        def get(name):
            import safetensors
            with safetensors.safe_open(os.path.join(path, wm[name]), framework="pt") as f:
                return f.get_tensor(name)

        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.float32)
        self.embed.weight.data.copy_(get("tok_embeddings.weight"))
        self.norm = nn.Parameter(get("norm.weight"), requires_grad=False)
        self.head = nn.Parameter(get("output.weight"), requires_grad=False)   # [V, H] BF16

        shards = load_rank(path, cfg, rank=rank)
        self.layers = []
        for i in range(cfg.num_hidden_layers):
            p = f"layers.{i}"
            ffn = shards[f"{p}.ffn"]
            self.layers.append(ErgoLayer(
                attn=shards[f"{p}.attention"],
                moe=ffn if cfg.is_moe_layer(i) else None,
                dense=None if cfg.is_moe_layer(i) else ffn,
                norms={
                    "attention_norm": get(f"{p}.attention_norm.weight"),
                    "post_attention_norm": get(f"{p}.post_attention_norm.weight"),
                    "post_attention_residual": get(f"{p}.post_attention_residual.scale"),
                    "ffn_norm": get(f"{p}.ffn_norm.weight"),
                    "post_ffn_norm": get(f"{p}.post_ffn_norm.weight"),
                    "post_ffn_residual": get(f"{p}.post_ffn_residual.scale"),
                },
            ))
        self.nkv = 1                       # 1 KV head per rank at TP=64
        self.window = cfg.local_attention_window   # sliding window for local layers
        self.use_nki = False               # device path: swap torch refs for the NKI kernels + all_reduce
        # Pack the MoE shards into the NKI kernel's tile format, once (shared across layers).
        from ..kernels.ergo_moe_mxfp4 import pack_rank_mxfp4_weights, prepare_nki_tables
        self.moe_tables = prepare_nki_tables()
        for layer in self.layers:
            if layer.moe is not None:
                layer.moe_packed = pack_rank_mxfp4_weights(layer.moe)

    # ---- cache contract (mirrors DecoderForCausalLM) ----
    def kv_layers(self):
        return list(self.layers)

    def state_layers(self):
        return []

    def state_shapes(self):
        return []

    def kv_shapes(self):
        return [((1, HEAD_DIM), (1, HEAD_DIM)) for _ in self.layers]

    def token_state_shapes(self):
        return [{} for _ in self.layers]

    def aux_kv_shapes(self):
        return []

    def bind_state(self, conv_states, rec_states):
        if conv_states or rec_states:
            raise ValueError("Ergo has no recurrent state")

    def bind_aux_kv(self, caches):
        if caches:
            raise ValueError("Ergo has no per-token caches beside K and V")

    def bind_token_states(self, caches):
        pass

    def bind_kv_cache(self, k_caches, v_caches, page_size, fp8_max=None, max_rows=1, max_keys=None):
        for layer, k, v in zip(self.layers, k_caches, v_caches):
            # the engine allocates [slots, nkv, d]; Ergo has 1 KV head per rank -> drop the nkv dim
            layer.k_cache = k[:, 0] if k.dim() == 3 else k
            layer.v_cache = v[:, 0] if v.dim() == 3 else v
        self.page_size = page_size

    # ---- engine interface (mirrors DecoderForCausalLM for model_runner._piecewise) ----
    def layer_kind(self, i):
        return ("moe",) if self.cfg.is_moe_layer(i) else ("dense",)

    def layer_tensors(self, i):
        return ()  # weights live on the layer; nothing extra passed to the group graph

    def prep_prefill(self, input_ids, positions, block_table, swa_table=None, swa_first=None, ngram_ids=None):
        """Embed the chunk; the torch-native prefill_step computes its own masks, so no bias tensors."""
        h = F.embedding(input_ids, self.embed.weight)                       # [S, H] F32
        attn = {None: (None,), self.window: (None,)}                        # window -> bias (unused here)
        return h, attn

    def group_fn(self, idxs):
        """A group of layers for the piecewise prefill: run prefill_step over the group."""
        def run_group(h, positions, slot_mapping, block_table, biases, table_w, bias_w, **kw):
            for i in idxs:
                layer = self.layers[i]
                h = prefill_step(layer.attn, layer.moe, layer.dense, layer.norms, h, positions,
                                 layer.k_cache, layer.v_cache, 0, i, self.cfg)
                h = h.to(self.dtype)
            return h
        return run_group

    def post_prefill(self, h, last_index, temperature, top_p, top_k, min_p, noise, board, write_slot,
                     bitmask=None, penalties=None, plp_targets=None):
        """Final norm + head + sample the token at last_index."""
        from ..engine.sampler import sample
        h = F.rms_norm(h.float(), (self.cfg.hidden_size,), self.norm.float(), self.cfg.rms_norm_eps)
        logits = F.linear(h.to(self.dtype), self.head)                      # [S, V]
        out = sample(logits[last_index].reshape(1, -1).float(), temperature, top_p, top_k, min_p, noise,
                     bitmask, penalties)
        board.index_put_((write_slot,), out[:, 0])
        return out

    # ---- forward (torch-native reference loops) ----
    def forward_decode_contig(self, input_ids, positions, k_caches, v_caches, slots, kv_lens, reduce=lambda t: t):
        """Decode one token per sequence (B=1 reference, contiguous caches). Returns logits [V]."""
        x = F.embedding(input_ids, self.embed.weight)[0]                       # [H] F32
        for i, layer in enumerate(self.layers):
            out, k, v = serving_decode_step(
                layer.attn, layer.moe, layer.dense, layer.norms, x, positions,
                k_caches[i], v_caches[i], slots, kv_lens, i, self.cfg, reduce)
            x = out.to(self.dtype)
        h = F.rms_norm(x.float(), (self.cfg.hidden_size,), self.norm.float(), self.cfg.rms_norm_eps)
        return F.linear(h.to(self.dtype), self.head)

    def forward_prefill(self, input_ids, positions, k_caches, v_caches, slot_start, reduce=lambda t: t):
        """Prefill one chunk. Returns logits [S, V]."""
        x = F.embedding(input_ids, self.embed.weight)                       # [S, H] F32
        for i, layer in enumerate(self.layers):
            x = prefill_step(layer.attn, layer.moe, layer.dense, layer.norms, x, positions,
                             k_caches[i], v_caches[i], slot_start, i, self.cfg, reduce)
            x = x.to(self.dtype)
        h = F.rms_norm(x.float(), (self.cfg.hidden_size,), self.norm.float(), self.cfg.rms_norm_eps)
        return F.linear(h.to(self.dtype), self.head)

    def forward_decode_paged(self, input_ids, positions, block_table, context_lens, slot_mapping,
                             k_caches, v_caches, reduce=lambda t: t):
        """Decode one token per sequence (B batched) from the engine's paged cache.
        Returns logits [B, V]."""
        B = input_ids.shape[0]
        x = F.embedding(input_ids, self.embed.weight)                       # [B, H] F32
        prev_lens = (context_lens - 1).clamp(min=0)
        rotary = ErgoRotaryTable(HEAD_DIM, self.cfg.max_position_embeddings, self.cfg.rope_theta)
        for i, layer in enumerate(self.layers):
            if self.use_nki:
                import torch.distributed as dist
                x = self._nki_decode_layer(layer, x, positions, block_table, context_lens, slot_mapping,
                                           i, dist.group.WORLD)
                continue
            is_local = self.cfg.is_local_layer(i)
            attn_in = F.rms_norm(x.float(), (self.cfg.hidden_size,),
                                  layer.norms["attention_norm"].float(), self.cfg.rms_norm_eps).to(self.dtype)
            k_prev = gather_kv(k_caches[i], block_table, prev_lens, self.page_size)   # [B, S_prev, 128]
            v_prev = gather_kv(v_caches[i], block_table, prev_lens, self.page_size)
            qkv = F.linear(attn_in, layer.attn["wqkv"])                     # [B, 3*d]
            q, k, v = qkv.split((HEAD_DIM, HEAD_DIM, HEAD_DIM), dim=-1)
            q = F.rms_norm(q.float(), (HEAD_DIM,), layer.attn["q_norm"].float(), self.cfg.rms_norm_eps).to(self.dtype)
            k = F.rms_norm(k.float(), (HEAD_DIM,), layer.attn["k_norm"].float(), self.cfg.rms_norm_eps).to(self.dtype)
            if is_local:
                cos, sin = rotary.cos_sin(positions)
                q = apply_gptj_rope(q.view(B, 1, HEAD_DIM), cos, sin).view(B, HEAD_DIM)
                k = apply_gptj_rope(k.view(B, 1, HEAD_DIM), cos, sin).view(B, HEAD_DIM)
            k_caches[i][slot_mapping] = k
            v_caches[i][slot_mapping] = v
            k_all = torch.cat([k_prev, k.unsqueeze(1)], dim=1)              # [B, S, 128]
            v_all = torch.cat([v_prev, v.unsqueeze(1)], dim=1)
            from ..kernels.ergo_gqa import ergo_gqa_decode_torch_ref
            attn_partial = ergo_gqa_decode_torch_ref(q, k_all, v_all, context_lens, layer.attn["wo"],
                                                     is_local=is_local, window=self.cfg.local_attention_window)
            attn_full = reduce(attn_partial)
            h = _residual_gate(attn_full, x, layer.norms["post_attention_norm"],
                               layer.norms["post_attention_residual"], self.cfg)
            ffn_in = F.rms_norm(h.float(), (self.cfg.hidden_size,), layer.norms["ffn_norm"].float(),
                                self.cfg.rms_norm_eps).to(self.dtype)
            if layer.moe is not None:
                routed, shared, w, idx = rank_decode_moe_batch(layer.moe, ffn_in, self.cfg)
                routed_full = reduce(routed)
                shared_full = reduce(shared)
                routed_normed = F.rms_norm(routed_full.float(), (self.cfg.hidden_size,), None, self.cfg.rms_norm_eps)
                exp_scales = layer.moe["expert_output_norm_scale"][idx].float()   # [B, top_k, H]
                routed_out = torch.sum(w.unsqueeze(-1) * routed_normed * exp_scales, dim=1)   # [B, H]
                shared_out = F.rms_norm(shared_full.float(), (self.cfg.hidden_size,),
                                        layer.moe["shared_norm"].float(), self.cfg.rms_norm_eps)
                ffn_out = (routed_out + shared_out).to(self.dtype)
            else:
                u = F.relu(F.linear(ffn_in, layer.dense["up"]).float()).square().to(self.dtype)
                ffn_partial = F.linear(u, layer.dense["down"]).float()
                ffn_out = reduce(ffn_partial).to(self.dtype)
            x = _residual_gate(ffn_out, h, layer.norms["post_ffn_norm"],
                               layer.norms["post_ffn_residual"], self.cfg)
        h = F.rms_norm(x.float(), (self.cfg.hidden_size,), self.norm.float(), self.cfg.rms_norm_eps)
        return F.linear(h.to(self.dtype), self.head)                          # [B, V]

    def forward_decode(self, input_ids, positions, block_table, context_lens, slot_mapping,
                       temperature, top_p, top_k, min_p, noise, board, read_slot, write_slot,
                       bitmask=None, penalties=None, swa_table=None, swa_first=None,
                       state_slot=None, ngram_ids=None, reduce=None):
        """The engine's full decode signature (B=1 reference). Runs the paged decode loop, samples,
        and stores the sampled token id into board[write_slot]. `reduce` is the TP AllReduce
        (identity for the single-rank reference)."""
        if reduce is None:
            reduce = lambda t: t  # noqa: E731
        from ..engine.sampler import sample
        k_caches = [layer.k_cache for layer in self.layers]
        v_caches = [layer.v_cache for layer in self.layers]
        logits = self.forward_decode_paged(input_ids, positions, block_table, context_lens, slot_mapping,
                                           k_caches, v_caches, reduce)          # [B, V]
        out = sample(logits.float(), temperature, top_p, top_k, min_p, noise, bitmask, penalties)
        board.index_put_((write_slot,), out[:, 0])
        return out

    def forward_prefill(self, input_ids, positions, block_table, slot_mapping, last_index,
                        temperature, top_p, top_k, min_p, noise, board, write_slot,
                        bitmask=None, penalties=None, swa_table=None, swa_first=None,
                        plp_targets=None, state_slot=None, ngram_ids=None, reduce=None):
        """The engine's full prefill signature (whole, single chunk). Embeds the sequence, runs
        prefill_step per layer, then samples only the token at last_index. reduce = TP AllReduce."""
        if reduce is None:
            reduce = lambda t: t  # noqa: E731
        from ..engine.sampler import sample
        S = input_ids.shape[0]
        x = F.embedding(input_ids, self.embed.weight)                      # [S, H] F32
        for i, layer in enumerate(self.layers):
            x = prefill_step(layer.attn, layer.moe, layer.dense, layer.norms, x, positions,
                             layer.k_cache, layer.v_cache, 0, i, self.cfg, reduce)
            x = x.to(self.dtype)
        h = F.rms_norm(x.float(), (self.cfg.hidden_size,), self.norm.float(), self.cfg.rms_norm_eps)
        logits = F.linear(h.to(self.dtype), self.head)                      # [S, V]
        out = sample(logits[last_index].reshape(1, -1).float(), temperature, top_p, top_k, min_p, noise,
                     bitmask, penalties)
        board.index_put_((write_slot,), out[:, 0])
        return out

    # ---- device path: NKI kernels + all_reduce (unvalidated; needs a Neuron run) ----
    def _nki_decode_layer(self, layer, x, positions, block_table, context_lens, slot_mapping, i, group):
        """One batched decode layer on device: NKI GQA decode + NKI MXFP4 MoE + funcol.all_reduce.
        Mirrors tools/bench_ergo_gate1_trn2.py ErgoGate1DecodeLayer.forward, with the full norms and
        variance-preserving residual gates. group = the 64-rank TP group (dist.group.WORLD)."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from trnrt import platform
        import torch.distributed._functional_collectives as funcol
        from ..kernels.ergo_gqa import ergo_gqa_decode_kernel, pack_kv_cache_blocks, build_decode_kv_mask
        from ..kernels.ergo_moe_mxfp4 import ergo_moe_mxfp4_kernel

        B = x.shape[0]
        is_local = self.cfg.is_local_layer(i)
        attn_in = F.rms_norm(x.float(), (self.cfg.hidden_size,), layer.norms["attention_norm"].float(),
                             self.cfg.rms_norm_eps).to(self.dtype)
        qkv = F.linear(attn_in, layer.attn["wqkv"])                         # [B, 3*d]
        q, k, v = qkv.split((HEAD_DIM, HEAD_DIM, HEAD_DIM), dim=-1)
        q = F.rms_norm(q.float(), (HEAD_DIM,), layer.attn["q_norm"].float(), self.cfg.rms_norm_eps).to(self.dtype)
        k = F.rms_norm(k.float(), (HEAD_DIM,), layer.attn["k_norm"].float(), self.cfg.rms_norm_eps).to(self.dtype)
        if is_local:
            rotary = ErgoRotaryTable(HEAD_DIM, self.cfg.max_position_embeddings, self.cfg.rope_theta)
            cos, sin = rotary.cos_sin(positions)
            q = apply_gptj_rope(q.view(B, 1, HEAD_DIM), cos, sin).view(B, HEAD_DIM)
            k = apply_gptj_rope(k.view(B, 1, HEAD_DIM), cos, sin).view(B, HEAD_DIM)
        prev_lens = (context_lens - 1).clamp(min=0)
        k_prev = gather_kv(layer.k_cache, block_table, prev_lens, self.page_size)
        v_prev = gather_kv(layer.v_cache, block_table, prev_lens, self.page_size)
        layer.k_cache[slot_mapping] = k
        layer.v_cache[slot_mapping] = v
        k_all = torch.cat([k_prev, k.unsqueeze(1)], dim=1)                  # [B, S, 128]
        v_all = torch.cat([v_prev, v.unsqueeze(1)], dim=1)
        k_blocks, v_blocks = pack_kv_cache_blocks(k_all, v_all)
        mask_blocks = build_decode_kv_mask(B, k_all.shape[1], context_lens, is_local=is_local,
                                           window=self.cfg.local_attention_window, device=q.device)
        ctx = wrap_nki(ergo_gqa_decode_kernel)[platform.nki_grid()](
            q_in=q.t().contiguous(), k_blocks=k_blocks, v_blocks=v_blocks, mask_blocks=mask_blocks,
            scale_f32=float(HEAD_DIM) ** -0.5,
        )
        attn_partial = funcol.all_reduce(F.linear(ctx, layer.attn["wo"]), "sum", group)
        h = _residual_gate(attn_partial, x, layer.norms["post_attention_norm"],
                           layer.norms["post_attention_residual"], self.cfg)
        ffn_in = F.rms_norm(h.float(), (self.cfg.hidden_size,), layer.norms["ffn_norm"].float(),
                            self.cfg.rms_norm_eps).to(self.dtype)
        if layer.moe is not None:
            w, idx = route_ergo_topk(ffn_in, layer.moe["gate_kernel"], layer.moe["router_bias"],
                                     self.cfg.num_experts_per_tok, self.cfg.moe_routed_scaling_factor)
            c_tiles = self.cfg.hidden_size // 128
            x_ct = ffn_in.view(B, c_tiles, 128).permute(2, 1, 0).reshape(128, c_tiles * B).contiguous()
            routed = wrap_nki(ergo_moe_mxfp4_kernel)[platform.nki_grid()](
                x_ct=x_ct, idx_i32=idx.to(torch.int32),
                up_u8=layer.moe_packed["up_u8"], up_sc=layer.moe_packed["up_sc"],
                dn_u8=layer.moe_packed["dn_u8"], dn_sc=layer.moe_packed["dn_sc"],
                lut_e2m1=self.moe_tables["lut_e2m1"], lut_e8m0=self.moe_tables["lut_e8m0"],
                oh4_bf16=self.moe_tables["oh4_bf16"], sh32_bf16=self.moe_tables["sh32_bf16"],
            )
            expert_partial = funcol.all_reduce(routed, "sum", group)        # [B, top_k, H]
            su = ffn_in @ layer.moe["shared_up_proj"]
            sa = F.relu(su.float()).square().to(self.dtype)
            shared_partial = funcol.all_reduce(sa @ layer.moe["shared_down_proj"], "sum", group)
            routed_normed = F.rms_norm(expert_partial.float(), (self.cfg.hidden_size,), None, self.cfg.rms_norm_eps)
            exp_scales = layer.moe["expert_output_norm_scale"][idx].float()
            routed_out = torch.sum(w.unsqueeze(-1) * routed_normed * exp_scales, dim=1)
            shared_out = F.rms_norm(shared_partial.float(), (self.cfg.hidden_size,),
                                    layer.moe["shared_norm"].float(), self.cfg.rms_norm_eps)
            ffn_out = (routed_out + shared_out).to(self.dtype)
        else:
            u = F.relu(F.linear(ffn_in, layer.dense["up"]).float()).square().to(self.dtype)
            ffn_partial = funcol.all_reduce(F.linear(u, layer.dense["down"]).float(), "sum", group)
            ffn_out = ffn_partial.to(self.dtype)
        return _residual_gate(ffn_out, h, layer.norms["post_ffn_norm"],
                              layer.norms["post_ffn_residual"], self.cfg)
