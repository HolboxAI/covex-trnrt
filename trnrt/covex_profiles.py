"""COVEX Priority 1 and Priority 2 opt-in serving profiles for GLM-5.3-Flash.

All speculative profiles keep `T <= 32` (fitting both `kda_shell` `3*T <= 128` partitions and Trn2 `gen3` DSA
`16*T <= 512` TensorE matmul limit), `kda_shell_max_rows == dsa_layer_max_rows == max_running * (1 + spec_k) <= 32`,
and `ffn_half_below == row_cap + 1` so all 45 layers (34 KDA + 11 DSA) stay fused via `ffn_half_dedupe`.

The exception is `ep8-mtp` (expert parallelism, 48 verify rows): it is above those caps on purpose and is not a serving
configuration until the grouped verify kernels are wired (see its entry).
"""

from __future__ import annotations

COVEX_PROFILES: dict[str, dict] = {
    # Priority 1: zero-recompile host cache + LPM admission + TLRU eviction on top of `latency`.
    "latency": {
        "base_preset": "latency",
        "defaults": {
            "host_cache_gb": 16.0,
            "host_cache_ckpt_frac": 0.6,
            "host_cache_batch": True,
            "host_cache_save_once": True,
            "pool_ascending": True,
            "schedule_policy": "lpm",
            "radix_eviction_policy": "tlru",
            "radix_eviction_policy_config": {"threshold": 4096, "next_prompt_estimate": 2048},
        },
    },
    # Priority 1 + 2: c8 with spec_k=3 (Q=4, T <= 32, 32*3=96 <= 128 partitions) via ffn_half_dedupe.
    "latency-k3": {
        "base_preset": "latency",
        "defaults": {
            "max_num_seqs": 16,
            "max_running": 8,
            "state_seats": 8,
            "state_checkpoints": 16,
            "decode_buckets": (1, 2, 4, 6, 8),
            "page_buckets": (1024, 2048, 4096),
            "kv_cache_gb": 4.0,
            "kda_shell_max_rows": 32,
            "kda_shell_verify_max_q": 4,
            "dsa_layer_max_rows": 32,
            "ffn_half_below": 33,
            "ffn_half_dedupe_from": 16,
            "dsa_cp_local_f": 512,
            "spec_method": "mtp",
            "spec_k": 3,
            "spec_max_batch": 8,
            "spec_hysteresis": 1,
            "spec_bucket_max": 8,
            "plain_decode": False,
            "plain_bucket_min": 0,
            "spec_page_buckets": (1024, 2048, 4096),
            "mtp_chunk_q": 64,
            "mtp_fill_rows": 1024,
            "mtp_kv_only": True,
            "dyn_mtp_kv": True,
            "host_cache_gb": 16.0,
            "host_cache_ckpt_frac": 0.6,
            "host_cache_batch": True,
            "host_cache_save_once": True,
            "pool_ascending": True,
            "schedule_policy": "lpm",
            "radix_eviction_policy": "tlru",
            "radix_eviction_policy_config": {"threshold": 4096, "next_prompt_estimate": 2048},
        },
    },
    # Priority 1 + 2: c10 with spec_k=2 (Q=3, T <= 30, 30*3=90 <= 128 kda_shell and 16*30=480 <= 512 DSA gen3).
    "balanced-mtp": {
        "base_preset": "latency",
        "defaults": {
            "max_num_seqs": 20,
            "max_running": 10,
            "state_seats": 10,
            "state_checkpoints": 20,
            "decode_buckets": (4, 8, 10),
            "page_buckets": (1024, 2048, 4096),
            "kv_cache_gb": 4.0,
            "kda_shell_max_rows": 30,
            "kda_shell_verify_max_q": 3,
            "dsa_layer_max_rows": 30,
            "ffn_half_below": 31,
            "ffn_half_dedupe_from": 16,
            "dsa_cp_local_f": 512,
            "spec_method": "mtp",
            "spec_k": 2,
            "spec_max_batch": 10,
            "spec_hysteresis": 1,
            "spec_bucket_max": 10,
            "plain_decode": False,
            "plain_bucket_min": 0,
            "spec_page_buckets": (1024, 2048, 4096),
            "mtp_chunk_q": 64,
            "mtp_fill_rows": 1024,
            "mtp_kv_only": True,
            "dyn_mtp_kv": True,
            "host_cache_gb": 16.0,
            "host_cache_ckpt_frac": 0.6,
            "host_cache_batch": True,
            "host_cache_save_once": True,
            "pool_ascending": True,
            "schedule_policy": "lpm",
            "radix_eviction_policy": "tlru",
            "radix_eviction_policy_config": {"threshold": 4096, "next_prompt_estimate": 2048},
        },
    },
    # Priority 1 + 2: c16 with spec_k=1 (Q=2, T <= 32, 32*3=96 <= 128 kda_shell and 16*32=512 <= 512 DSA gen3).
    "throughput-mtp": {
        "base_preset": "latency",
        "defaults": {
            "max_num_seqs": 32,
            "max_running": 16,
            "state_seats": 16,
            "state_checkpoints": 32,
            "decode_buckets": (8, 12, 16),
            "page_buckets": (1024, 2048, 4096),
            "kv_cache_gb": 5.25,
            "kda_shell_max_rows": 32,
            "kda_shell_verify_max_q": 2,
            "dsa_layer_max_rows": 32,
            "ffn_half_below": 33,
            "ffn_half_dedupe_from": 16,
            "dsa_cp_local_f": 512,
            "spec_method": "mtp",
            "spec_k": 1,
            "spec_max_batch": 16,
            "spec_hysteresis": 1,
            "spec_bucket_max": 16,
            "plain_decode": False,
            "plain_bucket_min": 0,
            "spec_page_buckets": (1024, 2048, 4096),
            "mtp_chunk_q": 64,
            "mtp_fill_rows": 1024,
            "mtp_kv_only": True,
            "dyn_mtp_kv": True,
            "host_cache_gb": 24.0,
            "host_cache_ckpt_frac": 0.6,
            "host_cache_batch": True,
            "host_cache_save_once": True,
            "pool_ascending": True,
            "schedule_policy": "lpm",
            "radix_eviction_policy": "tlru",
            "radix_eviction_policy_config": {"threshold": 4096, "next_prompt_estimate": 2048},
        },
    },
    # Priority 1 + 2 + 3: c10 with spec_k=2 (T <= 30) whole-layer KDA+MoE fusion + SBUF sendrecv/all_reduce + -O3 + rsp=2.
    "extreme-mtp": {
        "base_preset": "latency",
        "defaults": {
            "max_num_seqs": 20,
            "max_running": 10,
            "state_seats": 10,
            "state_checkpoints": 20,
            "decode_buckets": (4, 8, 10),
            "page_buckets": (1024, 2048, 4096),
            "kv_cache_gb": 4.0,
            "kda_shell_max_rows": 30,
            "kda_shell_verify_max_q": 3,
            "dsa_layer_max_rows": 30,
            "ffn_half_below": 31,
            "ffn_half_dedupe_from": 16,
            "ffn_half_dedupe_rsplit": 2,
            "kda_whole_layer": True,
            "kda_whole_cc_sbuf": True,
            "cc_opt_level": 3,
            "dsa_cp_local_f": 512,
            "spec_method": "mtp",
            "spec_k": 2,
            "spec_max_batch": 10,
            "spec_hysteresis": 1,
            "spec_bucket_max": 10,
            "plain_decode": False,
            "plain_bucket_min": 0,
            "spec_page_buckets": (1024, 2048, 4096),
            "mtp_chunk_q": 64,
            "mtp_fill_rows": 1024,
            "mtp_kv_only": True,
            "dyn_mtp_kv": True,
            "host_cache_gb": 16.0,
            "host_cache_ckpt_frac": 0.6,
            "host_cache_batch": True,
            "host_cache_save_once": True,
            "pool_ascending": True,
            "schedule_policy": "lpm",
            "radix_eviction_policy": "tlru",
            "radix_eviction_policy_config": {"threshold": 4096, "next_prompt_estimate": 2048},
        },
    },
    # Expert parallelism: 8 groups of 4 ranks, each group 36 whole experts at 512 rows a rank (models/decoder.py
    # moe_ep_layout, kernels/moe_ep_fp8.py), so a step's MoE cost stops growing with its rows and speculation stays on
    # at 16 requests (k = 2: 48 rows). The routes of the throughput build that go with speculative decoding are on
    # (build_fields below; the row classes are not: config.py refuses them with speculation). UNMEASURED on the
    # device: no number exists for this profile until Gate A and a served run.
    # NOT a serving configuration yet: above 32 rows (12 requests and up at k = 2) the 34 KDA layers leave the shell's
    # verify kernel for the XLA scan, and an expert-parallel layer has no FFN-half call, so the 11 DSA layers run
    # unfused at every row count. Both wait on the grouped verify kernels (hybrid.USE_KDA_VERIFY_Q3 /
    # USE_DSA_UNION_Q3); until then expect this profile to be slower than the latency build in attention.
    "ep8-mtp": {
        "base_preset": "latency",
        "defaults": {
            "max_num_seqs": 32,
            "max_running": 16,
            "state_seats": 16,
            "state_checkpoints": 32,
            "decode_buckets": (8, 12, 16),
            "page_buckets": (1024, 2048, 4096),
            "kv_cache_gb": 4.0,
            "kda_shell_max_rows": 32,
            "kda_shell_verify_max_q": 3,
            "dsa_layer_max_rows": 32,
            "ffn_half_below": 33,
            "dsa_cp_local_f": 512,
            "spec_method": "mtp",
            "spec_k": 2,
            "spec_max_batch": 16,
            "spec_hysteresis": 1,
            "spec_bucket_max": 16,
            "plain_decode": False,
            "plain_bucket_min": 0,
            "spec_page_buckets": (1024, 2048, 4096),
            "mtp_chunk_q": 64,
            "mtp_fill_rows": 1024,
            "mtp_kv_only": True,
            "dyn_mtp_kv": True,
            "host_cache_gb": 24.0,
            "host_cache_ckpt_frac": 0.6,
            "host_cache_batch": True,
            "host_cache_save_once": True,
            "pool_ascending": True,
            "schedule_policy": "lpm",
            "radix_eviction_policy": "tlru",
            "radix_eviction_policy_config": {"threshold": 4096, "next_prompt_estimate": 2048},
        },
        "build_fields": {
            "shell_mix_row_split": True,
            "state_ckpt_mid_export": True,
            "dsa_topk_rowsplit_big": True,
            "dsa_cp_fail_trip": True,
            "dsa_cp_fail_attn_trip": True,
            "dsa_slots_pipe_rows": 64,
            "sp_gather_direct": True,
            "dsa_drop_unread_o_dec": True,
        },
        "env": {"TRNRT_MOE_EP_GROUPS": "8", "TRNRT_PRESERVE_STRIDED_CKPTS": "8192"},
    },
}

# The build fields (__main__.BUILD_FIELDS) a profile may switch: the throughput build's routes that take speculative
# decoding. Not kda_shell (the verify form is the shell's) and not the DSA row classes (refused with speculation).
PROFILE_BUILD_FIELDS = frozenset((
    "mhc_seam", "shell_mix_row_split", "state_ckpt_mid_export", "dsa_topk_rowsplit_big", "dsa_cp_fail_trip",
    "dsa_cp_fail_attn_trip", "dsa_slots_pipe_rows", "sp_gather_direct", "dsa_drop_unread_o_dec",
))


def profile_build_fields(name: str) -> dict:
    """The build fields a profile sets over its base build's (BUILD_FIELDS[base_preset]); {} for most."""
    fields = dict(COVEX_PROFILES[name].get("build_fields", {}))
    bad = sorted(set(fields) - PROFILE_BUILD_FIELDS)
    if bad:
        raise ValueError(f"--covex-profile {name} sets build fields a profile may not: {bad}")
    return fields


def profile_env(name: str) -> dict[str, str]:
    """The environment a profile's engine processes need (set by __main__.apply_preset_env; a value already in the
    environment wins): the layouts that are read where no engine argument reaches."""
    return dict(COVEX_PROFILES[name].get("env", {}))


def profile_defaults(name: str, preset_override: str | None = None) -> tuple[str, dict]:
    """Return ``(base_preset, defaults_dict)`` for a named COVEX profile."""
    if name not in COVEX_PROFILES:
        raise ValueError(f"unknown --covex-profile {name!r}; expected one of {tuple(COVEX_PROFILES)}")
    entry = COVEX_PROFILES[name]
    base_preset = preset_override or entry["base_preset"]
    return base_preset, dict(entry["defaults"])
