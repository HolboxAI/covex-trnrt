"""Opt-in host prefix-cache and turn-scheduling profiles for GLM-5.3-Flash (zero kernel/graph changes)."""

from __future__ import annotations

MARCONI_HOST_PROFILES: dict[str, dict[str, object]] = {
    "latency-marconi": {
        "preset": "latency",
        "host_cache_gb": 18.0,
        "host_cache_ckpt_frac": 0.6,
        "host_cache_batch": True,
        "host_cache_save_once": True,
        "pool_ascending": True,
        "schedule_policy": "lpm",
        "radix_eviction_policy": "tlru",
        "radix_eviction_policy_config": {"threshold": 4096, "next_prompt_estimate": 2048},
    },
    "throughput-marconi": {
        "preset": "throughput",
        "host_cache_gb": 20.0,
        "host_cache_ckpt_frac": 0.6,
        "host_cache_batch": True,
        "host_cache_save_once": True,
        "pool_ascending": True,
        "schedule_policy": "lpm",
        "radix_eviction_policy": "tlru",
        "radix_eviction_policy_config": {"threshold": 4096, "next_prompt_estimate": 2048},
    },
}
