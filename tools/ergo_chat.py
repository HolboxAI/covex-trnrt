"""Run Amazon Ergo on one trn2.48xlarge through TrnRT's engine and answer chat prompts.

    python tools/ergo_chat.py --model /data/Ergo "What is the capital of France?" "Write a haiku about rain."
    python tools/ergo_chat.py --model /data/Ergo --users 16 --kv-gb 4 "..."   # 16 requests decoded together

One engine of 64 ranks (all of the instance's logical NeuronCores at LNC=2). Each prompt goes through the release's chat
template; the output is split into reasoning and answer by the `ergo` parsers. The first start is slow: every load refits
the MXFP4 experts to FP8, and the first warm-up compiles the graphs into the compile cache (NEURON_LIBTORCH_CACHE_ROOT),
which later starts reuse. This is the path the first device run took (batch 1, an 8K context, 512-token prefill chunks);
`--users` above 1 has not run on a device yet. See docs/MODELS.md, "Amazon Ergo".

`--device cpu --tp 1` runs the same steps on the host, for a reduced checkpoint (tests/test_ergo_chat_tool.py).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

DEFAULT_PROMPTS = [
    "What is the capital of France? Answer in one word.",
    (
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips "
        "did Natalia sell altogether in April and May?"
    ),
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
]


def build_engine(a: argparse.Namespace):
    """The engine for the checkpoint at a.model, loaded and warmed up (graphs compiled or taken from the cache)."""
    import torch

    from trnrt.config import EngineConfig
    from trnrt.engine.engine import LLMEngine

    cfg = EngineConfig(
        model_path=a.model,
        device=a.device,
        dtype=getattr(torch, a.dtype),
        kv_cache_dtype="auto",
        page_size=a.page_size,
        kv_cache_gb=a.kv_gb,
        max_num_seqs=a.users,
        max_model_len=a.max_len,
        max_prefill_tokens=a.chunk,
        decode_batch_buckets=(a.users,),
        prefill_token_buckets=(a.chunk,),
        page_buckets=(a.max_len // a.page_size,),
        tp=a.tp,
        tp_core_base=0,
    )
    t0 = time.perf_counter()
    eng = LLMEngine(cfg)
    print(f"loaded in {time.perf_counter() - t0:.0f} s", flush=True)
    t0 = time.perf_counter()
    eng.warmup()
    print(f"warmed up in {time.perf_counter() - t0:.0f} s", flush=True)
    return eng


def answer(eng, prompts: list[str], max_new: int, temperature: float) -> tuple[list[dict], float]:
    """All prompts submitted at once (decoded together, up to the engine's max_num_seqs): one row per prompt, and the
    wall time of the whole batch."""
    from trnrt.engine.request import SamplingParams
    from trnrt.serve.parsers import parse_full

    tok = eng.tokenizer
    ids = []
    for p in prompts:
        text = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
        ids.append(tok(text, add_special_tokens=False)["input_ids"])
    sp = SamplingParams(temperature=temperature, max_new_tokens=max_new)
    t0 = time.perf_counter()
    results = eng.generate(ids, sp)
    secs = time.perf_counter() - t0
    rows = []
    for p, prompt_ids, r in zip(prompts, ids, results, strict=True):
        text = tok.decode(r.output_ids, skip_special_tokens=True)
        # the template ends the prompt inside the reasoning block (`<ctrl1>`), so the output starts in it
        msg = parse_full(text, thinking_open=True, reasoning="ergo", tool_parser="ergo")
        rows.append(
            {
                "prompt": p,
                "prompt_tokens": len(prompt_ids),
                "output_tokens": len(r.output_ids),
                "finish": r.finish_reason,
                "reasoning": msg.get("reasoning_content"),
                "answer": msg.get("content"),
            }
        )
    return rows, secs


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("prompts", nargs="*", help="user messages (default: three short checks)")
    ap.add_argument("--model", required=True, help="the checkpoint directory (Amazon-FMR/Ergo, MXFP4)")
    ap.add_argument("--users", type=int, default=1, help="requests decoded together; the prompts repeat to fill them")
    ap.add_argument("--max-new", type=int, default=1024, help="tokens generated per request at most")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 is greedy")
    ap.add_argument("--max-len", type=int, default=8192, help="prompt and output tokens per request at most")
    ap.add_argument("--kv-gb", type=float, default=2.0, help="KV pool per rank, GiB (bf16: 32 KiB a token at tp 64)")
    ap.add_argument("--page-size", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=512, help="prefill tokens per step")
    ap.add_argument("--tp", type=int, default=64, help="ranks, one logical NeuronCore each")
    ap.add_argument("--device", default="neuron", choices=["neuron", "cpu"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--json", type=Path, default=None, help="also write the rows and timings here")
    a = ap.parse_args(argv)
    if a.users < 1:
        ap.error("--users must be at least 1")
    os.environ.setdefault("TRNRT_NUMA_PIN_OPTIONAL", "1")

    prompts = a.prompts or DEFAULT_PROMPTS
    batch = [prompts[i % len(prompts)] for i in range(max(a.users, len(prompts)))]
    eng = build_engine(a)
    try:
        rows, secs = answer(eng, batch, a.max_new, a.temperature)
    finally:
        eng.close()
    for i, row in enumerate(rows):
        print(f"\n[{i}] {row['prompt']}")
        print(
            f"    reasoning: {len(row['reasoning'] or '')} characters; {row['output_tokens']} tokens, {row['finish']}"
        )
        print(f"    answer: {row['answer']}")
    total = sum(row["output_tokens"] for row in rows)
    print(f"\n{len(rows)} requests, {total} tokens in {secs:.1f} s: {total / secs:.1f} tokens/s overall", flush=True)
    if a.json:
        a.json.write_text(json.dumps({"rows": rows, "seconds": round(secs, 3), "args": vars(a)}, default=str, indent=2))
    return rows


if __name__ == "__main__":
    main()
