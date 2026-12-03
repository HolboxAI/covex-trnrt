# Models

| Model | Architecture | Status |
|---|---|---|
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | `Glm5NextForConditionalGeneration` | ✅ Supported: served on `trn2.48xlarge` ([RESULTS.md](RESULTS.md)) |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | `Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM` | 🧪 Experimental: CPU-verified, not yet run on Trainium2 |
| [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) | `GlmMoeDsaForCausalLM` | 🧪 Experimental: CPU-verified, not yet run on Trainium2 |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | `DeepseekV41ForCausalLM` | 🧪 Experimental: CPU-verified, not yet run on Trainium2 |
| [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) | `ErgoForCausalLM` | 🧪 Experimental: CPU-verified; a first `trn2.48xlarge` run (tp 64) gave correct output ([below](#amazon-ergo-ergo)), not yet Preview |

## What the levels mean

| Level | Meaning | Evidence |
|---|---|---|
| Experimental | The code is in the tree. It parses the released `config.json` through the config and loader dispatch, and on reduced random configurations it matches an upstream reference on CPU. Not run on Trainium by this repository | CPU tests in CI, each stating its dimensions, tensor-parallel degree and tolerance |
| Preview | Real weights run on a `trn2.48xlarge` at a named tensor-parallel degree and pass a correctness check fixed in advance | An entry in [RESULTS.md](RESULTS.md) with the context [AGENTS.md](../AGENTS.md) asks of every number |
| Supported | Served end to end with `python -m trnrt serve` at a named release, with a preset, a compile cache, and measured throughput and latency on a named workload | The same, for that release |

No device number is published for an experimental model.

## How the experimental families are built

- **Dispatch.** `config.json`'s first architecture picks the family (`trnrt/models/families.py`), and its module is
  imported only then. GLM-5.3-Flash is tried first, so its configuration and classes are unchanged, and its path imports
  no family module (the HTTP app imports the registry, which imports nothing, after warmup).
- **Decoder.** Each family subclasses `trnrt/models/plain.py`'s `PlainDecoder`, which gives the runner's graph entry
  points and cache contract. By default it is one residual stream per token, with flat layers whose arithmetic reads
  their own tensors, so the runner traces runs of layers as it does for GLM-5.3-Flash. DeepSeek-V4.1-Flash overrides
  both: it keeps its four hyper-connection streams, and its `group_fn` closes over its layers (prefill runs as one
  graph over all of them).
- **Engine.** A model whose every layer attends over its KV cache (GLM-5.3) has no recurrent state. The scheduler
  then resumes the longest cached page-aligned prefix before the prompt's last token and takes no state checkpoints. The host cache tier restores prefixes
  from state checkpoints, so such a model runs without it (the engine logs that it is off).
- **Chat.** Each family names its reasoning and tool-call parsers and its default `--served-model-name`
  (`/model_info` reports the parsers).

## Qwen3.8-27B (`qwen3_5`)

64 layers: 48 Gated DeltaNet layers (16 key and 48 value heads of 128) and 16 gated attention layers (24 query and
4 KV heads of 256, partial rotary of 64 dims, a sigmoid output gate), zero-centred RMSNorms, a dense SwiGLU MLP. BF16.

| | |
|---|---|
| Code | `trnrt/models/qwen3_5.py` (config, decoder, loader), `gdn.py` (Gated DeltaNet), `gqa.py` (gated attention) |
| Reference | transformers 5.17.0 `qwen3_5` |
| Checked on CPU, fp32 | each mixer for chunked prefill, decode and prefill then decode at 2e-5 of the reference's largest value (or absolute, below 1), Gated DeltaNet also for an in-chunk state checkpoint and resume and for prefill chunks of 1 to 3 rows; shards summing to tp 1, at tp 2 for Gated DeltaNet and tp 2, 4 and 8 for attention; one layer at the real head geometry; the whole model's logits at every position at 5e-5; greedy through the engine at tp 1 and 2 equal to transformers; a prefix hit resumed from a state checkpoint equal to cold |
| Checkpoint | the released composite layout (`model.language_model.*`): the released `config.json` parses to 48 + 16 layers; the tensor names the loader reads from a tiny-width text checkpoint with the released layer count, rewritten to the release's `model.language_model.` names, are exactly 851 of the release's 1,199, the other 348 being its 333 vision and 15 MTP tensors (`tests/test_qwen3_5_checkpoint.py`, against the released tensor names); a small composite checkpoint loads through the real `model.language_model.*` prefix |
| Chat | `qwen3` reasoning, `qwen3_coder` tool calls; `reasoning_effort` `xhigh`, `medium` or `low` |
| Not yet | the MTP head, FP8 checkpoints, the vision tower, the MoE variant |
| Device path, opt-in | `TRNRT_QWEN_GDN_KERNEL=1` runs the Gated DeltaNet prefill through the NKI delta-rule kernel (`trnrt/kernels/delta_rule.py`) on a NeuronCore; off by default, never on the CPU; its reference arithmetic is checked against the torch scan |

## GLM-5.3 (`glm_moe_dsa`)

78 layers: multi-head latent attention with RoPE and a DSA lightning indexer (IndexShare: 57 layers reuse the token
selection of the nearest earlier indexer layer), then 3 dense and 75 MoE MLPs (256 experts, top 8, one shared
expert). FP8 with 128 x 128 block scales.

| | |
|---|---|
| Code | `trnrt/models/glm_moe_dsa.py` (config, decoder, MoE, loader), `mla_rope.py` (latent attention, indexer, IndexShare), `topk.py` (the exact top-k mask) |
| Reference | transformers 5.17.0 `glm_moe_dsa` |
| Checked on CPU, fp32 | reduced configuration (hidden 128, 6 layers, 8 experts, `index_topk` 8, so the sparse selection and IndexShare decide the result): each layer's hidden states at 1e-4 over chunked prefill and batched decode, and its selections equal to the reference's; the whole model's logits at every position at tp 1, 2 and 4; FP8 block-scaled checkpoints at 1e-4 (32 x 32 blocks at tp 1, 2 and 4, kept FP8 at tp 1 and 2; 128 x 128 blocks at tp 1, dequantized at load); greedy through the engine equal to transformers; a prefix hit equal to cold |
| Cache | per layer one latent "head": K the 512-wide latent; V the 64-wide rotated key, plus the 128-wide indexer key on the 21 layers that run their own indexer (the 57 IndexShare layers store none) |
| Chat | GLM's `glm45` reasoning and `glm47` tool calls, as GLM-5.3-Flash |
| Not yet | the MTP layer, YaRN RoPE scaling, a MoE route run at tp 64 on a device (the default expert path is a CPU path) |
| Device path, opt-in | `TRNRT_GLM_MOE_EP=1` holds whole FP8 experts per rank and runs the routed experts through the expert-parallel kernel (`trnrt/kernels/moe_ep.py`), its emulation on the CPU: on a reduced model (6 layers, hidden 512, 8 experts, FP8 128 x 128 blocks) and one pinned 18-token test sequence, at tp 2 and 4 it gives the tensor-parallel layout's greedy tokens and logits within 0.05 absolute of it (the emulation rounds to bf16 as the kernel would; on other sequences a near-tie between two experts' scores can flip a route under that rounding). The kernel bodies are traced on a bounds-checking stub, never compiled; `tools/check_moe_ep.py` checks them on a NeuronCore |
| Licence | the GLM-5.3 License: an MIT-style grant, plus a condition: a licensee that (with its affiliates) operates a model-as-a-service business and whose group revenue passes US$10 billion over any 12 consecutive months must pass Z.AI's security review before commercial use (`tests/fixtures/LICENSE-GLM-5.3`) |

## DeepSeek-V4.1-Flash (`deepseek_v41`)

40 layers whose residual stream is 4 parallel copies (manifold-constrained hyper-connections). Attention reads a
128-token window of raw keys plus compressed keys (2:1 and 1:1 key sources) chosen by an indexer; a MoE of 384 routed
experts (top 6, sqrt-softplus routing) and one shared expert; n-gram embedding tables (Engram) at a few layers. FP8
weights with 32 x 32 block scales, routed experts in MXFP4.

| | |
|---|---|
| Code | `trnrt/models/deepseek_v41.py` (config, mHC, router), `dsv41_attn.py` (compression, indexer, sparse attention), `dsv41_model.py` (layers, decoder), `dsv41_engram.py` (n-gram tables), `dsv41_engine.py` (the engine adapter and loader), `dsv41_ckpt.py` (the released checkpoint, rank by rank), `dsv41_mxfp4.py` (MXFP4 decode and its exact FP8 refit) |
| Reference | DeepSeek's released inference code at revision `2cba9e42aa026125f3ed06c6d98c1db82f7ca027` (MIT), vendored byte for byte in `tests/reference/deepseek_v41/` and run on the CPU in fp32 through torch stand-ins for its six GPU kernels (`kernel_cpu.py`). The decoder follows the released numerics by default: the FP8 activation roundings before its quantized linears and on the window keys and values, and the FP4 roundings of the compressed latents and the indexer (`TRNRT_DSV41_QUANTIZE=0` turns them off). The harness corrects the reference's stale index-key read in decode (see "Found on the way"). transformers has no implementation |
| Checked on CPU, fp32 | a small configuration covering every layer kind (window-only, both compression ratios, the indexer with candidate blocks). With the released roundings, against the reference with its own: one-chunk prefill and decode bit-equal, chunk splits within 2.2e-7 of the largest logit, greedy equal. Without them (and the reference's off): logits within 1e-4 of the reference's largest value through prefill and decode across window and compression boundaries at odd lengths, chunk splits with a compression group open across a chunk boundary, Engram, and the decoder at tp 2 and 4; through the engine, greedy generation equal to the reference's (also at tp 2), a prefix hit and a resume from an in-chunk checkpoint equal to cold, two requests together equal to each alone; through the test harness (the runner's call forms without the scheduler), checkpoints after odd row counts (3, 11, 19) resuming exactly |
| Checkpoint | the reader equals DeepSeek's own `convert.py` bit for bit on FP8 dequantization, MXFP4 experts and the model-parallel cut, classifies all 96,085 released tensors, and refits MXFP4 experts to FP8 exactly for rows spanning up to 13 binades with scales in the released range (a row that does not fit is refused, not rounded) |
| Engine state | the window ring and open compressor groups ride the state pool's rows, so prefix checkpoints and seat moves copy them; the compressed keys are paged per key source; Engram's n-gram ids are hashed in the graph from a history row |
| Chat | `deepseek_v41` reasoning and DSML tool calls; the released chat template reproduces every golden of DeepSeek's `encoding.py` |
| Not yet | the DSpark draft head, MXFP4 experts kept packed on the device, FP8 KV caches, speculative decoding |
| Found on the way | DeepSeek's released reference reads a stale index key in a decode step that leaves a compression group open; the test harness corrects it at run time and a test pins both behaviours |

## Amazon Ergo (`ergo`)

64 layers over one fp32 residual stream: 48 attend to a 512-key sliding window with rotary embeddings, 16 (every 4th)
to the whole context without position embeddings; GQA with 64 query and 8 KV heads of 128 and per-head QK norms. Layer
0 has a dense relu² MLP; layers 1 to 63 a MoE of 256 relu² experts (top 8, sigmoid routing with a selection bias) plus a
shared expert, each expert's output RMS-normalised by its own scale before its routing weight. Sandwich norms and a
learned residual gate around every block. 1.1T parameters, 55B active; MXFP4 experts (626 GB).

| | |
|---|---|
| Code | `trnrt/models/ergo.py` (config, decoder, loader) |
| Reference | transformers 5.25.1 `ergo` (`modeling_ergo.py`, the "ergo" checkpoint mapping), transcribed to plain torch in `tests/reference/ergo_hf.py` because the test environment pins transformers 5.17.0; the transcription equals transformers' own model (0.0 in fp32 and bf16) wherever 5.25.1 is installed |
| Checked on CPU | reduced configuration (hidden 64, 6 layers of which 2 global, a 6-key window, 8 experts top 3, fp32): every position's logits through chunked prefill and decode across the window boundary at 1e-4 (measured ~4e-6) of the reference, at tp 1, 2 and 4 and with a vocab-parallel head; the MXFP4 layout, decoded and refit to per-row FP8, bit-identical to the unquantized one; bf16 within 0.05 of the bf16 reference; greedy through the engine equal to the reference's, a prefix hit equal to cold |
| Parallelism | query heads split over tp (KV heads split up to tp 8, then replicated); the routed experts expert-parallel (E / tp whole experts a rank: each expert's output norm needs its full output row); the dense MLP and shared expert split; one engine of 64 ranks on a `trn2.48xlarge` (~17 GiB of weights a rank) |
| Checkpoint | the released names (`layers.{i}.attention.wqkv`, `feed_forward.up_proj` ...) and layouts, as transformers' conversion mapping reads them; MXFP4 experts are decoded exactly and, on a device, refit to FP8 with one power-of-two scale per row. That is exact for rows whose 32-blocks span up to 13 binades. In wider rows, the values that fall in e4m3's subnormal range round to its nearest step, at most 2^-10 / 120 (~8e-6) of the row's largest value; any other inexact value means the data is not MXFP4 and is refused. In the release, 3 of the 16,128 routed experts have such rows (one `down_proj` expert each in layers 5, 61 and 62): 162,403 values round, by at most 7.6e-6 of their row's largest, changing W·x by at most 4.1e-6 relative |
| First device run | one `trn2.48xlarge`, tp 64, bf16, the MXFP4 checkpoint refit to FP8: on the real weights, the first 4 layers' greedy tokens equal the CPU reference's (48 of 48, prompts of 5, 7 and 771 tokens, the last prefilled in two chunks past the window); all 64 layers answer three chat prompts correctly (a fact, the first GSM8K test item, a short program), each ending on the end-of-turn token. Driven through `LLMEngine`, not yet `serve`; no device number is published until a [RESULTS.md](RESULTS.md) entry makes it Preview |
| Chat | `ergo` reasoning (`<ctrl1>` ... `<ctrl2>`, kept as written) and `ergo` tool calls (one JSON object per `<ctrl3>` ... `<ctrl4>` block); the release's chat template (`tests/fixtures/Ergo-chat_template.jinja`). The tokenizer is built from `tokenizer.json` by `load_tokenizer` (transformers 5.17.0 has no ErgoTokenizer), with the four tags non-special so the server's decode keeps them; on the released files it encodes exactly as transformers 5.25.1's ErgoTokenizer. The template reads no `reasoning_effort` (the model always reasons; `enable_thinking` false closes the block in the prompt), so one is refused |
| Not yet | the template's `sanitize_control_tokens` (transformers 5.25: control tokens typed in user content are encoded as text, not as control tokens); the DSpark draft model; `global_attention_scale`; MXFP8 checkpoints; a window-sized KV cache for the sliding layers (they keep every position, masked); expert kernels (the experts are dense XLA einsums that read every local expert each step, the first thing to replace with a kernel that skips experts no row is routed to); a cache of the FP8 refit (every load refits the experts again); a serving preset (`--tp 64 --engines 1`) |

### Running Ergo

What has run is `tools/ergo_chat.py`: one engine of 64 ranks on a `trn2.48xlarge` through `LLMEngine`, batch 1, an
8K context. On that instance, with the image built from `docker/` ([DEPLOY.md](DEPLOY.md), steps 1 and 2):

```bash
# the MXFP4 checkpoint (626 GB) on the instance's NVMe, at the revision the device run used
hf download Amazon-FMR/Ergo --revision 746d7568105afa62f08e88f7632cef007897e1be --local-dir /models/Ergo
sync && echo 1 | sudo tee /proc/sys/vm/drop_caches   # a page cache full of the download starves the runtime
docker run --rm --privileged --network host --ipc=host \
  -v /data/trnrt/cache:/cache -v /data/trnrt/nki:/var/tmp/nki-intermediate-cache -v /models/Ergo:/model:ro \
  -e NEURON_LIBTORCH_CACHE_ROOT=/cache -e NEURON_LIBTORCH_ASSERT_CACHE_HIT=0 \
  --entrypoint python trnrt tools/ergo_chat.py --model /model "What is the capital of France?"
```

- **Start-up.** Every start refits the MXFP4 experts to FP8, which takes tens of minutes at tp 64. The first start also
  compiles the graphs into `/cache`; later starts with the same arguments reuse them.
- **Several users.** `--users N` decodes N requests together (the prompts repeat to fill them) with a decode graph for
  batch N. The KV pool, `--kv-gb` per rank, holds `kv-gb × 2^30 / 32 KiB` tokens over all requests: in bf16 at tp 64
  each rank keeps one KV head for all 64 layers, and the sliding layers keep every position. The default 2 GiB holds
  65,536 tokens (8 requests of 8K); 16 requests of 8K need `--kv-gb 4`, next to a rank's ~17 GiB of weights in its
  24 GiB. Batches above 1 have not run on a device yet.
- **HTTP.** `python -m trnrt serve` has not run Ergo on a device. Its defaults are GLM-5.3-Flash's (two engines of 32
  ranks, an FP8 KV cache); Ergo needs one engine of 64 ranks (`--tp 64 --engines 1`) and sizes like the script's.

## Device paths not yet run

Nothing below has run on Trainium2. Each is what a device bring-up of these models starts from.

| Model | Before a device run |
|---|---|
| Qwen3.8-27B | capture and compile its graphs on a CPU host; one engine of 8 ranks (`--tp 8`): the 24 query heads do not split over 16. The Gated DeltaNet prefill kernel route is opt-in (`TRNRT_QWEN_GDN_KERNEL=1`) |
| GLM-5.3 | a MoE route at tp 64: the expert-parallel layout (`TRNRT_GLM_MOE_EP=1`, `tools/check_moe_ep.py` first); per-graph compiler arguments for its decode pieces |
| DeepSeek-V4.1-Flash | prefill runs as one graph over all layers (the indexer's selection must not cross a cut between layers); Engram's in-graph hash uses int64 arithmetic; the experts are dequantized from their FP8 refit; with the released roundings on, tensor parallelism needs expert and output-projection slices of whole 32-blocks, which the released expert width is not at 64 ranks (an expert-parallel layout, or the roundings off); the roundings put FP8 casts in the graphs, which neuronx-cc may accept only with its FP8 option, and the runner adds that option only for FP8 weights or an FP8 KV cache (a first device run can set `TRNRT_DSV41_QUANTIZE=0`); where ranks share an output group, the released-rounding path still builds a slightly different graph on each rank, where a device needs one graph for all; the deferred cache writes resolve repeated destinations with an amax scatter, whose lowering on the device is not known; the exact MXFP4-to-FP8 refit is checked row by row at load and refuses a row it cannot hold exactly, so whether every released expert row fits shows only on the real checkpoint |
