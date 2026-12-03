# Third-party notices

This repository is licensed under the Apache License, Version 2.0 (LICENSE); NOTICE carries the attribution the license
requires. The files below include source from other projects, each under its own license.

## Source included in this repository

| Path | Origin | License | Changes |
|---|---|---|---|
| `trnrt/serve/parsers.py` | vLLM, https://github.com/vllm-project/vllm, Copyright contributors to the vLLM project. Portions adapted from v0.30.0 (commit ced6857afa0ea7b2e3f0846a62e1394e90f15607): `vllm/parser/glm47_moe.py`, `vllm/parser/qwen3.py`, `vllm/parser/engine/parser_engine.py`, `vllm/tool_parsers/utils.py`. Rules also followed: `tool_choice` checks (`vllm/entrypoints/openai/chat_completion/protocol.py`), the finish reason (`vllm/entrypoints/openai/chat_completion/serving.py`), and normalization of assistant tool-call arguments (`vllm/entrypoints/chat_utils.py`, commit 36fa72d2d0). | Apache-2.0 | Adapted: the GLM and Qwen3-Coder tool-call tags and regexes (the `<function=NAME>` / `<parameter=KEY>` layout, its one-newline trim), the argument typing by tool schema, and the rule that streamed arguments only extend what was sent follow vLLM. Reasoning and tool calls are parsed by one state machine over the detokenized text, shared by streaming and non-streaming. Whether output starts inside a reasoning block is read from the rendered prompt. A tool block that yields no call is returned as content. A call cut off by the token limit keeps its partial last argument, and its finish reason stays "length". `tool_choice` "required" and named tools are refused: vLLM enforces them with guided decoding, which this server does not run. |
| `benchmarks/accuracy/gsm8k.yaml`, `benchmarks/accuracy/lm_eval_patch/sitecustomize.py` | InferenceX, https://github.com/SemiAnalysisAI/InferenceX, Copyright 2025 SemiAnalysis LLC, Advanced Micro Devices, NVIDIA CORPORATION. `inferencex-e2e/infx/evals/gsm8k.yaml` and `inferencex-e2e/infx/evals/patches/lm_eval_sitecustomize.py` at commit 1af4d5ac. | Apache-2.0 | none (byte-identical): InferenceX's own GSM8K task and its lm-eval hooks, so the accuracy check is theirs. |
| `tests/reference/deepseek_v41_encoding.py` | `encoding/encoding.py` of deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash, Copyright (c) 2023 DeepSeek (licence text: `tests/fixtures/LICENSE-DeepSeek-V4.1-Flash`) | MIT | none (byte-identical). The reference the chat template and the DSML parser are tested against |
| `tests/fixtures/LICENSE-Qwen3.8-27B` | `LICENSE` of Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 | Apache-2.0 | none (byte-identical) |
| `tests/fixtures/LICENSE-GLM-5.3` | `LICENSE` of zai-org/GLM-5.3 at revision ba32f8c19c8738e2c57c71798c601d477a7bf844 | GLM-5.3 License | none (byte-identical) |
| `tests/fixtures/LICENSE-DeepSeek-V4.1-Flash` | `LICENSE` of deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027 | MIT | none (byte-identical) |
| `tests/test_spec_synth.py` | vLLM, https://github.com/vllm-project/vllm, Copyright contributors to the vLLM project. The two reference functions the test checks the schedule against (`SpeculativeConfig._acceptance_length_to_rates` in `vllm/config/speculative.py` and `unconditional_to_conditional_rates` in `vllm/v1/spec_decode/utils.py`), from pull request 40662. | Apache-2.0 | Copied as the test's reference (`vllm_rates`, `vllm_conditional`); the range check is left out. |
| `trnrt/models/glm_moe_dsa.py`, `trnrt/models/mla_rope.py` | Hugging Face transformers v5.17.0, https://github.com/huggingface/transformers, Copyright 2026 the HuggingFace Team. `src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py` (`GlmMoeDsaTopkRouter`, `apply_rotary_pos_emb_interleave`, `GlmMoeDsaIndexer`). | Apache-2.0 | Adapted: the expert routing arithmetic (sigmoid scores, selection bias, group limit, normalisation and scaling), the interleaved rotary embedding and the indexer's scoring are written over this repository's flat layers and paged caches; the attention is computed by weight absorption on the latent instead of expanding per-head keys and values, and the selection is a counting-based top-k mask (`trnrt/models/topk.py`). |
| `tests/fixtures/deepseek_v41/convert.py.txt` | `inference/convert.py` of deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash. Copyright (c) 2023 DeepSeek. | MIT | none (byte-identical); the `.txt` suffix keeps the formatters from touching it. `tests/dsv41_synth.py` loads it as the reference converter for the checkpoint reader's tests. |
| `tests/reference/deepseek_v41/` | DeepSeek-V4.1-Flash, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027: `inference/model.py`, `inference/engram.py` and `LICENSE`. Copyright (c) 2023 DeepSeek. | MIT | `model.py` and `engram.py` are byte-identical (a test checks their hashes) and are the reference the DeepSeek-V4.1-Flash tests compare the decoder with. `kernel_cpu.py`, `harness.py`, `shims.py` and the package `__init__.py` files are this repository's: pure-torch CPU equivalents of the six GPU kernels the released `model.py` imports from `kernel.py`, written from what those kernels compute, and the code that imports the released files with them. |
| `tests/reference/ergo_hf.py` | Hugging Face transformers v5.25.1, https://github.com/huggingface/transformers, Copyright 2026 Amazon and the HuggingFace Inc. team. `src/transformers/models/ergo/modeling_ergo.py` (`ErgoRMSNorm`, `ErgoRotaryEmbedding`, `rotate_half`, `apply_rotary_pos_emb`, `eager_attention_forward`, `ErgoAttention`, `ErgoMLP`, `ErgoSharedExpert`, `ErgoExpertNorm`, `ErgoExperts`, `ErgoLinearWithFP32Output`, `ErgoTopkRouter`, `ErgoMoE`, `ErgoResidualGate`, `ErgoDecoderLayer`, `ErgoForCausalLM`), `configuration_ergo.py` (the layer types) and `src/transformers/conversion_mapping.py` (the "ergo" renames and transposes). | Apache-2.0 | Adapted: the same arithmetic in the same order and dtypes, written as functions over a state dict for one sequence without a cache (eager attention, the experts' loop), so that the tests run it on transformers 5.17.0, which has no Ergo. A test compares it with transformers' own `ErgoForCausalLM` wherever that is installed (equal in fp32 and bf16 with 5.25.1). |
| `trnrt/models/dsv41_engram.py` | DeepSeek-V4.1-Flash, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027: `inference/engram.py` and `inference/model.py`. Copyright (c) 2023 DeepSeek. | MIT | Adapted: the bucket-prime search, the hash multipliers, the hash, the compressed-token map and the gate arithmetic are the released code's, rewritten as a host-side hasher over numpy and a lookup over uint8 tables decoded through 256-entry tables; the table split over ranks follows the released `ParallelEngramEmbedding`. The signed square root of the gate is a select instead of copysign. The licence text is in the file's docstring. |

## Data included in this repository

| Path | Origin | License | Changes |
|---|---|---|---|
| `tests/fixtures/GLM-5.3-Flash-config.json` | `config.json` of zai-org/GLM-5.3-Flash at revision eb9eb208eb0d988989d07a6a12d0fdeb5f52574a, https://huggingface.co/zai-org/GLM-5.3-Flash | MIT | none (byte-identical) |
| `tests/fixtures/GLM-5.3-Flash-chat_template.jinja` | `chat_template.jinja` of zai-org/GLM-5.3-Flash at revision eb9eb208eb0d988989d07a6a12d0fdeb5f52574a, https://huggingface.co/zai-org/GLM-5.3-Flash | MIT | none (byte-identical) |
| `tests/fixtures/Qwen3.8-27B-chat_template.jinja` | `chat_template.jinja` of Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, https://huggingface.co/Qwen/Qwen3.8-27B (licence text: `tests/fixtures/LICENSE-Qwen3.8-27B`) | Apache-2.0 | none (byte-identical; it has no final newline, and a test pins its SHA-256) |
| `tests/fixtures/GLM-5.3-chat_template.jinja` | `chat_template.jinja` of zai-org/GLM-5.3 at revision ba32f8c19c8738e2c57c71798c601d477a7bf844, https://huggingface.co/zai-org/GLM-5.3 (licence text: `tests/fixtures/LICENSE-GLM-5.3`) | GLM-5.3 License, an MIT-style permission grant with added conditions (see the file) | none (byte-identical) |
| `tests/fixtures/DeepSeek-V4.1-Flash-chat_template.jinja` | `chat_template.jinja` of deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash (licence text: `tests/fixtures/LICENSE-DeepSeek-V4.1-Flash`) | MIT | none (byte-identical) |
| `tests/fixtures/deepseek_v41_encoding/` (`test_input_1.json` to `test_input_5.json`, `test_output_1.txt` to `test_output_5.txt`) | `encoding/tests/` of deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027, the encoder's golden vectors (licence text: `tests/fixtures/LICENSE-DeepSeek-V4.1-Flash`) | MIT | none (byte-identical) |
| `tests/fixtures/GLM-5.3-config.json` | `config.json` of zai-org/GLM-5.3 at revision ba32f8c19c8738e2c57c71798c601d477a7bf844, https://huggingface.co/zai-org/GLM-5.3 | GLM-5.3 License, an MIT-style permission grant with added conditions (licence text: `tests/fixtures/LICENSE-GLM-5.3`) | none (byte-identical) |
| `tests/fixtures/Qwen3.8-27B-config.json` | `config.json` of Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, https://huggingface.co/Qwen/Qwen3.8-27B | Apache-2.0 | a final newline added |
| `tests/fixtures/Qwen3.8-27B-tensor-names.json` | the tensor names (the keys of `weight_map`) in `model.safetensors.index.json` of Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, https://huggingface.co/Qwen/Qwen3.8-27B | Apache-2.0 | only the names, sorted, one per line |
| `tests/fixtures/deepseek_v41/release_headers.json.gz` | The safetensors headers of the 48 weight files of deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027: each tensor's name, dtype, shape and shard number (no tensor data) | MIT | derived: the header of each file read with an HTTP range request, entries reduced to `[dtype, shape, shard]`, gzipped |
| `tests/fixtures/DeepSeek-V4.1-Flash-config.json` | `config.json` of deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash | MIT | none (byte-identical) |
| `tests/fixtures/Ergo-chat_template.jinja` | `chat_template.jinja` of Amazon-FMR/Ergo at revision 746d7568105afa62f08e88f7632cef007897e1be, https://huggingface.co/Amazon-FMR/Ergo (licence text: `tests/fixtures/LICENSE-Ergo`) | Amazon Ergo Open-Weights License | none (byte-identical; a test pins its SHA-256) |
| `tests/fixtures/LICENSE-Ergo` | `LICENSE.md` of Amazon-FMR/Ergo at revision 746d7568105afa62f08e88f7632cef007897e1be | Amazon Ergo Open-Weights License | none (byte-identical) |
| `tests/fixtures/DeepSeek-V4.1-Flash-inference-config.json` | `inference/config.json` of deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash | MIT | none (byte-identical) |

## Designs followed, no source copied

These are implemented here from their published descriptions or reference code, without copying source; they are listed
for credit, not because their licenses require it.

| Component | Reference | License of the reference |
|---|---|---|
| DeepSeek-V4.1 DSML tool calls (`<｜DSML｜ calls>`; each parameter's `string` flag types its value) | `encoding/encoding.py` (`parse_message_from_completion_text`, `parse_tool_calls`, `decode_dsml_to_arguments`) of deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027 | MIT |
| KDA chunked prefill (the per-chunk quantities of the delta-rule recurrence) | flash-linear-attention, `fla/ops/kda/chunk_fwd.py` (`chunk_kda_fwd`), https://github.com/fla-org/flash-linear-attention | MIT |
| Qwen3.5 Gated DeltaNet (`trnrt/models/gdn.py`): the scalar-decay chunked and recurrent delta rule, the conv and the gated norm | Hugging Face transformers 5.17.0, `models/qwen3_5/modeling_qwen3_5.py` (`Qwen3_5GatedDeltaNet`, `torch_chunk_gated_delta_rule`, `torch_recurrent_gated_delta_rule`, `Qwen3_5RMSNormGated`), https://github.com/huggingface/transformers; flash-linear-attention, `fla/ops/gated_delta_rule`, https://github.com/fla-org/flash-linear-attention | Apache-2.0; MIT |
| Qwen3.5 gated attention, zero-centred norms, rotary and decoder (`trnrt/models/gqa.py`, `trnrt/models/qwen3_5.py`) | Hugging Face transformers 5.17.0, `models/qwen3_5/modeling_qwen3_5.py` (`Qwen3_5Attention`, `Qwen3_5RMSNorm`, `Qwen3_5TextRotaryEmbedding`, `Qwen3_5MLP`, `Qwen3_5DecoderLayer`) and `configuration_qwen3_5.py`, https://github.com/huggingface/transformers | Apache-2.0 |
| DeepSeek-V4.1-Flash decoder (`trnrt/models/deepseek_v41.py`, `dsv41_attn.py`, `dsv41_model.py`): the window and compressed-key attention with its indexer, the hyper-connection mixing and the router | DeepSeek's released `inference/model.py` (`Attention`, `Compressor`, `Indexer`, `Block`, `Gate`, `MoE`) at the revision above, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash | MIT |
| Amazon Ergo decoder (`trnrt/models/ergo.py`): the sandwich norms and residual gates, the sliding-window and global attention with QK norms and interleaved rotary embeddings, the relu² MLPs, the sigmoid router with per-expert output norms, and the checkpoint's names and layouts | Hugging Face transformers 5.25.1, `models/ergo/modeling_ergo.py`, `configuration_ergo.py` and `conversion_mapping.py` ("ergo"), https://github.com/huggingface/transformers | Apache-2.0 |

## Models and services this code works with

GLM-5.3-Flash (`zai-org/GLM-5.3-Flash` on Hugging Face) is released under the MIT license; its weights are downloaded at run
time and are not part of this repository. Qwen3.8-27B (`Qwen/Qwen3.8-27B` on Hugging Face) is released under the Apache License 2.0; its weights are downloaded at
run time and are not part of this repository. Amazon Ergo (`Amazon-FMR/Ergo` on Hugging Face) is released under the Amazon Ergo
Open-Weights License; its weights are downloaded at run time and are not part of this repository. The AWS Neuron SDK (neuronx-cc, NKI, the Neuron runtime) is installed separately
under AWS's terms.

## License texts

### GLM-5.3-Flash files (`tests/fixtures/GLM-5.3-Flash-config.json`, `tests/fixtures/GLM-5.3-Flash-chat_template.jinja`)

From `LICENSE` of zai-org/GLM-5.3-Flash at revision eb9eb208eb0d988989d07a6a12d0fdeb5f52574a:

```
MIT License

Copyright (c) 2026 Z.AI Co., Ltd

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Qwen3.8-27B files (`tests/fixtures/Qwen3.8-27B-config.json`, `tests/fixtures/Qwen3.8-27B-tensor-names.json`)

From `LICENSE` of Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0: the Apache License, Version 2.0,
whose text is that of this repository's `LICENSE`, with the appendix notice filled in as

```
Copyright 2026 Alibaba Cloud

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

### DeepSeek-V4.1-Flash files (`tests/fixtures/deepseek_v41/`, `tests/fixtures/LICENSE-DeepSeek-V4.1-Flash`, `tests/reference/deepseek_v41/`, `tests/fixtures/DeepSeek-V4.1-Flash-config.json`)

From `LICENSE` of deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027:

```
MIT License

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
