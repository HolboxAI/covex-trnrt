# API

The router on `--port` (default 8000) speaks the OpenAI API: `/v1/chat/completions`, `/v1/completions`, `/v1/models` and `/health`, plus `/tokenize` and `/detokenize` ([below](#tokenize-and-detokenize)), and serves each engine's statistics and dashboard ([below](#statistics-and-the-dashboard)). Any OpenAI client works with `base_url="http://<host>:8000/v1"`. It also serves the native API: [`/generate`](#generate) and the [info and admin endpoints](#info-and-admin-endpoints). It also serves the OpenAI Responses API ([below](#responses-api)) and the Anthropic Messages API ([below](#anthropic-messages-api)).

## Example

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm",
  "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
  "session_id": "my-agent-session-1",
  "stream": true
}'
```

- `session_id` pins a conversation to one engine, so each turn resumes from the prefix cache. Without it, the router
  routes by the longest prefix it has sent to each engine.
- Reasoning comes back as `reasoning_content`, and tool calls as OpenAI `tool_calls`.
- GLM-5.3-Flash always reasons: its chat template has no switch to turn thinking off, so
  `"chat_template_kwargs": {"enable_thinking": false}` is refused. `"reasoning_effort"` sets how hard it reasons:
  `"low"`, `"high"` or `"max"`, the default. Other values are refused, since the template would answer them at max.
  The experimental families take their own templates' efforts, and the server refuses others with a 400
  ([MODELS.md](MODELS.md)):
  Qwen3.8-27B `"xhigh"` (its default), `"medium"` or `"low"`; DeepSeek-V4.1-Flash `"low"`, `"medium"`, `"high"` (its
  default) or `"max"`, or an integer from 1 to 100. Both templates also take `chat_template_kwargs.enable_thinking`,
  whose `false` turns reasoning off (DeepSeek-V4.1-Flash's own `thinking_mode` wins when both are given). The Responses and Messages APIs below map onto the same fields, so the same values
  apply there.
- `max_tokens` counts reasoning too. Without it, a chat request may generate up to the rest of the context
  (`--max-model-len` minus the prompt); a completion stops at 16 tokens, the OpenAI API's default.
  A `max_new_tokens` in the checkpoint's `generation_config.json` caps both defaults (`--generation-config none`
  turns it off with the other defaults): with 32 there, a chat request without `max_tokens` or
  `max_completion_tokens` generates at most 32 tokens. A request's own limit is not capped.
- Sampling defaults come from the checkpoint's `generation_config.json`: a request that sets no
  `temperature`, `top_p`, `top_k` or `min_p` gets the checkpoint's value (GLM-5.3-Flash: temperature 1.0, top_p 0.95).
  Without one, temperature and top_p are 1.0. `--generation-config none` turns the checkpoint's values off and
  serves those built-in defaults on every endpoint; `auto` is the default. Sampling draws from the
  64 most likely tokens at most (`trnrt/engine/sampler.py`), so top_p 1.0 is top-64.
- A response cut off by `max_tokens` has `finish_reason` `"length"`, even when it ends in a tool call: that call may
  be incomplete.
- A client that disconnects aborts its request, streamed or not.
- Endpoints on `--port` (the router): `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`,
  `/v1/messages/count_tokens`, `/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/v1/stats`, `/dashboard`, and
  `/generate`, `/model_info`, `/server_info`, `/get_load`, `/health_generate`, `/abort_request` and
  `/flush_cache`. Each
  engine also serves Prometheus metrics at `/metrics` on its own port (8001 and 8002 with the default `--port`), on
  127.0.0.1 only, among them the sparse-attention selection's counters (`trnrt:dsa_local_k_*`,
  [KNOWN_ISSUES.md](KNOWN_ISSUES.md)).
- The router listens on every interface (`--host 0.0.0.0`) and has no authentication: put it behind your own proxy, or
  pass `--host 127.0.0.1`.
- The router keeps an idle client connection open for 75 s (`--timeout-keep-alive`). A proxy or client connection pool
  in front of it should drop idle connections sooner than that; otherwise a request can go out on a connection the
  router is closing.
- Structured outputs, penalties, `min_tokens` and thinking budgets need an engine started with `--structured-outputs` or
  `--penalties` ([below](#structured-outputs-penalties-and-thinking-budgets)); otherwise they are answered with 400,
  naming the flag.
- Not supported, answered with 400: `tool_choice` `"required"` or a named tool, a function tool with `strict: true`
  (no tool-call grammar is served: send `false` or leave it out, on `/v1/responses` too), prompt logprobs
  (`prompt_logprobs`, `echo` with `logprobs`), and `min_new_tokens` on the OpenAI endpoints (use `min_tokens`).
- `tools` must be an array of function tools whose `name` is 1-128 characters of `[A-Za-z0-9_-]`, with an object
  `parameters` when given; `parallel_tool_calls` is `true`, `false` or null. Null `tools` and null `parameters` are the
  same as leaving them out. Anything else is a 400 naming the field.
- On `/v1/chat/completions` and `/v1/completions`, an unknown request field is answered with 400 naming it, never
  ignored. So is a field of the other endpoint (`prompt` on a chat request, `messages`, `tools` or `top_logprobs` on a
  completion). A field sent as null is unset, as everywhere, and accepted whatever its name. `model`, `user`,
  `safety_identifier`, `metadata`, `prompt_cache_key` and `prompt_cache_retention` are accepted and do not change
  the output; `store` is accepted only as `false` or null, since nothing is kept for later retrieval, and a chat
  request's `modalities` only as `["text"]` or null.
- Status codes: 400 for a request that cannot be served as sent (a field of the wrong type or out of range, a prompt
  longer than the context, a chat template variable the template never reads); 500 for an error inside the engine;
  503 once the engine has failed, with the reason on `/health`, and 503 for a full queue
  ([Scheduling](#scheduling-and-priority)).

## Scheduling and priority

Each engine schedules its own requests; the flags are in [CONFIGURATION.md](CONFIGURATION.md#scheduling). The default
is first come, first served, with no queue limit.

| Field or answer | Behaviour |
|---|---|
| `priority` (integer, on `/v1/chat/completions` and `/v1/completions`) | With `--enable-priority-scheduling`, a waiting request with a higher value starts first (`--schedule-low-priority-values-first`: a lower one), and a request without one starts last. With `--radix-eviction-policy priority`, the prefix cache keeps the prefixes of high-priority requests longer. Without either flag the field is refused with 400, since nothing would use it |
| A full queue | Past `--max-queued-requests` or `--max-queued-tokens` waiting on an engine, a request is answered 503 `{"detail": "The request queue is full."}`, with the header `x-trnrt-queue-full: 1`. The router passes it on and keeps routing to that engine; OpenAI clients retry a 503 |
| Displaced from a full queue | With priority scheduling, a request better than the worst one waiting takes its place. The displaced request gets 503 `The request is aborted by a higher priority request.` (as an error event if it streams). A request that has already generated tokens is never displaced |
| Preempted for priority | With priority scheduling, when every seat is taken, a waiting request whose priority beats a running one's by more than `--priority-scheduling-preemption-threshold` (10) takes that one's seat. The preempted request waits and later resumes from its cached prefix; its client sees only a pause |

## Statistics and the dashboard

| Endpoint | Where | Answer |
|---|---|---|
| `GET /v1/stats` | each engine | `gauges` (live: `kv_pages_used`, `kv_pages_total`, `running`, `waiting`, `seats`, `cap`, `kv_used_pct`, `preemptions`, `scheduling`, `prompt_cache`, `prod`, and `spec` under speculation); `windows` (`1m`, `5m`, `15m`, `start`, and `today` with the production log on: requests, RPM, TPM, prefix-cache hit %, output tok/s, TTFT, per-stream decode tok/s and end-to-end percentiles); `totals`; `series` (30 minutes of 10-s points); `recent` (the last 50 finished requests) |
| `GET /v1/stats` | the router | every engine's answer, as `{"engines": [{"url", "up", "stats"}], "router": ...}`; with `?engine=i`, engine i's alone, with a `router` block naming the engines |
| `GET /dashboard` | each engine, and the router | one self-contained page (no CDN) that draws `/v1/stats` every 2 s. The router's shows one engine at a time, with a link to each (`?engine=i`) |

The times are measured inside the engine, from when it receives a request (after the chat template and tokenization)
to its last token, so they exclude the client's network round trip. A choice that a `stop_regex` match ends is
recorded as a stop, here, in the production log and in `/metrics`, though the server ends it by aborting the engine
request; its last token is when the abort reaches the engine. A record holds counts and times, never a prompt or
an output. Like the rest of the router, these endpoints have no authentication.

## Sampling extras

These fields work on `/v1/chat/completions` and `/v1/completions`.

| Field | What it does |
|---|---|
| `n` | Up to 128 choices of one prompt, each its own engine request. The prefix cache computes the shared prompt once: the scheduler holds the other choices until they can resume from the first one's prompt checkpoint. Each choice has its `index`, streamed chunks included. `usage` counts the prompt once and every choice's output; `cached_tokens` is the fewest any choice read from the cache. A client that disconnects aborts every choice. |
| `best_of` | Accepted only equal to `n` (ranking extra candidates needs their logprobs, which no request returns). |
| `seed` with `n` | Choice i samples with `seed + i`, so the choices differ and each is reproducible. |
| `stop_regex` | A pattern or a list of up to 16, matched on the output text. The output ends at the end of the first match, the matched text included, with `finish_reason` `"stop"`. Each search reaches back about 2048 characters before the text already searched, so a match that starts further back is not found; a match may end anywhere after. With `min_tokens`, a match that ends among the first `min_tokens` output tokens is skipped and the output runs on to the next match, as for stop strings. Patterns are searched on the server's event loop, so their search time is bounded before they run, and a pattern or request that could take too long is refused with 400 naming why. Refused outright: nested or overlapping repeats (`(a+)+`, `a*a*`, `.+.*+x`), and a lookaround that can match more than one way or at more than one length (`(?=.*x)`, `(?=\s\|$)`; one of fixed length, such as `foo(?!bar)`, is served). Repeats that cannot take the same characters, such as `\w+@\w+` (the `@` between them), are served. Every other pattern has a cost, in units of the search time of `\w+@`, a single repeat, over the same text: its ways to match (alternations whose branches can start alike multiply them, as optional parts that can match the empty text do) times one plus the steps the matcher takes again at every character a repeat gives back (a part after the repeat that it could also take, a lookaround). A pattern may cost at most 16 units. A request may cost at most 32: its patterns' costs added up, times `n`, as each choice searches every pattern. For example, `.*The final answer is:` costs 21 and is refused; `(?s)<think>.*</think>` costs 9, so it is served with `n` up to 3 and refused with `n` 4 (36). Every pattern costs at least 1, so a request of more than 32 choices takes no `stop_regex`. |
| `include_stop_str_in_output`, `no_stop_trim` | Two names for one switch: keep the stop string, or the stop token's text, in the output. |
| `skip_special_tokens` | `false` keeps special tokens in the output text. |
| `stop_token_ids` | Tokens that end the request. The stop token (or EOS) is not part of the text. |

Every finished choice carries `matched_stop`: the stop string or `stop_regex` pattern that ended it, the token id
that did (EOS or a stop token), or `null` (a length).

## Responses API

`POST /v1/responses` serves the OpenAI Responses API, stateless. It is translated into a chat request, so the same
prompt, sampling and GLM parsers apply, and its output comes back as Responses items.

| Request field | Served as |
|---|---|
| `input` (a string, or message, `reasoning`, `function_call` and `function_call_output` items), `instructions` | the chat messages; an assistant turn's items join into one assistant message |
| `tools` (function tools), `tool_choice` | chat tools; `"auto"` and `"none"` (`"required"` and a named function are refused, as in chat) |
| `max_output_tokens`, `temperature`, `top_p`, `stream`, `parallel_tool_calls`, `session_id`, the chat sampling extras | the same chat fields |
| `reasoning.effort` | `reasoning_effort`: `"low"`, `"high"` or `"max"` for GLM-5.3-Flash, the served family's values otherwise, as in chat |
| `reasoning.summary` | a `summary_text` that mirrors the reasoning (there is no summarizer) |
| `include: ["reasoning.encrypted_content"]` | the reasoning text in the reasoning item's `encrypted_content`, not encrypted, so a client can send it back |

| Output | Item |
|---|---|
| reasoning | a `reasoning` item with `reasoning_text` content |
| the answer | a `message` item with one `output_text` part |
| each tool call | a `function_call` item; send its result back as `function_call_output` with its `call_id` |

A response cut off by `max_output_tokens` has status `"incomplete"`. `usage.output_tokens_details.reasoning_tokens`
counts the output tokens before `</think>`. Streamed, the events are `response.created`, `response.in_progress`, each
item's `response.output_item.added`, deltas and `.done` events, then `response.completed` (`response.incomplete`, or
`response.failed` on an engine error).

Nothing is stored. Refused with 400: `store: true`, `previous_response_id`, `background`, `truncation: "auto"`,
`max_tool_calls`, `top_logprobs`, `text.format` other than text, other `include` values, `reasoning` fields other than
`effort` and `summary`, `service_tier` other than `"auto"` or `"default"`, item references, non-text input parts and
tools other than functions. `metadata`, `user`, `safety_identifier` and `prompt_cache_key` are accepted and change
nothing: the prefix cache matches every prompt by its tokens, with no key. `GET`, `DELETE` and `cancel` of a response
answer 404. Unlike `/v1/chat/completions`, this endpoint ignores a field it does not know rather than refusing it,
so a misspelled field (`temprature`) is served as if absent: a field it cannot tell from a newer Responses field
is not refused. The chat fields it passes on are served or refused as on `/v1/chat/completions`.

## Anthropic Messages API

`POST /v1/messages` serves the Anthropic Messages API, and `POST /v1/messages/count_tokens` counts a request's input
tokens exactly as `/v1/messages` would render it (the same count `/tokenize` gives for the chat messages). Point an
Anthropic client at `base_url="http://<host>:8000"`.

| Request field | Served as |
|---|---|
| `system` (a string or text blocks), `messages` with `text`, `tool_use`, `tool_result` and `thinking` blocks | the chat messages: a user's tool results become tool messages in their place, an assistant's thinking its `reasoning_content` |
| `tools` (custom tools: `name`, `description`, `input_schema`), `tool_choice` `auto` / `none`, `disable_parallel_tool_use` | chat tools, `tool_choice`, `parallel_tool_calls: false` |
| `max_tokens` (required), `temperature`, `top_p`, `top_k`, `stop_sequences`, `stream`, `session_id` | the same chat fields; `stop` |
| `thinking` `{"type": "adaptive"}` or absent | GLM-5.3-Flash reasons as always |
| `output_config.effort` | `reasoning_effort`: `"low"`, `"high"` or `"max"` for GLM-5.3-Flash, the served family's values otherwise, as in chat |

The reply's content is a `thinking` block (with an empty `signature`), a `text` block and `tool_use` blocks.
GLM-5.3-Flash always reasons, so the `thinking` block comes back whether or not the request set `thinking`.
`stop_reason` is `end_turn`, `max_tokens`, `stop_sequence` (with `stop_sequence`) or `tool_use`. `usage.input_tokens`
counts the prompt tokens not read from the prefix cache and `cache_read_input_tokens` those that were, as Anthropic
splits them. Streamed, the events are Anthropic's: `message_start`, each block's `content_block_start`, deltas
(`thinking_delta`, `text_delta`, `input_json_delta`) and `content_block_stop`, then `message_delta` and `message_stop`.

Errors use Anthropic's shape, `{"type": "error", "error": {"type": "invalid_request_error", "message": ...}}`. Refused
with 400: `thinking` `{"type": "disabled"}` on GLM-5.3-Flash (its template cannot turn reasoning off; it becomes
`enable_thinking` false for a family whose template takes it), `{"type": "enabled"}` with
`budget_tokens` on an engine started without `--structured-outputs` (with it, the budget is enforced as
`thinking_token_budget`), `tool_choice` `any` and `tool` (a tool-call grammar for GLM's format is not built),
image and document blocks, `redacted_thinking`, a `tool_result` with `is_error` true (GLM's chat template cannot mark a
failed call; put the error in the result's content), server tools, `mcp_servers`, `container` and `context_management`,
and messages that end with an assistant message (a prefill): GLM's chat template closes that turn and opens a new
one, so the reply would be a fresh answer rather than its continuation, as `continue_final_message` would be on the
chat endpoint. `count_tokens` refuses it too.

## Tokenize and detokenize

`/tokenize` and `/detokenize` (also under `/v1`) do not run the model, and the router sends them to any live
engine.

| Endpoint | Request | Response |
|---|---|---|
| `/tokenize` | exactly one of `prompt` (a string, or a list of strings for a batch) or `messages` (with the chat fields `/v1/chat/completions` takes: `tools`, `tool_choice`, `chat_template_kwargs`, `reasoning_effort`); `add_special_tokens` (prompt only, default `true`); `return_token_strs` | `tokens`, `count`, `max_model_len`, and `token_strs` when asked |
| `/detokenize` | `tokens`: a list of token ids, or a list of such lists for a batch; `skip_special_tokens` (default `true`) | the text as `text` and as `prompt`, the same text |

A chat request is counted exactly as `/v1/chat/completions` would send it to the engine, rendered by the model's chat
template, so `count` is the prompt length that request would use against `--max-model-len`. Fields the chat endpoint
refuses that would change the rendering (`add_generation_prompt` false, `continue_final_message` true) are refused here
too.

```bash
curl -s localhost:8000/tokenize -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is the weather in Paris?"}]}'
```

## Generate

`/generate` (POST or PUT) is the native generation endpoint. It runs through the same engine path as `/v1/completions`: the same checks, stop strings, and a client
that disconnects aborts its request. The router routes it like a completion, by its prompt or its `session_id`.

| Request field | Meaning |
|---|---|
| `text` or `input_ids` | One prompt (a string, or a list of token ids), or a batch (a list of either). Exactly one of the two. |
| `sampling_params` | `max_new_tokens` (default 128), `temperature`, `top_p`, `top_k`, `min_p`, `stop`, `stop_token_ids`, `ignore_eos`, `sampling_seed`; with `--structured-outputs`, `json_schema`, `regex`, `ebnf` and `min_new_tokens`; with `--penalties`, `frequency_penalty`, `presence_penalty` and `repetition_penalty`. A batch may send one object per prompt. Defaults come from the checkpoint's `generation_config.json`, as on the OpenAI routes. |
| `stream` | Server-sent events, then `data: [DONE]`. Each event carries the output so far: `text`, `output_ids` and `meta_info`. A batch's events also carry their prompt's `index`. |
| `return_logprob`, `top_logprobs_num` (0 to 20), `return_text_in_logprobs` | Output-token logprobs in `meta_info`. |
| `logprob_start_len` | `-1` (or absent) only, when `return_logprob` is set. |
| `rid` | The request's id, which `/abort_request` names. A batch's ids are `rid_0`, `rid_1`, ..., or a list of one per prompt. A rid already running is refused. |
| `session_id` | As on the OpenAI routes: the router pins the session to one engine. |
| `return_prompt_token_ids` | Adds `prompt_token_ids` to the response. |
| `log_metrics` | `false` leaves the request out of `/metrics`, `/v1/stats` and the production log (`TRNRT_PROD_DIR`), as the `/health_generate` probe is. |
| `no_logs` | `true` keeps the request's record out of the production log alone; it is still counted in `/metrics` and `/v1/stats`. |

The response is one object for one prompt and a list for a batch:

| Field | Value |
|---|---|
| `text` | The output, cut before a stop string. The stop token that ends the request (EOS or a `stop_token_ids` entry) is not part of it, as on `/v1/completions`. |
| `output_ids` | The output token ids. |
| `meta_info.id` | The rid. |
| `meta_info.finish_reason` | `{"type": "stop", "matched": <stop string or token id>}`, `{"type": "length", "length": n}`, `{"type": "abort", "message": "Aborted"}`, or `null` while a stream runs. |
| `meta_info.prompt_tokens`, `completion_tokens`, `cached_tokens` | Token counts; `cached_tokens` is the prompt tokens resumed from the prefix cache. |
| `meta_info.num_retractions`, `e2e_latency` | Times the request was preempted; seconds from arrival to finish. |
| `meta_info.output_token_logprobs` | With `return_logprob`: `[logprob, token_id, text or null]` per output token. |
| `meta_info.output_top_logprobs` | With `top_logprobs_num` > 0: a list of `[logprob, token_id, text or null]` per output token. |
| `meta_info.input_token_logprobs`, `input_top_logprobs` | Always `[]`: prompt logprobs are not computed. |

Guided decoding (`json_schema`, `regex`, `ebnf`), `min_new_tokens` and the penalties are served as on the OpenAI
routes, by an engine started with `--structured-outputs` or `--penalties`
([below](#structured-outputs-penalties-and-thinking-budgets)); otherwise they are answered with 400, naming the flag.

Answered with 400, naming the field: prompt logprobs (`logprob_start_len` >= 0 with `return_logprob`); in
`sampling_params`, `n` > 1, `structural_tag`, `stop_regex`, `no_stop_trim`, `skip_special_tokens` false,
`spaces_between_special_tokens` false, `logit_bias`, `stream_interval` or `beam_width` other than 1, and
`custom_params`; and multimodal input, LoRA, hidden states, `priority`, `session_params` and the other
request fields this server does not serve. An unknown `sampling_params` key is refused too.
Each is accepted at its neutral value.

```bash
curl -s localhost:8000/generate -H 'Content-Type: application/json' \
  -d '{"text": "The capital of France is", "sampling_params": {"max_new_tokens": 16, "temperature": 0}}'
```

## Info and admin endpoints

The `get_` forms are served too. The router answers each from one engine or from
all of them:

| Endpoint | Engine answer | Router |
|---|---|---|
| `GET /model_info`, `/get_model_info` | `model_path` (as passed to `--model`), `served_model_name`, `is_generation`, `preferred_sampling_params` (the checkpoint's defaults), `reasoning_parser` and `tool_call_parser` (the served family's parsers: `glm45` and `glm47` for GLM-5.3-Flash and GLM-5.3, `qwen3` and `qwen3_coder` for Qwen3.8-27B, `deepseek_v41` for both with DeepSeek-V4.1-Flash, `ergo` for both with Amazon Ergo; [MODELS.md](MODELS.md)), `model_type`, `architectures` | The first live engine |
| `GET /server_info`, `/get_server_info` | The engine's configuration (every `EngineConfig` field), `tp_size`, `dp_size`, `context_length`, `preset`, `version`, `startup_seconds`, and `internal_states` (its `/get_load` entry) | The first answer, with `dp_size` the number of engines and `internal_states` one entry per engine |
| `GET /get_load` | `[{dp_rank, num_reqs, num_running_reqs, num_waiting_reqs, num_tokens, num_pending_tokens, token_usage, ts_tic}]`: `num_tokens` is the KV tokens in use plus the waiting requests' tokens | Every engine's entry, `dp_rank` its index |
| `GET /health_generate` | 200 once a step ends after a one-token probe is sent (the probe itself on an idle engine); 503 if none ends within 20 s, or once the engine failed. A full waiting queue (`--max-queued-requests`, `--max-queued-tokens`) refuses the probe as it would any request: the engine is serving others, so once a step ends the answer is 200 `{"status": "ok", "busy": true}`. The probe is not counted in `/metrics` | Every engine: 200 `"ok"` or `"degraded"` while any generated, 503 `"down"` when none did, naming the engines down; a busy engine counts as one that generated, and `busy` names it. An engine's 503 counts toward the router's `down_after`, as a stalled `/health` does, rather than marking it down at once |
| `POST /abort_request` | `{"rid": ...}` aborts that request (an exact match); `{"abort_all": true}` aborts every request. The aborted request answers with its output so far and finish reason `abort`. 200 whether or not the rid runs | Every engine: only the one holding the rid has it. 200 once any engine took it |
| `GET` or `POST /flush_cache` | Drops the prefix cache (device pages, state checkpoints and the host-memory tier), only while no request runs or waits. `?timeout=<s>` (default 0) waits up to that long for the engine to be idle. 200 when flushed, 400 with the reason when not. A client that goes away while its flush waits withdraws it: the cache is not dropped later, and the next `/flush_cache` is not refused as another in progress | Every engine; 200 only when all flushed. The router also forgets a flushed engine's prefixes. An engine with no answer after `timeout` plus the health timeout is named "no answer" in the 400. A client that goes away closes the router's requests to the engines, which withdraws their waiting flushes, and the router forgets every engine's prefixes, as it cannot tell which engines flushed first |

None of these returns a secret or a host path the operator did not pass.

## Structured outputs, penalties and thinking budgets

Each needs graphs that take inputs from the host. An engine serves them only when started with the flag
([CONFIGURATION.md](CONFIGURATION.md#structured-outputs-penalties-and-thinking-budgets)).

| Field | Flag | Behaviour |
|---|---|---|
| `response_format` `{"type": "json_object"}` | `--structured-outputs` | a JSON object (the schema `{"type": "object"}`) |
| `response_format` `{"type": "json_schema", "json_schema": {"schema": ...}}` | `--structured-outputs` | JSON matching the schema |
| `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar`; `structured_outputs` `{json, regex, choice, grammar, json_object}` | `--structured-outputs` | a schema, a regular expression, one of the strings, an EBNF grammar |
| `/generate` `sampling_params` `json_schema` (a string), `regex`, `ebnf` | `--structured-outputs` | the same |
| `min_tokens` | `--structured-outputs` | no end-of-sequence or `stop_token_ids` id among the first `min_tokens` tokens; a stop string that ends among them does not end the request |
| `thinking_token_budget` | `--structured-outputs` | at most this many reasoning tokens after `<think>`; then `</think>` is forced |
| `repetition_penalty`, `frequency_penalty`, `presence_penalty` | `--penalties` | repetition over prompt and output tokens, frequency and presence over the output |

- One constraint per request. Two (say `response_format` and `regex`) are refused with 400.
- Guided decoding uses [xgrammar](https://github.com/mlc-ai/xgrammar), an optional dependency:
  `pip install 'trnrt[grammar]'`. Without it, guided requests are answered with 400.
- GLM-5.3-Flash reasons first. The constraint applies to the answer after `</think>`, not to the reasoning.
- Logprobs stay the raw model's, before the mask and the penalties.
- A request with penalties, a grammar, or a thinking budget near its end waits for its newest token before each step,
  so it gives up the overlap of host and device work; the requests beside it keep it. A build with dynamic speculation
  stops speculating while a request that uses any of these runs; the latency build refuses them.
- If a grammar can continue only with text no token spells, the request ends there with `finish_reason` `"stop"`, and a
  warning is logged.
