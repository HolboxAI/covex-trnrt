# TrnRT documentation

| Guide | |
|---|---|
| [AWS.md](AWS.md) | Get a `trn2.48xlarge`, prepare the host, Neuron references |
| [DEPLOY.md](DEPLOY.md) | Build the image, build the compile cache, serve: every step and what it needs |
| [MODELS.md](MODELS.md) | The models, their support level, what each is checked against on CPU and what it still needs |
| [API.md](API.md) | The OpenAI-compatible endpoints, request fields, reasoning, tool calls, status codes |
| [CONFIGURATION.md](CONFIGURATION.md) | Every `serve` flag, the batch 4, 8 and 12 configurations, the `mtp-*` presets, environment variables |
| [AGENTX.md](AGENTX.md) | MTP speculative decoding: the preset for each concurrency, running and scoring an AgentX point, the benchmark mode |
| [RESULTS.md](RESULTS.md) | Benchmarks: AgentX, long prompts, cost, methodology |
| [benchmarks/](../benchmarks/README.md) | The recipe for the comparison with H100 and H200 (AgentX and 8K/1K): builds, serve and client scripts, scorers, accuracy checks |
| [MEGAKERNELS.md](MEGAKERNELS.md) | How the decode megakernels work, and the rules every kernel follows |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Repository map, request path, compile pipeline, adding a model family |
| [DEVELOPMENT.md](DEVELOPMENT.md) | Tests, lint, CI and releases |
| [KNOWN_ISSUES.md](KNOWN_ISSUES.md) | Verification status and known limits |
