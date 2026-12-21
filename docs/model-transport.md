# Choose the model transport

Both HexaShell and ORA support a signed-in Codex CLI or an OpenAI-compatible Chat Completions API. Both run `gpt-6-astra` with high reasoning effort and retain the benchmark's prompts, seed files and budgets. Choose a transport before opening a results directory. For the closest comparison, use the same transport across the methods and keep the choice fixed for each learning and evaluation series.

## Codex CLI

```bash
export PEGS_MODEL_TRANSPORT=codex
```

Sign in with an authorized account that has access to the required model. Follow the method guide for any additional setup. This is the default transport and the one used in the original pilot.

## OpenAI-compatible API

Set the base URL up to the version prefix and provide a key in your local shell. For example, a base ending at `/v1` lets the client construct `/v1/chat/completions`. Use the API provider's own endpoint and credential.

```bash
export PEGS_MODEL_TRANSPORT=api
export PEGS_API_BASE_URL=https://provider.example/v1
read -r -s -p 'API key: ' PEGS_API_KEY
export PEGS_API_KEY
```

Use the same launch commands from the [operator handoff](start-here.md). The API must accept non-streaming Chat Completions with image inputs, function tools, the model ID `gpt-6-astra`, and `reasoning_effort=high`. A direct HTTP run sends the agent's allowed observations to the provider you configured. Confirm the provider and model with the experiment owner before formal runs. First check one episode for image delivery, tool execution, and usage. The same setting also applies to HexaShell skill drafting.

Keep credentials in the operator's shell and outside result archives. The metrics and skill manifests record the selected transport. Use a separate output root when switching transports. Record the provider in the handoff, since reported token and cache accounting and inference time can differ between transports.
