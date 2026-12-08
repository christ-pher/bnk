# OpenAI Responses API

`POST /v1/responses` takes OpenAI's Responses API (the one Codex CLI speaks) on top of the same chat path as
`/v1/chat/completions`: the request is translated to chat messages and tools, the model runs exactly as it does for
any other client, and the result goes back as Responses output items or the API's typed stream events.
`serve/responses.py` does the translation; `tests/test_responses.py` checks it without a model.

## Codex CLI

```toml
# ~/.codex/config.toml
model = "Qwen4-35B-A3B"            # any id: bnk serves the model it loaded
model_provider = "bnk"
model_reasoning_effort = "high"    # low / medium / high / xhigh, mapped to the model's own levels
show_raw_agent_reasoning = true    # optional: show the model's thinking (bnk sends raw reasoning, no summaries)

[model_providers.bnk]
name = "bnk"
base_url = "http://<machine>:8080/v1"
wire_api = "responses"
env_key = "BNK_API_KEY"            # only when the server requires API keys
```

Checked with Codex CLI 0.172 against Qwen4-35B-A3B: a multi-step edit-and-test task (exec_command), an image read
through `view_image`, and sub-agents (the namespaced `multi_agent_v1` tools: spawn, wait, close). Codex prints
"Model metadata for ... not found": harmless, it falls back to defaults.

## What is supported

| Request | Handling |
|---|---|
| `input`: a string, or items | `message` (user / system / developer / assistant; `input_text`, `input_image` as a URL or data URL), `reasoning`, `function_call`, `function_call_output` (text, or parts with images), `custom_tool_call(_output)`, `local_shell_call(_output)` |
| `instructions` | a leading system message (not carried over by `previous_response_id`, as in OpenAI's API) |
| `tools` | `function`; `namespace` (each inner tool shown to the model as `<namespace>.<name>`, called back with its own `name` and a `namespace` field); `custom` (a function taking `{"input": string}`, with the grammar in its description; called back as a `custom_tool_call`); `local_shell`. Hosted tools (`web_search`, `file_search`, `code_interpreter`, ...) are left out: the model never sees them |
| `tool_choice` | `none` hides the tools; anything else is `auto` |
| `reasoning.effort` | as `reasoning_effort` on the chat endpoint (`none` turns thinking off) |
| `max_output_tokens`, `temperature`, `top_p` | as on the chat endpoint (also bnk's own `top_k`, `min_p`, `draft`, ...) |
| `previous_response_id`, `store` | stored responses (default `store: true`) are kept in memory, the 512 most recent or 256 MiB, and gone on restart; `GET` / `DELETE /v1/responses/{id}` |
| `include: ["reasoning.encrypted_content"]` | the reasoning text also goes in `encrypted_content` (base64, **not** encrypted), so clients that send back only that field keep the model's reasoning across turns |

Output: a `reasoning` item (the raw thinking in `content` as `reasoning_text`; `summary` stays empty), a `message`
item, then one item per tool call. `status` is `incomplete` (`max_output_tokens`) when the budget ran out. `usage`
has `input_tokens_details.cached_tokens` (the prompt tokens the engine reused) and
`output_tokens_details.reasoning_tokens`. Streaming sends `response.created`, `response.in_progress`,
`response.output_item.added` / `.done`, `response.content_part.added` / `.done`, `response.reasoning_text.delta` /
`.done`, `response.output_text.delta` / `.done`, `response.function_call_arguments.delta` / `.done`,
`response.custom_tool_call_input.delta` / `.done`, then `response.completed` (or `response.incomplete`, or
`response.failed` after an error), each with a `sequence_number`.

Not supported (400): `background`, `conversation` (the Conversations API), `item_reference`, `input_file`, image
`file_id`s. Ignored: `text.format` (structured output; the chat endpoint has no `response_format` either),
`parallel_tool_calls` (the model may always call several), `truncation`, `prompt_cache_key` (the engine's own prefix
reuse already applies).
