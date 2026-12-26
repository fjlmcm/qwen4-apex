# Qwen4-Apex HTTP API Reference

[Quickstart](../README.md#quickstart) · [Usage Guide](usage.md) · [Decision Engine](#native-0-decode-decision-engine-post-v1decide) · [Streaming](#streaming) · [Errors](#errors)

One server loads one model. Use `http://127.0.0.1:8000/v1` as the OpenAI base URL and `http://127.0.0.1:8000` for Anthropic. Send JSON with `Content-Type: application/json`.

## Routes

| Method and path | Purpose |
| --- | --- |
| `GET /v1/models` | List the primary model ID first, then accepted aliases |
| `GET /v1/models/{id}` | Look up one model ID |
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming, tools, `<think>` reasoning, GPU JSON Schema bitmask) |
| `POST /v1/completions` | Raw text completion |
| `POST /v1/messages` | Anthropic Messages API |
| **`POST /v1/decide`** | **Native `0-decode` calibrated classification / moderation / routing with `<0.05 ms` System-2 `<think>` cascade** |
| `GET /v1/status` | Inspect context size, physical KV pool capacity, throughput, and active requests |
| `GET /metrics` | Prometheus metrics |
| `GET /health` | Model, backend, and readiness status |
| `GET /ready` | Readiness probe (`200` when ready, `503` while draining) |

When authentication is enabled (`LOOPY_API_KEY` or `--api-key`), send `Authorization: Bearer <key>` or `x-api-key: <key>` to `/v1/*` and `/metrics`.

## Native `0-Decode` Decision Engine (`POST /v1/decide`)

Instead of generating prose JSON tokens, `POST /v1/decide` runs a single packed prefill pass (sharing your cached rubric/policy prefix via radix KV cache), extracts exact calibrated softmax probabilities across your allowed `labels` in **0 decode steps**, and optionally escalates low-confidence items into a System-2 `<think>` chain via `<0.05 ms` state rollback.

### Request Body

```json
{
  "system_policy": "You are a strict moderation engine. Classify messages as PASS, REJECT, or GRAY_REVIEW.",
  "input": "Click http://free-crypto-win.biz and enter your bank PIN to claim $10,000!",
  "labels": ["PASS", "REJECT", "GRAY_REVIEW"],
  "cascade_threshold": 0.90,
  "cascade_max_tokens": 128
}
```

### Response Body

```json
{
  "decision": "REJECT",
  "confidence": 0.9987,
  "probabilities": {"PASS": 0.0004, "REJECT": 0.9987, "GRAY_REVIEW": 0.0009},
  "calibration": {"label_mass": 0.9991, "escalated": false},
  "usage": {"prompt_tokens": 131, "cached_tokens": 99, "completion_tokens": 0}
}
```

## Chat Completions & GPU JSON Schema Enforcement

- **Sampling (`temperature > 0`)**: Fully supported across both single-stream (`C=1` lossless sharpened-topK $p/q$ DFlash2 & MTP) and continuous batching (`C=1..128` GPU L2 multinomial/top-k/top-p/min-p/repetition/frequency/presence penalty sampler).
- **Strict JSON Schema**: Supply `response_format: {"type": "json_schema", "json_schema": {...}}` on `/v1/chat/completions` to enforce 100% valid structured output via GPU-resident vocab bitmasking.
- **Response headers**: Non-streaming responses include `x-loopy-ttft-ms` and `x-loopy-decode-tok-s`.

### Defaults and Limits

| Field | Default | Behavior |
| --- | --- | --- |
| `max_tokens` | `2048` (`8192` via `deploy_local_gpu.sh`) | Positive output limit (`max_completion_tokens` also accepted) |
| `temperature` | `0` | Greedy by default (`0..2` OpenAI, `0..1` Anthropic) |
| `top_p` | `0.95` | Range `0..1` |
| `top_k` | `64` | Nonnegative integer (`0` disables cutoff) |
| `seed` | fixed | Unsigned 64-bit RNG seed (deterministic greedy & reproducible sampling) |
| `stream` | `false` | Set `true` for SSE streaming |

## Streaming

- **OpenAI SSE**: Pass `"stream": true` (optionally `"stream_options": {"include_usage": true}`). Stream terminates with `[DONE]`.
- **Anthropic SSE**: Standard `message_start`, `content_block_*`, `message_delta`, `message_stop` events.

## Errors

| HTTP | Meaning |
| --- | --- |
| `400` | Invalid JSON, sampling parameters, or prompt exceeding `--ctx-size` |
| `401` | Missing or invalid API key |
| `404` / `405` | Unknown model ID or route |
| `429` | Request queue full (`--max-queue`, default 64) |
| `500` / `503` | Engine error or draining |
| `504` | Request exceeded `--timeout-secs` (default `300`) |
