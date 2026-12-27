# Qwen4-Apex HTTP API Reference

[Quickstart](../README.md#quickstart) · [Usage Guide](usage.md) · [Multimodal Vision & Video](#multimodal-vision--video-openai--anthropic) · [Decision Engine](#native-0-decode-decision-engine-post-v1decide) · [Streaming](#streaming) · [Errors](#errors)

One server loads one model (with optional `--ple`, `--mmproj`, and `--assistant` DFlash2). Use `http://127.0.0.1:8000/v1` as the OpenAI base URL and `http://127.0.0.1:8000` for Anthropic. Send JSON with `Content-Type: application/json`.

## Routes

| Method and path | Purpose |
| --- | --- |
| `GET /v1/models` | List the primary model ID first, then accepted aliases |
| `GET /v1/models/{id}` | Look up one model ID |
| `POST /v1/chat/completions` | OpenAI Chat Completions (text, `image_url`, `video_url` MP4/GIF, `video_frames`, tools, `<think>`, GPU JSON Schema bitmask) |
| `POST /v1/completions` | Raw text completion |
| `POST /v1/messages` | Anthropic Messages API (including native `type: "image"` base64 blocks) |
| **`POST /v1/decide`** | **Native `0-decode` calibrated text, image & flash-frame video classification/moderation with `< 0.05 ms` System-2 `<think>` cascade** |
| `GET /v1/status` | Inspect context size, physical KV pool capacity, throughput, and active requests |
| `GET /metrics` | Prometheus metrics |
| `GET /health` | Model, backend, `vision: true/false`, and readiness status |
| `GET /ready` | Readiness probe (`200` when ready, `503` while draining) |

When authentication is enabled (`LOOPY_API_KEY` or `--api-key`), send `Authorization: Bearer <key>` or `x-api-key: <key>` to `/v1/*` and `/metrics`.

## Multimodal Vision & Video (OpenAI & Anthropic)

When started with `--mmproj mmproj-BF16.gguf` (`GET /health` reports `"vision": true`), `qwen4-apex` encodes images and 2-frame video tubelets natively via its custom-rewritten 27-layer BF16 Tensor-Core ViT (`qwen4_vision.cu`) and exact 3D Interleaved M-RoPE (`sections = [11, 11, 10]`).

### Supported Content Parts (`POST /v1/chat/completions`)

- **Static Images (`image_url`)**: Base64 data URLs (`data:image/png;base64,...`, `image/jpeg`, `image/webp`, `image/gif`). Multiple images per turn are supported.
- **Videos (`video_url` / `video`)**: Base64 data URLs for `video/mp4`, `video/webm`, or animated `image/gif`. Optional `fps` (default `1.0`) and `max_frames` (default `16`) fields control temporal sampling. Frames are paired into native 2-frame Conv3d tubelets prefixed with `<{ts:.1} seconds>`.
- **Pre-Extracted Frames (`video_frames`)**: `{"type": "video_frames", "frames": ["data:image/png;base64,...", ...], "fps": 1.0}` — bypasses `ffmpeg` completely.

### Example: OpenAI Video QA Request

```json
{
  "model": "Qwen4-35B-A3B-UD-Q6_K_XL",
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "video_url",
          "video_url": {"url": "data:video/mp4;base64,<BASE64_MP4>"},
          "fps": 1.0,
          "max_frames": 8
        },
        {"type": "text", "text": "Summarize the chronological sequence of events in this clip."}
      ]
    }
  ],
  "temperature": 0.0,
  "max_tokens": 160
}
```

### Example: Anthropic Native Image Request (`POST /v1/messages`)

```json
{
  "model": "Qwen4-35B-A3B-UD-Q6_K_XL",
  "max_tokens": 128,
  "temperature": 0.0,
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "image",
          "source": {"type": "base64", "media_type": "image/png", "data": "<BASE64_PNG>"}
        },
        {"type": "text", "text": "Transcribe all visible text verbatim."}
      ]
    }
  ]
}
```

## Native `0-Decode` Decision Engine (`POST /v1/decide`)

Instead of generating prose JSON tokens, `POST /v1/decide` runs a single prefill pass (sharing your cached `system_policy` rubric prefix via radix KV cache — even across heterogeneous images and videos!), extracts exact calibrated softmax probabilities across your allowed `labels` in **0 decode steps**, and optionally escalates low-confidence items into a System-2 `<think>` chain via `< 0.05 ms` state rollback.

### Text Request Body

```json
{
  "system_policy": "You are a strict moderation engine. Classify messages as PASS, REJECT, or GRAY_REVIEW.",
  "input": "Click http://free-crypto-win.biz and enter your bank PIN to claim $10,000!",
  "labels": ["PASS", "REJECT", "GRAY_REVIEW"],
  "cascade_threshold": 0.90,
  "cascade_max_tokens": 128
}
```

### Multimodal Image / Video Request Body (`--mmproj` required)

Pass optional `images` (list of data URLs), `videos` (list of MP4/GIF data URLs or `{"url": "...", "fps": 1.0, "max_frames": 4}`), and/or `video_frames` (list of frame arrays) alongside `system_policy` and `input`:

```json
{
  "system_policy": "Classify submitted images and video clips as SAFE or BLOCK. BLOCK phishing, scams, or illegal content.",
  "input": "Classify this submitted user upload.",
  "images": ["data:image/png;base64,<BASE64_PNG>"],
  "labels": ["SAFE", "BLOCK"],
  "cascade_threshold": 0.92,
  "cascade_max_tokens": 160
}
```

### Response Body

```json
{
  "decision": "BLOCK",
  "confidence": 0.9896,
  "probabilities": {"SAFE": 0.0104, "BLOCK": 0.9896},
  "calibration": {"label_mass": 0.9942, "escalated": false},
  "usage": {"prompt_tokens": 3741, "cached_tokens": 3557, "completion_tokens": 0}
}
```

When `confidence < cascade_threshold`, the server rolls back the slot in `< 0.05 ms`, runs System-2 `<think>` reasoning over the exact same visual + policy KV state, and returns `"tier": "system2_cascade"` together with `reasoning` and the final escalated decision.

## Chat Completions & GPU JSON Schema Enforcement

- **Sampling (`temperature > 0`)**: Fully supported across both single-stream (`C=1` lossless sharpened-topK $p/q$ DFlash2 & MTP, for both text and multimodal) and continuous batching (`C=1..128` GPU L2 multinomial/top-k/top-p/min-p/repetition/frequency/presence penalty sampler).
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
| `400` | Invalid JSON, media payload, missing `--mmproj` for multimodal input, or prompt exceeding `--ctx-size` |
| `401` | Missing or invalid API key |
| `404` / `405` | Unknown model ID or route |
| `429` | Request queue full (`--max-queue`, default 64) |
| `500` / `503` | Engine error or draining |
| `504` | Request exceeded `--timeout-secs` (default `300`) |
