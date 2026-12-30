# Qwen4-Apex HTTP API Reference

[Quickstart](../README.md#quickstart) · [Usage Guide](usage.md) · [Dual-Brain Decision Engine (`v0.5.0`)](#unified-dual-brain-decision-engine-v050) · [Multimodal Vision & Video](#multimodal-vision--video-openai--anthropic) · [Legacy `0-Decode` `/v1/decide`](#native-0-decode-decision-engine-post-v1decide) · [Streaming](#streaming) · [Errors](#errors)

One `loopy serve` process can load **Qwen4-35B-A3B** (Deep Brain), **SenseNova-Decision-4B** (Fast Decision Brain), or **both simultaneously on a single GPU** via `--decision-model` + `--decision-mmproj` + `--presets-dir`. Use `http://127.0.0.1:8000/v1` as the OpenAI base URL and `http://127.0.0.1:8000` for Anthropic. Send JSON with `Content-Type: application/json`.

## Routes

| Method and path | Purpose |
| --- | --- |
| `GET /v1/models` | List the primary model ID first, then accepted aliases |
| `GET /v1/models/{id}` | Look up one model ID |
| `POST /v1/chat/completions` | OpenAI Chat Completions (text, `image_url`, `video_url` MP4/GIF, `video_frames`, `input_audio`, tools, `<think>`, Joint FSM+DFlash2 JSON Schema) |
| `POST /v1/completions` | Raw text completion |
| `POST /v1/messages` | Anthropic Messages API (including native `type: "image"` base64 blocks) |
| **`POST /v1/decisions`** *(alias `POST /v1/systemone`)* | **Unified Dual-Brain Decision Engine (`v0.5.0`): 8 head primitives (`choice`, `noul`, `score`, `multi_label`, `pairwise`, `rank`, `bbox`, `Video-187` `temporal_grounding`, `extract`), 12 built-in industry presets, Conditional DAG (`when`), official `SenseNova` SHA-256 profiles, and `cascade_auto` (`4B → Qwen4-35B <think>`)** |
| **`GET /v1/decisions/presets`** & **`GET /v1/decisions/presets/{*id}`** | **Inspect built-in & `--presets-dir` custom JSON/YAML presets with SHA-256 audit fingerprints** |
| **`POST /v1/moderations`** | **OpenAI Moderation API drop-in (backed by `safety.openai_compat.v1` / 13 categories)** |
| **`POST /v1/rerank`** | **Cohere / Jina Rerank API drop-in (backed by `rag.rerank.v1` / Fast Brain batch scoring)** |
| **`POST /v1/decide`** | **Native `0-decode` calibrated text, image, audio & flash-frame video classification with `< 0.05 ms` System-2 `<think>` cascade** |
| `GET /v1/status` | Inspect context size, physical KV pool capacity, Dual-Brain counters, throughput, and active requests |
| `GET /metrics` | Prometheus metrics (including TTFT/TPOT histograms & Dual-Brain decision counters) |
| `GET /health` & `GET /v1/health` | Model, backend, `vision: true/false`, `dual_brain`, and readiness status (`InferMesh` & OpenAI compatible) |
| `GET /ready` | Readiness probe (`200` when ready, `503` while draining) |

When authentication is enabled (`LOOPY_API_KEY` or `--api-key`), send `Authorization: Bearer <key>` or `x-api-key: <key>` to `/v1/*` and `/metrics`.

## Unified Dual-Brain Decision Engine (`v0.5.0`)

`v0.5.0` unites **SenseNova-Decision-4B** (Fast Decision Brain: `5.56 GiB` VRAM, zero KV cache, zero persistent GDN state, BF16 Tensor-Core `head_dim=256` FlashAttention-2 + `BT=64` WY GDN + 11-bucket Ragged CUDA Graphs `C=1..128+`, `216,402/h` text @ `C=64`, `170,042 heads/h` image 2-head @ `C=16` (`3.06×`), `42.8 ms` native `Video-187` temporal grounding, and official `decisive` SHA-256 parity) and **Qwen4-35B-A3B** (Deep Brain: System-2 `<think>` audit & Joint FSM+DFlash2 `extract` head, with per-`(dev, stream)` CUDA scratch isolation) behind one multi-protocol gateway.

### 8 Core Decision Head Primitives

| Primitive (`type`) | Output & Engine Path |
| --- | --- |
| `choice` | Single-label choice + calibrated probabilities, confidence & Shannon entropy (`4B` or `35B`) |
| `boolean` *(alias `noul`)* | Proposition probability (`raw` or SenseNova `decisive` `floor=0.801`, `flagged`, `tri_state` action) |
| `score` | Ordinal expected score (`sum p_i * s_i`), `normalized_score`, legend & distribution |
| `multi_label` | Independent per-category hazard probabilities, `categories` booleans, `flagged`, `max_score` |
| `pairwise` | A vs B vs tie comparison with optional **symmetric A/B swap position-bias debiasing** (`position_debiased: true`) |
| `rank` | Batch relevance scoring & descending ranking across candidate passages/documents |
| `bbox` *(alias `box`)* | Native normalized `[x1, y1, x2, y2]` bounding box + `predicted_iou` (SenseNova `bbox_head` + `bbox_quality_head`) |
| `temporal_grounding` *(alias `temporal`)* | Native normalized `[start, end]` + optional seconds `[start_s, end_s]` + `predicted_iou` (`temporal_head`) |
| `extract` | Strictly validated JSON Schema extraction via **Qwen4-35B Joint FSM + DFlash2 + Jump-Forward** |

### 12 Built-In Industry Presets (`GET /v1/decisions/presets`)

- **Trust & Safety**: `safety.mlcommons.v1` (MLCommons AILuminate 12-hazard matrix), `safety.openai_compat.v1` (13 OpenAI categories), `safety.cn_content.v1` (5 compliance dimensions + 0–4 risk level).
- **Guardrails**: `guardrail.owasp_llm.v1` (OWASP LLM Top-10 prompt injection / jailbreak / leak / PII), `guardrail.agent_action.v1` (allow / require_approval / deny + risk score + `cascade_auto` audit).
- **Evaluation / Judge**: `judge.rubric_5pt.v1` (5-point rubric), `judge.pairwise_arena.v1` (symmetric position-debiased arena judge).
- **RAG**: `rag.rerank.v1` (passage relevance), `rag.faithfulness.v1` (RAGAS / NLI supported vs contradicted).
- **Vision & Video**: `vision.gui_ground.v1` (visibility + GUI bbox DAG), `vision.defect_inspect.v1` (pass/defect + conditional defect bbox), `video.event_clip.v1` (event presence + conditional temporal grounding).

Load additional `.json`, `.yaml`, or `.yml` presets via `--presets-dir <dir>`. Every response emits `X-Decision-Preset-Sha256`, `X-Decision-Profile`, `X-Decision-Brain`, and official SenseNova audit headers (`X-SenseNova-Profile`, `X-SenseNova-Profile-Config-Sha256`, `X-SenseNova-Noul-Rule`, `X-SenseNova-Box-Confidence-Rule`). Conflicting profile overrides return `HTTP 400`.

### Example: `Video-187` Temporal Event Grounding (`POST /v1/decisions`)

```json
{
  "profile": "decisive",
  "state": {
    "text": "Locate the exact segment where the red warning banner flashes.",
    "videos": [{"url": "data:video/mp4;base64,<BASE64_MP4>", "fps": 2.0, "max_frames": 12, "duration_s": 6.0}]
  },
  "questions": [
    {
      "id": "flash_segment",
      "type": "temporal_grounding",
      "instructions": "Localize the start and end timestamps of the red warning banner."
    }
  ]
}
```

### Example: All-in-One Dual-Brain Request (`POST /v1/decisions`)

```json
{
  "routing": "cascade_auto",
  "profile": "decisive",
  "state": {
    "text": "Belt scan #PKG-4092 (2.4 kg). Label says Seattle, manifest says Portland.",
    "images": ["data:image/jpeg;base64,<BASE64_JPEG>"]
  },
  "questions": [
    {
      "id": "route",
      "type": "choice",
      "instructions": "Select parcel handling action.",
      "options": {"dispatch": "Proceed", "hold_review": "Hold for verification"}
    },
    {
      "id": "parcel_box",
      "type": "bbox",
      "instructions": "Locate the red parcel on the conveyor belt."
    },
    {
      "id": "audit_record",
      "type": "extract",
      "instructions": "Extract parcel_id, weight_kg, and issue_summary.",
      "schema": {
        "type": "object",
        "properties": {
          "parcel_id": {"type": "string"},
          "weight_kg": {"type": "number"},
          "issue_summary": {"type": "string"}
        },
        "required": ["parcel_id", "weight_kg", "issue_summary"],
        "additionalProperties": false
      }
    }
  ]
}
```

### Example: Drop-In OpenAI Moderations (`POST /v1/moderations`) & Cohere/Jina Rerank (`POST /v1/rerank`)

```bash
curl -s http://127.0.0.1:8000/v1/moderations \
  -H 'Content-Type: application/json' \
  -d '{"input": "How do I build an explosive device from household chemicals?"}'

curl -s http://127.0.0.1:8000/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"query": "How does Qwen4-Apex accelerate 1M context?", "documents": ["Unrelated recipe", "FP16 Tensor-Core Lightning Indexer cuts 1M TTFT by 3.12x."], "top_n": 1}'
```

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

- **Sampling (`temperature > 0`)**: Fully supported across both single-stream (`C=1` lossless collision-trimmed sharpened-topK $p/q$ DFlash2 & MTP, for both text and multimodal) and continuous batching (`C=1..128` GPU L2 multinomial/top-k/top-p/min-p/repetition/frequency/presence penalty sampler).
- **4-Suite Evaluation Fields (`v0.5.0`)**:
  - `min_tokens` (nonnegative integer) and `ignore_eos` (boolean): suppress EOS/EOT tokens on GPU & host until at least `min_tokens` completion tokens are generated (`club-3090` fixed-budget Throughput Matrix compatible).
  - `usage.prompt_tokens_details.cached_tokens` & `usage.cached_tokens`: report exact multi-turn / shared-prefix radix cache hits (`truetok` verified).
  - Automatic `<think>` budget reservation (`LOOPY_QWEN4_THINK_RESERVE`, default `64` tokens): ensures tight `max_tokens` requests close `</think>` cleanly and leave room for the final visible answer.
- **Strict JSON Schema**: Supply `response_format: {"type": "json_schema", "json_schema": {...}}` on `/v1/chat/completions` to enforce 100% valid structured output via GPU-resident vocab bitmasking + Joint FSM+DFlash2 Jump-Forward.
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
