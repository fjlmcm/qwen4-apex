# Qwen4-Apex Usage Guide

[Quickstart](../README.md#quickstart) · [Models](#models-and-licences) · [Multimodal Vision & Video](#4-native-multimodal-vision--video---mmproj) · [Docker](#docker) · [API](#api--python-clients) · [Troubleshooting](#troubleshooting)

## Models and licences

`qwen4-apex` (`loopy`) ships no model weights. `loopy pull` downloads built-in aliases into `~/.cache/loopy/models` (or `LOOPY_MODELS_DIR`).

| Alias | Also accepted | Hugging Face repo | File | Recommended GPU Tier |
| --- | --- | --- | --- | --- |
| `qwen4-35b-ud-q6_k_xl` | `qwen4-ud-q6_k_xl`, `qwen4-full`, `qwen4-q6` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` | **48 GB–96 GB** (or **32 GB** text-only with `--no-mtp --kv-bits 4`) |
| `qwen4-35b-engram-q8_0` | `qwen4-engram-q8_0`, `qwen4-engram`, `engram-q8_0` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `engram-Q8_0.gguf_file` | Required `--ple` overlay for Unsloth split GGUFs (**0 VRAM**, 20.27 GiB host RAM) |
| `qwen4-35b` | `qwen4`, `qwen4-35b-a3b`, `qwen4-35b-q4_k_m` | [bartowski/Qwen4-35B-A3B-GGUF](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) | `Qwen4-35B-A3B-Q4_K_M.gguf` | **32 GB–96 GB** single-file (1M NF4 context & full Vision+Video+DFlash2 on 32 GB RTX 5090!) |
| `qwen4-35b-mmproj` | `qwen4-mmproj`, `qwen4-vision` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `mmproj-BF16.gguf` (`901 MB`, `1.20 GiB` VRAM) | Optional `--mmproj` 27-layer BF16 ViT projector for native Image & Video understanding |
| *Optional drafter* | DFlash2 (`--assistant`) | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `config.json` + `model.safetensors` (`790 MB`) | All GPUs (`sm_80+`), 100% lossless `temp > 0` speculative decoding (text & multimodal) |

Each model has its own license terms (Qwen4-35B-A3B is Apache-2.0). Read the model card before redistributing weights.

## Serving Qwen4-35B-A3B

### 1. Near-Lossless `UD-Q6_K_XL` (`KLD = 0.0269`, higher fidelity than official FP8) + Zero-VRAM `Q8_0` Engram

```sh
# Download trunk + Q8_0 Engram overlay (pair with optional RadixArk/Qwen4-35B-A3B-Dflash2)
loopy pull qwen4-35b-ud-q6_k_xl
loopy pull qwen4-35b-engram-q8_0

# 48 GB–96 GB GPUs (RTX 4090 48G / A800 / H800 / RTX PRO 6000):
LOOPY_QWEN4_GDN_BF16=1 loopy serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file \
  --assistant /path/to/dflash2 \
  --kv-bits 8 --mega-pool --parallel 64 --ctx-size 1048576 \
  --host 0.0.0.0 --port 8000

# Single 32 GB GPU (RTX 5090): skip built-in MTP head with --no-mtp at --parallel 1!
loopy serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file \
  --assistant /path/to/dflash2 \
  --no-mtp --kv-bits 4 --parallel 1 --ctx-size 131072 \
  --host 0.0.0.0 --port 8000
```

### 2. Single-File `Q4_K_M` (Max Speed + Full `1M` Context on Single 32 GB RTX 5090)

```sh
loopy pull qwen4-35b

# Full 1M context on single 32 GB RTX 5090 (NF4 KV, 31.9 GiB peak VRAM):
loopy serve qwen4-35b --kv-bits 4 --ctx-size 1048576 --parallel 1 --spec auto --port 8000

# High-concurrency 64-slot production server (FP8 KV + BF16 GDN + DFlash2):
LOOPY_QWEN4_GDN_BF16=1 loopy serve qwen4-35b \
  --assistant /path/to/dflash2 \
  --kv-bits 8 --mega-pool --parallel 64 --ctx-size 262144 --port 8000
```

### 3. Dedicated `0-Decode` Decision Engine (`POST /v1/decide`)

```sh
# Text + Multimodal (Image & Flash-Frame Video) Moderation Server:
LOOPY_QWEN4_GDN_BF16=1 loopy serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file \
  --mmproj ~/.cache/loopy/models/mmproj-BF16.gguf \
  --spec off --mega-pool --kv-bits 8 --parallel 64 --ctx-size 8192 --port 8000
```

### 4. Native Multimodal Vision & Video (`--mmproj`)

Attach `mmproj-BF16.gguf` (`1.20 GiB` VRAM) to unlock native static images (up to 1080p/4K via GPU antialiased bicubic resize), multi-image turns, animated GIFs, H.264/WebM MP4 videos (via `ffmpeg` + 2-frame temporal Conv3d tubelets), raw `video_frames`, Anthropic base64 image blocks, and Multimodal `POST /v1/decide`.

```sh
# Pull the 901 MB official BF16 ViT projector:
loopy pull qwen4-35b-mmproj

# RTX 4090 48 GB / PRO 6000 96 GB (Near-Lossless UD-Q6_K_XL + Vision + Video + DFlash2, 35.9 GiB ready):
loopy serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file \
  --mmproj ~/.cache/loopy/models/mmproj-BF16.gguf \
  --assistant /path/to/dflash2 \
  --kv-bits 8 --parallel 16 --ctx-size 32768 --host 0.0.0.0 --port 8000

# RTX 5090 32 GB (Q4_K_M + Vision + Video + DFlash2, 29.1 GiB ready — 599–633 tok/s multimodal!):
loopy serve qwen4-35b \
  --mmproj ~/.cache/loopy/models/mmproj-BF16.gguf \
  --assistant /path/to/dflash2 \
  --kv-bits 8 --parallel 16 --ctx-size 32768 --host 0.0.0.0 --port 8000
```

Or via the 1-command deploy script:

```sh
ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh
```

*(Install `ffmpeg` on the host if sending MP4/WebM `video_url` inputs; PNG/JPEG/WebP/GIF images and `video_frames` work with zero external dependencies.)*

## Key CLI Flags & Environment Variables

| Flag / Env Var | Values | Purpose |
| --- | --- | --- |
| `--mmproj <PATH>` / `LOOPY_MMPROJ` | GGUF file path | Attach `mmproj-BF16.gguf` (`1.20 GiB` VRAM) for native Vision, Video & Multimodal `/v1/decide` |
| `--ple <PATH>` / `LOOPY_QWEN4_PLE` | GGUF file path | Attach standalone Engram PLE table (`Q8_0`/`BF16`/`Q5_1`/`IQ4_NL`) pinned in host RAM (**0 VRAM**) |
| `--no-mtp` / `LOOPY_QWEN4_NO_MTP=1` | boolean | Skip loading built-in `blk.40` MTP head (`~1.05–2.05 GiB` VRAM saved on `UD-Q6_K_XL` for 32 GB GPUs) |
| `--kv-bits` | `4` \| `8` \| `16` | QSA Paged KV precision (`4`=NF4_64 `5.94 KiB/tok`, `8`=FP8_64 `10.94 KiB/tok`, `16`=FP16 `26.25 KiB/tok`) |
| `--mega-pool` | boolean | Auto-size shared paged KV pool to fill remaining free GPU VRAM via `cudaMemGetInfo` |
| `--assistant <DIR>` | DFlash2 dir | Attach `RadixArk/Qwen4-35B-A3B-Dflash2` for 100% lossless `temp > 0` sharpened-topK $p/q$ drafting |
| `--parallel <N>` | `1..128` | Max concurrent request slots (`64` on 32/48 GB, `128` on 80/96 GB) |
| `LOOPY_QWEN4_GDN_BF16` | `0` \| `1` | Store GDN recurrent state in BF16 (`2×` smaller state, higher `C=32..128` throughput) |
| `LOOPY_QWEN4_MAX_IMAGE_TOKENS` | `64..4096` (default `2048`) | Max post-merge visual tokens per image (`2048` preserves native 1080p FullHD at `2040` tokens) |
| `LOOPY_QWEN4_MAX_VIDEO_FRAME_TOKENS` | `16..2048` (default `256`) | Max post-merge visual tokens per 2-frame temporal video group |

## Docker

```sh
# Pull the prebuilt multi-arch GHCR runtime image (CUDA 12.8, sm_80/86/89/90/120a, includes ffmpeg):
docker pull ghcr.io/fjlmcm/qwen4-apex:latest

# Or launch with Docker Compose (auto-pulls weights + mmproj-BF16.gguf into ./models):
LOOPY_PULL_MODELS="qwen4-35b-ud-q6_k_xl,qwen4-35b-engram-q8_0,qwen4-35b-mmproj" \
LOOPY_MODEL="qwen4-35b-ud-q6_k_xl" \
LOOPY_QWEN4_PLE="/models/engram-Q8_0.gguf_file" \
LOOPY_MMPROJ="/models/mmproj-BF16.gguf" \
docker compose up -d
```

## API & Python Clients

See [`docs/api.md`](api.md) for full OpenAI `/v1/chat/completions` (text, `image_url`, `video_url`, `video_frames`), Anthropic `/v1/messages`, GPU-enforced JSON Schema (`response_format`), and native `0-decode` text & multimodal `POST /v1/decide` documentation.

```python
import base64, os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key=os.getenv("LOOPY_API_KEY") or "not-needed",
)

# Text or Multimodal Image QA (when started with --mmproj):
img_b64 = base64.b64encode(open("receipt.png", "rb").read()).decode()
reply = client.chat.completions.create(
    model="Qwen4-35B-A3B-UD-Q6_K_XL",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            {"type": "text", "text": "Extract the invoice date and total amount as JSON."},
        ],
    }],
    temperature=0.0,
    max_tokens=256,
)
print(reply.choices[0].message.content)
```

## Troubleshooting

- **Missing `libcudart.so.12` / `libcublas.so.12`**: Ensure CUDA 12.x runtime libraries are on `LD_LIBRARY_PATH` (automatically configured in Docker and `scripts/deploy_local_gpu.sh`).
- **Host RAM requirement for `--ple`**: `engram-Q8_0.gguf_file` pins `20.27 GiB` of host RAM (`Q4_K_M` pins `13.11 GiB`). Ensure at least `32 GB` system RAM (`64 GB` recommended for `UD-Q6_K_XL`).
- **MP4/WebM video decoding**: `ffmpeg` is required on `PATH` for MP4/WebM `video_url` inputs (already bundled in our official `Dockerfile`). Animated GIFs and pre-extracted `video_frames` require no external binary.
- **Authentication**: Set `LOOPY_API_KEY` or `--api-key` whenever binding `--host 0.0.0.0`.
