# Qwen4-Apex Usage Guide

[Quickstart](../README.md#quickstart) · [Models](#models-and-licences) · [Multimodal Vision & Video](#4-native-multimodal-vision--video---mmproj) · [Docker](#docker) · [API](#api--python-clients) · [Troubleshooting](#troubleshooting)

## Models and licences

`qwen4-apex` (`loopy`) ships no model weights. `loopy pull` downloads built-in aliases into `~/.cache/loopy/models` (or `LOOPY_MODELS_DIR`).

| Alias | Also accepted | Hugging Face repo | File | Recommended GPU Tier |
| --- | --- | --- | --- | --- |
| `qwen4-35b-ud-q6_k_xl` | `qwen4-ud-q6_k_xl`, `qwen4-full`, `qwen4-q6` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` | **48 GB–96 GB** (or **32 GB** text-only with `--no-mtp --kv-bits 4`) |
| `qwen4-35b-engram-q8_0` | `qwen4-engram-q8_0`, `qwen4-engram`, `engram-q8_0` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `engram-Q8_0.gguf_file` | Required `--ple` overlay for Unsloth split GGUFs (**0 VRAM**, 20.27 GiB host RAM) |
| `qwen4-35b` | `qwen4`, `qwen4-35b-a3b`, `qwen4-35b-q4_k_m` | [bartowski/Qwen4-35B-A3B-GGUF](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) | `Qwen4-35B-A3B-Q4_K_M.gguf` | **32 GB–96 GB** single-file (1M NF4 context & full Vision+Video+DFlash2 on 32 GB RTX 5090!) |
| `qwen4-35b-mmproj` | `qwen4-mmproj`, `qwen4-vision` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `mmproj-BF16.gguf` (`901 MB`, `0.85 GiB` FP8 / `1.20 GiB` BF16 VRAM) | Optional `--mmproj` 27-layer ViT projector for native Image & Video understanding |
| *Repacked NVFP4* | `repack_nvfp4` (`--fp8-dense`) | Repacked locally from `UD-Q6_K_XL` | `Qwen4-35B-A3B-NVFP4.gguf` (`20.25 GiB`, `cos = 0.9955`) | **24 GB RTX 4090** (`--no-mtp --engram-stream`) & **Blackwell `sm_120a`** (`mxf4nvf4` `11.84K tok/s` prefill!) |
| *Fast Decision Brain* | `--decision-model` + `--decision-mmproj` | [OpenSenseNova/SenseNova-Decision](https://github.com/OpenSenseNova/SenseNova-Decision) GGUF | `SenseNova-Decision-4B-Q8_0.gguf` + `mmproj-SenseNova-Decision-4B-F16.gguf` | **`5.56 GiB` VRAM (`kv=0`)** standalone (`8 GB+` GPU) or co-resident Dual-Brain on **48 GB–96 GB** (`216.4K/h` text, `170.0K heads/h` vision, `42.8 ms` `Video-187`) |
| *Optional drafter* | DFlash2 (`--assistant`) | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `config.json` + `model.safetensors` (`790 MB`) | All GPUs (`sm_80+`), Hybrid `DFlash2 + O(1) SamLookup` + 100% lossless `temp > 0` speculative decoding |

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

### 5. Unified Dual-Brain Decision Engine (`v0.5.0`: `Qwen4-35B` + `SenseNova-Decision-4B`) & Symmetric `--tp 2`

```sh
# A. Single-Card Co-Resident Dual-Brain (48 GB–96 GB GPU: 4B Fast Screen + 35B <think> Audit & JSON Extract):
loopy serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file --assistant /path/to/dflash2 \
  --decision-model ./SenseNova-Decision-4B-Q8_0.gguf \
  --decision-mmproj ./mmproj-SenseNova-Decision-4B-F16.gguf \
  --presets-dir ./my_presets --decision-profile decisive \
  --kv-bits 8 --parallel 16 --ctx-size 16384 --host 0.0.0.0 --port 8000

# B. Standalone SenseNova-Decision-4B Fast Brain (Only 5.56 GiB VRAM, zero KV cache, 216.4K/h text & 170.0K heads/h vision):
loopy serve ./SenseNova-Decision-4B-Q8_0.gguf \
  --mmproj ./mmproj-SenseNova-Decision-4B-F16.gguf \
  --presets-dir ./my_presets --parallel 64 --host 0.0.0.0 --port 8000

# C. Dual 24 GB / 32 GB PCIe GPUs — Symmetric Zero-NCCL TP2+EP2 (--tp 2, 17.85 + 14.21 GiB @ 64K FP8 KV + Ragged Batch DFlash2):
loopy serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file --assistant /path/to/dflash2 \
  --tp 2 --kv-bits 8 --parallel 32 --ctx-size 65536 --host 0.0.0.0 --port 8000
```

## Key CLI Flags & Environment Variables

| Flag / Env Var | Values | Purpose |
| --- | --- | --- |
| `--mmproj <PATH>` / `LOOPY_MMPROJ` | GGUF file path | Attach `mmproj-BF16.gguf` (`1.20 GiB` VRAM) for native Vision, Video & Multimodal `/v1/decide` |
| `--ple <PATH>` / `LOOPY_QWEN4_PLE` | GGUF file path | Attach standalone Engram PLE table (`Q8_0`/`BF16`/`Q5_1`/`IQ4_NL`) pinned in host RAM (**0 VRAM**) |
| `--engram-stream` | boolean | Stream Engram PLE rows on demand to keep Host RAM RSS `< 1.4 GiB` on `16–32 GB` RAM hosts |
| `--host-selector` | boolean | Pin LM-head selector in zero-copy mapped host RAM (`~1.62 GiB` GPU VRAM saved on `UD-Q6_K_XL`) |
| `--no-mtp` / `LOOPY_QWEN4_NO_MTP=1` | boolean | Skip loading built-in `blk.40` MTP head (`~1.05–2.05 GiB` VRAM saved on `UD-Q6_K_XL` for 24/32 GB GPUs) |
| `--tp <N>` | `1` \| `2` | Symmetric Zero-NCCL `TP2+EP2` across 2 GPUs (`128` experts/GPU + dense TP2, works without P2P BAR) |
| `--decision-model <PATH>` | GGUF file path | Co-load `SenseNova-Decision-4B` Fast Decision Brain (`+5.56 GiB`, `kv=0`) alongside `Qwen4-35B-A3B` |
| `--decision-mmproj <PATH>` | GGUF file path | Attach `mmproj-SenseNova-Decision-4B-F16.gguf` (`head_dim=64` Tensor-Core ViT for `bbox` & `Video-187`) |
| `--presets-dir <DIR>` | directory path | Load custom `.json` / `.yaml` / `.yml` decision presets with SHA-256 audit headers |
| `--decision-profile <NAME>` | `decisive` \| `raw` \| `calibrated` \| `tri_state` | Default decision calibration profile (`decisive` matches official SenseNova SHA-256 `8501f87a...`) |
| `--chunk-prefill <TOK>` | `0` \| `256..2048` | Interleave long prefills in chunks (e.g. `512` cuts Max ITL freeze `7.39×`) |
| `--kv-bits` | `4` \| `8` \| `16` | QSA Paged KV precision (`4`=FWHT-256/NF4 `5.94 KiB/tok`, `8`=FP8_64 `10.94 KiB/tok`, `16`=FP16 `26.25 KiB/tok`) |
| `--mega-pool` | boolean | Auto-size shared paged KV pool to fill remaining free GPU VRAM via `cudaMemGetInfo` |
| `--assistant <DIR>` | DFlash2 dir | Attach `RadixArk/Qwen4-35B-A3B-Dflash2` for Hybrid `DFlash2 + O(1) SamLookup` & lossless `temp > 0` drafting |
| `--parallel <N>` | `1..128` | Max concurrent request slots (`64` on 32/48 GB, `128` on 80/96 GB) |
| `LOOPY_QWEN4_THINK_RESERVE` | integer (default `64`) | Output tokens reserved after `</think>` so small `max_tokens` budgets never clip final answers |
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
