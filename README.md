# Qwen4-Apex

**Custom-Rewritten Zero-Python CUDA + Rust Multimodal Inference & Native Decision Engine for Qwen4-35B-A3B across `32 GB – 96 GB` NVIDIA GPUs**

[![Release](https://img.shields.io/badge/Release-v0.2.0-f59e0b.svg)](https://github.com/fjlmcm/qwen4-apex/releases/latest)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 12.8](https://img.shields.io/badge/CUDA%2012.8-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Multimodal](https://img.shields.io/badge/Vision%20%26%20Video-Native%20ViT--27%20%2B%203D%20M--RoPE-06b6d4.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md#3-native-multimodal-vision-video--visual-v1decide-verification-v020)
[![Context](https://img.shields.io/badge/Context-32G%201M%20%C2%B7%2048G%201M%20FP8%20%C2%B7%2096G%2011.23M-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Container](https://img.shields.io/badge/GHCR-ghcr.io%2Ffjlmcm%2Fqwen4--apex-10b981.svg)](#quickstart)

**English** | [简体中文](README_zh.md) | [日本語](README_ja.md)

**`qwen4-apex`** is a standalone, zero-Python, custom-rewritten **CUDA + Rust** multimodal inference and decision engine built to push **Qwen4-35B-A3B** (hybrid Gated DeltaNet + Sparse Lightning-Indexer QSA + Engram PLE MoE + 27-layer Vision/Video ViT) to its hardware roofline across consumer **32 GB RTX 5090**, **48 GB Ada**, **80 GB A800 / H800**, and **96 GB RTX PRO 6000** GPUs (deeply refactored and extended from [`loopy`](https://github.com/itsthecsguy/loopy)). A single compiled binary exposes OpenAI (`/v1/chat/completions` with `image_url`, `video_url` MP4/GIF & `video_frames`), Anthropic (`/v1/messages` with native image blocks), GPU-enforced `JSON Schema`, and a native `0-Decode` text/image/video decision engine (`POST /v1/decide`).

---

## Key Capabilities at a Glance (`v0.2.0` · Verified Across 4 NVIDIA Architectures & 5 GPU Tiers)

| Capability | Measured Hardware Result | Key Kernel / Engine Innovation |
| :--- | :--- | :--- |
| **Native Multimodal Vision & Video (`--mmproj`, `1.20 GiB` VRAM)** | **RTX 5090 (32 GB, `Q4_K_M` + DFlash2, `29.1 GiB`)**: **`602.2 tok/s`** Multi-Image · **`598.5 tok/s`** 6s MP4 · **`632.9 tok/s`** GIF · **`595.8 tok/s`** `1280×720` · `C=16` **`16/16` (`604.3 agg tok/s`)** · **`102.9K img/h`** & **`55.4K vid/h`** `/v1/decide`!<br>**RTX 4090 (48 GB, `UD-Q6_K_XL` + DFlash2, `35.9 GiB`)**: **`391.4 tok/s`** Multi-Image · **`359.1 tok/s`** MP4 · `C=16` **`16/16` (`384.4 agg tok/s`)** · **`8/8`** Image (`65.7K/h`) & **`6/6`** MP4 (`40.8K/h`) `/v1/decide` + `<think>` cascade | Custom-rewritten 27-layer BF16 Tensor-Core ViT (`qwen4_vision.cu`, `cos = 0.9996` vs PyTorch FP32, batch `max_diff = 0`) + GPU antialiased Catmull-Rom resize + 2-frame Conv3d tubelets + exact 3D Interleaved M-RoPE (`[11, 11, 10]`) + radix-cached visual `/v1/decide` |
| **Near-Lossless `UD-Q6_K_XL` (`> FP8`) + `0-VRAM` `Q8_0` Engram** | **`unsloth/UD-Q6_K_XL`** (`KLD = 0.0269`, higher fidelity than official Alibaba FP8 `~0.039`) + `20.27 GiB` `Q8_0` Engram (**0 VRAM**):<br>• **RTX 5090 (32 GB, `--no-mtp`)**: **`587.9`** (peak `647.2`) / **`441.9`** (`t=0.7`) / **`424.3 tok/s`** (`t=1.0`) in `31.8 GiB`!<br>• **RTX 4090 (48 GB)**: **`349.2 tok/s`** + full **`1M FP8`** in `43.0 GiB` + native Vision/Video in `35.9 GiB`!<br>• **RTX PRO 6000 (96 GB)**: **`522.2 tok/s`** + `C=128` **`3,380 E2E / 3,727 dec`** | Native multi-shard split GGUF auto-discovery + pinned host-RAM `--ple <engram.gguf_file>` zero-copy GPU gather (`BF16`/`Q8_0`/`Q5_1`/`IQ4_NL`) + exact `F32` promotion of tiny `15 MiB` `ssm_beta_alpha` + `--no-mtp` for 32 GB single-GPU near-lossless serving |
| **True `1M` Context (`3.12×` Faster TTFT, `100%` Needle)** | **RTX 5090 (32 GB, `Q4_K_M` `NF4_64`)**: `1,000,089` tok in **`31.89 GiB`**, TTFT **`172.9 s`** (`3.12×` vs `540.3s`), decode **`128.3 tok/s`** (`2.10×`) — **PASS**!<br>**RTX 4090 48G / PRO 6000 / H800 / A800 (`FP8_64`)**: **`1M FP8` Needle `100%` PASS** (`156.7` / `133.3` / `92.2` / `74.8 tok/s`)<br>**Mega-Pool KV**: `2.02M` (48G) · `7.26M` (H800) · `8.48M` (A800) · **`10.04M–11.23M`** (PRO 6000) | 256-tok Paged `FP8_64`/`NF4_64` QSA KV (`5.94 KiB/tok` NF4 vs `26.25 KiB/tok` FP16) + 32-tok `k_raw` ring + custom-rewritten PTX `mma.sync.aligned.m16n8k16` **FP16 Tensor-Core Lightning Indexer** + 2-pass `float4` coarse top-K + 64-tok L2 sub-tiling |
| **`100%` Lossless `temp > 0` Speculative Decoding (`2.04×`)** | **RTX 5090 (`Q4_K_M` DFlash2)**: `t=0` **`632.2`** · `t=0.7` **`441.5`** (peak `506.8`) · Qwen4 official `t=1.0` **`438.4 tok/s`** (**`2.04×`** vs baseline `214.8`!)<br>**RTX 5090 (`UD-Q6 --no-mtp` DFlash2)**: `t=0` **`587.9`** · `t=0.7` **`441.9`** · `t=1.0` **`424.3 tok/s`** | GPU L2 exact Leviathan/Chen rejection sampling kernel with `2048`-bit SMEM Bloom filter + temperature-sharpened top-K $p/q$ proposal (verified by 8,000-trial Monte-Carlo exact distribution unit test) + CUDA-Graph-captured pairwise selector |
| **`3,380–3,954 tok/s` High-Concurrency Batching (`C = 128`)** | **PRO 6000 (96 GB)**: `UD-Q6 C=128` **`3,380.3 E2E / 3,727.2 dec`** (`t=0.7` `2,818.9 E2E`); `Q4 bench batch128` **`3,953.5 tok/s`**<br>**RTX 5090 (32 GB)**: `Q4 C=64` **`3,256.1 E2E / 3,565.4 dec`** (`t=0.7` `2,690.6 E2E`, `TTFT 116 ms`)<br>**H800 (80 GB)**: `UD-Q6 C=128` **`2,645.6 E2E / 2,965.5 dec`** · **A800 (80 GB)**: `Q4 C=128` **`2,304.6 E2E / 2,587.7 dec`** | 4 custom-rewritten **Packed Ragged Batch Prefill** kernels (`ple_dilated_conv1d`, `gdn_conv1d`, `gdn_prefill`, `qsa_indexer_update`) packing `B` requests into 1 Tensor-Core pass + `128`-slot CUDA Graphs + optional BF16 GDN state + GPU L2 multinomial/JSON bitmask sampler |
| **Native `0-Decode` Decision Engine (`POST /v1/decide`)** | **Text (`Q4` 5090 / `UD-Q6` PRO 6000 / H800 / 48G / A800)**: **`675K/h`** · **`591K/h`** · **`432K/h`** · **`403K/h`** · **`362K/h`**<br>**Visual & Video Moderation (`3,557` cached policy tok)**: **RTX 5090** **`102.9K img/h` · `55.4K vid/h`** (`40.4 ms` avg) · **RTX 4090 48G** **`8/8`** `65.7K img/h` · **`6/6`** `40.8K vid/h` (`58.4 ms` avg) | Packed Ragged `0-Decode` prefill + shared radix policy prefix cache (reused across heterogeneous text, images & videos) + exact L2 label probability calibration + `< 0.05 ms` in-place System-2 `<think>` rollback cascade |

---

## Quickstart

### Option A — 1-Command Auto-Deploy Script (Auto-Detects `32G / 48G / 80G / 96G` GPUs)

```bash
git clone https://github.com/fjlmcm/qwen4-apex.git && cd qwen4-apex

# 1. Auto Mode (48G–96G -> Near-Lossless UD-Q6_K_XL + Q8_0 Engram; 32G -> Q4_K_M + DFlash2):
./scripts/deploy_local_gpu.sh

# 2. Enable Native Multimodal Vision & Video (--mmproj mmproj-BF16.gguf, +1.20 GiB VRAM):
ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh

# 3. Single 32 GB RTX 5090 Near-Lossless Text Mode (UD-Q6_K_XL > FP8 via --no-mtp + DFlash2):
QUALITY=ud-q6 ./scripts/deploy_local_gpu.sh

# 4. Dedicated 0-Decode Text + Image/Video Decision Engine Mode (POST /v1/decide Mega-Pool):
DECISION_MODE=1 ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh

# 5. Full 1M Context on Single 32 GB RTX 5090 (Q4_K_M + NF4_64 KV):
QUALITY=q4 KV_BITS=4 CTX_SIZE=1048576 QWEN4_PARALLEL=1 ./scripts/deploy_local_gpu.sh
```

*(Users in mainland China can prefix `HF_ENDPOINT=https://hf-mirror.com` to accelerate weight downloads.)*

### Option B — Zero-Compile Prebuilt Linux `x86_64` Binary (`CUDA 12.8` · `GLIBC 2.31+` · `sm_80 / 86 / 89 / 90 / 120a`)

```bash
curl -fsSLO https://github.com/fjlmcm/qwen4-apex/releases/latest/download/loopy-linux-x64.gz
curl -fsSLO https://github.com/fjlmcm/qwen4-apex/releases/latest/download/SHA256SUMS.txt
grep "loopy-linux-x64.gz$" SHA256SUMS.txt | sha256sum -c -
gunzip -f loopy-linux-x64.gz && chmod +x loopy-linux-x64

# 48 GB–96 GB GPUs (Near-Lossless UD-Q6_K_XL + 0-VRAM Q8_0 Engram + Native Vision & Video):
./loopy-linux-x64 pull qwen4-35b-ud-q6_k_xl && ./loopy-linux-x64 pull qwen4-35b-engram-q8_0 && ./loopy-linux-x64 pull qwen4-35b-mmproj
LOOPY_QWEN4_GDN_BF16=1 ./loopy-linux-x64 serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file \
  --mmproj ~/.cache/loopy/models/mmproj-BF16.gguf \
  --kv-bits 8 --mega-pool --parallel 64 --ctx-size 1048576 --host 0.0.0.0 --port 8000

# 32 GB RTX 5090 (Single-File Q4_K_M + Native Vision & Video in 29.1 GiB):
./loopy-linux-x64 pull qwen4-35b && ./loopy-linux-x64 pull qwen4-35b-mmproj
LOOPY_QWEN4_GDN_BF16=1 ./loopy-linux-x64 serve qwen4-35b \
  --mmproj ~/.cache/loopy/models/mmproj-BF16.gguf \
  --kv-bits 8 --parallel 16 --ctx-size 32768 --host 0.0.0.0 --port 8000
```

### Option C — Docker / GitHub Container Registry (Includes `ffmpeg` for MP4/WebM Video)

```bash
docker run --gpus all -p 8000:8000 -v ./models:/models \
  -e LOOPY_PULL_MODELS="qwen4-35b-ud-q6_k_xl,qwen4-35b-engram-q8_0,qwen4-35b-mmproj" \
  -e LOOPY_QWEN4_PLE="/models/engram-Q8_0.gguf_file" \
  -e LOOPY_MMPROJ="/models/mmproj-BF16.gguf" \
  -e LOOPY_QWEN4_GDN_BF16="1" \
  ghcr.io/fjlmcm/qwen4-apex:latest \
  serve qwen4-35b-ud-q6_k_xl --kv-bits 8 --mega-pool --parallel 64 --ctx-size 1048576 --host 0.0.0.0 --port 8000
```

---

## Which GPU & Weight Should I Pick? (Plain-English Guide)

*(Ensure your server has at least `32 GB` system RAM for `Q4_K_M` or `64 GB` system RAM for `UD-Q6_K_XL` so the Engram memory table stays pinned in host memory at 0 VRAM.)*

| Your Everyday Scenario | Best GPU Match | Recommended Weight & Why (In Plain Words) | Command to Run |
| :--- | :--- | :--- | :--- |
| **Personal coding & reasoning at maximum quality on a desktop PC**<br>*Instant responses for 1 user with better-than-FP8 model fidelity* | **`RTX 5090 (32 GB)`** | **`UD-Q6_K_XL` + `DFlash2` (`--no-mtp`)** — Streams at **424–647 tok/s** (many times faster than human reading) while keeping near-lossless reasoning quality inside a single 32 GB card (`31.8 GiB`, up to `128K` context). | `QUALITY=ud-q6 ./scripts/deploy_local_gpu.sh` |
| **Ultra-fast image & video QA, screenshot OCR, or high-speed visual content screening on one desktop card** | **`RTX 5090 (32 GB)`** | **`Q4_K_M` + `DFlash2` + `mmproj-BF16`** — Fits everything in `29.1 GiB`, reads screenshots/MP4/GIFs at **596–633 tok/s**, handles **16 concurrent image chats** (`604 tok/s`), or screens **102,900 images/h** / **55,400 videos/h** via `/v1/decide`. | `ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh` |
| **Small team (5–40 users), full `1M` codebase reading, or massive text screening on one card** | **`RTX 5090 (32 GB)`** | **`Q4_K_M` + `DFlash2`** — Fits full **1 million tokens** in 32 GB (`128 tok/s` decode), serves **64 simultaneous chats** (`3,256 E2E tok/s`), or screens **675,000 posts/hour** via `/v1/decide`. | `./scripts/deploy_local_gpu.sh` |
| **All-around production workhorse: near-lossless quality + accurate image/video moderation + full `1M` FP8 memory** | **`RTX 4090 48 GB`** *(or `L40S` / `RTX 6000 Ada`)* | **`UD-Q6_K_XL` + `Q8_0` Engram + `mmproj-BF16`** — Combines near-lossless quality, **`8/8` image & `6/6` MP4 moderation (`65.7K img/h`, `40.8K vid/h`)**, **full 1M FP8 context (`157 tok/s` in `43 GiB`)**, and **64 concurrent chats (`1,985 E2E tok/s`)**. | `ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh` |
| **Enterprise high-concurrency API & multi-million-token shared memory pool** | **`RTX PRO 6000 (96 GB)`**<br>or **`H800 / H100 (80 GB)`** | **`UD-Q6_K_XL` + `Q8_0` Engram** (+ optional `mmproj-BF16`) — Handles **128 simultaneous requests** (`3,380 E2E tok/s` on PRO 6000, `2,646 E2E` on H800) with **5.45M–10.04M** active memory tokens and **432K–591K decisions/hour**. *(Tip: on H800 PCIe, built-in MTP is faster than DFlash2 for single-user speed—set `ENABLE_DFLASH=0`.)* | PRO 6000: `./scripts/deploy_local_gpu.sh`<br>H800: `ENABLE_DFLASH=0 ./scripts/deploy_local_gpu.sh` |
| **Existing Ampere data-center cluster reuse (`A100 / A800 80 GB`)** | **`A800 / A100 (80 GB)`** | **`Q4_K_M` (built-in MTP)** — Unlocks **128-way serving (`2,305 E2E tok/s`)**, **8.48M NF4 KV pool**, full **1M FP8** context, and **362,000 decisions/hour** on existing `sm_80` hardware. | `QUALITY=q4 ENABLE_DFLASH=0 ./scripts/deploy_local_gpu.sh` |

---

## Benchmarks & Architecture Overview

![Qwen4-Apex Multi-GPU Hero Benchmarks](docs/assets/hero_benchmarks.svg)

### Native Multimodal Vision, Video & Visual `/v1/decide` Benchmarks (`v0.2.0`)

Measured with the exact same prebuilt `v0.2.0` CUDA 12.8 Fat Binary + `mmproj-BF16.gguf` (`1.20 GiB` VRAM) + `DFlash2` (`--parallel 16 --ctx-size 32768 --kv-bits 8`):

| Multimodal Workload | RTX 4090 48 GB (`sm_89`, `UD-Q6_K_XL`) | RTX 5090 32 GB (`sm_120a`, `Q4_K_M`) |
| :--- | :--- | :--- |
| **Ready VRAM (`+mmproj +DFlash2 +32K FP8 KV`)** | `35.86 GiB` (`boot 18.05 s`) | **`29.13 GiB`** (`boot 10.52 s`) |
| **Static OCR (`640×360` / `1280×720` / `1920×1080`)** | **PASS** · `253.4` / `308.4` / `225.4 tok/s` | **PASS** · `393.4` / **`595.8`** / **`344.9 tok/s`** |
| **Multi-Image Comparison / Anthropic Image** | **PASS** · **`391.4 tok/s`** (`90.5 ms`) / `107.8 ms` | **PASS** · **`602.2 tok/s`** (`58.2 ms`) / `74.4 ms` |
| **Native Video (6s MP4 / GIF / `video_frames`)** | **PASS** · **`359.1`** / `337.0` / `295.9 tok/s` | **PASS** · **`598.5`** / **`632.9`** / **`533.3 tok/s`** |
| **`C=16` Concurrent Multimodal Batching** | **`16/16`** zero cross-slot (`384.4 agg tok/s`) | **`16/16`** zero cross-slot (**`604.3 agg tok/s`**) |
| **Image `POST /v1/decide` (`3,557` cached policy tok)** | **`8/8`** (`58.4 ms` avg · **`65,736 img/h`** @ `C=16`) | **`7/8`**\* (`40.4 ms` avg · **`102,924 img/h`** @ `C=16`) |
| **MP4 Video `POST /v1/decide` (`3,556` cached policy tok)** | **`6/6`** (**`40,752 vid/h`** @ `C=8`) | **`6/6`** (**`55,368 vid/h`** @ `C=8`) |
| **Multimodal System-2 `<think>` Cascade / Pure-Text Check** | **PASS** (`s1 = 77.4 ms`) / `396.1 tok/s` | **PASS** (`s1 = 67.5 ms`) / `614.9 tok/s` |

*\*ViT numerical parity verified against PyTorch FP32 (`cos = 0.9996`, batch `max_diff = 0.0`) and official `ggml-org/llama.cpp b13723`. On 8-case Image `/v1/decide`, `UD-Q6_K_XL` scored `8/8` (`100%`) while `Q4_K_M` scored `7/8` in System-1 `0-Decode` (borderline items automatically escalate when `cascade_threshold` is set).*

### Cross-Architecture Real-Hardware Verification Matrix (`sm_80 / 89 / 90 / 120a`)

Every row below was measured with the **exact same prebuilt CUDA 12.8 Fat Binary (`loopy-linux-x64`)**, zero errors, `5×` cold determinism, and `31/31` CUDA unit tests passing (`7/7` `qwen4_apex_tests` + `24/24` `qwen4_cuda_tests`):

![Qwen4-Apex Cross-Architecture GPU Matrix](docs/assets/multi_gpu_matrix.svg)

| GPU (Arch) | Weight & Mode | `C=1` Best (`t=0 / 0.7 / 1.0`) | HTTP Batch Peak (`t=0` / `t=0.7`) | `POST /v1/decide` (Short / 2.9K Rubric) | `1M` Needle (`50%` Depth) | Max Mega-Pool KV |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RTX PRO 6000 (96 GB, `sm_120a`)** | `UD-Q6_K_XL` + `engram-Q8_0` | **`522.2` / `342.6` / `325.5`** *(DFlash2)* | `C=128`: **`3,380 E2E`** (`3,727 dec`) / **`2,819 E2E`** | **`590,814/h`** / **`524,080/h`** | **PASS** `FP8` (`43.2G` · `133.3 tok/s`) | **`5.45M`** FP8 / **`10.04M`** NF4 *(Q4: `11.23M`)* |
| **RTX 5090 (32 GB, `sm_120a`)** | `Q4_K_M` + `DFlash2` | **`632.2` / `441.5` / `438.4`** *(DFlash2)* | `C=64`: **`3,256 E2E`** (`3,565 dec`) / **`2,691 E2E`** | **`674,902/h`** / **`538,293/h`** | **PASS** `NF4` (`31.9G` · `128.3 tok/s`) | `1M` NF4 (`31.9 GiB`) |
| **RTX 5090 (32 GB, `sm_120a`)** | `UD-Q6_K_XL` `--no-mtp` + `DFlash2` | **`587.9` / `441.9` / `424.3`** *(peak `647.2`)* | Single-stream (`29.7–31.8 GiB`) | — | `128K NF4` (`31.4G` · `207.9 tok/s`)* | `128K` NF4 (`31.4 GiB`) |
| **H800 PCIe (80 GB, `sm_90`)** | `UD-Q6_K_XL` + `engram-Q8_0` | **`318.2` / `221.3` / `212.9`** *(MTP)* | `C=128`: **`2,646 E2E`** (`2,966 dec`) / **`2,124 E2E`** | **`432,057/h`** / **`358,481/h`** | **PASS** `FP8` (`43.2G` · `92.2 tok/s`) | **`3.94M`** FP8 / **`7.26M`** NF4 |
| **RTX 4090 (48 GB, `sm_89`)** | `UD-Q6_K_XL` + `engram-Q8_0` | **`349.2`** *(MTP)* / **`235.8` / `240.2`** *(DFlash2)* | `C=64`: **`1,985 E2E`** (`2,158 dec`) / **`1,507 E2E`** | **`403,035/h`** / **`362,591/h`** | **PASS** `FP8` (`43.0G` · `156.7 tok/s`) | **`1.10M`** FP8 / **`2.02M`** NF4 |
| **A800-SXM4 (80 GB, `sm_80`)** | `Q4_K_M` | **`241.1` / `187.2` / `176.2`** *(MTP)* | `C=128`: **`2,305 E2E`** (`2,588 dec`) / **`1,811 E2E`** | **`361,663/h`** / **`279,626/h`** | **PASS** `FP8` (`36.3G` · `74.8 tok/s`) | **`4.60M`** FP8 / **`8.48M`** NF4 |

*\*Honest engineering notes:*
- *On 32 GB RTX 5090, `UD-Q6_K_XL` (`28.36 GiB` trunk) fits comfortably at `--parallel 1 --no-mtp --kv-bits 4` (`30,428 MiB` base, `31,804 MiB` with DFlash2, `31,448 MiB` at `128K`); for multimodal (`--mmproj`), `C=16..64` concurrency, or `1M` context on 32 GB, use `Q4_K_M`.*
- *On synthetic repetitive filler containing `"IMPORTANT RECORD: The secret verification passkey..."`, higher-precision `UD-Q6_K_XL` occasionally identifies the embedded needle as a prompt-injection attempt and refuses to print it (`64K/128K` on 5090, `256K` on PRO 6000, `1M NF4` on 48G), while passing `512K FP8` and `1M FP8` across PRO 6000, 4090 48G, and H800.*
- *Across all 5 GPUs and both `Q4_K_M` & `UD-Q6_K_XL`, the 12-task no-`<think>` accuracy gate scores an identical `11/12` (`determinism_5x = True`), missing only no-CoT mental arithmetic `2^12 - 96` (a 3B-active no-`<think>` model trait, not quantization loss).*

### `1M` Long-Context Acceleration & Native `0-Decode` Decision Engine

![Qwen4-Apex 1M Context and Decision Engine Benchmarks](docs/assets/decision_longctx.svg)

Full kernel architecture diagrams, Wave 1–4 ablations, and exact per-prompt tables are documented in [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) and [`docs/api.md`](docs/api.md).

---

## Verification & Reproducibility

```bash
# Run local host unit tests (108/108: 52 CLI + 2 qwen4_mm + 54 GGUF):
cargo test -p loopy-cli --bin loopy && cargo test -p loopy-engine qwen4_mm --lib && cargo test -p loopy-gguf --lib

# Run on-GPU Qwen4-Apex CUDA kernel tests (7/7 qwen4_apex_tests incl. 3D M-RoPE + 24/24 core = 31/31):
cargo test --release -p loopy-engine --test qwen4_apex_tests -- --test-threads=1

# Run live HTTP E2E (Chat + Lossless temp>0 + GPU JSON Schema + C=16 + /v1/decide + Vision):
python3 benchmarks/verify_e2e.py
python3 benchmarks/verify_decide.py
```

---

## Attributions & License

Dual-licensed under **MIT OR Apache-2.0** (see [`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE), and [`NOTICE`](NOTICE)).

- Deeply refactored and extended from [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy) (MIT OR Apache-2.0).
- Model ecosystem credits (weights are **not** bundled in this repository): [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen), [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q6_K_XL`, `engram-Q8_0` & `mmproj-BF16.gguf`), [`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF), and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
