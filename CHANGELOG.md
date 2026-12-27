# Changelog

All notable changes to **`qwen4-apex`** are documented in this file.

## [0.2.0] - 2026-12-27

### Native Multimodal Vision & Video (`--mmproj mmproj-BF16.gguf`) + 3D Interleaved M-RoPE + Multimodal `POST /v1/decide`

- **Custom-Rewritten 27-Layer BF16 Tensor-Core ViT (`qwen4_vision.cu`, `1.20 GiB` VRAM)**:
  - Implemented zero-Python native CUDA ViT-27 (`hidden=1152`, `16` heads, `head_dim=72` padded to `80`, `ff=4304` padded to `4352`, `2×2` spatial merger `mm.0` GELU-tanh → `mm.2` `4608→2048`) with PTX `mma.sync.aligned.m16n8k16` BF16 Tensor-Core GEMMs, online-softmax FlashAttention-2 (`q4v_attn_flash72_bf16_kernel`), support-scaled antialiased Catmull-Rom bicubic GPU resize (`scale > 1.0001`, matching PIL/torchvision `antialias=True`), `align_corners=True` bilinear `48×48` position embedding interpolation, exact `GGML_ROPE_TYPE_VISION` 2D RoPE, and native 2-frame Conv3d temporal tubelets (`v.patch_embd.weight` + `.1`).
  - Numerically verified against PyTorch FP32 golden on real `mmproj-BF16.gguf` (**`cos = 0.9996`**, multi-item batch vs single-item **`max_diff = 0.000000`** across `batch=14/16`) and cross-checked against official `ggml-org/llama.cpp b13723` (`llama-server`).
- **Exact 3D Interleaved M-RoPE (`sections = [11, 11, 10]`) Across Single-Stream, Continuous Batching & Speculative Decoding**:
  - Wired 3D M-RoPE (`pos_t`, `pos_h`, `pos_w`) + per-slot scalar `mrope_delta` across `q4a_qsa_kvwrite_paged_mrope`, `q4a_qsa_indexer_update_paged_mrope`, `q4a_qsa_indexer_score_paged_mrope`, `q4a_qsa_indexer_update_ragged_mrope`, `CudaQwen4Engine` (including DFlash2 & MTP), and `BatchQwen4Engine` (`C=16` concurrent multimodal batching with **16/16** zero cross-slot contamination), mapping `<|video_pad|>` to `ple_image_token_id` (`248056`) for PLE hashing.
- **Full OpenAI, Anthropic & Multimodal `0-Decode` `POST /v1/decide` Support**:
  - OpenAI `/v1/chat/completions`: `image_url`, multi-image turns, `video_url` / `video` (H.264/WebM MP4 via `ffmpeg` & animated GIF), and raw `video_frames`.
  - Anthropic `/v1/messages`: native `type: "image"` base64 blocks.
  - Multimodal `POST /v1/decide`: `images`, `videos`, and `video_frames` with shared radix prefix caching up to the first visual token (`3,557` cached policy tokens reused at `0` cost across images & videos) + `< 0.05 ms` System-2 `<think>` rollback cascade.
  - Added built-in `loopy pull qwen4-35b-mmproj` alias (`unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf`), `ENABLE_VISION=1` in `scripts/deploy_local_gpu.sh`, `ffmpeg` in `Dockerfile`, `LOOPY_MMPROJ` in `docker-compose.yml`, and multimodal checks in `benchmarks/verify_e2e.py` & `benchmarks/verify_decide.py`.
- **Real-Hardware Verified on RTX 4090 48 GB (`sm_89`) & RTX 5090 32 GB (`sm_120a`) Using the Same 5-Arch CUDA 12.8 Fat Binary**:
  - **RTX 4090 48 GB (`UD-Q6_K_XL + engram-Q8_0 + DFlash2 + mmproj-BF16`, `35.86 GiB` ready)**: `640×360` OCR `253.4 tok/s`, `1280×720` `308.4 tok/s`, `1920×1080` FullHD (`2,082` tok) `225.4 tok/s`, Multi-Image **`391.4 tok/s`**, 6s 3-Scene MP4 **`359.1 tok/s`**, GIF `337.0 tok/s`, `C=16` Multimodal Batch **`16/16` (`384.4 agg tok/s`)**, Image `/v1/decide` **`8/8` (`58.4 ms` avg, `18.26/s` = `65.7K/h`)**, MP4 Video `/v1/decide` **`6/6` (`11.32/s` = `40.8K/h`)**, Multimodal Cascade PASS (`s1 = 77.4 ms`), Pure-Text DFlash2 `396.1 tok/s` (zero regression).
  - **RTX 5090 32 GB (`Q4_K_M + DFlash2 + mmproj-BF16`, `29.13 GiB` ready)**: `640×360` OCR `393.4 tok/s`, `1280×720` **`595.8 tok/s`**, `1920×1080` FullHD `344.9 tok/s`, Multi-Image **`602.2 tok/s`**, 6s 3-Scene MP4 **`598.5 tok/s`**, GIF **`632.9 tok/s`**, `C=16` Multimodal Batch **`16/16` (`604.3 agg tok/s`)**, Image `/v1/decide` **`40.4 ms` avg, `28.59/s` = `102.9K/h`** (`7/8` System-1 on `Q4_K_M`), MP4 Video `/v1/decide` **`6/6` (`15.38/s` = `55.4K/h`)**, Multimodal Cascade PASS (`s1 = 67.5 ms`), Pure-Text DFlash2 `614.9 tok/s`.
  - Unit tests: **`7/7` `qwen4_apex_tests`** on `sm_89` (including new `test_7_qwen4_mrope_vision_and_multimodal_decide_parity`) + **`108/108`** local host unit tests (`52` CLI + `2` `qwen4_mm` + `54` GGUF).

## [0.1.0] - 2026-12-27

### Initial Standalone Release — Verified Across 4 NVIDIA Architectures (`sm_80 A800` · `sm_89 RTX 4090 48G` · `sm_90 H800` · `sm_120a RTX 5090 / RTX PRO 6000`)

- **Native Multi-Shard Split GGUF + Zero-VRAM Pinned Host-RAM `--ple` Engram Overlay + `--no-mtp`**:
  - Added automatic split GGUF shard discovery (`-00001-of-0000N.gguf`), standalone `--ple <engram.gguf_file>` (`LOOPY_QWEN4_PLE`) host-pinned zero-copy GPU gather (`BF16`, `Q8_0`, `Q5_1`, `IQ4_NL`, `0 VRAM`), native `BF16` routed MoE / shared-expert CUDA kernels, exact `F32` promotion of tiny `ssm_beta_alpha` (`15 MiB`), `GgufFile::open_primary_header` fast arch detection, and `--no-mtp` (`LOOPY_QWEN4_NO_MTP=1`).
  - Unlocked near-lossless **`unsloth/UD-Q6_K_XL`** (`KLD = 0.0269`, higher fidelity than official Alibaba `FP8`) + `20.27 GiB` `Q8_0` Engram (`0 VRAM`) across **48 GB–96 GB GPUs** AND even a **single 32 GB RTX 5090** via `--no-mtp --parallel 1 --kv-bits 4` (`30.4 GiB` base, `31.8 GiB` with DFlash2, **`587.9`** peak `647.2` / **`441.9`** `t=0.7` / **`424.3 tok/s`** `t=1.0`, `207.9 tok/s` at `128K`).
  - Added built-in `loopy pull` aliases `qwen4-35b-ud-q6_k_xl` (`qwen4-full`) and `qwen4-35b-engram-q8_0` (`qwen4-engram`).
- **Paged Quantized QSA KV (`--kv-bits 4 | 8 | 16`) + FP16 Tensor-Core Lightning Indexer + 2-Pass Coarse Top-K + `--mega-pool`**:
  - Reduced QSA KV memory from `26.25 KiB/tok` → `10.94 KiB/tok` (`FP8_64`) / `5.94 KiB/tok` (`NF4_64`) with 32-tok `k_raw` circular rings and `cudaMemGetInfo`-backed `--mega-pool`.
  - Custom-rewritten PTX `mma.sync.aligned.m16n8k16` FP16 Tensor-Core Lightning Indexer + 2-pass vectorized `float4` coarse top-K + 64-tok L2 sub-tiling accelerated single-32 GB RTX 5090 **`1M` TTFT by `3.12×` (`540.3 s → 172.9 s`)** and **`1M` decode by `2.10×` (`61.1 → 128.3 tok/s`)** in `31.89 GiB` (**PASS**).
  - Verified **`512K FP8` and `1M FP8` Needle `100%` PASS** across **RTX 4090 48G** (`43.0 GiB`, `156.7 tok/s`), **RTX PRO 6000 96G** (`43.2 GiB`, `133.3 tok/s`), **H800 PCIe 80G** (`43.2 GiB`, `92.2 tok/s`), and **A800-SXM4 80G** (`36.3 GiB`, `74.8 tok/s`), with Mega-Pool capacity up to **`10.04M` (`UD-Q6_K_XL`) / `11.23M` (`Q4_K_M`)** tokens on 96 GB.
- **Packed Ragged Batch Prefill + `128`-Slot Continuous Batching + Optional BF16 GDN State + Native `0-Decode` `POST /v1/decide`**:
  - Implemented 4 custom-rewritten ragged stateful kernels packing `B` concurrent requests into ONE 40-layer Tensor-Core pass, scaling HTTP batching to **`3,380.3 E2E / 3,727.2 dec`** (`UD-Q6 C=128`, PRO 6000; `Q4 bench batch128 = 3,953.5`), **`3,256.1 E2E / 3,565.4 dec`** (`Q4 C=64`, RTX 5090), **`2,645.6 E2E`** (H800), **`2,304.6 E2E`** (A800), and **`1,984.5 E2E`** (`C=64`, RTX 4090 48G).
  - Boosted native `0-Decode` `POST /v1/decide` by **`3.42×–3.47×`** up to **`674,902/h`** short / **`538,293/h`** 2.9K cached rubric on RTX 5090 (`590.8K/h` PRO 6000, `432.1K/h` H800, `403.0K/h` 4090 48G, `361.7K/h` A800) with `8/8 = 100%` System-2 `<think>` rollback cascade.
- **`100%` Mathematically Lossless `temp > 0` Speculative Decoding (`MTP` & Sharpened-TopK Full $p/q$ `DFlash2`)**:
  - Added GPU L2 exact Leviathan/Chen rejection sampling with `2048`-bit SMEM Bloom filter and CUDA-Graph-captured pairwise selector, lifting RTX 5090 Qwen4 official `temp=1.0, top_p=0.95, top_k=20` speed to **`438.4 tok/s`** (**`2.04×`** vs baseline `loopy v0.6.0` `214.8 tok/s`).
- **Multi-Arch Release Packaging & CI**:
  - Shipped prebuilt stripped CUDA 12.8 Fat Binary (`loopy-linux-x64.gz` + `SHA256SUMS.txt`, GLIBC 2.31+, `sm_80/86/89/90/120a`), 1-command `scripts/deploy_local_gpu.sh`, `Dockerfile`, `docker-compose.yml`, and GHCR release workflow (`ghcr.io/fjlmcm/qwen4-apex`).
  - Verified **`54/54` `loopy-gguf` unit tests** and **`30/30` CUDA unit tests** (`6/6` `qwen4_apex_tests` + `24/24` `qwen4_cuda_tests`).
