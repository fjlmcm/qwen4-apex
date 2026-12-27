# Changelog

All notable changes to **`qwen4-apex`** are documented in this file.

## [0.3.0] - 2026-12-28

### Deep-Water Production Serving Engine, Blackwell Native `mxf4nvf4` FP4×FP4 TC, Single-24 GB Unlock, Zero-NCCL `TP=2/EP=2`, Native Audio Omni (`AuT-648M`) & Cross-Arch FP16 TC DFlash2

- **Hardware Low-Precision Tensor Core GEMMs + Single-24 GB NVFP4 Unlock + Official `repack_nvfp4` (`crates/loopy-cuda/kernels/qwen4_mmq_nvfp4.cuh`, `qwen4_mmq_fp8.cuh`, `crates/loopy-gguf/examples/repack_nvfp4.rs`)**:
  - Implemented Blackwell `sm_120a` native 3-stage `cp.async` block-scaled FP4×FP4 Tensor-Core grouped MoE (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`, zero host sync, CUDA-Graph-safe, auto-gated at `n_tok >= 64` via `LOOPY_QWEN4_NVFP4_TC_MIN_TOK` so compute-bound prefill wins while bandwidth-bound `C=32` avoids regression).
  - Implemented Ada/Hopper/Blackwell (`sm_89/90/120a`) blockwise-64 FP8×FP8 Tensor-Core BF16 dense GEMM (`qwen4_mmq_fp8.cuh`) and fused non-Blackwell NVFP4 dequant inside `qwen4_mmq.cuh`.
  - Shipped official `repack_nvfp4` example converting `UD-Q6_K_XL` (28.36 GiB) → `NVFP4` (`20.25 GiB`, 123/123 routed MoE tensors, `cos=0.9955`) in `28.5 s`.
  - **RTX 5090 32 GB (`sm_120a`, NVFP4)**: Pinned DFlash2 **`749.8 tok/s`** avg (**peak `845.2 tok/s`**); native `mxf4nvf4` TC boosts 2K Prefill **`9,861.8 → 10,943.0 tok/s` (`+11.0%`)**, 4K Prefill **`9,936.4 → 10,968.9 tok/s` (`+10.4%`)**, `C=16` **`1,025.1 → 1,108.4 tok/s` (`+8.1%`)**, `C=32` **`1,948.5 tok/s`** (zero regression); full NVFP4 + FP8 ViT (`0.85 GiB`) + DFlash2 + 32K FP8 KV fits in **`27.42 GiB`** with **`1.16 GiB` Host RSS** (`--engram-stream`).
  - **Single RTX 4090 24 GB (`sm_89`, NVFP4 `--no-mtp`)**: Unlocks full 35B-A3B on a single 24 GB consumer GPU — **`526.7 tok/s`** (peak **`589.8`**) pinned or **`445.5 tok/s`** (peak `537.6`) in **`23.23 GiB` VRAM / `0.98 GiB` Host RSS** (`5/5` QA PASS).
- **Zero-NCCL P2P Multi-GPU `TP=2 / EP=2` (`--tp 2`, `crates/loopy-engine/src/cuda/qwen4_tp.rs`)**:
  - Splits `UD-Q6_K_XL` (`28.36 GiB`) + DFlash2 + FP8 ViT + full 32K FP8 KV across `2× RTX 4090 24 GB` (GPU0 `22.22 GiB`, GPU1 `13.23 GiB` w/ `--no-mtp`): `C=1` DFlash2 **`426.2 tok/s`** (peak **`531.6`**), 720p Vision OCR **`484.9 tok/s`**, `C=4` **`386.1`**, `C=8` **`621.0`**, `C=16` **`765.4 tok/s`**.
- **Native CUDA Audio / Qwen4-Omni (`--audio-mmproj`, `qwen4_audio.cu`, `tools/pack_qwen4_audio_mmproj.py`)**:
  - Implemented 32-layer AuT-648M CUDA audio encoder + Zero-LoRA bridge (`0.74 GiB` FP8 / `1.32 GiB` BF16 VRAM) + OpenAI `input_audio` & audio `POST /v1/decide`.
  - **RTX 4090 48 GB (`UD-Q6_K_XL` + Vision + Audio + DFlash2 co-resident in `36.46 GiB`)**: EN ASR **`395.1 tok/s`**, ZH ASR `132.8 tok/s`, joint Image+Audio Omni **`381.0 tok/s`**, audio `/v1/decide` **`93,205 clips/hour`** (`25.89/s`, `36.9–52.2 ms`).
- **True Interleaved Chunked Prefill + Adaptive Batch MTP + Batch DFlash2 (`C=2..4`)**:
  - Added `--chunk-prefill <N>` (default `512`) interleaving `ActiveQwen4SlotState::Prefilling` chunks with active online decode: cuts worst **Max ITL `7.39×` (`780.8 → 105.7 ms`)** on RTX 4090 48G `UD-Q6_K_XL` under 2× 5,797-token prefill bursts.
  - Added `AdaptiveBatchMtpController` (`auto` default) with lossless 2-step calibration preserving `slot_ready`: automatically probes 24 drafts on A800 `Q4_K_M` prose → triggers **`176` bypasses**, recovering `0.843×/0.868×` negative ROI to **`0.989×/0.995×`**, while RTX 4090 48G `UD-Q6_K_XL` retains **`+23.4%`** (`C=2`: `276.8 → 341.6`) and **`+15.3%`** (`C=4`: `432.0 → 498.0`, `4/4` bit-exact).
  - Added `Batch DFlash2` (`C=2..4`, `+120 MiB` VRAM, works even with `--no-mtp`) reusing the 16 zero-replay GDN/PLE checkpoints (`n_ver = C*(k+1) <= 16`): RTX 5090 NVFP4 `C=2` **`486.9 → 609.3 tok/s` (`+25.1%`, `304.6/user`, `2/2` bit-exact)**, `C=4` **`705.8 tok/s` (`+1.9%`, `4/4` bit-exact, `82.2%` accept)**; A800 `Q4_K_M` `C=2` **`+10.6%`** (`80.56%` accept).
- **Zero-Overhead Joint FSM Structured Output + DFlash2 + Deterministic Jump-Forward (`json_grammar.rs`, `qwen4.rs`, `qwen4_dflash.rs`)**:
  - Keeps `C=1` `json_schema`/`json_object` on `CudaQwen4Engine + DFlash2` with CUDA-Graph-captured per-position masked verify (`forward_verify_masked_pq_with_replay`) and `JsonGrammarSession::forced_draft_tokens` proposing forced JSON structural literals at zero drafter cost.
  - **RTX 5090 (NVFP4)**: **`4/4` strict schema valid**, **`227.9 → 345.0 tok/s` (`+51.4%`, peak `417.6 tok/s`, `32` jump tokens)**; **RTX 4090 48G (`UD-Q6_K_XL`)**: **`4/4` strict schema valid**, **`162.1 → 230.4 tok/s` (`+42.1%`, peak `283.3 tok/s`, `34` jump tokens)**.
- **Single-Node 3-Tier Prefix Cache (`VRAM → Host DRAM → NVMe`) + Full Production Prometheus `/metrics`**:
  - Implemented `VRAM → Host DRAM (--kv-host-cache-gb) → NVMe (--kv-cache-dir)` atomic `.q4kv` snapshots with model/kv_bits fingerprint + FNV-1a checksum & cold restart indexing: RTX 4090 48G (`3,654` tok) achieves **`4.64×` Host DRAM TTFT speedup (`655.35 → 141.28 ms`)** and **`1.82×` NVMe cold-restart TTFT speedup (`631.94 → 347.31 ms`, `100%` exact match)**.
  - Added lock-free Prometheus TTFT & TPOT Histograms (`loopy_ttft_seconds_bucket`, `loopy_tpot_seconds_bucket`), 3-tier cache metrics, per-mode speculative acceptance rates, adaptive MTP bypasses, chunked prefill counts, and FSM jump-forward token counters.
- **Cross-Architecture FP16 Tensor-Core DFlash2 + FP8 ViT + `--engram-stream` (`a7cc66f`)**:
  - **H800 PCIe (`sm_90`, `UD-Q6_K_XL`)**: FP16 TC DFlash2 **`261.0 → 368.3 tok/s` (`+41.1%` vs scalar, peak `477.6`, `+15.0%` vs MTP, `4/4` bit-exact)**.
  - **A800-SXM4 (`sm_80`, `Q4_K_M`)**: DFlash2 **`193.9 → 316.8 tok/s` (`+63.4%`, peak `386.4`, `+28.4%` vs MTP)**.
  - Verified **`182/182` local host tests** and **`11/11` `qwen4_apex_tests`** (including `test_8`, `test_9`, `test_10`, `test_11`) across `sm_80`, `sm_89`, and `sm_120a`.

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
