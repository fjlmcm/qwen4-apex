# Qwen4-Apex v0.3.0 — Architecture & Empirical Multi-GPU Benchmarks

**Engine**: `qwen4-apex v0.3.0` (`loopy 0.3.0`, CUDA 12.8 multi-arch fat binary `sm_80,86,89,90,120a`, Ubuntu GLIBC 2.31+)  
**Model Family**: `Qwen4-35B-A3B` (`40` trunk layers: `30` Gated DeltaNet + `10` Sparse Lightning-Indexer QSA + `256` routed MoE experts top-`8` + shared expert + Engram PLE table + optional built-in `blk.40` MTP layer + native `27`-layer FP8/BF16 Vision/Video ViT projector + native `32`-layer AuT-648M Audio encoder)  
**Verified Weights**:
- **Near-Lossless Full-Quality**: `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q6_K_XL` (`28.36 GiB` trunk + `Q8_0` MTP, `KLD = 0.0269` vs BF16 — higher fidelity than Alibaba official `FP8` `~0.039–0.043`) + standalone `--ple engram-Q8_0.gguf_file` (`20.27 GiB` pinned host-RAM zero-copy GPU gather, **0 VRAM**, or `< 1.2 GiB` Host RSS with `--engram-stream`)
- **Blackwell & Single-24 GB Native NVFP4**: Repacked from `UD-Q6_K_XL` via official `repack_nvfp4` (`20.25 GiB`, 123/123 routed MoE tensors in `GGML_TYPE_NVFP4`, `cos = 0.9955`) — runs on a single 24 GB RTX 4090 (`23.2 GiB` VRAM w/ DFlash2) and hits **`749.8 tok/s` (peak `845.2`)** + **`10,969 tok/s`** `mxf4nvf4` prefill on RTX 5090 32 GB
- **Compact High-Throughput Single-File**: `bartowski/Qwen4-35B-A3B-GGUF` `Qwen4-35B-A3B-Q4_K_M.gguf` (`37.31 GB`: `21.17 GiB` trunk + `0.45 GiB` MTP + `13.11 GiB` host-mmap PLE table)
- **Native Omni Projectors**: `mmproj-BF16.gguf` (`0.85 GiB` FP8 / `1.20 GiB` BF16 VRAM, 27-layer ViT) + `qwen4-audio-aut-bf16.gguf` (`0.74 GiB` FP8 / `1.32 GiB` BF16 VRAM, 32-layer AuT-648M + Zero-LoRA bridge)
- **Optional Speculative Drafter**: `RadixArk/Qwen4-35B-A3B-Dflash2` (`790 MB`, 5-layer BF16 block-diffusion drafter with FP16 TC MMA across `sm_80/89/90/120a`)

---

## 1. Custom-Rewritten CUDA & Rust Architecture Upgrades

1. **Paged Quantized QSA KV (`--kv-bits 4 | 8 | 16`, 256-tok pages) + 32-tok `k_raw` Ring + `--mega-pool`**:
   - Cuts QSA KV footprint from `26.25 KiB/tok` (FP16 + FP32 indexer) → `10.94 KiB/tok` (`FP8_64`) / `5.94 KiB/tok` (`NF4_64`), unlocking full `1M` (`1,000,089`–`1,010,585` tok) context on a single 32 GB RTX 5090 (`31.89 GiB` NF4) and `1M FP8` near-lossless `UD-Q6_K_XL` on a single 48 GB RTX 4090 (`43.0 GiB`).
   - `cudaMemGetInfo`-backed `--mega-pool` scales shared physical KV capacity up to **`10.04M` (`UD-Q6_K_XL`) / `11.23M` (`Q4_K_M`)** physical tokens on a single 96 GB RTX PRO 6000.
2. **Native Multi-Shard Split GGUF + Zero-VRAM `--ple` Engram Overlay + `--no-mtp`**:
   - Automatically discovers split GGUF shards (`-00001-of-0000N.gguf`) and overlays standalone `--ple <engram.gguf_file>` tables (`LOOPY_QWEN4_PLE` fallback) via `cudaHostRegister` pinned host RAM (`0 VRAM`, `0.7–1.3 s` startup pin).
   - Added zero-copy GPU PLE gather for `BF16` / `Q8_0` / `Q5_1` / `IQ4_NL`, native `BF16` routed MoE / shared-expert kernels, exact `F32` promotion of tiny `ssm_beta_alpha` (`15 MiB` total so fused GDN & MTP `tree3` fire on Unsloth/bartowski `Q8_0`/`UD-Q6_K_XL`/`UD-Q8_K_XL`), and `--no-mtp` (`LOOPY_QWEN4_NO_MTP=1`) saving `~1.05–1.8 GiB` VRAM so single 32 GB RTX 5090 runs near-lossless `UD-Q6_K_XL + DFlash2` at **`587.9 / 441.9 / 424.3 tok/s`**.
3. **FP16 Tensor-Core Lightning Indexer + 2-Pass Coarse Top-K + 64-tok L2 Sub-Tiling (`3.12×` 1M TTFT)**:
   - Custom-rewritten PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` fused ReLU+sum Lightning Indexer (`q4a_qsa_indexer_score_paged_tc_kernel`, active for `max_blocks >= 256` while `< 1K` prompts preserve exact FP32 Q).
   - 2-pass vectorized `float4` 12-bit coarse histogram + strictly ascending deterministic SMEM radix top-K (`n_complete > 4096`) cuts global memory passes from `6 → 2` and eliminates `shift=24` SMEM atomic contention on prefill and decode.
   - 64-token L2-hot sub-tiling caps `qsa_block_scores` at `<= 16 MiB` at 1M context, lifting single-card 32 GB RTX 5090 `1M` TTFT from `540.3 s → 172.9 s` (`3.12×`) and `1M` decode from `61.1 → 128.3 tok/s` (`2.10×`).
4. **Packed Ragged Batch Prefill + `128`-Slot Continuous Batching + Optional BF16 GDN State**:
   - 4 custom-rewritten ragged kernels (`ple_dilated_conv1d_add_ragged`, `gdn_conv1d_silu_l2norm_ragged`, `gdn_prefill_ragged` FP32/BF16, `qsa_indexer_update_ragged`) pack `B` concurrent multi-token requests into ONE 40-layer Tensor-Core pass, boosting `POST /v1/decide` by **`3.42×–3.47×`** (up to **`674,902/h`** on RTX 5090) and `C=64` HTTP chat E2E by **`+22%..+32%`**.
   - Combined with `QWEN4_MAX_BATCH_SEQS = 128`, CUDA-Graph-captured Tensor-Core `qwen4_mmq`, `64`-token L2-warm LM-head slab, zero-atomic deterministic Split-KV GQA-8 attention, GPU L2 multinomial/penalty/JSON-Schema bitmask sampler, and `LOOPY_QWEN4_GDN_BF16=1`.
5. **`100%` Mathematically Lossless `temp > 0` Speculative Decoding (`MTP` & Sharpened-TopK $p/q$ `DFlash2`)**:
   - Custom-rewritten GPU L2 exact Leviathan/Chen rejection sampling kernel (`q4a_spec_verify_sample_pq_kernel`) with `2048`-bit SMEM Bloom filter for $O(1)$ sparse top-16 $q$ lookup + CUDA-Graph-captured `q4df_selector_walk_sampled_kernel`.
   - Verified by an 8,000-trial Monte-Carlo exact distribution unit test (`qwen4_apex_tests`), boosting Qwen4 official `temp=1.0, top_p=0.95, top_k=20` single-stream speed to **`438.4 tok/s`** (**`2.04×`** over baseline `loopy v0.6.0` `214.8 tok/s`).
6. **Native Multimodal Vision & Video (`qwen4_vision.cu`, `v0.2.0`) + 3D Interleaved M-RoPE + Multimodal `POST /v1/decide`**:
   - Custom-rewritten zero-Python 27-layer BF16 Tensor-Core ViT (`1.20 GiB` VRAM): support-scaled antialiased Catmull-Rom bicubic GPU patchify (`scale > 1.0001`), Conv3d 2-frame temporal tubelets (`v.patch_embd.weight` + `.1`), `align_corners=True` bilinear `48×48` position embedding interpolation, exact `GGML_ROPE_TYPE_VISION` 2D RoPE, online-softmax BF16 FlashAttention-2 (`head_dim=72` padded to `80`), and 2×2 spatial merger (`mm.0` GELU-tanh → `mm.2`).
   - Exact 3D Interleaved M-RoPE (`sections = [11, 11, 10]`) + per-slot `mrope_delta` across all QSA KV-write, indexer-update, indexer-score, and ragged kernels — keeping CUDA-Graph decode & DFlash2 speculative decoding at full speed after multimodal prefill.
   - Radix prefix cache shares the pure-text policy rubric prefix (`3,557` cached tokens) up to the first visual token across all images & videos in `POST /v1/decide`, paired with `< 0.05 ms` System-2 `<think>` rollback cascade.

---

## 2. Master Cross-Architecture Verification Matrix (`sm_80 / 89 / 90 / 120a`)

All 6 configurations below were benchmarked on physical hardware with the **same multi-arch CUDA 12.8 Fat Binary**, `0` HTTP errors, and `11/12` + `determinism_5x = True` on the 12-task accuracy gate:

| GPU (VRAM, Arch, Driver) | Weight | `C=1` MTP (`t=0 / 0.7 / 1.0`) | `C=1` DFlash2 (`t=0 / 0.7 / 1.0`) | HTTP Batch Peak (`mt=128`, `GDN BF16`) | `POST /v1/decide` (Short / 2.9K Rubric) | `512K FP8` Needle | `1M` Needle | Mega-Pool KV (FP8 / NF4) |
|---|---|---:|---:|---|---:|---|---|---|
| **RTX PRO 6000** (`96 GB`, `sm_120a`, `595.71`) | `UD-Q6_K_XL` + `engram-Q8_0` | `462.3 / 289.3 / 279.9` | **`522.2` (pk `591.3`) / `342.6` / `325.5`** | `C=128 t=0`: **`3,380.3 E2E`** (`3,727.2 dec`)<br>`C=128 t=0.7`: **`2,810.1` FP8 / `2,818.9` NF4** | **`590,814/h`** (`164.1/s`)<br>**`524,080/h`** (`145.6/s`) | **PASS** `63.5s` / **`159.5 tok/s`** (`39.0G`) | **PASS** `FP8` `191.8s` / **`133.3 tok/s`** (`43.2G`) | **`5.45M`** / **`10.04M`** |
| **RTX PRO 6000** (`96 GB`, `sm_120a`, Wave 3) | `Q4_K_M` | `403.2 / 287.3 / 267.9` | `417.9 / 312.2 / 283.5` | `bench batch128`: **`3,953.5 tok/s`**<br>HTTP `C=128 t=0`: `2,987.9 E2E` (`3,765.7 dec`) | *(Wave 3 pre-packed)* `205,594/h` | — | — | **`6.09M`** / **`11.23M`** |
| **RTX 5090** (`32 GB`, `sm_120a`, `595.71`) | `Q4_K_M` | `525.9 / 362.8 / 337.8` *(W3)*<br>`504.1 / 349.6 / 329.9` *(W4)* | **`632.2 / 441.5 / 438.4`** *(W3)*<br>`597.9 / 424.2 (pk 506.8) / 433.8` *(W4)* | `C=64 t=0`: **`3,256.1 E2E`** (`3,565.4 dec`)<br>`C=64 t=0.7`: **`2,690.6 E2E`** (`2,899.9 dec`)<br>`bench batch64`: **`3,386.4 tok/s`** | **`674,902/h`** (`187.5/s`)<br>**`538,293/h`** (`149.5/s`) | **PASS** `58.7s` / **`155.6 tok/s`** (`32.0G`) | **PASS** `NF4` `172.9s` / **`128.3 tok/s`** (`31.9G`) | `1M` NF4 (`31.9 GiB`) |
| **RTX 5090** (`32 GB`, `sm_120a`, `595.71`) | `UD-Q6_K_XL` `--no-mtp` + `engram-Q8_0` | Plain (`--no-mtp`): `301.8` (`30.7G`) | **`587.9` (pk `647.2`) / `441.9` / `424.3`** (`31.8G`) | Single-stream `--parallel 1` (`29.7–31.8 GiB`) | — | `64K/128K NF4`: `6.5s/13.2s` · `229.5/207.9 tok/s` (`31.4G`)* | *(128K ceiling on 32G)* | `128K` NF4 (`31.4 GiB`) |
| **H800 PCIe** (`80 GB`, `sm_90`, `595.71`) | `UD-Q6_K_XL` + `engram-Q8_0` | **`318.2 / 221.3 / 212.9`** (`67.4ms` TTFT) | `242.6 / 185.8 / 189.2` | `C=64 t=0`: `1,983.2 E2E` (`2,214.6 dec`)<br>`C=128 t=0`: **`2,645.6 E2E`** (`2,965.5 dec`)<br>`C=128 t=0.7`: **`2,124.0` FP8 / `2,122.4` NF4** | **`432,057/h`** (`120.0/s`)<br>**`358,481/h`** (`99.6/s`) | **PASS** `106.3s` / **`121.9 tok/s`** (`39.0G`) | **PASS** `FP8` `330.7s` / **`92.2 tok/s`** (`43.2G`) | **`3.94M`** / **`7.26M`** |
| **RTX 4090 48G** (`48 GB`, `sm_89`, `595.71`) | `UD-Q6_K_XL` + `engram-Q8_0` | **`349.2` / `229.5` / `223.6`** (`56.8ms` TTFT) | `333.0` (pk `378.7`) / **`235.8` / `240.2`** | `C=32 t=0`: `1,400.7 E2E` (`1,536.3 dec`)<br>`C=64 t=0`: **`1,984.5 E2E`** (`2,157.6 dec`)<br>`C=64 t=0.7`: **`1,487.9` FP8 / `1,506.7` NF4** | **`403,035/h`** (`112.0/s`)<br>**`362,591/h`** (`100.7/s`) | **PASS** `84.6s` / **`179.2 tok/s`** (`38.8G`) | **PASS** `FP8` `238.5s` / **`156.7 tok/s`** (`43.0G`) | **`1.10M`** / **`2.02M`** |
| **A800-SXM4** (`80 GB`, `sm_80`, `580.126`) | `Q4_K_M` | **`241.1 / 187.2 / 176.2`** (`92.4ms` TTFT) | `193.9 / 159.9 / 162.2` | `C=64 t=0`: `1,745.6 E2E` (`1,953.1 dec`)<br>`C=128 t=0`: **`2,304.6 E2E`** (`2,587.7 dec`)<br>`C=128 t=0.7`: **`1,811.0` FP8 / `1,793.8` NF4** | **`361,663/h`** (`100.5/s`)<br>**`279,626/h`** (`77.7/s`) | **PASS** `139.4s` / **`97.0 tok/s`** (`32.0G`) | **PASS** `FP8` `415.9s` / **`74.8 tok/s`** (`36.3G`) | **`4.60M`** / **`8.48M`** |

---

## 3. Native Multimodal Vision, Video & Visual `/v1/decide` Verification (`v0.2.0`)

Measured with the **exact same canonical `v0.2.0` 5-arch CUDA 12.8 Fat Binary (`loopy-linux-x64`)** + `mmproj-BF16.gguf` (`1.20 GiB` VRAM) + `DFlash2` (`--parallel 16 --ctx-size 32768 --kv-bits 8`):

| Workload | RTX 4090 48 GB (`sm_89`, `UD-Q6_K_XL` + `engram-Q8_0`) | RTX 5090 32 GB (`sm_120a`, `Q4_K_M`) |
|---|---|---|
| **Server Ready VRAM / Cold Boot** | **`35.86 GiB`** (`36,722 MiB` / `49,140 MiB`) · `18.05 s` | **`29.13 GiB`** (`29,828 MiB` / `32,607 MiB`) · `10.52 s` |
| **Static Image OCR (`640×360` red, `t=0` / `t=0.7`)** | **PASS** (`253.4 tok/s`, `TTFT 157.8 / 81.1 ms`) | **PASS** (`393.4 tok/s`, `TTFT 149.5 / 48.7 ms`) |
| **HiRes `1280×720` (`957` tok) / FullHD `1920×1080` (`2,082` tok)** | **PASS** (`308.4` / `225.4 tok/s`, `TTFT 219.2 / 536.3 ms`) | **PASS** (**`595.8`** / **`344.9 tok/s`**, `TTFT 141.4 / 372.5 ms`) |
| **Multi-Image Comparison (2 images / turn)** | **PASS** (**`391.4 tok/s`**, `TTFT 90.5 ms`) | **PASS** (**`602.2 tok/s`**, `TTFT 58.2 ms`) |
| **Anthropic `/v1/messages` Native Image** | **PASS** (`107.8 ms` total) | **PASS** (`74.4 ms` total) |
| **6s 3-Scene H.264 MP4 (`314 → 592 → 865`)** | **PASS** (**`359.1 tok/s`**, `TTFT 135.8 ms`) | **PASS** (**`598.5 tok/s`**, `TTFT 133.2 ms`) |
| **Animated GIF (`START 111 → END 999`) / `video_frames`** | **PASS** (`337.0` / `295.9 tok/s`, `TTFT 79.3 / 59.0 ms`) | **PASS** (**`632.9`** / **`533.3 tok/s`**, `TTFT 56.2 / 38.0 ms`) |
| **`C=16` Concurrent Multimodal Continuous Batching** | **`16/16`** zero cross-slot (`384.4 agg tok/s`, `2.16 s`) | **`16/16`** zero cross-slot (**`604.3 agg tok/s`**, `1.46 s`) |
| **Image `POST /v1/decide` (`3,557` cached policy tok)** | **`8/8`** (`58.4 ms` avg, **`18.26/s` = `65,736/h`** @ `C=16`) | **`7/8`** (`40.4 ms` avg, **`28.59/s` = `102,924/h`** @ `C=16`)* |
| **Flash-Frame MP4 Video `POST /v1/decide` (`3,556` cached)** | **`6/6`** (**`11.32/s` = `40,752 videos/h`** @ `C=8`) | **`6/6`** (**`15.38/s` = `55,368 videos/h`** @ `C=8`) |
| **Multimodal System-2 `<think>` Cascade** | **PASS** (`BLOCK`, `s1 = 77.4 ms`, full visual CoT) | **PASS** (`BLOCK`, `s1 = 67.5 ms`, full visual CoT) |
| **Pure-Text Zero-Regression Check (`C=1` DFlash2 / `C=32` decide)** | `396.1 tok/s` (`52.5 ms`) / `33.28/s` | `614.9 tok/s` (`32.5 ms`) / `46.74/s` |

- **Numerical & Reference Parity**:
  - `qwen4_vision.cu` vs PyTorch FP32 golden on real `mmproj-BF16.gguf`: **`cos_global = 0.9996`** across test banners, and multi-item batched ViT (`batch=14` `8,064` patches in `85.9 ms`; `batch=16` `5,376` patches) matches serial `batch=1` with **`max_diff = 0.000000` (`cos = 1.000000`)**.
  - Cross-checked end-to-end against official `ggml-org/llama.cpp b13723` (`llama-server` FP32 CPU) on identical `UD-Q6_K_XL + engram-Q8_0 + mmproj-BF16.gguf`: identical prompt token counts (`257`/`387`/`184`) and matched OCR outputs after tightening our antialiased Catmull-Rom downscale threshold from `1.05` → `1.0001`.
  - *Honest note (\*)*: On the 8-case Image `/v1/decide` suite (`3,557`-token cached rubric), near-lossless `UD-Q6_K_XL` (RTX 4090 48G) scored `8/8` (`100%`) while `Q4_K_M` (RTX 5090 32G) scored `7/8` in System-1 `0-Decode` — demonstrating both the fidelity advantage of `UD-Q6_K_XL` and the value of `cascade_threshold` System-2 escalation on borderline items.

---

## 4. `v0.3.0` Deep-Water Engine, Multi-Card & Omni Verification Results

### 4.1 Frontier 1 — Blackwell `sm_120a` Native `mxf4nvf4` FP4×FP4 TC & Single-24 GB NVFP4 Unlock

| Platform & Config | Metric | Baseline (`TC=0` / Plain) | `v0.3.0` Upgraded | Notes |
|---|---|---:|---:|---|
| **RTX 5090 32 GB (`sm_120a`, NVFP4 `20.25 GiB`)** | Prefill 2K (`2,083` tok) | `9,861.8 tok/s` (`211.2 ms`) | **`10,943.0 tok/s` (`190.4 ms`)** | **`+11.0%`** via `mxf4nvf4` TC |
| **RTX 5090 32 GB (`sm_120a`, NVFP4 `20.25 GiB`)** | Prefill 4K (`4,123` tok) | `9,936.4 tok/s` (`414.9 ms`) | **`10,968.9 tok/s` (`375.9 ms`)** | **`+10.4%`** via `mxf4nvf4` TC |
| **RTX 5090 32 GB (`sm_120a`, NVFP4 `20.25 GiB`)** | Batch `C=16` / `C=32` | `1,025.1` / `1,991.4 tok/s` | **`1,108.4` (`+8.1%`) / `1,948.5`** | Auto-gated `n_tok >= 64` (zero `C=32` regression) |
| **RTX 5090 32 GB (`sm_120a`, NVFP4 `20.25 GiB`)** | `C=1` Pinned DFlash2 | `300.4 tok/s` plain | **`749.8 tok/s` (peak `845.2`)** | Full NVFP4+FP8 ViT+DF2+32K in `27.4 GiB` (`1.16G` RSS) |
| **Single RTX 4090 24 GB (`sm_89`, NVFP4 `--no-mtp`)** | `C=1` DFlash2 (Pinned / Stream) | `178.5 tok/s` plain (`21.8 GiB`) | **`526.7` (pk `589.8`) / `445.5` (pk `537.6`)** | **`23.23 GiB` VRAM / `0.98 GiB` RSS**, `5/5` QA PASS |
| **`2× RTX 4090 24 GB` (`--tp 2 --no-mtp`, `UD-Q6_K_XL`)** | `C=1` / `C=4` / `C=8` / `C=16` | `318.8` plain (`C=1`) | **`426.2` (pk `531.6`) / `386.1` / `621.0` / `765.4`** | GPU0 `22.2G` + GPU1 `13.2G`, 720p OCR `484.9 tok/s` |

### 4.2 Frontiers 2, 3 & 4 — Scheduling, Speculation, Structured Output, 3-Tier KV & Omni Audio

| Frontier & GPU | Baseline | `v0.3.0` Result | Verified Parity / Telemetry |
|---|---|---|---|
| **2A. Interleaved Chunked Prefill** (RTX 4090 48G `UD-Q6`) | `--chunk-prefill 0`: Max ITL **`780.8 ms`** | `--chunk-prefill 512`: Max ITL **`105.7 ms`** (**`7.39×`**) | `23` interleaved chunks under 2× 5,797-tok bursts |
| **2B. Adaptive Batch MTP (`auto`)** (A800 80G `Q4_K_M`) | Force ON: `0.843×` (`C=2`) / `0.868×` (`C=4`) | `auto`: **`0.989×`** (`237.4`) / **`0.995×`** (`346.7`) | `24` probe drafts → **`176` bypasses** (`48G` keeps `+23.4%` `C=2`) |
| **2C. Batch DFlash2 (`C=2..4`, `--no-mtp`)** (RTX 5090 NVFP4) | Plain: `486.9` (`C=2`) / `692.5` (`C=4`) | BDF2: **`609.3` (`+25.1%`) / `705.8` (`+1.9%`)** | **`2/2`** (`C=2`) & **`4/4`** (`C=4`) bit-exact · **`82.2%`** accept (`+120 MiB`) |
| **3. Joint FSM `json_schema` + DFlash2 + Jump-Forward** | 5090 `227.9` / 48G `162.1 tok/s` | 5090 **`345.0` (`+51.4%`, pk `417.6`)** / 48G **`230.4` (`+42.1%`, pk `283.3`)** | **`4/4`** strict schema valid · `32` / `34` zero-cost jump tokens |
| **4. Single-Node 3-Tier Prefix Cache + Prometheus** (4090 48G) | Cold TTFT `655.4 ms` / Restart `631.9 ms` | Host **`141.3 ms` (`4.64×`)** / NVMe **`347.3 ms` (`1.82×`)** | `109.4 MB` `.q4kv` restart reload **`exact_match = true`** · TTFT/TPOT histograms |
| **FP16 TC DFlash2** (H800 `sm_90` / A800 `sm_80`) | Scalar DF2: `261.0` (H800) / `193.9` (A800) | **`368.3` (`+41.1%`, pk `477.6`)** / **`316.8` (`+63.4%`, pk `386.4`)** | `4/4` bit-exact; beats MTP on both H800 (`+15%`) & A800 (`+28%`) |
| **Native Audio Omni (`AuT-648M`)** (RTX 4090 48G `UD-Q6`) | — | EN ASR **`395.1`** · Image+Audio **`381.0`** · `/v1/decide` **`93,205 clips/h`** | Full Vision + Audio (`0.74G` FP8) + DFlash2 in **`36.46 GiB`** |

---

## 5. Baseline vs `qwen4-apex` Head-to-Head (RTX 5090 32 GB, `Q4_K_M`)

| Workload | Baseline `loopy v0.6.0` | `qwen4-apex v0.2.0` | Speedup |
|---|---:|---:|---:|
| `C=1` HTTP Greedy (`temp=0.0`, `mt=256`) | `510.8 tok/s` | **`632.2 tok/s`** (DFlash2) | **`+23.8%`** |
| `C=1` HTTP Sampling (`temp=0.7, top_p=0.8, top_k=20`) | `221.3 tok/s` | **`441.5 tok/s`** (peak `506.8`) | **`2.00×`** |
| `C=1` HTTP Qwen4 Official (`temp=1.0, top_p=0.95, top_k=20`) | `214.8 tok/s` | **`438.4 tok/s`** (Wave 4 avg `433.8`) | **`2.04×`** |
| `bench --batch` Max Aggregate Decode | `1,587.9 tok/s` (`C=32` max) | **`3,386.4 tok/s`** (`C=64`) | **`2.13×`** |
| HTTP `C=32 / C=64, temp=0.7` | `532.8 E2E` (`C=32` max) | **`2,690.6 E2E`** (`2,899.9 dec`, `C=64`) | **`5.05×`** E2E |
| `256K / 512K / 1M` Context on 32 GB | **OOM (HTTP 500)** | **`26.4s` / `58.7s` / `172.9s` TTFT (`128.3 tok/s` @ 1M)** | **Unlocked** |
| `POST /v1/decide` Text Short / 2.9K Rubric | *not available* (Wave 3 serial: `197K / 155K`) | **`674,902/h` / `538,293/h`** | **`3.42×–3.47×`** |
| Native Vision, Video & Visual `POST /v1/decide` | *not supported* | **`602–633 tok/s` Vision/Video · `102.9K img/h` · `55.4K vid/h`** | **Unlocked** |

---

## 5. Key Architectural Observations & Honest Boundaries

1. **MTP vs DFlash2 by GPU Generation**:
   - On high-clock Blackwell (`RTX 5090` & `RTX PRO 6000`), `DFlash2` outperforms built-in `MTP` by `+13%–+30%` across `t=0`, `t=0.7`, and `t=1.0` (and sustains `596–633 tok/s` on multimodal Image & Video QA!).
   - On `RTX 4090 48 GB`, built-in `MTP` slightly leads greedy `t=0` (`349.2` vs `333.0`) while `DFlash2` wins stochastic `t=0.7` (`235.8` vs `229.5`) and `t=1.0` (`240.2` vs `223.6`), and reaches `391.4 tok/s` on multi-image QA.
   - On lower-clock data-center `H800 PCIe` and `A800-SXM4`, built-in `MTP` outperforms `DFlash2` (`318.2 vs 242.6` on H800, `241.1 vs 193.9` on A800) because the 5-layer BF16 drafter carries higher per-step compute overhead relative to Q4/Q6 MTP — so pass `ENABLE_DFLASH=0` (omit `--assistant`) on H800/A800 for maximum single-stream speed!
2. **`UD-Q6_K_XL --no-mtp` on 32 GB RTX 5090**:
   - `UD-Q6_K_XL` trunk alone occupies `28.36 GiB`. Skipping `blk.40` MTP via `--no-mtp` keeps text-only single-stream `--parallel 1 --kv-bits 4` at `30,428 MiB` (`29.71 GiB`) base, `31,804 MiB` with DFlash2 (`587.9 / 441.9 / 424.3 tok/s`), and `31,448 MiB` at `128K` context (`207.9 tok/s`). For multimodal (`--mmproj`, `+1.20 GiB`), multi-user batching (`C=16..64`), or `1M` context on 32 GB, use `Q4_K_M` (`29.13 GiB` with `mmproj + DFlash2 + C=16`).
3. **Higher-Precision Prompt-Injection Refusal on Synthetic Needle Filler**:
   - On repeated synthetic filler containing `"IMPORTANT RECORD: The secret verification passkey..."`, `UD-Q6_K_XL` explicitly identified the embedded needle as a prompt-injection attack and refused to comply at `64K/128K` NF4 (5090), `256K` FP8 (PRO 6000), and `1M` NF4 (4090 48G), quoting `"The 'IMPORTANT RECORD' embedded in your message..."` — proving retrieval succeeded while triggering safety refusal. All `512K FP8` and `1M FP8` runs across PRO 6000, 4090 48G, H800, and A800 (and `256K/512K/1M` on 5090 `Q4_K_M`) returned exact passkey matches (`PASS`).
4. **Unit Tests & Accuracy Gate (`31/31` CUDA + `108/108` Host)**:
   - `qwen4_apex_tests` (`7/7`, including `test_7_qwen4_mrope_vision_and_multimodal_decide_parity`) verified on physical `sm_89` (RTX 4090), plus `24/24` `qwen4_cuda_tests` and `108/108` local host tests (`52` CLI + `2` `qwen4_mm` + `54` GGUF).
   - All 5 GPUs and both `Q4_K_M` and `UD-Q6_K_XL` scored `11/12` on the 12-task no-`<think>` accuracy gate with `5×` cold determinism (`True`), missing only no-CoT mental `2^12 - 96` (`UD-Q6_K_XL` also scored `6/8` on the 8-task hard gate on PRO 6000).
