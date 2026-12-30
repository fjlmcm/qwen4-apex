# Qwen4-Apex

**Custom-Rewritten Zero-Python CUDA + Rust Omni-Multimodal Inference & Unified Dual-Brain Decision Engine (`Qwen4-35B-A3B` + Native `SenseNova-Decision-4B`) across `24 GB – 96 GB` NVIDIA GPUs**

[![Release](https://img.shields.io/badge/Release-v0.5.0-f59e0b.svg)](https://github.com/fjlmcm/qwen4-apex/releases/latest)
[![Dual-Brain](https://img.shields.io/badge/Dual--Brain-Qwen4--35B%20%2B%20SenseNova--4B%20%C2%B7%208%20Heads%20%C2%B7%20Video--187-ec4899.svg)](#unified-dual-brain-decision-engine-v050)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 12.8](https://img.shields.io/badge/CUDA%2012.8-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Omni](https://img.shields.io/badge/Omni-Vision%20%C2%B7%20Video%20%C2%B7%20Audio%20(AuT--648M)-06b6d4.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Blackwell](https://img.shields.io/badge/Blackwell%20%26%20Ada-Native%20NVFP4%20mxf4%20%C2%B7%20FP8%20TC%20%C2%B7%2024G%20Unlock-10b981.svg)](crates/loopy-cuda/kernels/qwen4_mmq_nvfp4.cuh)
[![Context](https://img.shields.io/badge/Context-32G%201M%20%C2%B7%203--Tier%20VRAM%2FHost%2FNVMe%20KV-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)

**English** | [简体中文](README_zh.md) | [日本語](README_ja.md)

**`qwen4-apex`** is a standalone, zero-Python, custom-rewritten **CUDA + Rust** omni-multimodal inference and **Unified Dual-Brain Decision Engine** (deeply refactored and extended from [`loopy`](https://github.com/itsthecsguy/loopy)). **One binary drives two brains simultaneously on a single GPU (or standalone)**: **Qwen4-35B-A3B** (Deep Brain: Gated DeltaNet + Sparse Lightning-Indexer QSA + Engram PLE MoE + 27-layer Vision/Video ViT + 32-layer AuT-648M Audio + `<think>` audit & Joint FSM+DFlash2 JSON extraction) and native **SenseNova-Decision-4B** (Fast Decision Brain: zero-KV, zero-GDN-state Packed Ragged Batch `Qwen3.5` CUDA engine + native `head_dim=64` CUDA ViT + `255`-class `cls.output`, `bbox` & `temporal_grounding` heads in **`5.50 GiB`**). Exposes OpenAI (`/v1/chat/completions`, `/v1/moderations`), Anthropic (`/v1/messages`), Cohere/Jina (`/v1/rerank`), and Unified Decisions (`POST /v1/decisions` / `/v1/systemone` & `POST /v1/decide`) with **8 Head Primitives**, **12 Built-In Industry Presets**, and `--presets-dir` YAML/JSON hot-loading.

---

## Key Capabilities at a Glance (`v0.5.0` · Verified Across 4 NVIDIA Architectures & 8 GPU Configs, `24 GB – 96 GB`)

| Capability | Measured Hardware Result | Key Kernel / Engine Innovation |
| :--- | :--- | :--- |
| **🆕 `v0.5.0` 2-Stage `BT=64` WY Tensor-Core GDN + Union-8 Sparse TC QSA + Hybrid `DFlash2 + O(1) SamLookup`** | **`RTX PRO 6000 Blackwell` (96 GB `sm_120a`, `NVFP4`, `23.4 GiB` @ `64K` KV)**: **`14.1K` Prefill `11,841.0 tok/s` (`1.19 s`)** · `7.1K` `11,420.2 tok/s` · `C=1` HTTP 4-task mean **`515.9 tok/s`** (`json_series` **`575.1`**, `dijkstra` **`527.5`**, `--engram-stream` `1.39 GiB` RSS **`545.6`**) · `0-DIFF` `100%` · `T=0.7/1.0` `328.3 / 358.6` · `FWHT-256 --kv-bits 4` Batch `C=8` **`714.5 dec`** → `C=128` **`2,273.0 dec tok/s`**.<br>**`sm_89` 48 GB (`UD-Q6_K_XL`)**: **`5.7K` Prefill `7,258.9 tok/s` (`~2×` v0.4.1)** · `C=1` `--host-selector` JSON **`410.3`** / Tarjan **`381.6 tok/s`**! | 2-stage `BT=64` WY BF16 Tensor-Core GDN prefill (`qwen4_ops.cu`) + 8-query Block-Union BF16 TC QSA (`qwen4_apex.cu`) + `O(1)` `SamLookup` Suffix Automaton + `propose_series` + CUDA-Graphed commit/inject + collision-trimmed `T>0` $p/q$ sampling + `FWHT-256` Hadamard 4-bit KV + 100% 4-suite compliance |
| **🆕 `v0.5.0` Unified Dual-Brain Decision Engine (`Qwen4-35B` + `SenseNova-4B` `3.06×` Vision & `Video-187`)** | **Standalone `SenseNova-4B` (`sm_89` 48G, `5.56 GiB`, `kv=0`)**: Official `decisive` SHA-256 (`8501f87a...`) 100% PASS; Text `C=1` **`27.98 ms` (`128.4K/h`)**, **`C=64` `216.4K/h` (`60.1/s`, `2.46×` official)**; Image 2-Head (`choice+bbox`) `C=1` **`47.8 ms`**, **`C=16` `170.0K heads/h` (`23.6 img/s`, `3.06×` v0.4.1!)**; **`Video-187` temporal grounding `42.8 ms` GPU (`IoU 0.816`)**.<br>**Single-Card Co-Resident `Qwen4-35B + 4B` (`2,960` reqs, `0` errors)**: `56.3/s` (`0%` idle tax), `99.8K/h` @ `5%` esc; `DecisionBench v3-Hard` **`96.94%`** (`100%` Vision)! | BF16 TC `head_dim=256` FA2 + `BT=64` WY GDN + zero-bounce GPU ViT + 11-bucket Ragged CUDA Graphs (`qwen35_decision.cu`) + native `Video-187` temporal heads + per-`(dev, stream)` scratch isolation + 8 heads + 12 presets + SHA-256 audit headers |
| **Blackwell `sm_120a` Native NVFP4 (`mxf4nvf4` TC) + Single `24 GB` Unlock (`repack_nvfp4`)** | **RTX 5090 (32 GB, NVFP4 `20.25 GiB`)**: **`749.8 tok/s`** avg (**peak `845.2`**) DFlash2; native `mxf4nvf4` TC Prefill **`10,943` (2K, `+11.0%`) / `10,969 tok/s` (4K, `+10.4%`)**, `C=16` **`1,108.4` (`+8.1%`)**, `C=32` **`1,948.5`** (zero regression); full NVFP4 + FP8 ViT + DFlash2 + 32K KV in **`27.4 GiB`** (`1.16 GiB` Host RSS w/ `--engram-stream`!).<br>**Single RTX 4090 (24 GB, NVFP4 `--no-mtp`)**: **`526.7 tok/s`** (peak **`589.8`**) pinned or **`445.5 tok/s`** (peak `537.6`) in **`23.23 GiB` VRAM / `0.98 GiB` Host RSS**, `5/5` QA PASS! | Custom-rewritten `sm_120a` 3-stage `cp.async` `mxf4nvf4` FP4×FP4 TC grouped MoE (`qwen4_mmq_nvfp4.cuh`, `n_tok >= 64`) + `sm_89/90/120a` blockwise-64 FP8×FP8 TC dense GEMM (`qwen4_mmq_fp8.cuh`) + non-Blackwell fused NVFP4 MMQ + official `repack_nvfp4` converter (`28.5s`, `cos=0.9955`) |
| **🆕 `v0.5.0` Zero-NCCL Symmetric `TP2 + EP2` (`--tp 2`) Across Dual `24 GB – 32 GB` Cards** | **`2× RTX 4080 SUPER` (`--tp 2 --no-mtp`, full `28.36 GiB` `UD-Q6_K_XL + DFlash2 + 64K FP8 KV`, weights `14.74 + 13.11 GiB`, total `17.85 + 14.21 GiB`)**: `0-DIFF` `100%` · **`6.3K` Prefill `5,366.3 tok/s`** · `C=1` **`375.5` (JSON) / `250.8 tok/s`** · Ragged Batch DFlash2 `C=8` **`650.8 E2E / 717.7 dec`** · `C=16` **`824.6 / 888.4`** · `C=32` **`1,063.9 E2E / 1,128.9 dec tok/s`**!<br>**`2× RTX 4090 24 GB`**: `C=1` **`426.2` (pk `531.6`)** · 720p OCR **`484.9 tok/s`**! | Full Symmetric `TP2 + EP2` (`qwen4_tp.rs`): shards GDN (`8 QK / 16 V`), QSA (`8 Q / 1 KV` + `50%` KV cache), Shared Expert (`ff/2`), and `128` routed experts per GPU with BF16-snapped `4 KiB/tok` wire transport (`cos=0.999923`, `32/32` graphed tokens bit-exact) |
| **Interleaved Chunked Prefill + Adaptive Batch MTP + Batch DFlash2 (`C=2..4`)** | **Chunked Prefill (`--chunk-prefill 512`, 4090 48G `UD-Q6`)**: Cuts worst streaming freeze **Max ITL `7.39×` (`780.8 → 105.7 ms`)** under 2× 5,797-tok bursts.<br>**Adaptive Batch MTP (`auto`, A800 `Q4_K_M`)**: Auto-probes 24 drafts → triggers **`176` bypasses**, recovering `0.843×/0.868×` negative ROI to **`0.989×/0.995×`** (4090 48G `UD-Q6` keeps **`+23.4%`** `C=2` / **`+15.3%`** `C=4`!).<br>**Batch DFlash2 (`C=2..4`, works w/ `--no-mtp`, `+120 MiB` VRAM)**: 5090 NVFP4 `C=2` **`609.3 tok/s` (`+25.1%`, `304.6/user`, `2/2` bit-exact)**, `C=4` **`705.8` (`4/4` bit-exact, `82.2%` accept)**; A800 `C=2` **`+10.6%`** (`80.6%` accept)! | True `ActiveQwen4SlotState::Prefilling` wave interleaving + closed-loop live `tok/s` Adaptive MTP ROI controller + 16-slot zero-replay GDN/PLE checkpoints (`n_ver = C*(k+1) <= 16`) |
| **Zero-Overhead Joint FSM `json_schema` + DFlash2 + Deterministic Jump-Forward** | **RTX 5090 (NVFP4)**: Strict schema **`4/4`**, **`227.9 → 345.0 tok/s` (`+51.4%`, peak `417.6 tok/s`)**, `32` zero-drafter-cost jump tokens.<br>**RTX 4090 48G (`UD-Q6_K_XL`)**: Strict schema **`4/4`**, **`162.1 → 230.4 tok/s` (`+42.1%`, peak `283.3 tok/s`)**, `34` jump tokens! | Single-stream grammar stays on `CudaQwen4Engine + DFlash2` with CUDA-Graph-captured per-position masked verify + `JsonGrammarSession::forced_draft_tokens` proposing forced JSON keys/punctuation at zero drafter cost |
| **Single-Node 3-Tier Prefix Cache (`VRAM → Host DRAM → NVMe`) + Prometheus Histograms** | **RTX 4090 48G (`UD-Q6_K_XL`, `3,654` cached tok)**:<br>• **Tier-2 Host DRAM Promotion**: `655.35 → 141.28 ms` (**`4.64×` TTFT speedup**, `saved_tokens=3,654`).<br>• **Tier-3 NVMe Cold Reload Across Full Server Restart** (`109.4 MB` `.q4kv`): `631.94 → 347.31 ms` (**`1.82×` speedup**, `100%` exact match!).<br>• **Prometheus `/metrics`**: Lock-free `loopy_ttft_seconds_bucket` & `loopy_tpot_seconds_bucket`, 3-tier hits/entries, spec accept rates, adaptive MTP bypasses & jump tokens! | Automatic LRU spill VRAM → pinned Host DRAM (`--kv-host-cache-gb`) → atomic `.q4kv` NVMe files (`--kv-cache-dir`) with model/KV-bits fingerprint + FNV-1a integrity checksum & boot auto-indexing |
| **Native Omni Multimodal: Vision, Video & Audio (`AuT-648M` + `FP8 ViT`)** | **Vision & Video (`FP8 ViT 0.85 GiB` / `BF16 1.20 GiB`)**: 5090 `632.9` GIF · `602.2` Multi-Img · `598.5` MP4 · `C=16` `604.3` · **`102.9K img/h` & `55.4K vid/h`** `/v1/decide`; 4090 48G **`8/8` img (`65.7K/h`) & `6/6` MP4 (`40.8K/h`)**.<br>**Native Audio (`--audio-mmproj`, `0.74 GiB` FP8 AuT-648M on 4090 48G `UD-Q6`, full Omni in `36.5 GiB`)**: EN ASR **`395.1 tok/s`** · ZH ASR `132.8 tok/s` · Joint Image+Audio **`381.0 tok/s`** · Audio `/v1/decide` **`93,205 clips/h`**! | Custom-rewritten 27-layer ViT (`qwen4_vision.cu`, FP8/BF16, `cos=0.9996`) + 32-layer AuT-648M audio encoder + Zero-LoRA bridge (`qwen4_audio.cu`) + 3D Interleaved M-RoPE + multimodal radix prefix cache |
| **Cross-Arch FP16 TC DFlash2 (`sm_80 / 89 / 90 / 120a`) + `1M` Context + `C=128` Batching** | **H800 PCIe (`sm_90`, `UD-Q6`)**: FP16 TC DFlash2 **`261.0 → 368.3 tok/s` (`+41.1%`, peak `477.6`, `+15.0%` vs MTP, `4/4` bit-exact)**!<br>**A800-SXM4 (`sm_80`, `Q4_K_M`)**: DFlash2 **`193.9 → 316.8 tok/s` (`+63.4%`, peak `386.4`, `+28.4%` vs MTP)**!<br>**True `1M` Needle**: All 5 GPU tiers PASS (`31.9 GiB` on 32G 5090, `172.9s` TTFT `3.12×`, `128–157 tok/s`; Mega-Pool up to **`11.23M` KV** on 96G).<br>**Batching & Text `/v1/decide`**: PRO 6000 `C=128` **`3,380 E2E / 3,727 dec`** (`Q4 bench: 3,954`), 5090 `C=64` **`3,256 E2E`**, Text `/v1/decide` up to **`674,902/h`**! | Native `mma.sync.aligned.m16n8k16` FP16 Tensor-Core DFlash2 (`inkling2_dspark.cu`) + FP16 TC Lightning Indexer + Packed Ragged Prefill + `100%` lossless `temp > 0` $p/q$ speculative rejection sampling (`2.04×`) |

---

## Quickstart

### Option A — 1-Command Auto-Deploy Script (Auto-Detects `24G / 32G / 48G / 80G / 96G` GPUs)

```bash
git clone https://github.com/fjlmcm/qwen4-apex.git && cd qwen4-apex

# 1. Auto Mode (48G–96G -> Near-Lossless UD-Q6_K_XL + Q8_0 Engram; 32G -> Q4_K_M + DFlash2):
./scripts/deploy_local_gpu.sh

# 2. Enable Native Multimodal Vision & Video (--mmproj mmproj-BF16.gguf, 0.85 GiB FP8 / 1.20 GiB BF16):
ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh

# 3. Single 32 GB RTX 5090 Near-Lossless Text Mode (UD-Q6_K_XL > FP8 via --no-mtp + DFlash2):
QUALITY=ud-q6 ./scripts/deploy_local_gpu.sh

# 4. Dedicated 0-Decode Text + Image/Video Decision Engine Mode (POST /v1/decide Mega-Pool):
DECISION_MODE=1 ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh
```

*(Users in mainland China can prefix `HF_ENDPOINT=https://hf-mirror.com` to accelerate weight downloads.)*

### Option B — Zero-Compile Prebuilt Linux `x86_64` Binary (`CUDA 12.8` · `GLIBC 2.31+` · `sm_80 / 86 / 89 / 90 / 120a`)

```bash
curl -fsSLO https://github.com/fjlmcm/qwen4-apex/releases/latest/download/loopy-linux-x64.gz
curl -fsSLO https://github.com/fjlmcm/qwen4-apex/releases/latest/download/SHA256SUMS.txt
grep "loopy-linux-x64.gz$" SHA256SUMS.txt | sha256sum -c -
gunzip -f loopy-linux-x64.gz && chmod +x loopy-linux-x64

# 1. Production 48 GB–96 GB (Near-Lossless UD-Q6_K_XL + Chunked Prefill + 3-Tier VRAM/Host/NVMe KV + Vision):
./loopy-linux-x64 pull qwen4-35b-ud-q6_k_xl && ./loopy-linux-x64 pull qwen4-35b-engram-q8_0 && ./loopy-linux-x64 pull qwen4-35b-mmproj
LOOPY_QWEN4_GDN_BF16=1 ./loopy-linux-x64 serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file \
  --mmproj ~/.cache/loopy/models/mmproj-BF16.gguf \
  --kv-bits 8 --mega-pool --parallel 64 --ctx-size 1048576 \
  --chunk-prefill 512 --kv-host-cache-gb 16 --kv-cache-dir /var/cache/qwen4-kv \
  --host 0.0.0.0 --port 8000

# 2. Single 24 GB RTX 4090 or 32 GB RTX 5090 with Native NVFP4 (repack UD-Q6_K_XL -> 20.25 GiB NVFP4 in 28s):
cargo run --release -p loopy-gguf --example repack_nvfp4 -- \
  Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf engram-Q8_0.gguf_file Qwen4-35B-A3B-NVFP4.gguf
./loopy-linux-x64 serve Qwen4-35B-A3B-NVFP4.gguf \
  --ple engram-Q8_0.gguf_file --engram-stream --no-mtp --assistant ./dflash2 \
  --kv-bits 8 --parallel 1 --ctx-size 16384 --host 0.0.0.0 --port 8000

# 3. Dual 24 GB RTX 4090 Zero-NCCL TP=2 / EP=2 (Near-Lossless UD-Q6_K_XL + Vision + DFlash2 + C=16):
./loopy-linux-x64 serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file \
  --mmproj ~/.cache/loopy/models/mmproj-BF16.gguf \
  --tp 2 --no-mtp --kv-bits 8 --parallel 16 --ctx-size 16384 --host 0.0.0.0 --port 8000

# 4. v0.5.0 Unified Dual-Brain Decision Engine (Qwen4-35B + Native SenseNova-4B on ONE 48G–96G GPU):
./loopy-linux-x64 serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file --assistant ./dflash2 \
  --decision-model ./SenseNova-Decision-4B-Q8_0.gguf \
  --decision-mmproj ./mmproj-SenseNova-Decision-4B-F16.gguf \
  --presets-dir ./my_presets --decision-profile decisive \
  --kv-bits 8 --parallel 16 --ctx-size 16384 --host 0.0.0.0 --port 8000

# 5. v0.5.0 Standalone SenseNova-Decision-4B Fast Brain (Only 5.56 GiB VRAM, zero KV cache, C=64 216.4K/h & C=16 Vision 170.0K heads/h!):
./loopy-linux-x64 serve ./SenseNova-Decision-4B-Q8_0.gguf \
  --mmproj ./mmproj-SenseNova-Decision-4B-F16.gguf \
  --presets-dir ./my_presets --parallel 64 --host 0.0.0.0 --port 8000
```

---

## Unified Dual-Brain Decision Engine (`v0.5.0`)

![Qwen4-Apex v0.5.0 Unified Dual-Brain Decision Engine](docs/assets/dual_brain_decision.svg)

- **1 Engine, 2 Brains**: Run **SenseNova-Decision-4B** standalone (`5.50 GiB`), **Qwen4-35B-A3B** standalone, or **both co-resident in ONE process & ONE GPU** (`40.97→42.30 GiB` on RTX 4090 48 GB, isolated per CUDA stream with `0` errors across `2,960` concurrent mixed requests up to `C=64`!) with `routing: "cascade_auto"` (`4B` screens at `27–75 ms` → uncertain or high-risk cases automatically escalate to `35B` `<think>` audit & Joint FSM+DFlash2 JSON extraction!).
- **8 Core Head Primitives + Extensible `DecisionHead` Trait + Conditional DAG (`when`)**: `choice`, `boolean`/`noul`, `score`, `multi_label`, `pairwise` (symmetric position-bias debiasing), `rank`, `bbox`/`box` (`98.61%` IoU vs SenseNova official + explicit `predicted_iou`), `temporal_grounding`, and `extract` (`35B` strict JSON Schema).
- **12 Built-In Industry Presets + `--presets-dir` YAML/JSON Hot-Load + SHA-256 Audit Headers**:
  - **Trust & Safety**: `safety.mlcommons.v1`, `safety.openai_compat.v1`, `safety.cn_content.v1`
  - **Guardrails**: `guardrail.owasp_llm.v1`, `guardrail.agent_action.v1`
  - **Judge & RAG**: `judge.rubric_5pt.v1`, `judge.pairwise_arena.v1`, `rag.rerank.v1`, `rag.faithfulness.v1`
  - **Vision & Video**: `vision.gui_ground.v1`, `vision.defect_inspect.v1`, `video.event_clip.v1`
- **Multi-Protocol Drop-In Endpoints**: `POST /v1/decisions` (alias `/v1/systemone`), `GET /v1/decisions/presets`, `POST /v1/moderations` (OpenAI drop-in), `POST /v1/rerank` (Cohere/Jina drop-in), plus legacy `POST /v1/decide` (see [`docs/api.md`](docs/api.md#unified-dual-brain-decision-engine-v050)).

### Canonical Decision Benchmark (`DecisionBench v3-Hard` · 212 Bilingual Cases · Single Models vs Cascades Separated)

![DecisionBench v3-Hard Single Models vs Dual-Brain Cascades](docs/assets/dual_brain_iq.svg)

Frozen, SHA-256-fingerprinted hard bilingual benchmark (`196` H2H cases / `45.9%` Chinese / `23` long-context cases up to `3,032` ch / `16` Abstention-Conflict / multi-step Agent & multi-turn Crescendo safety / `800×520` realistic GUI & table Vision + `16` exclusivity cases) on physical RTX 4090 48 GB. **Track A (Standalone Single Models)** and **Track B (Dual-Brain Cascade Systems)** are strictly separated — full report in [`docs/DUAL_BRAIN_IQ_BENCHMARK.md`](docs/DUAL_BRAIN_IQ_BENCHMARK.md), official leaderboard in [`benchmarks/decision_bench/LEADERBOARD_V3.md`](benchmarks/decision_bench/LEADERBOARD_V3.md) ([`v2-Core`](benchmarks/decision_bench/LEADERBOARD.md)), reusable runner in [`benchmarks/decision_bench/runner.py`](benchmarks/decision_bench/runner.py):

**Track A — Standalone Single Models (`196` Hard Cases)**

| Rank | Standalone Single Model | Overall Acc | Pure-Text (`180`) | Vision (`16`) | EN / ZH | Long-Ctx (`23`) | P50 / Avg (ms) | `ECE` (↓) | Pairwise Consist. |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`Qwen4-35B-A3B` S2 (`<think>`)** | **`189/196` (`96.43%`)** | **`96.67%`** | **`93.8%`** | **`96.2 / 96.7%`** | **`100.0%`** | `1,149` / `1,826` | **`0.0237`** | `68.8%` |
| **2** | **`SenseNova-Decision-4B` (`5.5 GiB`, 0-KV)** | **`176/196` (`89.80%`)** | `90.00%` | `87.5%` | `87.7 / 92.2%` | `87.0%` | **`77.7`** / **`72.3`** | `0.0436` | **`100.0%`** |
| **3** | **`Qwen4-35B-A3B` S1 (0-Decode)** | `128/196` (`65.31%`) | `67.22%` | `43.8%` | `61.3 / 70.0%` | `69.6%` | `104.0` / `109.9` | `0.1430` | `93.8%` |

**Track B — Dual-Brain Cascade System (`conf<0.92`, Separate Track)**

| Rank | Dual-Brain Cascade System | Overall Acc | Δ vs 4B / Deep S2 | Vision (`16`) | P50 / Avg (ms) | Esc % | `ECE` (↓) | Dual VRAM |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`4B → Qwen4-35B <think>` (Live)** | **`190/196` (`96.94%`)** *(beats both solo!)* | **`+7.14` / `+0.51 pp`** | **`100.0%`** | **`91.5`** / **`746.6`** (`12.6×` P50) | `26.0%` | **`0.0153`** | `40.77 GiB` |

*Track C Exclusivity (`16` cases): `4B` native `bbox` **`4/4 PASS` (`avg IoU = 0.9012`, GUI button `0.9179`)**; bilingual JSON `extract` on `Qwen4-35B` **`12/12` schema, `10/12` exact (`93.6%` fields)** in **`223.4 ms`** avg. Zero joint misses (`0/196`, Oracle Union = `100%`).*
*Single-Card Mixed-Concurrency Stress (`2,960` reqs, `0` errors on RTX 4090 48 GB · [`dual_brain_concurrency_4090_48g.json`](benchmarks/decision_bench/results/dual_brain_concurrency_4090_48g.json)): `4B` solo saturates at **`56.1 req/s` (`202.1K/h`)**; co-resident `Qwen4-35B + 4B` (`40.97→42.30 GiB`) has **`0%` idle tax (`56.3/s`)**, sustains **`27.3–27.7 req/s` (`98.4K–99.8K/h`, `+2%–5%` Fast P99 jitter)** @ `5%` esc, **`19.6 req/s` (`70.6K/h`, `+8.8%` P99)** @ `10%` esc, and **`10.3 req/s` (`37.2K/h`)** @ `25%` esc (`9.2×`/`6.5×`/`3.4×` vs `3.00/s` Deep-Only S2).*

### Option C — Docker / GitHub Container Registry (Includes `ffmpeg` for MP4/WebM Video & Audio)

```bash
docker run --gpus all -p 8000:8000 -v ./models:/models \
  -e LOOPY_PULL_MODELS="qwen4-35b-ud-q6_k_xl,qwen4-35b-engram-q8_0,qwen4-35b-mmproj" \
  -e LOOPY_QWEN4_PLE="/models/engram-Q8_0.gguf_file" \
  -e LOOPY_MMPROJ="/models/mmproj-BF16.gguf" \
  -e LOOPY_QWEN4_GDN_BF16="1" \
  ghcr.io/fjlmcm/qwen4-apex:latest \
  serve qwen4-35b-ud-q6_k_xl --kv-bits 8 --mega-pool --parallel 64 --ctx-size 1048576 --chunk-prefill 512 --host 0.0.0.0 --port 8000
```

---

## Which GPU & Weight Should I Pick? (Plain-English Guide)

*(Host RAM note: Use `--engram-stream` to keep Host RAM under **`1.2 GiB`** on machines with `16–32 GB` RAM; on servers with `64 GB+` RAM, default pinned host Engram unlocks maximum speed.)*

| Your Everyday Scenario | Best GPU Match | Recommended Weight & Why (In Plain Words) | Command / Setup |
| :--- | :--- | :--- | :--- |
| **Single `24 GB` home desktop card running full 35B-A3B!** | **`Single RTX 4090 (24 GB)`** | **`NVFP4` (`20.25 GiB`) + `--no-mtp` + `DFlash2`** — Fits in `23.2 GiB` VRAM (**`< 1 GiB` Host RAM** with `--engram-stream`!) and streams code at **`445.5–526.7 tok/s`** (peak **`589.8`**), passing `5/5` QA checks! | Repack `NVFP4` + `--no-mtp --engram-stream` |
| **Dual `24 GB` workstation cards running near-lossless `UD-Q6_K_XL` + Vision** | **`2× RTX 4090 (24 GB)`** | **`UD-Q6_K_XL` + `--tp 2 --no-mtp` + `DFlash2` + `FP8 ViT`** — Zero-NCCL P2P splits experts across both cards (`22.2G + 13.2G`), hitting **`426–532 tok/s`** `C=1`, **`485 tok/s`** 720p OCR, and **`765 tok/s`** at `C=16`! | `--tp 2 --no-mtp --mmproj ... --parallel 16` |
| **Fastest single desktop GPU for coding, structured JSON & Blackwell FP4** | **`RTX 5090 (32 GB)`** | **`NVFP4` (`20.25 GiB`) + `DFlash2`** (`749.8` avg, **peak `845.2 tok/s`**, **`10.97K tok/s`** `mxf4nvf4` prefill, **`345–418 tok/s`** strict JSON, **`609 tok/s`** Batch DFlash2 `C=2`) — or **`UD-Q6_K_XL` `--no-mtp`** (`588 tok/s`, `>FP8` quality) — or **`Q4_K_M`** for full **`1M`** context & **`C=64` (`3,256 E2E`)**! | `NVFP4` or `QUALITY=ud-q6` / `ENABLE_VISION=1` |
| **Enterprise Dual-Brain Decision Gateway (`4B` Fast Screen + `35B` `<think>` Audit + `bbox` + Strict JSON)** | **`RTX 4090 48 GB`** / **`RTX PRO 6000 (96 GB)`** *(or `8 GB+` GPU for `4B` alone)* | **`Qwen4-35B UD-Q6` + `--decision-model SenseNova-4B-Q8`** — Both brains co-reside in **`39.87 GiB`** on ONE 48 GB GPU (`73 ms` safe fast-path, automatic `<think>` audit on attacks, `548 ms` 3-head `choice+bbox+JSON`); or run `4B` alone in **`5.50 GiB`** at **`202.3K/h`**! | `--decision-model SenseNova-4B.gguf --presets-dir ...` |
| **All-around production workhorse: near-lossless Omni (Vision + Video + Audio) + `1M` FP8 + 3-Tier KV** | **`RTX 4090 48 GB`** *(or `L40S` / `RTX 6000 Ada`)* | **`UD-Q6_K_XL` + `Q8_0` Engram + Vision/Video + Audio (`AuT-648M`)** — Co-resident in `36.5 GiB` (`93K audio/h`, `65.7K img/h`, `40.8K vid/h`), **`7.39×`** lower Max ITL via `--chunk-prefill 512`, **`4.64×` Host / `1.82×` NVMe** KV reload, and **`1M FP8`** in `43 GiB`! | `ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh` |
| **Enterprise high-concurrency API & multi-million-token shared memory pool** | **`RTX PRO 6000 (96 GB)`**<br>or **`H800 / H100 (80 GB)`** | **`UD-Q6_K_XL` + `Q8_0` Engram + `DFlash2`** — Handles **128 simultaneous chats** (`3,380 E2E` PRO 6000 / `2,646 E2E` H800) with **5.45M–10.04M** KV pool. In `v0.3.0`, H800 FP16 TC DFlash2 jumps **`+41.1%`** to **`368.3 tok/s` (peak `477.6`)**, beating MTP by `+15%`! | `./scripts/deploy_local_gpu.sh` |
| **Existing Ampere data-center cluster reuse (`A100 / A800 80 GB`)** | **`A800 / A100 (80 GB)`** | **`Q4_K_M` + `DFlash2` + `Adaptive Batch MTP`** — `v0.3.0` lifts A800 DFlash2 **`+63.4%`** to **`316.8 tok/s` (peak `386.4`)**, runs `C=128` at **`2,305 E2E`**, and auto-bypasses negative-ROI Batch MTP (`0.995×`)! | `QUALITY=q4 ./scripts/deploy_local_gpu.sh` |

---

## Benchmarks & Architecture Overview

![Qwen4-Apex v0.5.0 Multi-GPU Hero Benchmarks](docs/assets/hero_benchmarks.svg)

### Cross-Architecture Real-Hardware Verification Matrix (`v0.5.0` · `24 GB – 96 GB` · `sm_80 / 89 / 90 / 120a`)

Every configuration below was benchmarked on physical NVIDIA hardware using our multi-arch CUDA 12.8 build, with **`182/182` host tests** and **`11/11` `qwen4_apex_tests`** passing across `sm_80`, `sm_89`, and `sm_120a`:

![Qwen4-Apex v0.5.0 Multi-Config GPU Matrix](docs/assets/multi_gpu_matrix.svg)

| GPU (VRAM, Arch) | Weight & Mode | `C=1` Best (`DFlash2` / `MTP`) | Batch & Deep-4 Highlights | `POST /v1/decide` | `1M` Needle & KV Pool |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RTX PRO 6000 (96 GB, `sm_120a`)** | `UD-Q6_K_XL` + `engram-Q8_0` | **`522.2`** (pk `591.3`) · `t1.0`: `325.5` | `C=128`: **`3,380 E2E`** (`3,727 dec`) *(Q4: `3,954`)* | **`590.8K/h`** text (`524K/h` 2.9K) | **PASS** `1M FP8` (`43.2G` · `133 tok/s`) · **`10.04M` NF4** |
| **RTX 5090 (32 GB, `sm_120a`)** | `NVFP4` (`20.25 GiB`) `--no-mtp` | **`749.8`** (pk **`845.2`**) · Str `524.2` | **`10.97K`** `mxf4` prefill (`+11%`) · `C=32` **`1,949`** · BDF2 `C=2` **`609.3` (`+25%`, `2/2`)** · FSM+DF2 **`345.0` (`+51%`, pk `418`)** | — | `27.4 GiB` full NVFP4 + FP8 ViT + DF2 + 32K (`1.16G` RSS) |
| **RTX 5090 (32 GB, `sm_120a`)** | `Q4_K_M` / `UD-Q6 --no-mtp` | `Q4`: **`632.2`** (`t1.0`: **`438.4`**, `2.04×`)<br>`UD-Q6`: **`587.9`** (pk `647.2`, `31.8G`) | `Q4 C=64`: **`3,256 E2E`** (`3,565 dec`) · Vision/Video **`632.9` GIF / `602.2` Img / `598.5` MP4** · `C=16` MM `604.3` | **`674.9K/h`** text · **`102.9K`** img/h · **`55.4K`** vid/h | **PASS** `1M NF4` (`31.9G` · `172.9s` `3.12×` · `128 tok/s`) |
| **H800 PCIe (80 GB, `sm_90`)** | `UD-Q6_K_XL` + `engram-Q8_0` | **`368.3`** (pk **`477.6`**, FP16 TC DF2 **`+41.1%`**, `4/4` exact) | `C=128`: **`2,646 E2E`** (`2,966 dec`, `t0.7`: `2,124`) | **`432.1K/h`** text (`358K/h` 2.9K) | **PASS** `1M FP8` (`43.2G` · `92 tok/s`) · **`7.26M` NF4** |
| **RTX 4090 (48 GB, `sm_89`)** | `UD-Q6_K_XL` + `Omni` | **`349.2`** MTP · **`391.4`** Img · **`381.0`** Omni · **`395.1`** EN ASR | `C=64`: **`1,985 E2E`** · Chunked Prefill **`7.39×` Max ITL** · Batch MTP `+23.4%` (`C=2`) · FSM+DF2 **`230.4` (`+42%`)** | **`403.0K/h`** text · **`93.2K`** audio/h · **`65.7K`** img (`8/8`) · **`40.8K`** vid (`6/6`) | **PASS** `1M FP8` (`43.0G` · `157 tok/s`) · **3-Tier KV: Host `4.64×` / NVMe `1.82×`** |
| **A800-SXM4 (80 GB, `sm_80`)** | `Q4_K_M` | **`316.8`** (pk **`386.4`**, DF2 **`+63.4%`**, `+28.4%` vs MTP) | `C=128`: **`2,305 E2E`** (`2,588 dec`) · **Adaptive MTP `0.995×`** (`176` bypasses) · Batch DF2 `C=2` **`+10.6%`** | **`361.7K/h`** text (`280K/h` 2.9K) | **PASS** `1M FP8` (`36.3G` · `75 tok/s`) · **`8.48M` NF4** |
| **`2× RTX 4090` (`24 GB`, `sm_89`)** | `UD-Q6_K_XL` `--tp 2 --no-mtp` | **`426.2`** (pk **`531.6`**) · 720p OCR **`484.9`** | Zero-NCCL EP=2: `C=4` **`386.1`** · `C=8` **`621.0`** · `C=16` **`765.4 tok/s`** | — | `22.2 GiB + 13.2 GiB` (`+DFlash2 +FP8 ViT +32K FP8 KV`) |
| **`Single RTX 4090` (`24 GB`, `sm_89`)** | `NVFP4` (`20.25 GiB`) `--no-mtp` | **`526.7`** (pk **`589.8`**) pinned · **`445.5`** (`--engram-stream`) | Single-24 GB 35B-A3B unlock (`5/5` QA PASS; `C=16` OOMs on 24 GB) | — | **`23.23 GiB` VRAM / `0.98 GiB` Host RSS** (`--engram-stream`) |

### `1M` Long-Context, Omni `0-Decode` Decision Engine & Deep-4 Production Serving

![Qwen4-Apex v0.5.0 1M Context, Omni Decision Engine and Production Serving](docs/assets/decision_longctx.svg)

*Honest engineering boundaries:*
- *`mxf4nvf4` FP4×FP4 TC (`qwen4_mmq_nvfp4.cuh`) automatically activates at `n_tok >= 64` (overridable via `LOOPY_QWEN4_NVFP4_TC_MIN_TOK`): compute-bound Prefill gains **`+10.4%–+11.0%`**, while bandwidth-bound `C=32` (`~1 tok/expert`) stays on `qwen4_mmq` for zero regression (`1,948.5 tok/s`).*
- *Batch DFlash2 (`C=2..4`, `n_ver = C*(k+1) <= 16`) shines at `C=2` (`+25.1%` 5090 / `+10.6%` A800, 100% bit-exact), whereas at `C=4` (`k<=3`) serial drafting yields `+1.9%` on 5090 and `0.906×` on 2 TB/s HBM A800.*
- *Interleaved Chunked Prefill (`--chunk-prefill 512`) cuts worst Max ITL freeze **`7.39×`** (`780.8 → 105.7 ms`) while trading P99 ITL during active bursts (`90.6 ms`) and long-prompt TTFT (`770 → 1,051 ms`); tune `--chunk-prefill 256/512/1024` per SLA.*

Full kernel architecture diagrams, `v0.1.0 → v0.5.0` ablations, and API docs are in [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) and [`docs/api.md`](docs/api.md).

---

## Verification & Reproducibility

```bash
# Run local host unit tests (182/182: 11 core + 43 cuda + 21 engine + 54 gguf + 53 cli):
cargo test --workspace --lib && cargo test -p loopy-cli --bin loopy

# Run on-GPU Qwen4-Apex CUDA kernel tests (11/11 incl. test_8 Batch MTP, test_9 TP=2, test_10 NVFP4, test_11 Deep-4):
cargo test --release -p loopy-engine --test qwen4_apex_tests -- --test-threads=1

# Run live HTTP E2E (Chat + Lossless temp>0 + Joint FSM JSON + C=16 + /v1/decide + Vision):
python3 benchmarks/verify_e2e.py
python3 benchmarks/verify_decide.py
```

---

## Attributions & License

Dual-licensed under **MIT OR Apache-2.0** (see [`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE), and [`NOTICE`](NOTICE)).

- Deeply refactored and extended from [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy) (MIT OR Apache-2.0).
- Model ecosystem credits (weights are **not** bundled in this repository): [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen), [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q6_K_XL`, `engram-Q8_0` & `mmproj-BF16.gguf`), [`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), and [`OpenSenseNova/SenseNova-Decision`](https://github.com/OpenSenseNova/SenseNova-Decision) (Apache-2.0, `SenseNova-Decision-4B` architecture & evaluation conventions).
