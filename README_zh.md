# Qwen4-Apex

**面向 `24 GB – 96 GB` NVIDIA GPU 的零 Python、深度重写 CUDA + Rust 全模态推理与统一双脑决策引擎（`Qwen4-35B-A3B` + 原生 `SenseNova-Decision-4B`）**

[![Release](https://img.shields.io/badge/Release-v0.5.0-f59e0b.svg)](https://github.com/fjlmcm/qwen4-apex/releases/latest)
[![Dual-Brain](https://img.shields.io/badge/双脑引擎-Qwen4--35B%20%2B%20SenseNova--4B%20%C2%B7%208大决策头%20%C2%B7%20Video--187-ec4899.svg)](#统一双脑行业级决策引擎v050)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 12.8](https://img.shields.io/badge/CUDA%2012.8-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Omni](https://img.shields.io/badge/Omni-视觉%20%C2%B7%20视频%20%C2%B7%20音频%20(AuT--648M)-06b6d4.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Blackwell](https://img.shields.io/badge/Blackwell%20%26%20Ada-原生%20NVFP4%20mxf4%20%C2%B7%20FP8%20TC%20%C2%B7%20单24G解锁-10b981.svg)](crates/loopy-cuda/kernels/qwen4_mmq_nvfp4.cuh)
[![Context](https://img.shields.io/badge/Context-32G%201M%20%C2%B7%20三级%20VRAM%2F主存%2FNVMe%20KV-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)

[English](README.md) | **简体中文** | [日本語](README_ja.md)

**`qwen4-apex`** 是一套独立部署、零 Python 依赖、基于 **CUDA + Rust** 深度重写的全模态推理与**统一双脑决策引擎**（在 [`loopy`](https://github.com/itsthecsguy/loopy) 基础上深度重构并大幅扩展）。**1 套引擎可同时开启 2 颗大脑（亦可各自独立运行）**：**深度脑 `Qwen4-35B-A3B`**（Gated DeltaNet + 稀疏闪电索引 QSA + Engram PLE MoE + 27 层视觉/视频 ViT + 32 层 AuT-648M 音频 + `<think>` 深度审计与联合 FSM+DFlash2 严格 JSON 提取）与原生**快决策脑 `SenseNova-Decision-4B`**（零 KV 缓存、零持久 GDN 状态的 Packed Ragged 批处理 `Qwen3.5` CUDA 引擎 + 原生 `head_dim=64` CUDA 视觉 ViT + 255 类 `cls.output` / `bbox` 目标定位 / `temporal` 时序定位，独立仅占 **`5.50 GiB`**）。单份二进制提供 OpenAI（`/v1/chat/completions`、`/v1/moderations`）、Anthropic（`/v1/messages`）、Cohere/Jina（`/v1/rerank`）及统一决策网关（`POST /v1/decisions` / `/v1/systemone`、`POST /v1/decide`），内置 **8 大决策头原语**、**12 套行业标准预设**与 `--presets-dir` YAML/JSON 热加载。

---

## 核心能力速览（`v0.5.0` · 4 代 NVIDIA 架构、8 档真机全验证，`24 GB – 96 GB`）

| 核心能力 | 真机实测成绩 | 关键内核 / 引擎创新 |
| :--- | :--- | :--- |
| **🆕 `v0.5.0` 二阶 `BT=64` WY Tensor-Core GDN + 8 查询块并集稀疏 TC QSA + 混合投机（`DFlash2 + O(1) SamLookup`）** | **`RTX PRO 6000 Blackwell`（96 GB `sm_120a`, `NVFP4`, `64K` KV 仅占 `23.4 GiB`）**：**`14.1K` Prefill 飙至 `11,841.0 tok/s`（仅 `1.19 s`）** · `7.1K` `11,420.2 tok/s` · `C=1` HTTP 4 任务均速 **`515.9 tok/s`**（`json_series` **`575.1`**，`dijkstra` **`527.5`**，`--engram-stream` `1.39 GiB` 主存 **`545.6`**）· `0-DIFF` `100%` · `T=0.7/1.0` `328.3 / 358.6` · `FWHT-256 --kv-bits 4` Ragged 批投机 `C=8` **`714.5 dec`** → `C=128` **`2,273.0 dec tok/s`**。<br>**`sm_89` 48 GB（`UD-Q6_K_XL`）**：**`5.7K` Prefill `7,258.9 tok/s`（较 v0.4.1 翻倍）** · `C=1` `--host-selector` JSON **`410.3`** / Tarjan **`381.6 tok/s`**！ | 二阶 `BT=64` WY BF16 Tensor-Core GDN 预填充（`qwen4_ops.cu`）+ 8 查询块并集 BF16 TC QSA（`qwen4_apex.cu`）+ `O(1)` 后缀自动机 `SamLookup` + `propose_series` 序列外推 + 图捕获 Commit/Inject + 无偏碰撞裁剪 `T>0` 采样 + `FWHT-256` Hadamard 4-bit KV + 4 大社区评测套件 100% 满分兼容 |
| **🆕 `v0.5.0` 统一双脑决策引擎（`Qwen4-35B` + `SenseNova-4B` 视觉暴涨 `3.06×` & 原生 `Video-187`）** | **独立快脑 `SenseNova-4B`（`sm_89` 48G，仅 `5.56 GiB`，`kv=0`）**：官方 `decisive` SHA-256（`8501f87a...`）100% 对齐；文本 `C=1` **`27.98 ms`（`12.84万/h`）**，**`C=64` `21.64万/h`（`60.1/s`，官方 `2.46×`）**；图像双头（`choice+bbox`）`C=1` **`47.8 ms`**，**`C=16` 飙至 `17.00万 heads/h`（`23.6 img/s`，较 v0.4.1 暴涨 `3.06×`！）**；新增 **`Video-187` 视频时序定位 `42.8 ms` GPU 延迟（`IoU 0.816`）**。<br>**单卡双脑同驻混合并发（`2,960` 请求、`0` 报错）**：`0%` 空载损耗（`56.3/s`），`5%` 升级 `9.98万/h`；`DecisionBench v3-Hard` **`96.94%`**（视觉 `100%`）！ | BF16 TC `head_dim=256` FA2 + `BT=64` WY GDN + 零回弹 GPU 视觉注入 + 11 桶 Ragged CUDA Graphs（`qwen35_decision.cu`）+ 原生 `Video-187` 时序头 + 按 `(dev, stream)` 显存隔离 + 8 大决策头 + 12 行业预设 + SHA-256 审计头 |
| **Blackwell `sm_120a` 原生 NVFP4 (`mxf4nvf4` TC) + 单 `24 GB` 显卡解锁（官方 `repack_nvfp4`）** | **RTX 5090 (32 GB, NVFP4 `20.25 GiB`)**：锁页 DFlash2 均速 **`749.8 tok/s`**（**峰值 `845.2`**）；原生 `mxf4nvf4` TC Prefill **`10,943`（2K，`+11.0%`）/ `10,969 tok/s`（4K，`+10.4%`）**，`C=16` **`1,108.4`（`+8.1%`）**，`C=32` **`1,948.5`**（零回退）；NVFP4 + FP8 视觉 + DFlash2 + 32K KV 同驻仅占 **`27.4 GiB`**（`--engram-stream` 主存仅 `1.16 GiB`！）。<br>**单张 RTX 4090 (24 GB, NVFP4 `--no-mtp`)**：锁页 **`526.7 tok/s`**（峰 **`589.8`**），流式 **`445.5 tok/s`**（峰 `537.6`），仅占 **`23.23 GiB` 显存 / `0.98 GiB` 主存**，`5/5` QA 全过！ | 深度重写 `sm_120a` 3 级 `cp.async` `mxf4nvf4` FP4×FP4 TC 分组 MoE（`qwen4_mmq_nvfp4.cuh`，`n_tok >= 64` 分流）+ `sm_89/90/120a` 块级 64 FP8×FP8 TC 稠密 GEMM（`qwen4_mmq_fp8.cuh`）+ 非 Blackwell 融合 NVFP4 MMQ + 官方 `repack_nvfp4`（28.5s，`cos=0.9955`） |
| **🆕 `v0.5.0` 零 NCCL 对称 `TP2 + EP2`（`--tp 2`，双 24G–32G 均衡跑满血 `UD-Q6_K_XL`）** | **双 `RTX 4080 SUPER`（`--tp 2 --no-mtp`，满血 `28.36 GiB` `UD-Q6_K_XL + DFlash2 + 64K FP8 KV`，权重 `14.74 + 13.11 GiB`，运行总显存 `17.85 + 14.21 GiB`）**：`0-DIFF` `100%` · **`6.3K` Prefill `5,366.3 tok/s`** · `C=1` **`375.5` (JSON) / `250.8 tok/s`** · Ragged 批投机 `C=8` **`650.8 E2E / 717.7 dec`** · `C=16` **`824.6 / 888.4`** · `C=32` **`1,063.9 E2E / 1,128.9 dec tok/s`**！<br>**双 RTX 4090 24 GB**：`C=1` **`426.2`（峰 `531.6`）** · 720p OCR **`484.9 tok/s`**！ | 全对称 `TP2 + EP2`（`qwen4_tp.rs`）：双卡对称切分 GDN（每卡 `8 QK / 16 V`）、QSA（每卡 `8 Q / 1 KV` + `50%` KV 池）、共享专家（`ff/2`）与各 `128` 路由专家，BF16 对齐 `4 KiB/tok` 跨卡归约（余弦 `0.999923`，图重放 `32/32` bit-exact） |
| **真实交错分块预填充 + 自适应 Batch MTP + Batch DFlash2 (`C=2..4`)** | **交错分块预填充（`--chunk-prefill 512`，4090 48G `UD-Q6`）**：遭遇 2 路 5,797-tok 长 Prompt 突刺时，在线用户最坏停顿 **Max ITL 降低 `7.39×`（`780.8 → 105.7 ms`）**。<br>**自适应 Batch MTP（`auto`，A800 `Q4_K_M`）**：试探 24 个 draft 后自动触发 **`176` 次旁路**，将 `0.843×/0.868×` 负 ROI 拉回 **`0.989×/0.995×`**（4090 48G `UD-Q6` 保持 `C=2` **`+23.4%`** / `C=4` **`+15.3%`**）。<br>**Batch DFlash2（`C=2..4`，`--no-mtp` 可用，仅 `+120 MiB` 显存）**：5090 NVFP4 `C=2` **`609.3 tok/s`（`+25.1%`，单人 `304.6`，`2/2` bit-exact）**，`C=4` **`705.8`（`4/4` bit-exact，`82.2%` 接受率）**；A800 `C=2` **`+10.6%`**！ | `ActiveQwen4SlotState::Prefilling` 真实交错调度 + 在线闭环 `tok/s` 自适应 MTP 控制器 + 16 槽零重放 GDN/PLE 核内检查点（`n_ver = C*(k+1) <= 16`） |
| **零开销结构化输出（Joint FSM `json_schema` + DFlash2 + Jump-Forward）** | **RTX 5090 (NVFP4)**：严格 Schema **`4/4`**，**`227.9 → 345.0 tok/s`（`+51.4%`，峰 `417.6 tok/s`）**，触发 `32` 个零草拟成本 Jump-Forward token。<br>**RTX 4090 48G (`UD-Q6_K_XL`)**：严格 Schema **`4/4`**，**`162.1 → 230.4 tok/s`（`+42.1%`，峰 `283.3 tok/s`）**，触发 `34` 个 Jump-Forward token！ | 单流语法约束全程留在 `CudaQwen4Engine + DFlash2` + CUDA-Graph 捕获逐位掩码校验 + `JsonGrammarSession::forced_draft_tokens` 零成本跳过确定性 JSON 键名与标点 |
| **单机三级前缀缓存（`VRAM → 主存 DRAM → NVMe`）+ 生产级 Prometheus 直方图** | **RTX 4090 48G（`UD-Q6_K_XL`，`3,654` tok 文档）**：<br>• **Tier-2 主存 DRAM 晋升**：`655.35 → 141.28 ms`（**`4.64×` TTFT 提速**，`saved_tokens=3,654`）。<br>• **Tier-3 NVMe 跨服务重启热加载**（`109.4 MB` `.q4kv`）：`631.94 → 347.31 ms`（**`1.82×` 提速**，`100%` exact match！）。<br>• **Prometheus `/metrics`**：无锁 `loopy_ttft_seconds_bucket` / `loopy_tpot_seconds_bucket` 直方图、三级命中/晋升、投机接受率、自适应 MTP 旁路与 FSM Jump 计数全量就绪！ | VRAM 自动 LRU 驱逐至锁页主存（`--kv-host-cache-gb`）再溢写至原子 `.q4kv` NVMe 文件（`--kv-cache-dir`），内置模型/KV 位数指纹 + FNV-1a 校验与重启自动索引 |
| **原生全模态 Omni：视觉、视频与音频（`AuT-648M` + `FP8 ViT`）** | **视觉与视频（FP8 ViT `0.85 GiB` / BF16 `1.20 GiB`）**：5090 `632.9` GIF · `602.2` 多图 · `598.5` MP4 · `C=16` `604.3` · **`10.29万图/h` & `5.54万视频/h`** `/v1/decide`；4090 48G **`8/8` 图（`6.57万/h`）& `6/6` MP4（`4.08万/h`）**。<br>**原生音频（`--audio-mmproj`，4090 48G `UD-Q6` 仅 `0.74 GiB` FP8 AuT，视+音+DFlash2 同驻 `36.5 GiB`）**：英文 ASR **`395.1 tok/s`** · 中文 ASR `132.8 tok/s` · 图+音联合问答 **`381.0 tok/s`** · 音频 `/v1/decide` **`9.32万条/h`**！ | 深度重写 27 层 ViT（`qwen4_vision.cu`，FP8/BF16，`cos=0.9996`）+ 32 层 AuT-648M 音频编码器与 Zero-LoRA 桥接（`qwen4_audio.cu`）+ 3D 交错 M-RoPE + 多模态 Radix 缓存 |
| **全架构 FP16 TC DFlash2（`sm_80 / 89 / 90 / 120a`）+ `1M` 百万上下文 + `C=128` 批处理** | **H800 PCIe（`sm_90`, `UD-Q6`）**：FP16 TC DFlash2 **`261.0 → 368.3 tok/s`（`+41.1%`，峰 `477.6`，反超内置 MTP `+15.0%`，`4/4` bit-exact）**！<br>**A800-SXM4（`sm_80`, `Q4_K_M`）**：DFlash2 **`193.9 → 316.8 tok/s`（`+63.4%`，峰 `386.4`，领先 MTP `+28.4%`）**！<br>**真 `1M` 捞针**：5 档主力卡全部 PASS（32G 5090 仅 `31.9 GiB`，TTFT `172.9s` `3.12×`，解码 `128–157 tok/s`；96G Mega-Pool 达 **`1,123 万` KV**）。<br>**高并发 & 文本 `/v1/decide`**：PRO 6000 `C=128` **`3,380 E2E / 3,727 dec`**（Q4 压测 `3,954`），5090 `C=64` **`3,256 E2E`**，文本决策高达 **`67.5万/h`**！ | 原生 `mma.sync.aligned.m16n8k16` FP16 Tensor-Core DFlash2 + FP16 TC 闪电索引器 + Packed Ragged 打包预填充 + `100%` 数学无损 `temp > 0` $p/q$ 投机拒绝采样（`2.04×`） |

---

## 快速上手

### 方式 A — 一键自动部署脚本（自动识别 `24G / 32G / 48G / 80G / 96G` 显卡）

```bash
git clone https://github.com/fjlmcm/qwen4-apex.git && cd qwen4-apex

# 1. 自动推荐模式（48G–96G 自动拉取近无损 UD-Q6_K_XL + Q8_0 Engram；32G 自动拉取 Q4_K_M + DFlash2）：
./scripts/deploy_local_gpu.sh

# 2. 开启原生多模态视觉 & 视频能力（mmproj-BF16.gguf，FP8 模式仅增 0.85 GiB 显存）：
ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh

# 3. 单张 32 GB RTX 5090 跑近无损满血级 UD-Q6_K_XL（纯文本，自动开启 --no-mtp + DFlash2）：
QUALITY=ud-q6 ./scripts/deploy_local_gpu.sh

# 4. 专用 0-Decode 图文/视频内容审核决策模式（POST /v1/decide Mega-Pool）：
DECISION_MODE=1 ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh
```

*（国内网络可在命令前加 `HF_ENDPOINT=https://hf-mirror.com` 加速模型下载。）*

### 方式 B — 免编译 Linux `x86_64` 官方预编译胖二进制（`CUDA 12.8` · `GLIBC 2.31+` · 五代架构合一）

```bash
curl -fsSLO https://github.com/fjlmcm/qwen4-apex/releases/latest/download/loopy-linux-x64.gz
curl -fsSLO https://github.com/fjlmcm/qwen4-apex/releases/latest/download/SHA256SUMS.txt
grep "loopy-linux-x64.gz$" SHA256SUMS.txt | sha256sum -c -
gunzip -f loopy-linux-x64.gz && chmod +x loopy-linux-x64

# 1. 48 GB–96 GB 生产级部署（近无损 UD-Q6_K_XL + 交错分块预填充 + 三级 VRAM/主存/NVMe KV + 视觉）：
./loopy-linux-x64 pull qwen4-35b-ud-q6_k_xl && ./loopy-linux-x64 pull qwen4-35b-engram-q8_0 && ./loopy-linux-x64 pull qwen4-35b-mmproj
LOOPY_QWEN4_GDN_BF16=1 ./loopy-linux-x64 serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file \
  --mmproj ~/.cache/loopy/models/mmproj-BF16.gguf \
  --kv-bits 8 --mega-pool --parallel 64 --ctx-size 1048576 \
  --chunk-prefill 512 --kv-host-cache-gb 16 --kv-cache-dir /var/cache/qwen4-kv \
  --host 0.0.0.0 --port 8000

# 2. 单张 24 GB RTX 4090 或 32 GB RTX 5090 跑原生 NVFP4（28s 一键重打包 UD-Q6_K_XL -> 20.25 GiB）：
cargo run --release -p loopy-gguf --example repack_nvfp4 -- \
  Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf engram-Q8_0.gguf_file Qwen4-35B-A3B-NVFP4.gguf
./loopy-linux-x64 serve Qwen4-35B-A3B-NVFP4.gguf \
  --ple engram-Q8_0.gguf_file --engram-stream --no-mtp --assistant ./dflash2 \
  --kv-bits 8 --parallel 1 --ctx-size 16384 --host 0.0.0.0 --port 8000

# 3. 双张 24 GB RTX 4090 零 NCCL TP=2 / EP=2（近无损 UD-Q6_K_XL + 视觉 + DFlash2 + 16 并发）：
./loopy-linux-x64 serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file \
  --mmproj ~/.cache/loopy/models/mmproj-BF16.gguf \
  --tp 2 --no-mtp --kv-bits 8 --parallel 16 --ctx-size 16384 --host 0.0.0.0 --port 8000

# 4. v0.5.0 统一双脑决策引擎（单张 48G–96G 显卡同时开 Qwen4-35B + SenseNova-4B）：
./loopy-linux-x64 serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file --assistant ./dflash2 \
  --decision-model ./SenseNova-Decision-4B-Q8_0.gguf \
  --decision-mmproj ./mmproj-SenseNova-Decision-4B-F16.gguf \
  --presets-dir ./my_presets --decision-profile decisive \
  --kv-bits 8 --parallel 16 --ctx-size 16384 --host 0.0.0.0 --port 8000

# 5. v0.5.0 独立快脑 SenseNova-Decision-4B（仅 5.56 GiB 显存，零 KV 缓存，C=64 文本 21.64万/h · C=16 视觉 17.00万 heads/h）：
./loopy-linux-x64 serve ./SenseNova-Decision-4B-Q8_0.gguf \
  --mmproj ./mmproj-SenseNova-Decision-4B-F16.gguf \
  --presets-dir ./my_presets --parallel 64 --host 0.0.0.0 --port 8000
```

---

## 统一双脑行业级决策引擎（`v0.5.0`）

![Qwen4-Apex v0.5.0 统一双脑决策引擎](docs/assets/dual_brain_decision_zh.svg)

- **1 套引擎，同时开 2 颗大脑**：支持独立运行 **SenseNova-Decision-4B**（仅 `5.50 GiB`）、独立运行 **Qwen4-35B-A3B**，或**单进程单卡双脑同驻**（RTX 4090 48G 占 `40.97→42.30 GiB`，跨流 CUDA scratch 全隔离，实测 `2,960` 次高并发混合请求 `0` 报错）。配合 `routing: "cascade_auto"`，简单请求由 4B 快脑 `27–75 ms` 秒判，低置信/高危拦截自动升级同机 35B 深度脑 `<think>` 深度审计与联合 FSM+DFlash2 严格 JSON 提取！
- **8 大决策头原语 + 可扩展 `DecisionHead` Trait + 条件 DAG（`when`）**：`choice`（单选）、`boolean`/`noul`（二元）、`score`（序数打分）、`multi_label`（多标签矩阵）、`pairwise`（对称交换消除位置偏见）、`rank`（候选排序）、`bbox`/`box`（原生视觉框选，`98.61%` IoU + 显式 `predicted_iou`）、`temporal_grounding`（视频时序定位）及 `extract`（`35B` 严格 JSON Schema 提取）。
- **12 套内置行业标准预设 + `--presets-dir` YAML/JSON 热加载 + SHA-256 审计指纹**：
  - **内容安全**：`safety.mlcommons.v1`（MLCommons 12 风险矩阵）、`safety.openai_compat.v1`（OpenAI 13 类）、`safety.cn_content.v1`（中文合规 5 维 + 0–4 级风险）
  - **护栏风控**：`guardrail.owasp_llm.v1`（OWASP LLM Top-10 注入/越狱/泄密）、`guardrail.agent_action.v1`（Agent 工具调用放行/审批/拦截）
  - **评测与 RAG**：`judge.rubric_5pt.v1`、`judge.pairwise_arena.v1`、`rag.rerank.v1`、`rag.faithfulness.v1`（RAGAS/NLI 幻觉检验）
  - **视觉与视频**：`vision.gui_ground.v1`（GUI 定位）、`vision.defect_inspect.v1`（质检缺陷定位）、`video.event_clip.v1`（视频事件切段）
- **多协议零改造直连网关**：`POST /v1/decisions`（兼容别名 `/v1/systemone`）、`GET /v1/decisions/presets`、`POST /v1/moderations`（OpenAI Moderation 直连）、`POST /v1/rerank`（Cohere/Jina Rerank 直连）及原有 `POST /v1/decide`（详见 [`docs/api.md`](docs/api.md#unified-dual-brain-decision-engine-v050)）。

### 决策模型硬核双语标准基准（`DecisionBench v3-Hard` · 212 题 · 单模型独立榜 vs 级联方案榜严格分离）

![DecisionBench v3-Hard 单模型独立榜 vs 双脑级联方案榜](docs/assets/dual_brain_iq_zh.svg)

冻结 SHA-256 指纹的硬核中英双语标准题库（`196` 题高难盲测 / **`45.9%` 中文** / `23` 题千字级企业长文最长 `3,032` 字 / 16 题「信息不足与规则真冲突转人工」 / 多步 Agent 攻击与多轮渐进越狱 / `800×520` 拟真 GUI 与表格视觉 + `16` 题独占能力），在单张 RTX 4090 48 GB 上严格分轨评测 **Track A（单模型独立榜）** 与 **Track B（双脑级联方案榜）** — 完整报告见 [`docs/DUAL_BRAIN_IQ_BENCHMARK.md`](docs/DUAL_BRAIN_IQ_BENCHMARK.md)，官方分轨榜单 [`benchmarks/decision_bench/LEADERBOARD_V3.md`](benchmarks/decision_bench/LEADERBOARD_V3.md)（[`v2-Core`](benchmarks/decision_bench/LEADERBOARD.md)），可复用评测器见 [`benchmarks/decision_bench/runner.py`](benchmarks/decision_bench/runner.py)：

**Track A — 单模型独立榜（`196` 题硬核盲测，不混入级联）**

| 排名 | 单模型 / 模式 | 总准确率 | 纯文本 (`180`) | 视觉 (`16`) | 英文 / 中文 | 千字长文 (`23`) | P50 / 均延迟 (ms) | `ECE` (↓) | 成对位置一致 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`Qwen4-35B-A3B` S2 (`<think>`)** | **`189/196` (`96.43%`)** | **`96.67%`** | **`93.8%`** | **`96.2 / 96.7%`** | **`100.0%`** | `1,149` / `1,826` | **`0.0237`** | `68.8%` |
| **2** | **`SenseNova-Decision-4B` (`5.5G`, 零KV)** | **`176/196` (`89.80%`)** | `90.00%` | `87.5%` | `87.7 / 92.2%` | `87.0%` | **`77.7`** / **`72.3`** | `0.0436` | **`100.0%`** |
| **3** | **`Qwen4-35B-A3B` S1 (0-Decode)** | `128/196` (`65.31%`) | `67.22%` | `43.8%` | `61.3 / 70.0%` | `69.6%` | `104.0` / `109.9` | `0.1430` | `93.8%` |

**Track B — 双脑级联方案榜（独立赛道，实测反超单深脑）**

| 排名 | 双脑级联方案 (`conf<0.92`) | 总准确率 | 对比 4B / 单深脑 | 视觉 (`16`) | P50 / 均延迟 (ms) | 升级率 | `ECE` (↓) | 双脑显存 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`4B → Qwen4-35B <think>`（实测）** | **`190/196` (`96.94%`)** *(反超双方单脑!)* | **`+7.14` / `+0.51 pp`** | **`100.0%`** | **`91.5`** / **`746.6`** (`12.6×` P50) | `26.0%` | **`0.0153`** | `40.77 GiB` |

*Track C 独占实测（`16` 题）：`4B` 原生 `bbox` **`4/4 PASS`（均 IoU `0.9012`，GUI 红按钮 `0.9179`）**；`Qwen4-35B` 中英 JSON 抽取 **`12/12` Schema 合规、`10/12` 全对（字段 `93.6%`，均 `223.4 ms`）**。双脑零共同错题（`0/196`，理论互补上限 `100%`）。*
*单卡混合并发压测（RTX 4090 48 GB 共 `2,960` 请求、`0` 报错 · [`dual_brain_concurrency_4090_48g.json`](benchmarks/decision_bench/results/dual_brain_concurrency_4090_48g.json)）：单跑 `4B` 峰值 **`56.1 req/s`（`20.21万/h`）**；共驻 `Qwen4-35B + 4B`（`40.97→42.30 GiB`）**`0%` 空载损耗（`56.3/s`）**，`5%` 升级 **`27.3–27.7 req/s`（`9.84–9.98万/h`，快路径 P99 仅抖动 `+2%–5%`）**，`10%` 升级 **`19.6 req/s`（`7.06万/h`，P99 `+8.8%`）**，`25%` 升级 **`10.3 req/s`（`3.72万/h`）**（比纯深脑 S2 `3.00/s` 高 `9.2×`/`6.5×`/`3.4×`）。*

### 方式 C — Docker / GitHub Container Registry（内置 `ffmpeg` 开箱解析 MP4/WebM 与音频）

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

## 我该选哪张显卡和哪种模式？（小白也能看懂的场景指南）

*（主机内存提示：内存紧张的机器加 `--engram-stream` 即可把主机内存压到 **`< 1.2 GiB`**；若系统内存 `>= 64 GB`，默认锁页主机 Engram 可释放极致吐字速度。）*

| 你的日常使用场景 | 最匹配的显卡 | 推荐权重与理由（大白话） | 推荐配置 |
| :--- | :--- | :--- | :--- |
| **家里只有单张 `24 GB` 显卡，也想流畅跑满血级 35B-A3B！** | **`单张 RTX 4090 (24 GB)`** | **`NVFP4`（`20.25 GiB`）+ `--no-mtp` + `DFlash2`** — 仅占 `23.2 GiB` 显存（流式模式仅 **`0.98 GiB` 主存**），写代码飙到 **`445.5–526.7 字/秒`**（峰值 **`589.8`**），5/5 问答全对！ | 重打包 `NVFP4` + `--no-mtp --engram-stream` |
| **两张 `24 GB` 显卡工作站，想跑满血 `UD-Q6_K_XL` + 看图 + 多人并发** | **`双 RTX 4090 (24 GB)`** | **`UD-Q6_K_XL` + `--tp 2 --no-mtp` + `DFlash2` + `FP8 ViT`** — 零 NCCL 跨卡分片（`22.2G + 13.2G`），单人 **`426–532 字/秒`**，720p 看图 **`485 字/秒`**，**16 人并发 `765 tok/s`**！ | `--tp 2 --no-mtp --mmproj ... --parallel 16` |
| **单卡极限个人主机：超快写代码、严格 JSON 输出与 Blackwell 原生 FP4** | **`RTX 5090 (32 GB)`** | **`NVFP4` + `DFlash2`**（**均速 `749.8`、峰 `845.2 tok/s`**、`10.97K` 原生 FP4 预填、严格 JSON **`345–418 tok/s`**、双人批投机 **`609 tok/s`**）— 或 **`UD-Q6 --no-mtp`**（`588 tok/s` 超 FP8 精度）— 或 **`Q4_K_M`** 跑完整 **`1M` 百万字 / `C=64`（`3,256 E2E`）**！ | `NVFP4` 或 `QUALITY=ud-q6` / `ENABLE_VISION=1` |
| **企业级双脑决策网关（4B 毫秒初筛/定位 + 35B `<think>` 深度审计/严格 JSON）** | **`RTX 4090 48 GB`** / **`RTX PRO 6000 (96 GB)`** *（独立跑 4B 仅需 `8 GB+` 显卡）* | **`Qwen4-35B UD-Q6` + `--decision-model SenseNova-4B-Q8`** — 单张 48G 卡同驻双脑仅占 **`39.87 GiB`**（安全调用 `73ms` 秒放、注入攻击自动 35B 深度审计、三头合一 `548ms`）；独立跑 4B 仅占 **`5.50 GiB`** 飙到 **`20.23万/h`**！ | `--decision-model SenseNova-4B.gguf --presets-dir ...` |
| **全能生产主力：近无损全模态（图+视+音）+ 百万字 FP8 + 三级缓存** | **`RTX 4090 48 GB`** *（或 `L40S` / `6000 Ada`）* | **`UD-Q6_K_XL` + 视觉/视频 + 音频（`AuT-648M`）** — 全家桶仅 `36.5 GiB`（音频审核 **`9.32万/h`**、图 `6.57万/h`、视频 `4.08万/h`），交错预填降卡顿 **`7.39×`**，主存/NVMe 三级缓存提速 **`4.64×`/`1.82×`**，1M FP8 仅 `43 GiB`！ | `ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh` |
| **企业级高并发 API 与千万级共享对话记忆池** | **`RTX PRO 6000 (96 GB)`**<br>或 **`H800 / H100 (80 GB)`** | **`UD-Q6_K_XL` + `Q8_0` Engram + `DFlash2`** — 单卡扛起 **128 路高并发**（PRO 6000 `3,380 E2E` / H800 `2,646 E2E`），提供 **545万–1,004万** KV 池。`v0.3.0` H800 FP16 TC DFlash2 暴涨 **`+41.1%`** 至 **`368.3 tok/s`（峰 `477.6`）**，已直接反超内置 MTP！ | `./scripts/deploy_local_gpu.sh` |
| **盘活存量 Ampere 数据中心集群（`A100 / A800 80 GB`）** | **`A800 / A100 (80 GB)`** | **`Q4_K_M` + `DFlash2` + 自适应 Batch MTP** — `v0.3.0` 让 A800 DFlash2 提速 **`+63.4%`** 至 **`316.8 tok/s`（峰 `386.4`）**，`C=128` 达 **`2,305 E2E`**，且散文场景自动旁路负 ROI MTP（`0.995×`）！ | `QUALITY=q4 ./scripts/deploy_local_gpu.sh` |

---

## 全景性能与架构实测

![Qwen4-Apex v0.5.0 多架构真机全景性能](docs/assets/hero_benchmarks_zh.svg)

### 跨架构多档真机实测矩阵（`v0.5.0` · `24 GB – 96 GB` · `sm_80 / 89 / 90 / 120a`）

以下全部成绩均在真实物理 NVIDIA 显卡上实测验证，本地 **`182/182` 单元测试**与真机 **`11/11` `qwen4_apex_tests`**（覆盖 `sm_80` / `sm_89` / `sm_120a`）全部通过：

![Qwen4-Apex v0.5.0 多档真机跨架构矩阵](docs/assets/multi_gpu_matrix_zh.svg)

| 物理显卡（显存，架构） | 权重与模式 | `C=1` 最快（`DFlash2` / `MTP`） | 高并发与深水区实测亮点 | `POST /v1/decide` | `1M` 捞针与显存/缓存水位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RTX PRO 6000 (96 GB, `sm_120a`)** | `UD-Q6_K_XL` + `engram-Q8_0` | **`522.2`**（峰 `591.3`）· `t1.0`: `325.5` | `C=128`: **`3,380 E2E`**（`3,727 dec`）*(Q4 压测 `3,954`)* | **`59.1万/h`** 文本（2.9K `52.4万/h`） | **PASS** `1M FP8`（`43.2G` · `133 tok/s`）· **`1,004万` NF4** |
| **RTX 5090 (32 GB, `sm_120a`)** | `NVFP4`（`20.25 GiB`）`--no-mtp` | **`749.8`**（峰 **`845.2`**）· 流式 `524.2` | **`10.97K`** `mxf4` 预填（`+11%`）· `C=32` **`1,949`** · Batch DF2 `C=2` **`609.3`（`+25%`, `2/2`）** · JSON+DF2 **`345.0`（`+51%`, 峰 `418`）** | — | **`27.4 GiB`** 装下 NVFP4 + FP8 视觉 + DF2 + 32K（主存 `1.16G`） |
| **RTX 5090 (32 GB, `sm_120a`)** | `Q4_K_M` / `UD-Q6 --no-mtp` | `Q4`: **`632.2`**（`t1.0`: **`438.4`**, `2.04×`）<br>`UD-Q6`: **`587.9`**（峰 `647.2`, `31.8G`） | `Q4 C=64`: **`3,256 E2E`**（`3,565 dec`）· 视觉/视频 **`632.9` GIF / `602.2` 多图 / `598.5` MP4** · `C=16` 多模态 `604.3` | **`67.5万/h`** 文本 · **`10.29万`** 图/h · **`5.54万`** 视频/h | **PASS** `1M NF4`（`31.9G` · `172.9s` `3.12×` · `128 tok/s`） |
| **H800 PCIe (80 GB, `sm_90`)** | `UD-Q6_K_XL` + `engram-Q8_0` | **`368.3`**（峰 **`477.6`**，FP16 TC DF2 **`+41.1%`**，`4/4` 一致） | `C=128`: **`2,646 E2E`**（`2,966 dec`，`t0.7`: `2,124`） | **`43.2万/h`** 文本（2.9K `35.8万/h`） | **PASS** `1M FP8`（`43.2G` · `92 tok/s`）· **`726万` NF4** |
| **RTX 4090 (48 GB, `sm_89`)** | `UD-Q6_K_XL` + 全模态 Omni | **`349.2`** MTP · **`391.4`** 多图 · **`381.0`** 全模态 · **`395.1`** 英文语音 | `C=64`: **`1,985 E2E`** · 交错预填 **`7.39×` Max ITL** · Batch MTP `+23.4%` (`C=2`) · JSON+DF2 **`230.4`（`+42%`）** | **`40.3万/h`** 文本 · **`9.32万`** 音频/h · **`6.57万`** 图（`8/8`）· **`4.08万`** 视频（`6/6`） | **PASS** `1M FP8`（`43.0G` · `157 tok/s`）· **三级 KV：主存 `4.64×` / NVMe `1.82×`** |
| **A800-SXM4 (80 GB, `sm_80`)** | `Q4_K_M` | **`316.8`**（峰 **`386.4`**，DF2 **`+63.4%`**，超 MTP `+28.4%`） | `C=128`: **`2,305 E2E`**（`2,588 dec`）· **自适应 MTP `0.995×`**（`176` 次旁路）· Batch DF2 `C=2` **`+10.6%`** | **`36.2万/h`** 文本（2.9K `28.0万/h`） | **PASS** `1M FP8`（`36.3G` · `75 tok/s`）· **`848万` NF4** |
| **双 RTX 4090 (`24 GB`, `sm_89`)** | `UD-Q6_K_XL` `--tp 2 --no-mtp` | **`426.2`**（峰 **`531.6`**）· 720p OCR **`484.9`** | 零 NCCL EP=2：`C=4` **`386.1`** · `C=8` **`621.0`** · `C=16` **`765.4 tok/s`** | — | `22.2 GiB + 13.2 GiB`（含 `DFlash2 + FP8 ViT + 32K FP8 KV`） |
| **单 RTX 4090 (`24 GB`, `sm_89`)** | `NVFP4`（`20.25 GiB`）`--no-mtp` | **`526.7`**（峰 **`589.8`**）锁页 · **`445.5`**（`--engram-stream`） | 单 24 GB 卡解锁 35B-A3B（`5/5` QA 全过；24G 显存不支持 `C=16` 并发） | — | **`23.23 GiB` 显存 / `0.98 GiB` 主存**（`--engram-stream`） |

### 百万上下文（1M）、全模态 `0-Decode` 决策与 4 大深水区实测

![Qwen4-Apex v0.5.0 百万上下文、全模态决策与生产系统](docs/assets/decision_longctx_zh.svg)

*透明工程边界说明：*
- *`mxf4nvf4` FP4×FP4 TC（`qwen4_mmq_nvfp4.cuh`）默认在 `n_tok >= 64` 算力受限区自动触发（可用 `LOOPY_QWEN4_NVFP4_TC_MIN_TOK` 覆盖）：Prefill 稳定加速 **`+10.4%~+11.0%`**，而带宽受限的 `C=32`（每专家约 1 token）保留在 `qwen4_mmq` 避免量化开销，零回退（`1,948.5 tok/s`）。*
- *Batch DFlash2（`C=2..4`，`n_ver = C*(k+1) <= 16`）在 `C=2` 收益最显著（5090 `+25.1%` / A800 `+10.6%`，100% bit-exact）；到 `C=4`（`k<=3`）时串行草拟开销摊薄收益（5090 `+1.9%`，A800 高带宽下 `0.906×`）。*
- *交错分块预填充（`--chunk-prefill 512`）将最坏冻结 Max ITL 压低 **`7.39×`**（`780.8 → 105.7 ms`），代价是突刺期间每次 512-tok chunk 约 `90.6 ms` P99 ITL 及长 Prompt TTFT `770 → 1,051 ms`，可按业务 SLA 自由调节 `--chunk-prefill 256/512/1024`。*

完整的内核架构设计、消融实验与 API 详表请参阅 [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) 与 [`docs/api.md`](docs/api.md)。

---

## 复现与致谢

本项目采用 **MIT OR Apache-2.0** 双许可开源（详见 [`LICENSE-MIT`](LICENSE-MIT)、[`LICENSE-APACHE`](LICENSE-APACHE) 与 [`NOTICE`](NOTICE)）。

- 引擎底座深度重构并扩展自 [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)（MIT OR Apache-2.0）。
- 模型与量化生态致谢（本仓库**不包含**任何模型权重文件）：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen)、[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)（`UD-Q6_K_XL`、`engram-Q8_0` 与 `mmproj-BF16.gguf`）、[`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF)、[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) 及 [`OpenSenseNova/SenseNova-Decision`](https://github.com/OpenSenseNova/SenseNova-Decision)（Apache-2.0，`SenseNova-Decision-4B` 模型架构与评估规范）。
