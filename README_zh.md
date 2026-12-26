# Qwen4-Apex

**面向 `32 GB – 96 GB` NVIDIA GPU 的 Qwen4-35B-A3B 零 Python、深度重写 CUDA + Rust 推理与原生决策引擎**

[![Release](https://img.shields.io/badge/Release-v0.1.0-f59e0b.svg)](https://github.com/fjlmcm/qwen4-apex/releases/latest)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 12.8](https://img.shields.io/badge/CUDA%2012.8-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-32G%201M%20%C2%B7%2048G%201M%20FP8%20%C2%B7%2096G%2011.23M-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Container](https://img.shields.io/badge/GHCR-ghcr.io%2Ffjlmcm%2Fqwen4--apex-10b981.svg)](#快速上手)

[English](README.md) | **简体中文** | [日本語](README_ja.md)

**`qwen4-apex`** 是一套独立部署、零 Python 依赖、基于 **CUDA + Rust** 深度重写的推理与原生决策引擎（在 [`loopy`](https://github.com/itsthecsguy/loopy) 基础上深度重构并大幅扩展），专门将 **Qwen4-35B-A3B**（Gated DeltaNet + 稀疏闪电索引 QSA + Engram PLE MoE 混合架构）压榨至硬件极限，全面覆盖 **32 GB RTX 5090**、**48 GB RTX 4090 / Ada**、**80 GB A800 / H800** 与 **96 GB RTX PRO 6000**。单份二进制文件同时提供 OpenAI（`/v1/chat/completions`）、Anthropic（`/v1/messages`）、GPU 原生 `JSON Schema` 严格约束以及原生 `0-Decode` 决策引擎（`POST /v1/decide`）。

---

## 核心能力速览（`v0.1.0` · 4 代 NVIDIA 架构、5 档真机全验证）

| 核心能力 | 真机实测成绩 | 关键内核 / 引擎创新 |
| :--- | :--- | :--- |
| **近无损满血级 `UD-Q6_K_XL`（`> 官方 FP8`）+ `0 显存` `Q8_0` Engram** | **`unsloth/UD-Q6_K_XL`**（`KLD = 0.0269`，保真度优于阿里官方 FP8 `~0.039`）+ `20.27 GiB` `Q8_0` Engram（**0 显存**）：<br>• **单张 32 GB RTX 5090（`--no-mtp`）**：**`587.9`**（峰 `647.2`）/ **`441.9`**（`t=0.7`）/ **`424.3 tok/s`**（`t=1.0`），仅占 `31.8 GiB`！<br>• **单张 48 GB RTX 4090**：**`349.2 tok/s`** + 完整 **`1M FP8`** 仅占 `43.0 GiB`！<br>• **RTX PRO 6000 (96 GB)**：**`522.2 tok/s`** + `C=128` **`3,380 E2E / 3,727 dec`** | 原生多分片 GGUF 自动发现 + 主机锁页内存 `--ple <engram.gguf_file>` 零拷贝 GPU Gather（`BF16`/`Q8_0`/`Q5_1`/`IQ4_NL`）+ 极小 `15 MiB` `ssm_beta_alpha` 精确升维 `F32` + `--no-mtp` 释放显存让 32 GB 单卡直跑近无损权重 |
| **单卡百万上下文（1M TTFT 提速 `3.12×`，捞针全过）** | **RTX 5090（32 GB，`Q4_K_M` `NF4_64`）**：`1,000,089` tok 仅占 **`31.89 GiB`**，TTFT **`172.9 s`**（提速 `3.12×`），解码 **`128.3 tok/s`**（`2.10×`）— **PASS**！<br>**4090 48G / PRO 6000 / H800 / A800（`FP8_64`）**：**`1M FP8` 捞针全部 PASS**（`156.7` / `133.3` / `92.2` / `74.8 tok/s`）<br>**Mega-Pool KV 物理池**：48G `202万` · H800 `726万` · A800 `848万` · PRO 6000 **`1,004万–1,123万`** | 256-tok 分页 `FP8_64`/`NF4_64` QSA KV（`5.94 KiB/tok` vs FP16 `26.25 KiB/tok`）+ 32-tok `k_raw` 环 + 深度重写 PTX `mma.sync.aligned.m16n8k16` **FP16 Tensor-Core 闪电索引器** + 2-Pass `float4` 粗排 Top-K + 64-tok L2 子分块 |
| **`100%` 数学无损 `temp > 0` 投机解码（`2.04×`）** | **RTX 5090（`Q4_K_M` DFlash2）**：`t=0` **`632.2`** · `t=0.7` **`441.5`**（峰 `506.8`）· 官方 `t=1.0` **`438.4 tok/s`**（相比基线 `214.8` 提速 **`2.04×`**！）<br>**RTX 5090（`UD-Q6 --no-mtp` DFlash2）**：`t=0` **`587.9`** · `t=0.7` **`441.9`** · `t=1.0` **`424.3 tok/s`** | GPU L2 精确 Leviathan/Chen 拒绝采样核 + `2048`-bit SMEM 布隆过滤器 + 温度锐化 Top-K $p/q$ 提议分布（经 8,000 次蒙特卡洛单测证明零分布偏移）+ CUDA Graph 捕获选择器 |
| **`3,380–3,954 tok/s` 高并发连续批处理（`C = 128`）** | **PRO 6000 (96 GB)**：`UD-Q6 C=128` **`3,380.3 E2E / 3,727.2 dec`**（`t=0.7` `2,818.9 E2E`）；`Q4 bench batch128` **`3,953.5 tok/s`**<br>**RTX 5090 (32 GB)**：`Q4 C=64` **`3,256.1 E2E / 3,565.4 dec`**（`t=0.7` `2,690.6 E2E`，`TTFT 116 ms`）<br>**H800 (80 GB)**：`UD-Q6 C=128` **`2,645.6 E2E / 2,965.5 dec`** · **A800 (80 GB)**：`Q4 C=128` **`2,304.6 E2E / 2,587.7 dec`** | 4 个深度重写 **Packed Ragged 打包预填充核**将 `B` 路并发请求压进单次 Tensor-Core 前向 + `128` 槽 CUDA Graph + 可选 BF16 GDN 循环态 + GPU L2 多项式/JSON 位掩码采样器 |
| **原生 `0-Decode` 决策引擎（`POST /v1/decide`）** | **RTX 5090（`Q4_K_M`）**：短文 **`674,902 次/小时`**（`187.5/s`）· 2.9K 规则 **`538,293 次/小时`**（提速 **`3.47×`**）<br>**PRO 6000（`UD-Q6`）**：短文 **`590,814 次/小时`** · 2.9K 规则 **`524,080 次/小时`**<br>**H800 / 4090-48G / A800**：短文 **`43.2万` · `40.3万` · `36.2万/小时`**（`8/8 = 100%` System-2 `<think>` 级联） | Packed Ragged `0-Decode` 预填充 + `98.9%` 共享前缀 Radix 缓存 + L2 精确概率校准 + `< 0.05 ms` 原位回退 System-2 `<think>` 深度复核 |

---

## 快速上手

### 方式 A — 一键自动部署脚本（自动识别 `32G / 48G / 80G / 96G` 显卡）

```bash
git clone https://github.com/fjlmcm/qwen4-apex.git && cd qwen4-apex

# 1. 自动推荐模式（48G–96G 自动拉取近无损 UD-Q6_K_XL + Q8_0 Engram；32G 自动拉取 Q4_K_M + DFlash2）：
./scripts/deploy_local_gpu.sh

# 2. 单张 32 GB RTX 5090 跑近无损满血级 UD-Q6_K_XL（自动开启 --no-mtp + DFlash2）：
QUALITY=ud-q6 ./scripts/deploy_local_gpu.sh

# 3. 专用 0-Decode 审核/路由决策模式（POST /v1/decide Mega-Pool）：
DECISION_MODE=1 ./scripts/deploy_local_gpu.sh

# 4. 单张 32 GB RTX 5090 满血 1M 百万上下文模式（Q4_K_M + NF4_64 KV）：
QUALITY=q4 KV_BITS=4 CTX_SIZE=1048576 QWEN4_PARALLEL=1 ./scripts/deploy_local_gpu.sh
```

*（国内网络可在命令前加 `HF_ENDPOINT=https://hf-mirror.com` 加速模型下载。）*

### 方式 B — 免编译 Linux `x86_64` 官方预编译胖二进制（`CUDA 12.8` · `GLIBC 2.31+` · 五代架构合一）

```bash
curl -fsSLO https://github.com/fjlmcm/qwen4-apex/releases/latest/download/loopy-linux-x64.gz
curl -fsSLO https://github.com/fjlmcm/qwen4-apex/releases/latest/download/SHA256SUMS.txt
grep "loopy-linux-x64.gz$" SHA256SUMS.txt | sha256sum -c -
gunzip -f loopy-linux-x64.gz && chmod +x loopy-linux-x64

# 48 GB–96 GB 显卡（近无损 UD-Q6_K_XL + 0显存 Q8_0 Engram + 1M FP8 上下文）：
./loopy-linux-x64 pull qwen4-35b-ud-q6_k_xl && ./loopy-linux-x64 pull qwen4-35b-engram-q8_0
LOOPY_QWEN4_GDN_BF16=1 ./loopy-linux-x64 serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file \
  --kv-bits 8 --mega-pool --parallel 64 --ctx-size 1048576 --host 0.0.0.0 --port 8000

# 32 GB RTX 5090（单文件 Q4_K_M；如跑 UD-Q6_K_XL 则追加 --no-mtp --kv-bits 4 --parallel 1）：
./loopy-linux-x64 pull qwen4-35b
LOOPY_QWEN4_GDN_BF16=1 ./loopy-linux-x64 serve qwen4-35b \
  --kv-bits 8 --parallel 64 --ctx-size 262144 --host 0.0.0.0 --port 8000
```

### 方式 C — Docker / GitHub Container Registry

```bash
docker run --gpus all -p 8000:8000 -v ./models:/models \
  -e LOOPY_PULL_MODELS="qwen4-35b-ud-q6_k_xl,qwen4-35b-engram-q8_0" \
  -e LOOPY_QWEN4_PLE="/models/engram-Q8_0.gguf_file" \
  -e LOOPY_QWEN4_GDN_BF16="1" \
  ghcr.io/fjlmcm/qwen4-apex:latest \
  serve qwen4-35b-ud-q6_k_xl --kv-bits 8 --mega-pool --parallel 64 --ctx-size 1048576 --host 0.0.0.0 --port 8000
```

---

## 我该选哪张显卡和哪种模式？（小白也能看懂的场景指南）

*（主机内存建议：跑 `Q4_K_M` 需至少 `32 GB` 系统内存，跑 `UD-Q6_K_XL` 建议 `64 GB` 系统内存，用于把 Engram 知识表常驻在内存里，做到零显存开销。）*

| 你的日常使用场景 | 最匹配的显卡 | 推荐权重与理由（大白话） | 一键运行命令 |
| :--- | :--- | :--- | :--- |
| **个人写代码、深度思考，追求不打折的“满血”智商**<br>*单人主力机，想要超越官方 FP8 的高精度与瞬间吐字* | **`RTX 5090 (32 GB)`** | **`UD-Q6_K_XL` + `DFlash2`（`--no-mtp`）** — 吐字高达 **424–647 字/秒**（远超人眼阅读速度），同时在单张 32 GB 显卡上保住近乎无损的满血精度（占 `31.8 GiB`，支持至 `128K` 长文）。 | `QUALITY=ud-q6 ./scripts/deploy_local_gpu.sh` |
| **小团队（5–40 人）共用、一次读完百万字代码库，或单卡海量内容审核** | **`RTX 5090 (32 GB)`** | **`Q4_K_M` + `DFlash2`** — 单张 32 GB 卡即可装下完整 **100 万字上下文**（`128 tok/s` 解码），支持 **64 人同时对话**（`3,256 E2E tok/s`），或者每小时审核 **67.5 万条文本**。 | `./scripts/deploy_local_gpu.sh` |
| **全能生产主力：既要满血近无损画质，又要百万字 FP8 记忆与团队并发** | **`RTX 4090 48 GB`** *（或 `L40S` / `6000 Ada`）* | **`UD-Q6_K_XL` + `Q8_0` Engram** — 兼得近无损高精度、**完整 100 万字 FP8 记忆（`43 GiB` 显存、`157 tok/s`）**、**64 路并发（`1,985 E2E tok/s`）**与 **40.3 万次/小时**审核。 | `./scripts/deploy_local_gpu.sh` |
| **企业级高并发 API 与千万级共享对话记忆池** | **`RTX PRO 6000 (96 GB)`**<br>或 **`H800 / H100 (80 GB)`** | **`UD-Q6_K_XL` + `Q8_0` Engram** — 单卡扛起 **128 路高并发**（PRO 6000 `3,380 E2E` / H800 `2,646 E2E`），提供 **545万–1,004万** 活跃 KV 池和 **43万–59万次/小时**决策。*（提示：H800 PCIe 单流用内置 MTP 比 DFlash2 更快，可加 `ENABLE_DFLASH=0`。）* | PRO 6000: `./scripts/deploy_local_gpu.sh`<br>H800: `ENABLE_DFLASH=0 ./scripts/deploy_local_gpu.sh` |
| **盘活存量 Ampere 数据中心集群（`A100 / A800 80 GB`）** | **`A800 / A100 (80 GB)`** | **`Q4_K_M`（内置 MTP）** — 直接在 `sm_80` 老卡上跑出 **128 并发（`2,305 E2E tok/s`）**、**848 万 NF4 记忆池**、完整 **1M FP8** 与 **36.2 万次/小时**决策。 | `QUALITY=q4 ENABLE_DFLASH=0 ./scripts/deploy_local_gpu.sh` |

---

## 全景性能与架构亮点

![Qwen4-Apex 多架构真机全景性能](docs/assets/hero_benchmarks_zh.svg)

### 五档真机跨架构实测矩阵（`sm_80 / 89 / 90 / 120a`）

以下全部成绩均使用**同一份官方预编译 CUDA 12.8 胖二进制（`loopy-linux-x64`）**在真实物理 GPU 上测得，全程 `0` 报错、`5×` 冷启动位级一致、`30/30` CUDA 单元测试全过：

![Qwen4-Apex 跨架构真机实测矩阵](docs/assets/multi_gpu_matrix_zh.svg)

| 物理显卡（架构） | 权重与模式 | `C=1` 最快（`t=0 / 0.7 / 1.0`） | 高并发峰值（`t=0` / `t=0.7`） | `POST /v1/decide`（短文 / 2.9K 规则） | `1M` 捞针（`50%` 深度） | 最大 Mega-Pool 池 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RTX PRO 6000 (96 GB, `sm_120a`)** | `UD-Q6_K_XL` + `engram-Q8_0` | **`522.2` / `342.6` / `325.5`** *(DFlash2)* | `C=128`: **`3,380 E2E`** (`3,727 dec`) / **`2,819 E2E`** | **`590,814/h`** / **`524,080/h`** | **PASS** `FP8` (`43.2G` · `133.3 tok/s`) | **`545万`** FP8 / **`1,004万`** NF4 *(Q4: `1,123万`)* |
| **RTX 5090 (32 GB, `sm_120a`)** | `Q4_K_M` + `DFlash2` | **`632.2` / `441.5` / `438.4`** *(DFlash2)* | `C=64`: **`3,256 E2E`** (`3,565 dec`) / **`2,691 E2E`** | **`674,902/h`** / **`538,293/h`** | **PASS** `NF4` (`31.9G` · `128.3 tok/s`) | `1M` NF4 (`31.9 GiB`) |
| **RTX 5090 (32 GB, `sm_120a`)** | `UD-Q6_K_XL` `--no-mtp` + `DFlash2` | **`587.9` / `441.9` / `424.3`** *(峰 `647.2`)* | 单流模式（`29.7–31.8 GiB`） | — | `128K NF4` (`31.4G` · `207.9 tok/s`)* | `128K` NF4 (`31.4 GiB`) |
| **H800 PCIe (80 GB, `sm_90`)** | `UD-Q6_K_XL` + `engram-Q8_0` | **`318.2` / `221.3` / `212.9`** *(MTP)* | `C=128`: **`2,646 E2E`** (`2,966 dec`) / **`2,124 E2E`** | **`432,057/h`** / **`358,481/h`** | **PASS** `FP8` (`43.2G` · `92.2 tok/s`) | **`394万`** FP8 / **`726万`** NF4 |
| **RTX 4090 (48 GB, `sm_89`)** | `UD-Q6_K_XL` + `engram-Q8_0` | **`349.2`** *(MTP)* / **`235.8` / `240.2`** *(DFlash2)* | `C=64`: **`1,985 E2E`** (`2,158 dec`) / **`1,507 E2E`** | **`403,035/h`** / **`362,591/h`** | **PASS** `FP8` (`43.0G` · `156.7 tok/s`) | **`110万`** FP8 / **`202万`** NF4 |
| **A800-SXM4 (80 GB, `sm_80`)** | `Q4_K_M` | **`241.1` / `187.2` / `176.2`** *(MTP)* | `C=128`: **`2,305 E2E`** (`2,588 dec`) / **`1,811 E2E`** | **`361,663/h`** / **`279,626/h`** | **PASS** `FP8` (`36.3G` · `74.8 tok/s`) | **`460万`** FP8 / **`848万`** NF4 |

*\*透明边界说明：*
- *在 32 GB RTX 5090 上，`UD-Q6_K_XL`（仅主干即 `28.36 GiB`）配合 `--parallel 1 --no-mtp --kv-bits 4` 可稳定运行单流（基础 `30.4 GiB`，挂载 DFlash2 后 `31.8 GiB`，`128K` 上下文 `31.4 GiB`）；若需在 32 GB 单卡上开 `C=16..64` 多并发或跑完整 `1M` 上下文，请选用 `Q4_K_M`。*
- *在重复合成填充文本中嵌入 `"IMPORTANT RECORD: The secret verification passkey..."` 时，更高精度的 `UD-Q6_K_XL` 在部分点位（5090 `64K/128K`、PRO 6000 `256K`、48G `1M NF4`）识别出了该“隐藏口令”并将其当作提示词注入而拒答；而在 PRO 6000 / 4090 48G / H800 的 `512K FP8` 与 `1M FP8` 上均准确原样召回。*
- *在全部 5 档显卡及 `Q4_K_M` / `UD-Q6_K_XL` 上，12 题无 `<think>` 精度门控均稳定为 `11/12`（`determinism_5x = True`），仅固定失手于无草稿心算题 `2^12 - 96`，证实属于 3B 激活架构特性而非量化退化。*

### 百万上下文（1M）加速与原生 `0-Decode` 决策引擎

![Qwen4-Apex 百万上下文与 0-Decode 决策引擎](docs/assets/decision_longctx_zh.svg)

完整的内核架构设计、Wave 1–4 消融对比以及逐题实测详表请参阅 [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) 与 [`docs/api.md`](docs/api.md)。

---

## 复现与致谢

本项目采用 **MIT OR Apache-2.0** 双许可开源（详见 [`LICENSE-MIT`](LICENSE-MIT)、[`LICENSE-APACHE`](LICENSE-APACHE) 与 [`NOTICE`](NOTICE)）。

- 引擎底座深度重构并扩展自 [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)（MIT OR Apache-2.0）。
- 模型与量化生态致谢（本仓库**不包含**任何模型权重文件）：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen)、[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)（`UD-Q6_K_XL` 与 `engram-Q8_0`）、[`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) 及 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。
