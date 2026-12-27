# Qwen4-Apex

**`32 GB – 96 GB` NVIDIA GPU 向け Qwen4-35B-A3B ゼロ Python・カスタム再構築（リライト）CUDA + Rust マルチモーダル推論＆ネイティブ意思決定エンジン**

[![Release](https://img.shields.io/badge/Release-v0.2.0-f59e0b.svg)](https://github.com/fjlmcm/qwen4-apex/releases/latest)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 12.8](https://img.shields.io/badge/CUDA%2012.8-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Multimodal](https://img.shields.io/badge/Vision%20%26%20Video-Native%20ViT--27%20%2B%203D%20M--RoPE-06b6d4.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md#3-native-multimodal-vision-video--visual-v1decide-verification-v020)
[![Context](https://img.shields.io/badge/Context-32G%201M%20%C2%B7%2048G%201M%20FP8%20%C2%B7%2096G%2011.23M-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Container](https://img.shields.io/badge/GHCR-ghcr.io%2Ffjlmcm%2Fqwen4--apex-10b981.svg)](#クイックスタート)

[English](README.md) | [简体中文](README_zh.md) | **日本語**

**`qwen4-apex`** は、[`loopy`](https://github.com/itsthecsguy/loopy) を基盤に深くリファクタリング＆カスタム再構築（リライト）した、スタンドアロン・ゼロ Python の **CUDA + Rust** マルチモーダル推論＆意思決定エンジンです。**Qwen4-35B-A3B**（Gated DeltaNet + 疎 Lightning-Indexer QSA + Engram PLE MoE + 27 層 Vision/Video ViT）の性能を **32 GB RTX 5090**、**48 GB RTX 4090 / Ada**、**80 GB A800 / H800**、**96 GB RTX PRO 6000** で極限まで引き出します。単一バイナリで OpenAI（`/v1/chat/completions`：`image_url`・`video_url` MP4/GIF・`video_frames` 対応）、Anthropic（`/v1/messages` 画像ブロック対応）、GPU ビットマスク `JSON Schema`、およびテキスト・画像・動画対応ネイティブ `0-Decode` 意思決定 API（`POST /v1/decide`）を提供します。

---

## 主な成果一覧（`v0.2.0` · 全 4 世代アーキテクチャ・5 構成実機検証済）

| 機能 | 実機ベンチマーク結果 | 主要カーネル・エンジン最適化 |
| :--- | :--- | :--- |
| **ネイティブ画像・動画理解（`--mmproj`、`1.20 GiB` VRAM）** | **RTX 5090（32 GB, `Q4_K_M` + DFlash2, `29.1 GiB`）**：複数画像 **`602.2 tok/s`** · 6s MP4 **`598.5 tok/s`** · GIF **`632.9 tok/s`** · `C=16` **`16/16`（`604.3 agg tok/s`）** · 画像/動画 `/v1/decide` **`102.9K/h`・`55.4K/h`**<br>**RTX 4090（48 GB, `UD-Q6_K_XL` + DFlash2, `35.9 GiB`）**：複数画像 **`391.4 tok/s`** · MP4 **`359.1 tok/s`** · `C=16` **`16/16`** · **`8/8`** 画像（`65.7K/h`）& **`6/6`** MP4（`40.8K/h`）`/v1/decide` + `<think>` 連携 | カスタム再構築 27 層 BF16 Tensor-Core ViT（`qwen4_vision.cu`、PyTorch FP32 と `cos = 0.9996`、バッチ `max_diff = 0`）+ GPU アンチエイリアス Bicubic + 2 フレーム Conv3d チューレット + 厳密 3D Interleaved M-RoPE（`[11, 11, 10]`） |
| **準ロスレス `UD-Q6_K_XL`（`> 公式 FP8`）+ `0-VRAM` `Q8_0` Engram** | **`unsloth/UD-Q6_K_XL`**（`KLD = 0.0269`、公式 FP8 `~0.039` より高精度）+ `20.27 GiB` `Q8_0` Engram（**0 VRAM**）：<br>• **単一 32 GB RTX 5090（`--no-mtp`）**：**`587.9`**（最大 `647.2`）/ **`441.9`**（`t=0.7`）/ **`424.3 tok/s`**（`t=1.0`、`31.8 GiB`）<br>• **単一 48 GB RTX 4090**：**`349.2 tok/s`** + フル **`1M FP8`**（`43.0 GiB`）+ マルチモーダル（`35.9 GiB`）<br>• **RTX PRO 6000 (96 GB)**：**`522.2 tok/s`** + `C=128` **`3,380 E2E / 3,727 dec`** | マルチシャード分割 GGUF 自動検出 + ホストピン留めメモリ `--ple` ゼロコピー GPU Gather（`BF16`/`Q8_0`/`Q5_1`/`IQ4_NL`）+ 微小 `ssm_beta_alpha` の厳密 `F32` 昇格 + 32 GB 単機対応 `--no-mtp` |
| **単一 GPU フル `1M` 文脈（`3.12×` 高速化・ニードル合格）** | **RTX 5090（32 GB, `Q4_K_M` `NF4_64`）**：`1,000,089` tok を **`31.89 GiB`** に収容、TTFT **`172.9 s`**（`3.12×`）、デコード **`128.3 tok/s`**（`2.10×`）— **PASS**<br>**4090 48G / PRO 6000 / H800 / A800（`FP8_64`）**：**`1M FP8` 全構成 PASS**（`156.7` / `133.3` / `92.2` / `74.8 tok/s`）<br>**Mega-Pool KV**：48G `2.02M` · H800 `7.26M` · A800 `8.48M` · PRO 6000 **`10.04M–11.23M`** | 256-tok ページド `FP8_64`/`NF4_64` QSA KV + 32-tok `k_raw` リング + カスタム再構築 PTX `mma.sync.aligned.m16n8k16` **FP16 Tensor-Core Lightning Indexer** + 2-Pass 粗選 Top-K + 64-tok L2 サブタイリング |
| **`100%` 数学的ロスレス `temp > 0` 投機デコード（`2.04×`）** | **RTX 5090（`Q4_K_M` DFlash2）**：`t=0` **`632.2`** · `t=0.7` **`441.5`**（最大 `506.8`）· 公式 `t=1.0` **`438.4 tok/s`**（ベースライン比 **`2.04×`**）<br>**RTX 5090（`UD-Q6 --no-mtp` DFlash2）**：`t=0` **`587.9`** · `t=0.7` **`441.9`** · `t=1.0` **`424.3 tok/s`** | GPU L2 厳密 Leviathan/Chen 棄却サンプリング + `2048`-bit SMEM ブルームフィルタ + Sharpened-TopK $p/q$ 提案分布（8,000 試行モンテカルロ単体テスト検証済） |
| **`3,380–3,954 tok/s` 高並列バッチ処理（`C = 128`）** | **PRO 6000 (96 GB)**：`UD-Q6 C=128` **`3,380.3 E2E / 3,727.2 dec`**（`Q4 bench`: **`3,953.5`**）<br>**RTX 5090 (32 GB)**：`Q4 C=64` **`3,256.1 E2E / 3,565.4 dec`**（`t=0.7` `2,690.6 E2E`）<br>**H800 (80 GB)**：`2,645.6 E2E` · **A800 (80 GB)**：`2,304.6 E2E` | 4 種のカスタム再構築 **Packed Ragged バッチプリフィル**カーネル + `128` スロット CUDA Graph + BF16 GDN 状態 + GPU L2 サンプリング＆JSON ビットマスク |
| **ネイティブ `0-Decode` テキスト＆視覚/動画意思決定（`POST /v1/decide`）** | **テキスト（5090 / PRO 6000 / H800 / 48G / A800）**：**`675K/h`** · **`591K/h`** · **`432K/h`** · **`403K/h`** · **`362K/h`**<br>**画像・動画審査（`3,557` 規約キャッシュ共有）**：**5090** **`102.9K 図/h`・`55.4K 動画/h`** · **4090 48G** **`8/8`** `65.7K 図/h`・**`6/6`** `40.8K 動画/h` | Packed Ragged `0-Decode` プリフィル + 画像・動画横断 Radix キャッシュ共有 + L2 厳密確率較正 + `< 0.05 ms` System-2 `<think>` ロールバック連携 |

---

## クイックスタート

### 方法 A — ワンコマンド自動デプロイ（`32G / 48G / 80G / 96G` 自動判別）

```bash
git clone https://github.com/fjlmcm/qwen4-apex.git && cd qwen4-apex

# 1. 自動モード（48G–96G: UD-Q6_K_XL + Q8_0 Engram、32G: Q4_K_M + DFlash2）:
./scripts/deploy_local_gpu.sh

# 2. ネイティブ画像・動画マルチモーダル有効化（--mmproj mmproj-BF16.gguf、+1.20 GiB VRAM）:
ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh

# 3. 単一 32 GB RTX 5090 準ロスレス・テキストモード（--no-mtp + DFlash2）:
QUALITY=ud-q6 ./scripts/deploy_local_gpu.sh

# 4. 専用 0-Decode 画像/動画モデレーション意思決定モード（POST /v1/decide）:
DECISION_MODE=1 ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh
```

### 方法 B — コンパイル不要の公式プリビルド Linux `x86_64` バイナリ（`CUDA 12.8` · `sm_80 / 86 / 89 / 90 / 120a`）

```bash
curl -fsSLO https://github.com/fjlmcm/qwen4-apex/releases/latest/download/loopy-linux-x64.gz
curl -fsSLO https://github.com/fjlmcm/qwen4-apex/releases/latest/download/SHA256SUMS.txt
grep "loopy-linux-x64.gz$" SHA256SUMS.txt | sha256sum -c -
gunzip -f loopy-linux-x64.gz && chmod +x loopy-linux-x64

# 48 GB–96 GB GPU（準ロスレス UD-Q6_K_XL + 0-VRAM Q8_0 Engram + ネイティブ画像・動画）:
./loopy-linux-x64 pull qwen4-35b-ud-q6_k_xl && ./loopy-linux-x64 pull qwen4-35b-engram-q8_0 && ./loopy-linux-x64 pull qwen4-35b-mmproj
LOOPY_QWEN4_GDN_BF16=1 ./loopy-linux-x64 serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file \
  --mmproj ~/.cache/loopy/models/mmproj-BF16.gguf \
  --kv-bits 8 --mega-pool --parallel 64 --ctx-size 1048576 --host 0.0.0.0 --port 8000
```

### 方法 C — Docker / GitHub Container Registry（`ffmpeg` 同梱で MP4/WebM 即時対応）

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

## どの GPU とモードを選ぶべき？（用途別ガイド）

*（ホスト RAM の目安：Engram テーブルを 0 VRAM で常駐させるため、`Q4_K_M` は 32 GB 以上、`UD-Q6_K_XL` は 64 GB 以上のシステムメモリを推奨します。）*

| 主な利用シーン | 最適な GPU | おすすめ構成と理由 | 実行コマンド |
| :--- | :--- | :--- | :--- |
| **個人のコーディング・推論で最高品質を追求**<br>*単一デスクトップ機で公式 FP8 を超える忠実度と爆速応答* | **`RTX 5090 (32 GB)`** | **`UD-Q6_K_XL` + `DFlash2`（`--no-mtp`）** — **424–647 tok/s** の超高速生成を保ちながら、準ロスレス品質を単一 32 GB カード内に収容（`31.8 GiB`、最大 `128K`）。 | `QUALITY=ud-q6 ./scripts/deploy_local_gpu.sh` |
| **超高速の画像・動画 QA、スクリーンショット OCR、大量ビジュアルモデレーション** | **`RTX 5090 (32 GB)`** | **`Q4_K_M` + `DFlash2` + `mmproj-BF16`** — 全体で `29.1 GiB` に収まり、画像/MP4/GIF を **596–633 tok/s** で応答。**16 並列マルチモーダル**（`604 tok/s`）や **毎時 10.29 万画像 / 5.54 万動画**審査を実現。 | `ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh` |
| **少人数チーム（5–40名）、100万トークン読解、大量テキストモデレーション** | **`RTX 5090 (32 GB)`** | **`Q4_K_M` + `DFlash2`** — 単一 32 GB で **1M 文脈**（`128 tok/s`）、**64 並列チャット**（`3,256 E2E`）、または **毎時 67.5 万件**の `/v1/decide` 審査を実現。 | `./scripts/deploy_local_gpu.sh` |
| **高品質マルチモーダル審査・1M FP8 長文脈・チーム並列を 1 枚で両立** | **`RTX 4090 48 GB`** *（または `L40S` / `6000 Ada`）* | **`UD-Q6_K_XL` + `Q8_0` Engram + `mmproj-BF16`** — 準ロスレス品質で **`8/8` 画像 & `6/6` MP4 審査（`65.7K 図/h`・`40.8K 動画/h`）**、**フル 1M FP8（`43 GiB`・`157 tok/s`）**、**64 並列（`1,985 E2E`）**を 1 枚でこなします。 | `ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh` |
| **企業向け高並列 API・数百万トークン共有 KV プール** | **`RTX PRO 6000 (96 GB)`**<br>または **`H800 / H100 (80 GB)`** | **`UD-Q6_K_XL` + `Q8_0` Engram**（`mmproj-BF16` 追加可）— **128 並列**（PRO 6000 `3,380 E2E` / H800 `2,646 E2E`）、**5.45M–10.04M** KV プール、**毎時 43万–59万件判定**。*（H800 PCIe の単流は内蔵 MTP が最速のため `ENABLE_DFLASH=0` 推奨）* | PRO 6000: `./scripts/deploy_local_gpu.sh`<br>H800: `ENABLE_DFLASH=0 ./scripts/deploy_local_gpu.sh` |
| **既存の Ampere データセンター GPU 活用（`A100 / A800 80 GB`）** | **`A800 / A100 (80 GB)`** | **`Q4_K_M`（内蔵 MTP）** — 既存 `sm_80` 環境で **128 並列（`2,305 E2E`）**、**8.48M NF4 KV**、フル **1M FP8**、**毎時 36.2 万件判定**を解放。 | `QUALITY=q4 ENABLE_DFLASH=0 ./scripts/deploy_local_gpu.sh` |

---

## ベンチマーク＆実機マトリクス

![Qwen4-Apex 実機ベンチマーク概要](docs/assets/hero_benchmarks_ja.svg)

### ネイティブ画像・動画＆マルチモーダル `/v1/decide` 実機検証（`v0.2.0`）

| マルチモーダル項目 | RTX 4090 48 GB (`sm_89`, `UD-Q6_K_XL`) | RTX 5090 32 GB (`sm_120a`, `Q4_K_M`) |
| :--- | :--- | :--- |
| **待機 VRAM（`mmproj + DFlash2 + 32K FP8 KV` 込）** | `35.86 GiB`（起動 `18.05 s`） | **`29.13 GiB`**（起動 `10.52 s`） |
| **静止画 OCR（`640×360` / `1280×720` / `1920×1080`）** | **PASS** · `253.4` / `308.4` / `225.4 tok/s` | **PASS** · `393.4` / **`595.8`** / **`344.9 tok/s`** |
| **複数画像比較 / Anthropic ネイティブ画像** | **PASS** · **`391.4 tok/s`** / `107.8 ms` | **PASS** · **`602.2 tok/s`** / `74.4 ms` |
| **ネイティブ動画（6s MP4 / GIF / `video_frames`）** | **PASS** · **`359.1`** / `337.0` / `295.9 tok/s` | **PASS** · **`598.5`** / **`632.9`** / **`533.3 tok/s`** |
| **`C=16` 並列マルチモーダルバッチ** | **`16/16`**（`384.4 agg tok/s`） | **`16/16`**（**`604.3 agg tok/s`**） |
| **画像 / MP4 動画 `POST /v1/decide`（`3,557` tok 共有）** | **`8/8`** `65.7K 図/h` · **`6/6`** `40.8K 動画/h` | **`7/8`** `102.9K 図/h` · **`6/6`** `55.4K 動画/h` |

![Qwen4-Apex 複数世代 GPU 実機マトリクス](docs/assets/multi_gpu_matrix_ja.svg)

![Qwen4-Apex 1M 長文脈と意思決定エンジン](docs/assets/decision_longctx_ja.svg)

詳細なカーネル設計、マルチモーダル＆Wave 1–4 最適化記録、および全 GPU の詳細テーブルは [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) と [`docs/api.md`](docs/api.md) をご参照ください。

---

## ライセンス＆謝辞

**MIT OR Apache-2.0** デュアルライセンス（[`LICENSE-MIT`](LICENSE-MIT)、[`LICENSE-APACHE`](LICENSE-APACHE)、[`NOTICE`](NOTICE)）。

- [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)（MIT OR Apache-2.0）を基盤にリファクタリング＆大幅拡張。
- モデル・量子化エコシステム（重みファイルは本リポジトリに含まれません）：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen)、[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)（`UD-Q6_K_XL`・`engram-Q8_0`・`mmproj-BF16.gguf`）、[`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF)、[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。
