# Qwen4-Apex

**`24 GB – 96 GB` NVIDIA GPU 向け ゼロ Python・カスタム再構築（リライト）CUDA + Rust オムニマルチモーダル推論＆統合デュアルブレイン意思決定エンジン（`Qwen4-35B-A3B` + ネイティブ `SenseNova-Decision-4B`）**

[![Release](https://img.shields.io/badge/Release-v0.5.0-f59e0b.svg)](https://github.com/fjlmcm/qwen4-apex/releases/latest)
[![Dual-Brain](https://img.shields.io/badge/Dual--Brain-Qwen4--35B%20%2B%20SenseNova--4B%20%C2%B7%208%E3%83%98%E3%83%83%E3%83%89%20%C2%B7%20Video--187-ec4899.svg)](#統合デュアルブレイン意思決定エンジンv050)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 12.8](https://img.shields.io/badge/CUDA%2012.8-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Omni](https://img.shields.io/badge/Omni-Vision%20%C2%B7%20Video%20%C2%B7%20Audio%20(AuT--648M)-06b6d4.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Blackwell](https://img.shields.io/badge/Blackwell%20%26%20Ada-NVFP4%20mxf4%20%C2%B7%20FP8%20TC%20%C2%B7%2024G%E5%AF%BE%E5%BF%9C-10b981.svg)](crates/loopy-cuda/kernels/qwen4_mmq_nvfp4.cuh)
[![Context](https://img.shields.io/badge/Context-32G%201M%20%C2%B7%203%E5%B1%A4%20VRAM%2FHost%2FNVMe%20KV-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)

[English](README.md) | [简体中文](README_zh.md) | **日本語**

**`qwen4-apex`** は、[`loopy`](https://github.com/itsthecsguy/loopy) を基盤に深くリファクタリング＆カスタム再構築（リライト）した、スタンドアロン・ゼロ Python の **CUDA + Rust** オムニマルチモーダル推論＆**統合デュアルブレイン意思決定エンジン**です。**単一バイナリで 2 つの頭脳を単一 GPU 上に同時稼働（単独稼働も可）**できます：**深層脳 `Qwen4-35B-A3B`**（Gated DeltaNet + 疎 QSA + Engram MoE + 27 層 ViT + 32 層 AuT-648M 音声 + `<think>` 監査・FSM+DFlash2 厳密 JSON 抽出）とネイティブ**高速意思決定脳 `SenseNova-Decision-4B`**（KV キャッシュゼロ・GDN 永続状態ゼロの Packed Ragged `Qwen3.5` CUDA エンジン + `head_dim=64` CUDA ViT + 255 クラス `cls.output` / `bbox` / `temporal`、単独 **`5.50 GiB`**）。OpenAI（`/v1/chat/completions`・`/v1/moderations`）、Anthropic（`/v1/messages`）、Cohere/Jina（`/v1/rerank`）、および統合決定 API（`POST /v1/decisions` / `/v1/systemone`・`POST /v1/decide`）を **8 ヘッドプリミティブ**・**12 業界標準プリセット**・`--presets-dir` YAML/JSON ホットロードと共に提供します。

---

## 主な成果一覧（`v0.5.0` · 全 4 世代アーキテクチャ・8 構成実機検証済、`24 GB – 96 GB`）

| 機能 | 実機ベンチマーク結果 | 主要カーネル・エンジン最適化 |
| :--- | :--- | :--- |
| **🆕 `v0.5.0` 2 段 `BT=64` WY Tensor-Core GDN + Union-8 疎 TC QSA + ハイブリッド投機（`DFlash2 + O(1) SamLookup`）** | **`RTX PRO 6000 Blackwell`（96 GB `sm_120a`, `NVFP4`, `64K` KV で `23.4 GiB`）**：**`14.1K` プリフィル `11,841.0 tok/s`（`1.19 s`）** · `7.1K` `11,420.2 tok/s` · `C=1` HTTP 4 タスク平均 **`515.9 tok/s`**（`json_series` **`575.1`**、`dijkstra` **`527.5`**、`--engram-stream` `1.39 GiB` RAM **`545.6`**）· `0-DIFF` `100%` · `T=0.7/1.0` `328.3 / 358.6` · `FWHT-256 --kv-bits 4` Batch `C=8` **`714.5 dec`** → `C=128` **`2,273.0 dec tok/s`**。<br>**`sm_89` 48 GB（`UD-Q6_K_XL`）**：**`5.7K` プリフィル `7,258.9 tok/s`（v0.4.1 比約 `2×`）** · `C=1` `--host-selector` JSON **`410.3`** / Tarjan **`381.6 tok/s`**！ | 2 段 `BT=64` WY BF16 Tensor-Core GDN プリフィル（`qwen4_ops.cu`）+ 8 クエリ結合疎 TC QSA（`qwen4_apex.cu`）+ `O(1)` 接尾辞オートマトン `SamLookup` + `propose_series` + CUDA Graph 捕捉 Commit/Inject + `FWHT-256` 4-bit KV + 4 大ベンチマーク完全準拠 |
| **🆕 `v0.5.0` 統合デュアルブレイン意思決定エンジン（`Qwen4-35B` + `SenseNova-4B` 画像 `3.06×` & `Video-187`）** | **単独 `SenseNova-4B`（`sm_89` 48G、`5.56 GiB`、`kv=0`）**：公式 `decisive` SHA-256（`8501f87a...`）100% 一致；テキスト `C=1` **`27.98 ms`（`128.4K/h`）**、**`C=64` `216.4K/h`（`60.1/s`、公式比 `2.46×`）**；画像 2 ヘッド（`choice+bbox`）`C=1` **`47.8 ms`**、**`C=16` `170.0K heads/h`（`23.6 img/s`、v0.4.1 比 `3.06×`！）**；**`Video-187` 動画時間定位 `42.8 ms` GPU（`IoU 0.816`）**。<br>**単一 GPU 混合並列（`2,960` 件・`0` エラー）**：アイドル損失 `0%`（`56.3/s`）、`5%` 昇格 `99.8K/h`；`DecisionBench v3-Hard` **`96.94%`**（視覚 `100%`）！ | BF16 TC `head_dim=256` FA2 + `BT=64` WY GDN + ゼロバウンス GPU ViT + 11 バケット Ragged CUDA Graphs（`qwen35_decision.cu`）+ ネイティブ `Video-187` 時間ヘッド + `(dev, stream)` 分離 + 8 ヘッド + 12 プリセット + SHA-256 監査ヘッダ |
| **Blackwell `sm_120a` ネイティブ NVFP4 (`mxf4nvf4` TC) + 単一 `24 GB` 対応（`repack_nvfp4`）** | **RTX 5090 (32 GB, NVFP4 `20.25 GiB`)**：DFlash2 平均 **`749.8 tok/s`**（**最大 `845.2`**）；`mxf4nvf4` TC プリフィル **`10,943` (2K, `+11.0%`) / `10,969 tok/s` (4K, `+10.4%`)**、`C=16` **`1,108.4` (`+8.1%`)**、`C=32` **`1,948.5`**（劣化なし）；NVFP4 + FP8 ViT + DF2 + 32K KV で **`27.4 GiB`**（`--engram-stream` で RAM `1.16 GiB`）。<br>**単一 RTX 4090 (24 GB, NVFP4 `--no-mtp`)**：ピン留め **`526.7 tok/s`**（最大 **`589.8`**）、ストリーム **`445.5 tok/s`**、**`23.23 GiB` VRAM / `0.98 GiB` ホスト RAM**、`5/5` QA 合格！ | カスタム再構築 `sm_120a` 3段 `cp.async` `mxf4nvf4` FP4×FP4 TC MoE（`qwen4_mmq_nvfp4.cuh`、`n_tok >= 64`）+ `sm_89/90/120a` FP8×FP8 TC 密 GEMM（`qwen4_mmq_fp8.cuh`）+ 公式 `repack_nvfp4`（28.5秒、`cos=0.9955`） |
| **🆕 `v0.5.0` ゼロ NCCL 対称 `TP2 + EP2`（`--tp 2`、`2× 24–32 GB` で `UD-Q6_K_XL` 均等分散）** | **`2× RTX 4080 SUPER`（`--tp 2 --no-mtp`、`28.36 GiB` `UD-Q6_K_XL + DFlash2 + 64K FP8 KV`、重み `14.74 + 13.11 GiB`、合計 VRAM `17.85 + 14.21 GiB`）**：`0-DIFF` `100%` · **`6.3K` プリフィル `5,366.3 tok/s`** · `C=1` **`375.5` (JSON) / `250.8 tok/s`** · Ragged Batch DFlash2 `C=8` **`650.8 E2E / 717.7 dec`** · `C=16` **`824.6 / 888.4`** · `C=32` **`1,063.9 E2E / 1,128.9 dec tok/s`**！<br>**`2× RTX 4090 24 GB`**：`C=1` **`426.2`（最大 `531.6`）** · 720p OCR **`484.9 tok/s`**！ | 完全対称 `TP2 + EP2`（`qwen4_tp.rs`）：GDN（`8 QK / 16 V`）・QSA（`8 Q / 1 KV` + `50%` KV）・共有 Expert（`ff/2`）・各 `128` ルーティング Expert を均等分割し BF16 整合 `4 KiB/tok` 通信で統合（`cos=0.999923`、Graph `32/32` 完全一致） |
| **交錯分割プリフィル + 適応 Batch MTP + Batch DFlash2 (`C=2..4`)** | **交錯分割プリフィル（`--chunk-prefill 512`、4090 48G）**：5,797-tok 長文バースト時の最大ストリーム停止 **Max ITL を `7.39×` 削減（`780.8 → 105.7 ms`）**。<br>**適応 Batch MTP（`auto`、A800 `Q4_K_M`）**：24 draft 試行後に **`176` 回自動回避**し、負 ROI（`0.843×/0.868×`）を **`0.989×/0.995×`** へ回復（4090 48G は `+23.4%` `C=2` 維持）。<br>**Batch DFlash2（`C=2..4`、`--no-mtp` 対応、`+120 MiB`）**：5090 NVFP4 `C=2` **`609.3 tok/s` (`+25.1%`、`2/2` 完全一致)**、`C=4` **`705.8` (`4/4` 完全一致、採択率 `82.2%`)**；A800 `C=2` **`+10.6%`**！ | `Prefilling` 交錯ウェーブスケジューラ + リアルタイム `tok/s` 適応 MTP 制御 + 16 スロットゼロ再計算 GDN/PLE チェックポイント（`n_ver <= 16`） |
| **ゼロオーバーヘッド構造化出力（FSM `json_schema` + DFlash2 + Jump-Forward）** | **RTX 5090 (NVFP4)**：厳密 Schema **`4/4`**、**`227.9 → 345.0 tok/s`（`+51.4%`、最大 `417.6 tok/s`）**、`32` Jump-Forward トークン。<br>**RTX 4090 48G (`UD-Q6_K_XL`)**：厳密 Schema **`4/4`**、**`162.1 → 230.4 tok/s`（`+42.1%`、最大 `283.3 tok/s`）**、`34` Jump-Forward トークン！ | 単流文法制約を `CudaQwen4Engine + DFlash2` 上で維持し、CUDA Graph マスク検証＋確定 JSON 記号のゼロコスト Jump-Forward を融合 |
| **単一ノード 3 層 KV キャッシュ（`VRAM → Host DRAM → NVMe`）+ Prometheus** | **RTX 4090 48G（`UD-Q6_K_XL`、`3,654` tok）**：<br>• **Tier-2 Host DRAM 昇格**：`655.35 → 141.28 ms`（**`4.64×` TTFT 高速化**）。<br>• **Tier-3 NVMe サーバ再起動後ロード**（`109.4 MB` `.q4kv`）：`631.94 → 347.31 ms`（**`1.82×` 高速化**、`100%` 完全一致）。<br>• **Prometheus `/metrics`**：TTFT/TPOT ヒストグラム、3 層ヒット数、投機採択率、適応 MTP 回避・Jump 計測完備！ | LRU 自動スピル VRAM → ピン留め主記憶（`--kv-host-cache-gb`）→ モデル指紋＋FNV-1a チェックサム付 `.q4kv`（`--kv-cache-dir`）で再起動横断再利用 |
| **ネイティブ Omni（視覚・動画・音声 `AuT-648M` + `FP8 ViT`）** | **視覚・動画**：5090 `632.9` GIF · `602.2` 複数画像 · `598.5` MP4 · **`102.9K 図/h`・`55.4K 動画/h`**；4090 48G **`8/8` 図（`65.7K/h`）・`6/6` MP4（`40.8K/h`）**。<br>**ネイティブ音声（`--audio-mmproj`、4090 48G `0.74 GiB` FP8 AuT、全機能 `36.5 GiB`）**：英語 ASR **`395.1 tok/s`** · 中国語 ASR `132.8 tok/s` · 画像＋音声 Omni **`381.0 tok/s`** · 音声 `/v1/decide` **`93,205 件/h`**！ | カスタム再構築 27 層 ViT（FP8/BF16、`cos=0.9996`）+ 32 層 AuT-648M 音声エンコーダ＆Zero-LoRA ブリッジ（`qwen4_audio.cu`）+ 3D M-RoPE |
| **全世代 FP16 TC DFlash2（`sm_80 / 89 / 90 / 120a`）+ `1M` 文脈 + `C=128`** | **H800 PCIe (`sm_90`, `UD-Q6`)**：FP16 TC DFlash2 **`261.0 → 368.3 tok/s`（`+41.1%`、最大 `477.6`、MTP 比 `+15.0%`、`4/4` 一致）**！<br>**A800-SXM4 (`sm_80`, `Q4_K_M`)**：DFlash2 **`193.9 → 316.8 tok/s`（`+63.4%`、最大 `386.4`、MTP 比 `+28.4%`）**！<br>**`1M` ニードル**：全 5 構成合格（32G 5090 `31.9 GiB`、`3.12×` TTFT、`128–157 tok/s`；96G Mega-Pool **`11.23M` KV**）；`C=128` **`3,380 E2E`**・テキスト判定 **`675K/h`**！ | `mma.sync.aligned.m16n8k16` FP16 Tensor-Core DFlash2 + FP16 TC Lightning Indexer + Packed Ragged プリフィル + `100%` ロスレス `temp > 0` $p/q$ 投機検証 |

---

## クイックスタート

### 方法 A — ワンコマンド自動デプロイ（`24G / 32G / 48G / 80G / 96G` 自動判別）

```bash
git clone https://github.com/fjlmcm/qwen4-apex.git && cd qwen4-apex

# 1. 自動モード（48G–96G: UD-Q6_K_XL + Q8_0 Engram、32G: Q4_K_M + DFlash2）:
./scripts/deploy_local_gpu.sh

# 2. ネイティブ画像・動画マルチモーダル有効化（FP8 ViT 0.85 GiB / BF16 1.20 GiB）:
ENABLE_VISION=1 ./scripts/deploy_local_gpu.sh

# 3. 単一 32 GB RTX 5090 準ロスレス・テキストモード（--no-mtp + DFlash2）:
QUALITY=ud-q6 ./scripts/deploy_local_gpu.sh
```

### 方法 B — 公式プリビルド Linux `x86_64` バイナリ（`CUDA 12.8` · `sm_80 / 86 / 89 / 90 / 120a`）

```bash
curl -fsSLO https://github.com/fjlmcm/qwen4-apex/releases/latest/download/loopy-linux-x64.gz
curl -fsSLO https://github.com/fjlmcm/qwen4-apex/releases/latest/download/SHA256SUMS.txt
grep "loopy-linux-x64.gz$" SHA256SUMS.txt | sha256sum -c -
gunzip -f loopy-linux-x64.gz && chmod +x loopy-linux-x64

# 48 GB–96 GB 本番構成（UD-Q6_K_XL + 分割プリフィル + 3層 VRAM/Host/NVMe KV + 視覚）:
./loopy-linux-x64 pull qwen4-35b-ud-q6_k_xl && ./loopy-linux-x64 pull qwen4-35b-engram-q8_0 && ./loopy-linux-x64 pull qwen4-35b-mmproj
LOOPY_QWEN4_GDN_BF16=1 ./loopy-linux-x64 serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file \
  --mmproj ~/.cache/loopy/models/mmproj-BF16.gguf \
  --kv-bits 8 --mega-pool --parallel 64 --ctx-size 1048576 \
  --chunk-prefill 512 --kv-host-cache-gb 16 --kv-cache-dir /var/cache/qwen4-kv \
  --host 0.0.0.0 --port 8000

# 単一 24 GB RTX 4090 / 32 GB RTX 5090 向け NVFP4（UD-Q6_K_XL -> 20.25 GiB NVFP4 変換）:
cargo run --release -p loopy-gguf --example repack_nvfp4 -- \
  Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf engram-Q8_0.gguf_file Qwen4-35B-A3B-NVFP4.gguf
./loopy-linux-x64 serve Qwen4-35B-A3B-NVFP4.gguf \
  --ple engram-Q8_0.gguf_file --engram-stream --no-mtp --assistant ./dflash2 \
  --kv-bits 8 --parallel 1 --ctx-size 16384 --host 0.0.0.0 --port 8000

# v0.5.0 単一 GPU デュアルブレイン（Qwen4-35B + SenseNova-4B 共存、48G+ カード向け）:
./loopy-linux-x64 serve qwen4-35b-ud-q6_k_xl \
  --ple ~/.cache/loopy/models/engram-Q8_0.gguf_file --assistant ./dflash2 \
  --decision-model ./SenseNova-Decision-4B-Q8_0.gguf \
  --decision-mmproj ./mmproj-SenseNova-Decision-4B-F16.gguf \
  --presets-dir ./my_presets --decision-profile decisive \
  --kv-bits 8 --parallel 16 --ctx-size 16384 --host 0.0.0.0 --port 8000
```

---

## 統合デュアルブレイン意思決定エンジン（`v0.5.0`）

![Qwen4-Apex v0.5.0 統合デュアルブレイン意思決定エンジン](docs/assets/dual_brain_decision_ja.svg)

- **1 エンジン · 2 つの頭脳**：**SenseNova-Decision-4B** 単独（`5.50 GiB`）、**Qwen4-35B-A3B** 単独、または**単一プロセス・単一 GPU 共存**（RTX 4090 48G で `40.97→42.30 GiB`、ストリーム別 CUDA スクラッチ分離により `2,960` 件混合並列でエラー `0`）を切り替え可能。`routing: "cascade_auto"` により通常判定は 4B が `27–75 ms` で処理し、低確信・高リスク案件のみ 35B `<think>` 監査および FSM+DFlash2 JSON 抽出へ自動昇格します。
- **8 ヘッドプリミティブ + 拡張可能 `DecisionHead` Trait + 条件 DAG（`when`）**：`choice`、`boolean`/`noul`、`score`、`multi_label`、`pairwise`（対称位置バイアス除去）、`rank`、`bbox`（公式比 IoU `98.61%` + `predicted_iou`）、`temporal_grounding`、`extract`（`35B` 厳密 JSON Schema）。
- **12 業界標準プリセット + YAML/JSON ホットロード + SHA-256 監査ヘッダ**：Trust & Safety（`safety.mlcommons.v1` / `safety.openai_compat.v1` / `safety.cn_content.v1`）、Guardrails（`guardrail.owasp_llm.v1` / `guardrail.agent_action.v1`）、Judge & RAG（`judge.rubric_5pt.v1` / `judge.pairwise_arena.v1` / `rag.rerank.v1` / `rag.faithfulness.v1`）、Vision/Video（`vision.gui_ground.v1` / `vision.defect_inspect.v1` / `video.event_clip.v1`）。ドロップイン互換 `/v1/decisions`（`/v1/systemone`）、`/v1/moderations`、`/v1/rerank` 対応（[`docs/api.md`](docs/api.md#unified-dual-brain-decision-engine-v050)）。

### 標準ハード判定ベンチマーク（`DecisionBench v3-Hard` · 212 問 · 単体モデル vs カスケード厳格分離）

![DecisionBench v3-Hard 単体モデル vs カスケード分離比較](docs/assets/dual_brain_iq_ja.svg)

凍結 SHA-256 指紋の二言語ハード問題集（`196` 問直接対決・中国語 `45.9%`・長文 `23` 問最大 `3,032` 文字・情報不足棄権 `16` 問・多段 Agent 攻撃・高精細 `800×520` GUI/表視覚 + `16` 問専用能力）を RTX 4090 48 GB で **Track A（単体モデル独立）** と **Track B（カスケード）** に厳格分離して評価。**Track A 単体**：`Qwen4-35B S2` **`96.43%`（視覚 `93.8%`・長文 `100%`・平均 `1,826 ms`）** > `SenseNova-4B` **`89.80%`（`5.5 GiB`・`72 ms`・順序スコア/多ラベル `100%`）** > `Qwen4 S1` `65.31%`。**Track B カスケード**は単体深脳を上回り、`4B→Qwen4` **`96.94%`（視覚 `100%`・中国語 `97.8%`・P50 `91.5 ms`・最良 `ECE 0.0153`）**。**単一 GPU 混合並列検証（4090 48G 計 `2,960` リクエスト・`0` エラー）**：`4B` 単独 **`56.1/s`（`202.1K/h`）**、共存 `Qwen4+4B` は `0%` 昇格で **`56.3/s`**（損失 `0%`）、`5%` 昇格 **`27.7/s`（`99.8K/h`、Fast P99 ジッタ `+2%–5%`）**、`10%` 昇格 **`19.6/s`（`70.6K/h`）**、`25%` 昇格 **`10.3/s`（`37.2K/h`）** を達成。詳細は [`docs/DUAL_BRAIN_IQ_BENCHMARK.md`](docs/DUAL_BRAIN_IQ_BENCHMARK.md)、[`benchmarks/decision_bench/LEADERBOARD_V3.md`](benchmarks/decision_bench/LEADERBOARD_V3.md) および [`dual_brain_concurrency_4090_48g.json`](benchmarks/decision_bench/results/dual_brain_concurrency_4090_48g.json) をご参照ください。

### 方法 C — Docker / GitHub Container Registry（`ffmpeg` 同梱）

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

## 用途別 GPU 選定ガイド

| 主な利用シーン | 最適な GPU | おすすめ構成と特徴 |
| :--- | :--- | :--- |
| **単一 `24 GB` GPU で 35B-A3B を実用速度で動かしたい** | **`単一 RTX 4090 (24 GB)`** | **`NVFP4` (`20.25 GiB`) + `--no-mtp` + `DFlash2`** — `23.2 GiB` VRAM（`--engram-stream` でホスト RAM **`< 1 GiB`**）、**`445.5–526.7 tok/s`**（最大 **`589.8`**）、`5/5` QA 合格。 |
| **`24 GB × 2` ワークステーションで準ロスレス＋視覚＋高並列** | **`2× RTX 4090 (24 GB)`** | **`UD-Q6_K_XL` + `--tp 2 --no-mtp` + `FP8 ViT`** — ゼロ NCCL EP=2（`22.2G + 13.2G`）で `C=1` **`426–532 tok/s`**、720p OCR `485`、`C=16` **`765 tok/s`**。 |
| **個人最速コーディング・厳密 JSON・Blackwell FP4** | **`RTX 5090 (32 GB)`** | **`NVFP4` + `DFlash2`**（**平均 `749.8`・最大 `845.2 tok/s`**、`10.97K` プリフィル、厳密 JSON **`345–418 tok/s`**、Batch DF2 `C=2` **`609 tok/s`**）または `UD-Q6 --no-mtp` / `Q4 1M`。 |
| **企業向けデュアルブレイン意思決定ゲートウェイ（4B 高速判定＋35B `<think>` 監査＋JSON）** | **`RTX 4090 48 GB`** / **`PRO 6000 (96 GB)`** *（4B 単独は `8 GB+` 可）* | **`Qwen4-35B UD-Q6` + `--decision-model SenseNova-4B-Q8`** — 単一 48G カードに **`39.87 GiB`** で共存（安全呼出 `73ms`・攻撃自動 35B 監査・3ヘッド `548ms`）；4B 単独なら **`5.50 GiB`** で **`202.3K/h`**。 |
| **万能本番機：準ロスレス Omni（視覚＋動画＋音声）＋ 1M FP8 ＋ 3 層 KV** | **`RTX 4090 48 GB`** *(`L40S` / `6000 Ada`)* | **`UD-Q6_K_XL` + Omni**（全機能 `36.5 GiB`、音声判定 `93.2K/h`・画像 `65.7K/h`・動画 `40.8K/h`）、交錯プリフィル **`7.39×`**、3 層 KV **`4.64×`/`1.82×`**、1M FP8 `43 GiB`。 |
| **企業向け 128 並列 API・数百万トークン KV プール** | **`RTX PRO 6000 (96 GB)`** / **`H800 (80 GB)`** | **`UD-Q6_K_XL` + `DFlash2`** — `C=128` **`3,380 E2E`**（PRO 6000）/ **`2,646 E2E`**（H800）。`v0.3.0` で H800 FP16 TC DFlash2 が **`368.3 tok/s`（`+41.1%`、最大 `477.6`）** へ大幅高速化。 |
| **既存 Ampere クラスタ活用（`A100 / A800 80 GB`）** | **`A800 / A100 (80 GB)`** | **`Q4_K_M` + `DFlash2` + 適応 Batch MTP** — DFlash2 が **`316.8 tok/s`（`+63.4%`、最大 `386.4`）** に向上、`C=128` `2,305 E2E`、適応 MTP 自動回避（`0.995×`）。 |

---

## ベンチマーク＆実機マトリクス

![Qwen4-Apex v0.5.0 実機ベンチマーク概要](docs/assets/hero_benchmarks_ja.svg)

![Qwen4-Apex v0.5.0 マルチ構成 GPU 実機マトリクス](docs/assets/multi_gpu_matrix_ja.svg)

![Qwen4-Apex v0.5.0 1M 長文脈・Omni 意思決定・本番最適化](docs/assets/decision_longctx_ja.svg)

詳細なカーネル設計、消去実験および全 GPU の詳細テーブルは [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) と [`docs/api.md`](docs/api.md) をご参照ください。

---

## ライセンス＆謝辞

**MIT OR Apache-2.0** デュアルライセンス（[`LICENSE-MIT`](LICENSE-MIT)、[`LICENSE-APACHE`](LICENSE-APACHE)、[`NOTICE`](NOTICE)）。

- [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy)（MIT OR Apache-2.0）を基盤にリファクタリング＆大幅拡張。
- モデル・量子化エコシステム（重みファイルは本リポジトリに含まれません）：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen)、[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)、[`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF)、[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)、[`OpenSenseNova/SenseNova-Decision`](https://github.com/OpenSenseNova/SenseNova-Decision)（Apache-2.0）。
