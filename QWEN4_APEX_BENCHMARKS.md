# Qwen4-Apex Benchmarks & Engineering Verification Report

**Model**: `bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf` (`37.31 GB`: `21.17 GiB` trunk + `0.45 GiB` built-in MTP `blk.40` + `13.11 GiB` host-mmap PLE table)  
**Optional Drafter**: `RadixArk/Qwen4-35B-A3B-Dflash2` (`790 MB`)  
**Baseline**: Unmodified `loopy v0.6.0` (`loopy_v060_r3_sm120a`, compiled with CUDA 12.8 `sm_120a`, with `LOOPY_QWEN4_HCUP_Q4_WAVE=2` for Driver 580 parity)  
**Hardware Tested**:
- **NVIDIA GeForce RTX 5090 (32,607 MiB)** — CUDA 12.8 `sm_120a`, Driver 580.76.05
- **NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB)** — CUDA 12.8 `sm_120a`

---

## 1. Key Engineering Upgrades (`qwen4-apex`)

1. **Paged Quantized QSA KV (`--kv-bits 4 | 8 | 16`, 256-tok pages) + 32-tok `k_raw` Circular Ring + FP16 `k_pool` + `--mega-pool`**:
   - Cuts QSA KV footprint from `26.25 KiB/tok` (FP16 + FP32 indexer) → `10.94 KiB/tok` (`FP8_64`) / `5.94 KiB/tok` (`NF4_64`), unlocking **full `1,010,585` (`1M+`) context + built-in MTP on a single 32 GB RTX 5090** (`31.70 GiB` VRAM) and **`11.23M` physical KV tokens** on a single 96 GB RTX PRO 6000.
   - `cudaMemGetInfo`-backed `--mega-pool` with safe headroom reservation eliminates OOM in hybrid serve mode.
2. **High-Concurrency Continuous Batching (`QWEN4_MAX_BATCH_SEQS = 128`)**:
   - CUDA-Graph-captured Tensor-Core `qwen4_mmq` / `qwen4_mmq_x16` (`n_tok > 16` + LM Head `n_tok >= 8`), `64`-token L2-warm LM-head slab (`60.6 MiB` inside 96 MiB L2 so `C=32/48/64` read LM-head weights once), deterministic zero-atomic `8/4/2`-split Paged GQA-8 attention, GPU L2 multinomial/penalty/bitmask sampler (4 B/slot D2H instead of 64 MB PCIe logit copy), and optional BF16 GDN recurrent state (`LOOPY_QWEN4_GDN_BF16=1`, halving GDN VRAM `60 → 30 MiB/slot` and HBM traffic `120 → 60 MiB/slot/step`).
3. **100% Mathematically Lossless `temp > 0` Speculative Decoding (`MTP` & `DFlash2`)**:
   - Custom-rewritten GPU L2 exact rejection sampling kernel (`q4a_spec_verify_sample_kernel`) + CUDA-Graph-captured sampled verify path unlocks `temp > 0` (`top_k`, `top_p`, `min_p`) speculative decoding for both built-in MTP and `--assistant <dflash2>` in `loopy serve`.
4. **Native `0-Decode` Decision Engine (`POST /v1/decide`) + CoW/GDN Prefix Cache + `<0.05 ms` System-2 `<think>` Cascade**:
   - CoW Paged QSA + GDN/PLE prefix snapshot sharing (`98.9%` hit rate on 2.9K rubrics), batched Tensor-Core LM Head + exact `248,320`-vocab GPU `LogSumExp` / margin / entropy calibration, and `<0.05 ms` D2D state rollback to System-2 `<think>` reasoning on low-confidence requests.
5. **Blackwell Driver 580 Reliability & Unit Tests**:
   - Defaulted Q4_0 HC-up collapse to the faster wave kernel (`wave_mode=2`, fixing Driver 580 `cudaErrorIllegalAddress` in `blk.40` MTP), routed `compact_kv` MTP refresh cleanly, and guarded single-slot BF16 GDN prefill.
   - Verified **27/27 CUDA unit tests passing** (`qwen4_apex_tests` 3/3 + `qwen4_cuda_tests` 24/24, zero env vars).

---

## 2. RTX 5090 (32 GB) Side-by-Side Results

### 2.1 Single-Stream `C=1` HTTP (`/v1/chat/completions`, `max_tokens=256`)

| Sampling Regime | Baseline `loopy v0.6.0` | `qwen4-apex` (MTP + FP8) | `qwen4-apex` (DFlash2 + FP8) | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| `temp=0.0` (Greedy) | `510.8` dec (`473.8` E2E) | `525.9` dec (`489.3` E2E) | **`632.2` dec** (`580.0` E2E) | **+23.8%** |
| `temp=0.7, top_p=0.8, top_k=20` | `221.3` dec (`214.8` E2E) | `362.8` dec (`344.7` E2E) | **`441.5` dec** (`414.7` E2E) | **2.00× (+99.5%)** |
| `temp=1.0, top_p=0.95, top_k=20` (Qwen4 Official) | `214.8` dec (`208.7` E2E) | `337.8` dec (`322.1` E2E) | **`438.4` dec** (`412.1` E2E) | **2.04× (+104.1%)** |

### 2.2 High-Concurrency Batching (`bench --batch` & HTTP `/v1/chat/completions`, `max_tokens=128`)

| Mode / Concurrency | Baseline `loopy v0.6.0` | `qwen4-apex` (FP8 + GDN FP32) | `qwen4-apex` (FP8 + GDN BF16) | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| `bench batch16` (AggDec/s) | `1,086.48` | `1,079.99` | **`1,103.35`** (`68.96/s`) | +1.6% |
| `bench batch32` (AggDec/s) | `1,587.87` | `2,137.85` | **`2,274.75`** (`71.09/s`) | **+43.3%** |
| `bench batch48` (AggDec/s) | *unsupported (max 32)* | `2,420.66` | **`2,702.51`** (`56.30/s`) | **+70.2%** vs Base max |
| `bench batch64` (AggDec/s) | *unsupported (max 32)* | `2,944.69` | **`3,386.41`** (`52.91/s`) | **2.13× (+113.3%)** |
| HTTP `C=32, temp=0.0` | `1,780.7` dec (`1,571.7` E2E) | — | **`2,082.8` dec** (`1,792.3` E2E) | **+17.0%** |
| HTTP `C=32, temp=0.7` | `552.8` dec (`532.8` E2E) | — | **`1,992.9` dec** (`1,719.0` E2E) | **3.61× (+260.5%)** |
| HTTP `C=64, temp=0.0` | *unsupported* | — | **`3,039.3` dec** (`2,475.5` E2E) | **+70.7%** vs Base C=32 |
| HTTP `C=64, temp=0.7` | *unsupported* | — | **`3,354.8` dec** (`2,202.0` E2E) | **6.07×** vs Base C=32 t=0.7 |

### 2.3 Long-Context Needle-in-a-Haystack on Single 32 GB RTX 5090 (50% Depth, `temp=0.0`)

| Target Context | Engine / KV Mode | Prompt Tokens | Peak VRAM (32,607 MiB) | TTFT | Decode | Recall |
|---|---|---:|---:|---:|---:|:---:|
| `256K` | Baseline `v0.6.0` (FP16) | — | **OOM (HTTP 500)** | — | — | FAIL |
| `256K` | `qwen4-apex` `FP8_64` | `264,342` | `28,283 MiB` | `47.0 s` | `131.9 tok/s` | **PASS** (`APEX-256K-73914`) |
| `256K` | `qwen4-apex` `NF4_64` | `264,342` | `26,871 MiB` | `47.4 s` | `144.6 tok/s` | **PASS** (`APEX-256K-73914`) |
| `512K` | `qwen4-apex` `FP8_64` | `507,318` | `31,185 MiB` | `121.4 s` | `78.74 tok/s` | **PASS** (`APEX-512K-73914`) |
| `512K` | `qwen4-apex` `NF4_64` | `507,318` | `28,459 MiB` | `122.4 s` | `93.42 tok/s` | **PASS** (`APEX-512K-73914`) |
| **`1M+`** | **`qwen4-apex` `NF4_64`** | **`1,010,585`** | **`31,699 MiB`** (`908 MiB` free) | `540.3 s` | **`61.06 tok/s`** | **PASS** (`APEX-1020K-73914`) |

### 2.4 Native `0-Decode` Decision Engine (`POST /v1/decide`, RTX 5090 `C=16`)

- Short policy (`131 tok`, `99 tok` prefix hit): **`54.8 dec/s` = `197,300 decisions/hour`** (`label_mass = 0.994`).
- 2.9K rubric (`2,930 tok`, `2,898 tok` = `98.9%` prefix hit): **`43.1 dec/s` = `155,159 decisions/hour`** (`label_mass = 0.950`).
- System-2 `<think>` cascade (`cascade_threshold = 0.99`): **`8/8` (`100%`) accuracy** (`4` System-1 0-decode + `4` escalated via `<0.05 ms` rollback).

---

## 3. RTX PRO 6000 Blackwell (96 GB) Matrix Results

- **Mega-Pool Physical KV Capacity (`max_batch=128`, `gdn_bf16=true`)**:
  - `FP8_64 --mega-pool`: **`6,094,592` (`6.09M`) physical KV tokens** (`23,807` pages, `95.46 GiB` VRAM).
  - `NF4_64 --mega-pool`: **`11,229,184` (`11.23M`) physical KV tokens** (`43,864` pages, `95.46 GiB` VRAM).
- **Single-Stream `C=1`**: MTP `403.2` (`t=0.0`) / `287.3` (`t=0.7`) / `267.9` (`t=1.0`); DFlash2 `417.9` (`t=0.0`) / `312.2` (`t=0.7`) / `283.5` (`t=1.0`).
- **Extreme Concurrency (`bench --batch`, `--kv-bits 8`)**:
  - `GDN FP32`: `batch32 = 1,867.58` | `batch64 = 2,627.99` | `batch96 = 3,008.98` | `batch128 = 3,375.08 tok/s`
  - **`GDN BF16`**: `batch32 = 2,081.98` | `batch64 = 3,055.71` | `batch96 = 3,462.44` | **`batch128 = 3,953.53 tok/s`** (`30.89 tok/s/stream`, `+17.1%` over FP32)
- **HTTP Continuous Batching (`max_tokens=128`, `gdn_bf16=true`, `--mega-pool`)**:
  - `C=64, temp=0.0`: `2,846.8` dec (`2,338.8` E2E, `64/64`) | `C=64, temp=0.7`: `2,632.4` dec (`2,199.4` E2E, `64/64`)
  - `C=96, temp=0.7`: `3,056.5` dec (`2,491.9` E2E, `96/96`)
  - `C=128, temp=0.0`: **`3,765.7` dec** (`2,987.9` E2E, `128/128`)
  - `C=128, temp=0.7` (`FP8_64`): **`3,399.1` dec** (`2,711.2` E2E, `128/128`)
  - `C=128, temp=0.7` (`NF4_64`, 11.23M KV pool): **`3,482.0` dec** (`2,729.7` E2E, `128/128`)
- **JSON Schema GPU Bitmask (`C=32, temp=0.7, max_tokens=160`)**: **`32/32` (`100%` valid JSON)**, `1,066.6` dec (`602.6` E2E).
- **`POST /v1/decide` (`C=32`)**: **`57.1 dec/s` = `205,594 decisions/hour`** (short) / **`41.8 dec/s` = `150,521 decisions/hour`** (2.9K rubric, `98.9%` prefix hit) / **`8/8` (`100%`)** System-2 cascade.

---

## 4. Scientific Accuracy & Determinism A/B Gate (`C=4`, `temp=0.0`, 12 Math/Logic/Code/Fact Tasks)

| Configuration | Score | 5× Cold Determinism | Errors |
|---|:---:|:---:|:---:|
| `FP16 KV + GDN FP32` | `11/12` | `True` | `0` |
| `FP8_64 KV + GDN FP32` | `11/12` | `True` | `0` |
| `NF4_64 KV + GDN FP32` | `11/12` | `True` | `0` |
| `FP8_64 KV + GDN BF16` (`BATCH_EXACT=0`) | `11/12` | `True` | `0` |
| `FP8_64 KV + GDN BF16` (`BATCH_EXACT=1`) | `11/12` | `True` | `0` |

*(Zero accuracy regression across all quantized KV and BF16 GDN modes; all 5 configurations missed only the identical no-CoT mental arithmetic prompt `2^12 - 96` in Q4_K_M.)*
