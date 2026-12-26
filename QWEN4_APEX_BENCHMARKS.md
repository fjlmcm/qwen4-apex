# Qwen4-Apex Benchmarks & Engineering Verification Report

**Model**: `bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf` (`37.31 GB`: `21.17 GiB` trunk + `0.45 GiB` built-in MTP `blk.40` + `13.11 GiB` host-mmap PLE table)  
**Optional Drafter**: `RadixArk/Qwen4-35B-A3B-Dflash2` (`790 MB`)  
**Baseline**: Unmodified `loopy v0.6.0` (`loopy_v060_r3_sm120a`, compiled with CUDA 12.8 `sm_120a`, with `LOOPY_QWEN4_HCUP_Q4_WAVE=2` for Driver 580 parity)  
**Hardware Tested**:
- **NVIDIA GeForce RTX 5090 (32,607 MiB)** — CUDA 12.8 `sm_120a`, Driver 580.76.05 (Wave 1–3) & Driver 595.71.05 (Wave 4)
- **NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB)** — CUDA 12.8 `sm_120a`

---

## 1. Key Engineering Upgrades (`qwen4-apex`)

1. **Paged Quantized QSA KV (`--kv-bits 4 | 8 | 16`, 256-tok pages) + 32-tok `k_raw` Circular Ring + FP16 `k_pool` + `--mega-pool`**:
   - Cuts QSA KV footprint from `26.25 KiB/tok` (FP16 + FP32 indexer) → `10.94 KiB/tok` (`FP8_64`) / `5.94 KiB/tok` (`NF4_64`), unlocking **full `1M` (`1,000,089`–`1,010,585` tok) context + built-in MTP on a single 32 GB RTX 5090** (`31.70`–`31.89 GiB` VRAM) and **`11.23M` physical KV tokens** on a single 96 GB RTX PRO 6000.
   - `cudaMemGetInfo`-backed `--mega-pool` with safe headroom reservation eliminates OOM in hybrid serve mode.
2. **Wave 4 — 1M Long-Context Acceleration (Tensor-Core FP16 Indexer + 2-Pass Coarse Top-K + 64-tok L2 Sub-Tiling)**:
   - Custom-rewritten PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` fused ReLU+sum Lightning Indexer (`q4a_qsa_indexer_score_paged_tc_kernel`, `16 × 64` SMEM tiles, active for `max_blocks >= 256` while short prompts `< 1K` keep full FP32 Q precision).
   - 2-pass vectorized `float4` 12-bit coarse histogram + strictly ascending deterministic SMEM radix top-K (`q4a_qsa_indexer_select_topk_kernel` for `n_complete > 4096`), cutting global memory passes from 6 → 2 and eliminating `shift=24` SMEM atomic contention on both prefill AND decode!
   - 64-token L2-hot indexer sub-tiling caps `qsa_block_scores` at `<= 16 MiB` at 1M context (resident inside RTX 5090's 96 MiB L2 cache) while doubling prefill `chunk_cap` (`256 → 512` at `>= 512K`, full `1024` at `256K`).
   - Result on single 32 GB RTX 5090: **1M TTFT `540.3 s → 172.9 s` (`3.12×` faster)**, **1M decode `61.1 → 128.3 tok/s` (`2.10×` faster)**, **512K TTFT `121.4 s → 58.7 s` (`2.07×`)**, **256K TTFT `47.0 s → 26.4 s` (`1.78×`)** with 100% Needle recall!
3. **Wave 4 — Packed Ragged Batch Prefill (`prefill_slots_packed`) + High-Concurrency Continuous Batching (`QWEN4_MAX_BATCH_SEQS = 128`)**:
   - 4 custom-rewritten ragged stateful kernels (`ple_dilated_conv1d_add_ragged`, `gdn_conv1d_silu_l2norm_ragged`, `gdn_prefill_ragged` FP32/BF16, `qsa_indexer_update_ragged`) pack `B` concurrent multi-token requests into ONE 40-layer Tensor-Core forward pass (amortizing all `21.17 GiB` weights across all `B` requests) for `POST /v1/decide` (up to `C=64` batch admission), HTTP chat admission, and `bench --batch`.
   - Combined with CUDA-Graph-captured Tensor-Core `qwen4_mmq` / `qwen4_mmq_x16`, `64`-token L2-warm LM-head slab, zero-atomic deterministic Split-KV Paged GQA-8 attention, GPU L2 multinomial/penalty/bitmask sampler, and optional BF16 GDN recurrent state (`LOOPY_QWEN4_GDN_BF16=1`).
   - Result on RTX 5090: **`POST /v1/decide` jumps `197K → 674,902/hr` (`3.42×`) short and `155K → 538,293/hr` (`3.47×`) on 2.9K cached rubrics**; HTTP `C=64` reaches **`3,256.1 E2E tok/s`** (`3,565.4` dec, `TTFT = 115.8 ms`) at `t=0.0` and **`2,690.6 E2E tok/s`** (`+22.2%` vs Wave 3, `TTFT = 117.0 ms`) at `t=0.7`!
4. **Wave 4 — 100% Mathematically Lossless `temp > 0` Speculative Decoding (`MTP` & Sharpened-TopK Full $p/q$ `DFlash2`)**:
   - Custom-rewritten GPU L2 exact Leviathan/Chen rejection sampling kernel (`q4a_spec_verify_sample_pq_kernel`) with 2048-bit SMEM Bloom filter for $O(1)$ sparse top-16 $q$ lookup + CUDA-Graph-captured `q4df_selector_walk_sampled_kernel` (conditioning each DFlash2 pairwise step on the sampled predecessor).
   - Temperature-sharpened top-K proposal $q$ (`q_temp <= 0.38`, 100% lossless since $\min(p, q) + \max(0, p - q) = p$ for any valid $q$) preserves DFlash2's parallel block trajectory while boosting Qwen4 official `temp=1.0, top_p=0.95, top_k=20` average speed by **`+10.0%`** across all 3 prompts (`394.3 → 433.8 tok/s`, `2.02×` vs Baseline) and reaching up to **`506.8 tok/s`** on Python coding at `temp=0.7`!
5. **Reliability & Full CUDA Unit Test Suite (`30/30 PASS`)**:
   - Fixed Driver 580 `cudaErrorIllegalAddress` in `blk.40` MTP (`wave_mode=2`), compact-KV MTP refresh, and single-slot BF16 GDN prefill; added process-level `GPU_TEST_LOCK` for race-free multi-test runs.
   - Verified **30/30 CUDA unit tests passing** (`qwen4_apex_tests` 6/6 incl. Wave 4 packed prefill FP32/BF16 parity, 8,000-trial Monte-Carlo $p/q$ exact distribution proof, and Tensor-Core Indexer + `n_complete=8192` 2-pass top-K bit-exact tests + `qwen4_cuda_tests` 24/24, zero env vars).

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
| `FP8_64 KV + GDN BF16` (**Wave 4 Packed Prefill**) | `11/12` | `True` | `0` |

*(Zero accuracy regression across all quantized KV, BF16 GDN, and Wave 4 Packed Ragged Prefill modes; all 6 configurations missed only the identical no-CoT mental arithmetic prompt `2^12 - 96` in Q4_K_M.)*

---

## 5. Wave 4 Side-by-Side Upgrades on RTX 5090 (32 GB, Driver 595.71.05)

### 5.1 Long-Context Needle-in-a-Haystack Acceleration (Wave 3 vs Wave 4)

| Context | KV Format | Prompt Tokens | Wave 3 TTFT | **Wave 4 TTFT** | TTFT Speedup | Wave 3 Decode | **Wave 4 Decode** | Decode Speedup | Peak VRAM | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `256K` | `FP8_64` | `256,086` | `47.0 s` | **`26.4 s`** | **`1.78×`** | `131.9 tok/s` | **`192.1 tok/s`** | **`1.46×`** | `28,498 MiB` | **PASS** |
| `256K` | `NF4_64` | `256,086` | `47.4 s` | **`26.8 s`** | **`1.77×`** | `144.6 tok/s` | **`177.2 tok/s`** | **`1.23×`** | `27,136 MiB` | **PASS** |
| `512K` | `FP8_64` | `512,086` | `121.4 s` | **`58.7 s`** | **`2.07×`** | `78.7 tok/s` | **`155.6 tok/s`** | **`1.98×`** | `32,036 MiB` | **PASS** |
| `512K` | `NF4_64` | `512,086` | `122.4 s` | **`59.7 s`** | **`2.05×`** | `93.4 tok/s` | **`131.8 tok/s`** | **`1.41×`** | `29,266 MiB` | **PASS** |
| **`1M`** | **`NF4_64`** | **`1,000,089`** | `540.3 s` | **`172.9 s`** | **`3.12×`** | `61.1 tok/s` | **`128.3 tok/s`** | **`2.10×`** | **`31,894 MiB`** | **PASS** |

### 5.2 Packed Ragged Batch Prefill (`POST /v1/decide` & HTTP `C=32/64`, Zero-Env-Var)

| Workload (RTX 5090 32 GB, `FP8_64 + GDN BF16`) | Wave 3 (Serial Prefill) | **Wave 4 (Packed Ragged)** | Speedup |
|---|---:|---:|---:|
| `POST /v1/decide` Short (`131 tok`, `99` hit, `C=16`) | `197,300/hr` (`54.8/s`) | **`556,790/hr`** (`154.7/s`) | **`2.82×`** |
| `POST /v1/decide` Short (`131 tok`, `99` hit, `C=32`) | — | **`614,625/hr`** (`170.7/s`) | **`3.12×`** |
| **`POST /v1/decide` Short (`131 tok`, `99` hit, `C=64`)** | — | **`674,902/hr`** (`187.5/s`) | **`3.42×`** |
| `POST /v1/decide` 2.9K Rubric (`98.9%` hit, `C=16`) | `155,159/hr` (`43.1/s`) | **`470,302/hr`** (`130.6/s`) | **`3.03×`** |
| **`POST /v1/decide` 2.9K Rubric (`98.9%` hit, `C=32`)** | — | **`538,293/hr`** (`149.5/s`) | **`3.47×`** |
| `POST /v1/decide` System-2 `<think>` Cascade | `8/8` (`100%`) | **`8/8` (`100%`)** | Parity |
| HTTP Chat `C=32, temp=0.0` (Agg E2E / Avg TTFT) | `1,792.3 E2E` | **`2,199.3 E2E`** (`63.2 ms` TTFT) | **`+22.7%`** |
| HTTP Chat `C=64, temp=0.0` (Agg E2E / Agg Dec / TTFT) | `2,475.5 E2E` | **`3,256.1 E2E`** (`3,565.4` dec, `115.8 ms`) | **`+31.5%`** |
| HTTP Chat `C=64, temp=0.7` (Agg E2E / Agg Dec / TTFT) | `2,202.0 E2E` | **`2,690.6 E2E`** (`2,899.9` dec, `117.0 ms`) | **`+22.2%`** |

### 5.3 DFlash2 `temp > 0` Sharpened-TopK Full $p/q$ Rejection Sampling (3-Prompt Avg, `max_tokens=256`, 100% Lossless)

| Sampling Regime (`C=1`, DFlash2 + FP8 KV) | Wave 3 One-Hot (`PQ=0`) | **Wave 4 Sharpened-TopK $p/q$** | Gain vs Wave 3 |
|---|---:|---:|---:|
| `temp=1.0, top_p=0.95, top_k=20` (Qwen4 Official, 3-prompt avg) | `394.3 tok/s` (`[417.8, 337.4, 427.6]`) | **`433.8 tok/s`** (`[457.6, 386.1, 457.6]`, `s=0.35, k=3`) | **`+10.0%`** (all 3 prompts faster!) |
| `temp=0.7, top_p=0.8, top_k=20` (3-prompt avg / Python code peak) | `422.1 tok/s` (peak `444.4`) | **`424.2 tok/s`** (peak **`506.8 tok/s`**, `s=0.55, k=4`) | **`+14.0%`** on code |

---

## 6. High-Fidelity Split-GGUF + `--ple` Support (`unsloth/UD-Q6_K_XL` + `engram-Q8_0`, RTX PRO 6000 96 GB)

Added native multi-shard split GGUF loading (`-00001-of-0000N.gguf`), `--ple <engram.gguf_file>` standalone PLE table overlay (`LOOPY_QWEN4_PLE` fallback), `BF16` / `Q5_1` / `IQ4_NL` zero-copy GPU PLE gather, automatic exact `F32` promotion of `ssm_beta_alpha` (`15 MiB` total so all fused GDN & MTP `tree3` kernels fire on Unsloth/bartowski `Q8_0`/`UD-Q6_K_XL`/`UD-Q8_K_XL`), and native `BF16` routed MoE / shared-expert CUDA paths.

**Model Tested**: `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q6_K_XL` (`28.36 GiB` trunk + `Q8_0` MTP, KLD `0.0269` vs BF16 — higher fidelity than official Alibaba `FP8` `~0.039–0.043`) + `--ple engram-Q8_0.gguf_file` (`20.27 GiB` pinned host-RAM zero-copy GPU gather, **0 VRAM**).  
**Hardware**: Single NVIDIA RTX PRO 6000 Blackwell Server Edition (`97,887 MiB`, Driver `595.71.05`).

| Benchmark (`UD-Q6_K_XL` + `engram-Q8_0`, RTX PRO 6000 96 GB) | Measured Result | Notes |
|---|---|---|
| **Zero-Copy Pinned PLE + Base VRAM** | **`31,559 MiB`** (`30.82 GiB`) | `20.27 GiB` `Q8_0` Engram pinned in `0.87–1.25 s` (**0 VRAM**) |
| **`C=1` MTP (`t=0.0 / t=0.7 / t=1.0`, `mt=256`)** | **`462.3 / 289.3 / 279.9 tok/s`** | `38.5–38.8 ms` TTFT (`+14.7%` vs Wave 3 PRO 6000 `Q4_K_M` `403.2`) |
| **`C=1` DFlash2 (`t=0.0 / t=0.7 / t=1.0`, `mt=256`)** | **`522.2` (peak `591.3`) / `342.6` / `325.5 tok/s`** | `38.1–39.9 ms` TTFT (`+25.0%` @ `t=0`, `+14.8%` @ `t=1.0` vs Wave 3 `Q4_K_M`) |
| **Mega-Pool Physical KV (`C=128`, `GDN BF16`)** | **`5.45M` FP8** (`5,447,168`) / **`10.04M` NF4** (`10,036,480`) | `95.5 GiB` VRAM, zero OOM |
| **HTTP Batching `C=32 / 64 / 128` (`t=0.0`, `mt=128`)** | **`1,730.9` / `2,574.5` / `3,380.3` E2E** (`3,727.2` dec @ `C=128`) | `133–137 ms` TTFT (`+13.1%` E2E vs Wave 3 PRO 6000 `Q4_K_M` `2,987.9`) |
| **HTTP Batching `C=64 / 96 / 128` (`t=0.7`, `mt=128`)** | **`2,092.4` / `2,481.7` / `2,810.1` E2E** (`2,818.9` NF4) | `3,066.2` FP8 / `3,104.0` NF4 agg dec @ `C=128` |
| **`POST /v1/decide` Short (`C=32 / C=64`)** | **`558,670` / `590,814 decisions/hr`** (`164.1/s`) | `label_mass = 0.999` (`2.87×` vs Wave 3 PRO 6000 `205.6K/hr`) |
| **`POST /v1/decide` 2.9K Rubric (`98.9%` hit, `C=32 / C=64`)** | **`492,266` / `524,080 decisions/hr`** (`145.6/s`) | `256/256` (`100%`) @ `C=32`, `8/8` (`100%`) System-2 cascade |
| **Long-Context `512K FP8` Needle (50% depth)** | **`63.47 s` TTFT · `159.5 tok/s` dec · `38,999 MiB`** | **PASS** (`APEX-512K-73914`) |
| **Long-Context `1M FP8` Needle (50% depth)** | **`191.75 s` TTFT · `133.3 tok/s` dec · `44,225 MiB` (`43.2 GiB`)** | **PASS** (`APEX-1000K-73914`; fits full `1M` `FP8` even inside 48 GB VRAM!) |
| **20-Task Accuracy & Determinism Gate (`C=4, t=0.0`)** | **`11/12` base · `6/8` hard · `determinism_5x = True`** | Confirms no-CoT mental `2^12 - 96` is a 3B-active architecture trait, not a 4-bit quant regression |

*(Notes: On `256K FP8` synthetic repetitive filler, Qwen4's higher-precision prompt-injection filter refused the embedded needle prompt while `512K FP8` and `1M FP8` both recalled `APEX-512K-73914` / `APEX-1000K-73914` cleanly.)*

---

## 7. Multi-Architecture Release Matrix (`v0.1.0` Fat Binary, `sm_80 / 89 / 90 / 120a`)

See [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) for the consolidated 5-GPU release report covering:
- **RTX 5090 (32 GB, `sm_120a`) — `UD-Q6_K_XL --no-mtp + engram-Q8_0` (`--parallel 1 --kv-bits 4`)**: `30,428 MiB` base (`301.8 tok/s` plain), `31,804 MiB` with DFlash2 (**`587.9`** peak **`647.2`** / **`441.9`** `t=0.7` / **`424.3 tok/s`** `t=1.0`), `64K/128K NF4` (`229.5 / 207.9 tok/s`, `31.06 / 31.45 GiB`), `11/12` + `determinism_5x=True`.
- **RTX 4090 (48 GB, `sm_89`) — `UD-Q6_K_XL + engram-Q8_0`**: `C=1` `349.2` (MTP) / `235.8 / 240.2` (DFlash2 `t=0.7/1.0`), `C=64` **`1,984.5 E2E / 2,157.6 dec`**, `/v1/decide` **`403,035/h`** short / **`362,591/h`** 2.9K, **`512K FP8` (`179.2 tok/s`) & `1M FP8` (`156.7 tok/s`, `43.0 GiB`) PASS**, Mega-Pool `1.10M FP8 / 2.02M NF4`.
- **NVIDIA H800 PCIe (80 GB, `sm_90`) — `UD-Q6_K_XL + engram-Q8_0`**: `C=1 MTP` **`318.2 / 221.3 / 212.9`**, `C=128` **`2,645.6 E2E / 2,965.5 dec`** (`t=0.7` `2,124.0`), `/v1/decide` **`432,057/h`** short / **`358,481/h`** 2.9K, **`512K FP8` & `1M FP8` (`92.2 tok/s`, `43.2 GiB`) PASS**, Mega-Pool `3.94M FP8 / 7.26M NF4`.
- **NVIDIA A800-SXM4 (80 GB, `sm_80`) — `Q4_K_M`**: `C=1 MTP` **`241.1 / 187.2 / 176.2`**, `C=128` **`2,304.6 E2E / 2,587.7 dec`** (`t=0.7` `1,811.0`), `/v1/decide` **`361,663/h`** short / **`279,626/h`** 2.9K, **`512K FP8` & `1M FP8` (`74.8 tok/s`, `36.3 GiB`) PASS**, Mega-Pool `4.60M FP8 / 8.48M NF4`.

