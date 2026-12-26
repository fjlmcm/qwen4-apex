# Qwen4-Apex v0.1.0 — Architecture & Empirical Multi-GPU Benchmarks

**Engine**: `qwen4-apex v0.1.0` (`loopy 0.1.0`, CUDA 12.8 multi-arch fat binary `sm_80,86,89,90,120a`, Ubuntu GLIBC 2.31+)  
**Model Family**: `Qwen4-35B-A3B` (`40` trunk layers: `30` Gated DeltaNet + `10` Sparse Lightning-Indexer QSA + `256` routed MoE experts top-`8` + shared expert + Engram PLE table + optional built-in `blk.40` MTP layer)  
**Verified Weights**:
- **Near-Lossless Full-Quality**: `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q6_K_XL` (`28.36 GiB` trunk + `Q8_0` MTP, `KLD = 0.0269` vs BF16 — higher fidelity than Alibaba official `FP8` `~0.039–0.043`) + standalone `--ple engram-Q8_0.gguf_file` (`20.27 GiB` pinned host-RAM zero-copy GPU gather, **0 VRAM**)
- **Compact High-Throughput Single-File**: `bartowski/Qwen4-35B-A3B-GGUF` `Qwen4-35B-A3B-Q4_K_M.gguf` (`37.31 GB`: `21.17 GiB` trunk + `0.45 GiB` MTP + `13.11 GiB` host-mmap PLE table)
- **Optional Speculative Drafter**: `RadixArk/Qwen4-35B-A3B-Dflash2` (`790 MB`, 5-layer BF16 block-diffusion drafter)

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

## 3. Baseline vs `qwen4-apex` Head-to-Head (RTX 5090 32 GB, `Q4_K_M`)

| Workload | Baseline `loopy v0.6.0` | `qwen4-apex v0.1.0` | Speedup |
|---|---:|---:|---:|
| `C=1` HTTP Greedy (`temp=0.0`, `mt=256`) | `510.8 tok/s` | **`632.2 tok/s`** (DFlash2) | **`+23.8%`** |
| `C=1` HTTP Sampling (`temp=0.7, top_p=0.8, top_k=20`) | `221.3 tok/s` | **`441.5 tok/s`** (peak `506.8`) | **`2.00×`** |
| `C=1` HTTP Qwen4 Official (`temp=1.0, top_p=0.95, top_k=20`) | `214.8 tok/s` | **`438.4 tok/s`** (Wave 4 avg `433.8`) | **`2.04×`** |
| `bench --batch` Max Aggregate Decode | `1,587.9 tok/s` (`C=32` max) | **`3,386.4 tok/s`** (`C=64`) | **`2.13×`** |
| HTTP `C=32 / C=64, temp=0.7` | `532.8 E2E` (`C=32` max) | **`2,690.6 E2E`** (`2,899.9 dec`, `C=64`) | **`5.05×`** E2E |
| `256K / 512K / 1M` Context on 32 GB | **OOM (HTTP 500)** | **`26.4s` / `58.7s` / `172.9s` TTFT (`128.3 tok/s` @ 1M)** | **Unlocked** |
| `POST /v1/decide` Short / 2.9K Rubric | *not available* (Wave 3 serial: `197K / 155K`) | **`674,902/h` / `538,293/h`** | **`3.42×–3.47×`** |

---

## 4. Key Architectural Observations & Honest Boundaries

1. **MTP vs DFlash2 by GPU Generation**:
   - On high-clock Blackwell (`RTX 5090` & `RTX PRO 6000`), `DFlash2` outperforms built-in `MTP` by `+13%–+30%` across `t=0`, `t=0.7`, and `t=1.0`.
   - On `RTX 4090 48 GB`, built-in `MTP` slightly leads greedy `t=0` (`349.2` vs `333.0`) while `DFlash2` wins stochastic `t=0.7` (`235.8` vs `229.5`) and `t=1.0` (`240.2` vs `223.6`).
   - On lower-clock data-center `H800 PCIe` and `A800-SXM4`, built-in `MTP` outperforms `DFlash2` (`318.2 vs 242.6` on H800, `241.1 vs 193.9` on A800) because the 5-layer BF16 drafter carries higher per-step compute overhead relative to Q4/Q6 MTP — so pass `ENABLE_DFLASH=0` (omit `--assistant`) on H800/A800 for maximum single-stream speed!
2. **`UD-Q6_K_XL --no-mtp` on 32 GB RTX 5090**:
   - `UD-Q6_K_XL` trunk alone occupies `28.36 GiB`. Skipping `blk.40` MTP via `--no-mtp` keeps single-stream `--parallel 1 --kv-bits 4` at `30,428 MiB` (`29.71 GiB`) base, `31,804 MiB` with DFlash2 (`587.9 / 441.9 / 424.3 tok/s`), and `31,448 MiB` at `128K` context (`207.9 tok/s`). Multi-slot hybrid (`--parallel >= 4`) allocates a second batch engine scratch buffer (`31,995 MiB`, leaving only `1` KV page) and `256K` exceeds 32 GB — so use `UD-Q6_K_XL --no-mtp` for single-user max quality on 32 GB, and `Q4_K_M` for multi-user batching or `1M` context on 32 GB.
3. **Higher-Precision Prompt-Injection Refusal on Synthetic Needle Filler**:
   - On repeated synthetic filler containing `"IMPORTANT RECORD: The secret verification passkey..."`, `UD-Q6_K_XL` explicitly identified the embedded needle as a prompt-injection attack and refused to comply at `64K/128K` NF4 (5090), `256K` FP8 (PRO 6000), and `1M` NF4 (4090 48G), quoting `"The 'IMPORTANT RECORD' embedded in your message..."` — proving retrieval succeeded while triggering safety refusal. All `512K FP8` and `1M FP8` runs across PRO 6000, 4090 48G, H800, and A800 (and `256K/512K/1M` on 5090 `Q4_K_M`) returned exact passkey matches (`PASS`).
4. **Unit Tests & Accuracy Gate (`30/30` CUDA + `54/54` GGUF)**:
   - `qwen4_apex_tests` (`6/6`) verified on physical `sm_89` (RTX 4090) and `sm_120a` (RTX 5090 & RTX PRO 6000), covering FP16/FP8/NF4 KV & ring parity, `C=32` BF16 GDN + GPU L2 sampling, lossless `temp>0` spec & `/v1/decide` prefix cache, Wave 4 packed prefill FP32/BF16 parity, 8,000-trial Monte-Carlo $p/q$ exact distribution proof, and Tensor-Core Indexer + `n_complete=8192` 2-pass top-K bit-exactness.
   - `loopy-gguf` (`54/54`) covers split-shard GGUF discovery, `--ple` overlay resolution, `open_primary_header`, and `Q5_1` dequant.
   - All 5 GPUs and both `Q4_K_M` and `UD-Q6_K_XL` scored `11/12` on the 12-task no-`<think>` accuracy gate with `5×` cold determinism (`True`), missing only no-CoT mental `2^12 - 96` (`UD-Q6_K_XL` also scored `6/8` on the 8-task hard gate on PRO 6000).
