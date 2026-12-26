# Changelog

All notable changes to **`qwen4-apex`** are documented in this file.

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
