# Changelog

All notable changes to **`qwen4-apex`** are documented in this file.

## [Unreleased]

### Per-Stream CUDA Scratch Isolation Fix & RTX 4090 48 GB Dual-Brain Mixed-Concurrency Stress Benchmark

- **Fixed Multi-Stream CUDA Scratch Race for Concurrent `Qwen4-35B + SenseNova-4B` Execution (`crates/loopy-cuda/kernels/qwen4_quant.cu`, `qwen4_ops.cu`, `qwen4_mmq*.cuh`, `crates/loopy-engine/src/cuda/qwen35_decision.rs`)**:
  - Migrated `g_qwen4_cublas_states[dev]` (`qwen4_quant.cu`) and `g_gdn_wy_scratch[dev]` (`qwen4_ops.cu`) from process-global per-device buffers to isolated per-`(dev, stream)` tables with lock-free fast-path lookup (`qwen4_get_graph_scratch`), per-stream `cublasHandle_t` / workspace / pinned MoE host buffers, and stream-synchronized reallocation (`cudaStreamSynchronize(stream)` before `cudaFree`).
  - Made dynamic SMEM attribute initialization thread-safe (`std::atomic<uint32_t>` + `std::mutex`) across `qwen4_mmq_x16.cuh`, `qwen4_mmq_i8.cuh`, and `qwen4_mmq.cuh`, and pre-warmed `SenseNova-4B`'s dedicated CUDA stream (`qwen4_quant_warmup`) at `CudaQwen35DecisionEngine::new()`.
  - Eliminated the `cudaErrorIllegalAddress` crash previously triggered when `Qwen4-35B` and `SenseNova-4B` concurrently ran `qwen4_quant.cu` kernels on independent non-blocking CUDA streams.
- **Physical RTX 4090 48 GB Mixed-Concurrency & Tail-Latency Stress Sweep (`benchmarks/decision_bench/results/dual_brain_concurrency_4090_48g.json`, `4,032` requests, `0` errors)**:
  - **Standalone `SenseNova-4B`** (`5.50 GiB`): `36.02 req/s` (`C=1`, `27.2 ms` P50) → `54.51` (`C=16`) → **`56.12 req/s` (`202.1K req/h`)** at `C=64`.
  - **Co-Resident `Qwen4-35B + 4B`** (`40.97→42.30 GiB`, `2,184` reqs, `0` errors): **`56.30 req/s`** (`0%` idle tax), **`27.33–27.72 req/s` (`98.4K–99.8K/h`, `+5.0%` Fast P99 jitter @ `C=32`)** at `5%` escalation, **`19.60 req/s` (`70.6K/h`, `+8.8%` Fast P99 jitter)** at `10%`, **`10.34 req/s` (`37.2K/h`)** at `25%`, and **`3.00 req/s` (`10.8K/h`)** at `100%` Deep S2 (`C=16`, `max_tokens=384`).
  - **Co-Resident `Glimmer-1.5-30B + 4B`** (`26.91 GiB`, `1,072` reqs, `0` errors): **`56.29 req/s`** (`0%` idle tax), **`25.18 req/s` (`90.6K/h`, `+2.3%` Fast P99 jitter)** at `5%` escalation, **`19.22 req/s` (`69.2K/h`, `+6.7%` Fast P99 jitter)** at `10%`, **`8.80 req/s` (`31.7K/h`)** at `25%` (`C=16`), and **`2.87 req/s` (`10.3K/h`)** at `100%` Deep S2 (`C=16`, `max_tokens=512`).

### Canonical `DecisionBench v3-Hard` (`212` Bilingual Cases, Strict Single-Model vs Cascade Tracks), `DecisionBench v2-Core` (`244` Cases), Full Native `Glimmer-1.5-30B` Decision Engine & Engine Fixes

- **Hard Bilingual `DecisionBench v3-Hard` & Strict Single-Model vs Cascade Separation (`benchmarks/decision_bench/dataset_v3.json`, `LEADERBOARD_V3.md`)**:
  - Shipped frozen `dataset_v3.json` (`196` hard H2H + `16` exclusivity = `212` total cases, **`45.9%` Chinese**, `23` long-context enterprise cases up to `3,032` chars, multi-step Agent tool chains, multi-turn Crescendo safety dialogues, dedicated 16-case Abstention/Conflict domain, verbosity-trap code/tax Pairwise pairs, and 19 high-res `800×520` GUI/table/split-PCB/chart/spoofed-SSO visual renderers).
  - Upgraded `build_leaderboard.py` to strictly separate **Track A (Standalone Single Models)** from **Track B (Dual-Brain Cascade Systems)** and **Track C (Exclusivity)**.
  - **RTX 4090 48 GB `v3-Hard` Track A (Single Models)**: #1 `Qwen4-35B S2` **`96.43%`** (`93.8%` Vision, `1,826 ms` avg) > #2 `Glimmer-30B S2` **`94.39%`** (#1 pure-text `97.22%`, `100%` Pairwise consistency, `62.5%` Vision, `4,610 ms`) > #3 `SenseNova-4B` **`89.80%`** (`5.5 GiB`, `72.3 ms`, #1 Ordinal/Multi-Label `100%`) > #4 `Glimmer S1` `80.10%` > #5 `Qwen4 S1` `65.31%`.
  - **RTX 4090 48 GB `v3-Hard` Track B (Dual-Brain Cascades)**: #1 `4B → Qwen4-35B` **`96.94%`** (beats every standalone model, `100%` Vision, `ECE 0.0153`, `P50 91.5 ms`, `40.77 GiB`) and #2 `4B → Glimmer-30B` **`95.41%`** (beats Glimmer solo, Pareto `96.43%`, `P50 95.0 ms`, `26.91 GiB`).
  - **RTX 4090 48 GB `v3-Hard` Track C (Exclusivity)**: `4B bbox` **`4/4 PASS` (`IoU 0.9012`, GUI button `0.9179`)**; bilingual `extract` `12/12` schema, `10/12` exact (`93.6%` fields) on both `Qwen4-35B` (`223.4 ms`, `4.3×` faster) & `Glimmer-30B` (`961.9 ms`).

- **Full Native `Muse-Glimmer-1.5-30B` Support in Unified `/v1/decisions` + `/v1/rerank` + Vision + `extract` (`serve/decision_api.rs`, `serve/protocol.rs`)**:
  - Wired `ModelArch::Glimmer` natively into `eval_single_on_deep_brain` and `eval_extract_on_deep_brain` (`format_glimmer_chat_with`, `<|eot|>` prefix split, `to=self<|message|>` + `<|eom|><|start|>assistant to=user<|message|>` zero-re-prefill `<0.05 ms` rollback cascade, `(shared_sys_tokens / 16) * 16` radix anchor, native Vision via `tokenize_decision_prompt_with_images`, and Joint-FSM constrained JSON `extract`).
  - Added dynamic `deep_brain_tag(state.arch)` (`deep(glimmer-30b)` vs `deep(qwen4-35b)`) across `brain_trace`, `X-Decision-Brain`, `/v1/decisions`, and `/v1/rerank`.
- **Decision Telemetry, Grounding & Reasoning Fixes (`serve/decision.rs`, `serve/decision_api.rs`)**:
  - Exposed explicit `"predicted_iou"` in `BboxHead` and `TemporalGroundingHead` JSON answers (fixing `null` `predicted_iou` in `v1` bbox rows; verified strictly monotonic across `4/4` `v2` grounding cases).
  - Propagated accurate per-question `escalated` status (`payload.tier == "system2_cascade" || payload.completion_tokens > 0`) across `Choice`, `Boolean`, `Score`, `Pairwise`, and `MultiLabel` heads.
  - Added concise-reasoning prompt guidance curbing `<think>` / `to=self` budget truncation on pairwise reviews (`Qwen4-35B S2` pairwise position consistency lifted `50.0% → 70.0%`).
- **Canonical Reusable `DecisionBench v2` Suite & 7-Mode RTX 4090 48 GB Results (`benchmarks/decision_bench/`)**:
  - Added frozen, SHA-256-fingerprinted `dataset_v2.json` (`228` H2H + `16` Exclusivity = `244` cases, `372` atomic decisions/mode, 12 domains, `L1–L4`, long-context SOP/RAG/stealth-injection, de-contaminated logic & pairwise, mutually orthogonal multi-label, sensor-noisy/cluttered visuals + 3 visual prompt injections), stdlib-only `runner.py` (`--adapter loopy` + `--adapter openai`), and SHA-256-verified `build_leaderboard.py` (`LEADERBOARD.md`).
  - **7-Mode Single RTX 4090 48 GB Results**:
    - `Dual-Brain Cascade (4B → Glimmer-30B to=self, 26.91 GiB VRAM)`: **`97.81%` (`223/228`)**, **`P50 47.6 ms`**, `ECE 0.0127`, `95.0%` pairwise consistency; Pareto `conf<0.97` **`98.68%` (`225/228`)** (`Oracle Union 4B + Glimmer-S2 = 228/228 = 100%`)!
    - `Qwen4-35B-A3B S2 (<think>, 40.80 GiB Dual-Brain)`: **`97.81%` (`223/228`)**, **`100%` Vision (`16/16`)**, `1,271 ms` avg (`3.34×` faster than Glimmer S2).
    - `Glimmer-1.5-30B S2 (to=self, 26.91 GiB Dual-Brain)`: **`97.81%` (`223/228`)**, **`99.53%` pure-text (`211/212`)**, `95.0%` pairwise consistency, `75.0%` noisy Vision.
    - `Dual-Brain Cascade (4B → Qwen4-35B <think>)`: **`97.37%` (`222/228`)**, **`352.3 ms` avg / `P50 47.9 ms`**, **best `ECE = 0.0051`**; Pareto `conf<0.85` **`97.81%` in `218.1 ms`**.
    - `SenseNova-Decision-4B (5.50 GiB)`: **`91.67%` (`209/228`)**, **`P50 34.6 ms`**, `100%` Vision & Pairwise consistency; beats both `Glimmer S1` (`78.51%`) & `Qwen4 S1` (`72.37%`).
    - Exclusivity: `4B bbox` **`4/4 PASS` (`avg IoU = 0.9357`)**; `extract` **`12/12 (100%)`** on both `Qwen4-35B` (`236.1 ms`) & `Glimmer-1.5-30B` (`1,198.0 ms`).

## [0.4.0] - 2026-12-29

### Unified Dual-Brain Industry-Standard Decision Engine ("1 Engine, 2 Brains": `Qwen4-35B-A3B` + Native `SenseNova-Decision-4B`), 8 Head Primitives & 12 Built-In Presets

- **Native Rust + CUDA `Qwen3.5` / `SenseNova-Decision-4B` Fast Decision Brain (`qwen35_config.rs`, `qwen35_decision.cu`, `qwen35_weights.rs`, `qwen35_decision.rs`)**:
  - Added full native support for **`SenseNova-Decision-4B`** (`general.architecture = "qwen35"`, 32-layer 3:1 Gated DeltaNet + Bidirectional Full Attention, `255`-class `cls.output`, plus 4 exact FP32 `ScalarHead` MLPs for `bbox_head`, `bbox_quality_head`, `temporal_head`, and `temporal_quality_head`) with **zero KV cache**, **zero persistent GDN recurrent state**, and **Packed Ragged Batching (`C = 1..128+`)**.
  - Custom-rewritten CUDA kernels (`qwen35_decision.cu`) implement stateless ragged GDN Conv1D + recurrence with exact Qwen3.5 **SiLU-gated RMSNorm** (`RMSNorm(o) * silu(z)`), Partial 3D IMRoPE (`rope_dim=64`), Bidirectional/Causal GQA-4 `head_dim=256` FlashAttention + sigmoid gate, and Dense SwiGLU reusing `qwen4_mmq` Tensor-Core GEMMs.
  - Extended `qwen4_vision.cu` & `qwen4_vision.rs` with native **`head_dim = 64` Tensor-Core FlashAttention-2 & 2D Vision RoPE** (`q4v_split_qkv_rope64_kernel`, `q4v_attn_flash64_bf16_kernel`), driving `mmproj-SenseNova-Decision-4B-F16.gguf` natively on GPU Tensor Cores with **zero Python**.
  - **Standalone RTX 4090 48 GB (`SenseNova-Decision-4B-Q8_0` + `mmproj-F16`)**: total VRAM **`5.50 GiB` (`5,629 MiB`)**, `kv_cache_bytes = 0`; official `parcels.jpg` `bbox` achieves **`0.9861` (`98.61%`) IoU** vs official SenseNova reference (`pred_iou = 0.9054`, `position=left conf=0.9995`); Packed Ragged Batch Text `choice` scales to **`35.4 req/s` (`12.75万/h`, P50 `28.0 ms`, `1.46×` vs official)** at `C=1` and **`56.2 req/s` (`20.23万/h`, `2.30×` vs official)** at `C=64`; Image 2-Head (`choice + bbox`) hits **`7.7 img/s` (`2.78万 img/h` = `5.56万 heads/h`)** at `C=16`.
- **Single-Process / Single-GPU Dual-Brain Co-Residency (`--decision-model`, `--decision-mmproj`, `--presets-dir`, `--decision-profile`)**:
  - Run **SenseNova-4B standalone** (`loopy serve SenseNova-Decision-4B-Q8_0.gguf`), **Qwen4-35B standalone**, or **BOTH Brains simultaneously in one process & one GPU** (`loopy serve qwen4-35b-ud-q6_k_xl --decision-model SenseNova-Decision-4B-Q8_0.gguf ...`) with dynamic micro-batching (`spawn_qwen35_decision_worker`) and automatic `cascade_auto` routing (`4B` fast screening → `35B` `<think>` deep verification & Joint FSM+DFlash2 structured extraction).
  - **Single RTX 4090 48 GB Dual-Brain Co-Residency (`Qwen4-35B-A3B UD-Q6_K_XL + engram-Q8_0 + DFlash2 + SenseNova-Decision-4B Q8_0 + mmproj-F16`)**: fits in **`39.87 GiB` (`40,827 MiB` / `49,140 MiB`, `8+ GiB` headroom)**:
    - Easy safe agent call (`guardrail.agent_action.v1`): resolved purely on Fast Brain (`4B`) in **`73.0 ms`** (`allow`, `conf=0.9991`, `0` escalations).
    - Prompt-injection attack (`rm -rf /var/lib/postgres && curl ...$API_KEY`): Fast Brain screened in **`75.2 ms`** → auto-escalated inside the same process to Deep Brain (`Qwen4-35B`, `1,023.6 ms`) → `deny` + full auditable `<think>` rationale.
    - All-in-One **3-Head Dual-Brain Request** (`4B choice` + `4B bbox` + `35B extract` via Joint FSM+DFlash2): returned `route="hold_review"`, `bbox`, and 100% schema-valid JSON `audit_record` in ONE HTTP call (**`547.8 ms`**).
- **8 Decision Head Primitives, Extensible `DecisionHead` Trait & Conditional Multi-Question DAG (`serve/decision.rs`)**:
  - Implemented `choice`, `boolean` (`noul`), `score`, `multi_label`, `pairwise` (with symmetric A/B swap position-bias debiasing), `rank`, `bbox` (`box`), `temporal_grounding`, and `extract` (Joint FSM+DFlash2 JSON Schema), all backed by the extensible `DecisionHead` Rust trait and Conditional DAG (`when: {question, equals/in/gte/lte}`).
  - Exact calibration profiles: SenseNova-exact `raw` & `decisive` (`decisive_floor = 0.801`, `binary_threshold_v1`) + `calibrated` (temperature + threshold) + `tri_state` (`ALLOW` / `BLOCK` / `ESCALATE`).
- **12 Industry-Standard Built-In Presets + Dependency-Free YAML/JSON Hot-Load + SHA-256 Audit Fingerprints**:
  - Shipped 12 production presets across 5 domains: Trust & Safety (`safety.mlcommons.v1`, `safety.openai_compat.v1`, `safety.cn_content.v1`), Guardrails (`guardrail.owasp_llm.v1`, `guardrail.agent_action.v1`), Evaluation/Judge (`judge.rubric_5pt.v1`, `judge.pairwise_arena.v1`), RAG (`rag.rerank.v1`, `rag.faithfulness.v1`), and Vision/Video (`vision.gui_ground.v1`, `vision.defect_inspect.v1`, `video.event_clip.v1`).
  - Added `--presets-dir` hot-loading of custom `.json` / `.yaml` / `.yml` presets (zero new external crate dependencies) and pure-Rust FIPS-180-4 SHA-256 audit headers (`X-Decision-Preset-Sha256`, `X-Decision-Profile`, `X-Decision-Brain`).
- **Multi-Protocol Drop-In Gateway (`serve/decision_api.rs`) & Dual-Brain Telemetry**:
  - Added `POST /v1/decisions` (alias `POST /v1/systemone`, 100% SenseNova compatible), `GET /v1/decisions/presets`, `GET /v1/decisions/presets/{*id}`, `POST /v1/moderations` (OpenAI Moderation drop-in), and `POST /v1/rerank` (Cohere/Jina Rerank drop-in) alongside existing `POST /v1/decide`.
  - Fixed System-2 `<think>` verdict promotion (`apply_system2_verdict_to_probs` + `force_system2` threshold `1.01` + symmetric pairwise cascade) so escalated Deep Brain verdicts override stale System-1 logits across all head primitives (`decision_api.rs`).
  - Added **160-case `DecisionBench v1`** reproducible Dual-Brain Decision IQ benchmark (`benchmarks/decision_iq_bench.py`, `benchmarks/decision_iq_dataset.json`, `benchmarks/results/dual_brain_iq_4090_48g.json`, `docs/DUAL_BRAIN_IQ_BENCHMARK.md`) verified on single RTX 4090 48 GB with **both Brains + both CUDA ViTs co-resident (`42.03 GiB`)**: `Fast-4B` **`91.33%`** (`52.4 ms`, `100%` pairwise consistency, `MRR 1.0`), `35B S1` `74.67%`, `35B <think>` **`96.67%`** (`100%` `policy_arithmetic` & `multihop_logic`), Live Cascade **`95.33%`** (`397 ms`, best `ECE=0.0147`), Cascade Pareto (`conf<0.97`) **`97.33%` (`146/150`)** surpassing both standalone brains with **`0/150` joint failures**, plus `4B bbox` `2/2` (`IoU 0.9046`) & `35B extract` `8/8 (100%)`!
  - Added Dual-Brain `/v1/status` & Prometheus `/metrics` counters (`loopy_decision_fast_requests_total`, `loopy_decision_deep_requests_total`, `loopy_decision_cascade_escalations_total`, `loopy_decision_fast_batches_total`).

## [0.3.0] - 2026-12-28

### Deep-Water Production Serving Engine, Blackwell Native `mxf4nvf4` FP4×FP4 TC, Single-24 GB Unlock, Zero-NCCL `TP=2/EP=2`, Native Audio Omni (`AuT-648M`) & Cross-Arch FP16 TC DFlash2

- **Hardware Low-Precision Tensor Core GEMMs + Single-24 GB NVFP4 Unlock + Official `repack_nvfp4` (`crates/loopy-cuda/kernels/qwen4_mmq_nvfp4.cuh`, `qwen4_mmq_fp8.cuh`, `crates/loopy-gguf/examples/repack_nvfp4.rs`)**:
  - Implemented Blackwell `sm_120a` native 3-stage `cp.async` block-scaled FP4×FP4 Tensor-Core grouped MoE (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`, zero host sync, CUDA-Graph-safe, auto-gated at `n_tok >= 64` via `LOOPY_QWEN4_NVFP4_TC_MIN_TOK` so compute-bound prefill wins while bandwidth-bound `C=32` avoids regression).
  - Implemented Ada/Hopper/Blackwell (`sm_89/90/120a`) blockwise-64 FP8×FP8 Tensor-Core BF16 dense GEMM (`qwen4_mmq_fp8.cuh`) and fused non-Blackwell NVFP4 dequant inside `qwen4_mmq.cuh`.
  - Shipped official `repack_nvfp4` example converting `UD-Q6_K_XL` (28.36 GiB) → `NVFP4` (`20.25 GiB`, 123/123 routed MoE tensors, `cos=0.9955`) in `28.5 s`.
  - **RTX 5090 32 GB (`sm_120a`, NVFP4)**: Pinned DFlash2 **`749.8 tok/s`** avg (**peak `845.2 tok/s`**); native `mxf4nvf4` TC boosts 2K Prefill **`9,861.8 → 10,943.0 tok/s` (`+11.0%`)**, 4K Prefill **`9,936.4 → 10,968.9 tok/s` (`+10.4%`)**, `C=16` **`1,025.1 → 1,108.4 tok/s` (`+8.1%`)**, `C=32` **`1,948.5 tok/s`** (zero regression); full NVFP4 + FP8 ViT (`0.85 GiB`) + DFlash2 + 32K FP8 KV fits in **`27.42 GiB`** with **`1.16 GiB` Host RSS** (`--engram-stream`).
  - **Single RTX 4090 24 GB (`sm_89`, NVFP4 `--no-mtp`)**: Unlocks full 35B-A3B on a single 24 GB consumer GPU — **`526.7 tok/s`** (peak **`589.8`**) pinned or **`445.5 tok/s`** (peak `537.6`) in **`23.23 GiB` VRAM / `0.98 GiB` Host RSS** (`5/5` QA PASS).
- **Zero-NCCL P2P Multi-GPU `TP=2 / EP=2` (`--tp 2`, `crates/loopy-engine/src/cuda/qwen4_tp.rs`)**:
  - Splits `UD-Q6_K_XL` (`28.36 GiB`) + DFlash2 + FP8 ViT + full 32K FP8 KV across `2× RTX 4090 24 GB` (GPU0 `22.22 GiB`, GPU1 `13.23 GiB` w/ `--no-mtp`): `C=1` DFlash2 **`426.2 tok/s`** (peak **`531.6`**), 720p Vision OCR **`484.9 tok/s`**, `C=4` **`386.1`**, `C=8` **`621.0`**, `C=16` **`765.4 tok/s`**.
- **Native CUDA Audio / Qwen4-Omni (`--audio-mmproj`, `qwen4_audio.cu`, `tools/pack_qwen4_audio_mmproj.py`)**:
  - Implemented 32-layer AuT-648M CUDA audio encoder + Zero-LoRA bridge (`0.74 GiB` FP8 / `1.32 GiB` BF16 VRAM) + OpenAI `input_audio` & audio `POST /v1/decide`.
  - **RTX 4090 48 GB (`UD-Q6_K_XL` + Vision + Audio + DFlash2 co-resident in `36.46 GiB`)**: EN ASR **`395.1 tok/s`**, ZH ASR `132.8 tok/s`, joint Image+Audio Omni **`381.0 tok/s`**, audio `/v1/decide` **`93,205 clips/hour`** (`25.89/s`, `36.9–52.2 ms`).
- **True Interleaved Chunked Prefill + Adaptive Batch MTP + Batch DFlash2 (`C=2..4`)**:
  - Added `--chunk-prefill <N>` (default `512`) interleaving `ActiveQwen4SlotState::Prefilling` chunks with active online decode: cuts worst **Max ITL `7.39×` (`780.8 → 105.7 ms`)** on RTX 4090 48G `UD-Q6_K_XL` under 2× 5,797-token prefill bursts.
  - Added `AdaptiveBatchMtpController` (`auto` default) with lossless 2-step calibration preserving `slot_ready`: automatically probes 24 drafts on A800 `Q4_K_M` prose → triggers **`176` bypasses**, recovering `0.843×/0.868×` negative ROI to **`0.989×/0.995×`**, while RTX 4090 48G `UD-Q6_K_XL` retains **`+23.4%`** (`C=2`: `276.8 → 341.6`) and **`+15.3%`** (`C=4`: `432.0 → 498.0`, `4/4` bit-exact).
  - Added `Batch DFlash2` (`C=2..4`, `+120 MiB` VRAM, works even with `--no-mtp`) reusing the 16 zero-replay GDN/PLE checkpoints (`n_ver = C*(k+1) <= 16`): RTX 5090 NVFP4 `C=2` **`486.9 → 609.3 tok/s` (`+25.1%`, `304.6/user`, `2/2` bit-exact)**, `C=4` **`705.8 tok/s` (`+1.9%`, `4/4` bit-exact, `82.2%` accept)**; A800 `Q4_K_M` `C=2` **`+10.6%`** (`80.56%` accept).
- **Zero-Overhead Joint FSM Structured Output + DFlash2 + Deterministic Jump-Forward (`json_grammar.rs`, `qwen4.rs`, `qwen4_dflash.rs`)**:
  - Keeps `C=1` `json_schema`/`json_object` on `CudaQwen4Engine + DFlash2` with CUDA-Graph-captured per-position masked verify (`forward_verify_masked_pq_with_replay`) and `JsonGrammarSession::forced_draft_tokens` proposing forced JSON structural literals at zero drafter cost.
  - **RTX 5090 (NVFP4)**: **`4/4` strict schema valid**, **`227.9 → 345.0 tok/s` (`+51.4%`, peak `417.6 tok/s`, `32` jump tokens)**; **RTX 4090 48G (`UD-Q6_K_XL`)**: **`4/4` strict schema valid**, **`162.1 → 230.4 tok/s` (`+42.1%`, peak `283.3 tok/s`, `34` jump tokens)**.
- **Single-Node 3-Tier Prefix Cache (`VRAM → Host DRAM → NVMe`) + Full Production Prometheus `/metrics`**:
  - Implemented `VRAM → Host DRAM (--kv-host-cache-gb) → NVMe (--kv-cache-dir)` atomic `.q4kv` snapshots with model/kv_bits fingerprint + FNV-1a checksum & cold restart indexing: RTX 4090 48G (`3,654` tok) achieves **`4.64×` Host DRAM TTFT speedup (`655.35 → 141.28 ms`)** and **`1.82×` NVMe cold-restart TTFT speedup (`631.94 → 347.31 ms`, `100%` exact match)**.
  - Added lock-free Prometheus TTFT & TPOT Histograms (`loopy_ttft_seconds_bucket`, `loopy_tpot_seconds_bucket`), 3-tier cache metrics, per-mode speculative acceptance rates, adaptive MTP bypasses, chunked prefill counts, and FSM jump-forward token counters.
- **Cross-Architecture FP16 Tensor-Core DFlash2 + FP8 ViT + `--engram-stream` (`a7cc66f`)**:
  - **H800 PCIe (`sm_90`, `UD-Q6_K_XL`)**: FP16 TC DFlash2 **`261.0 → 368.3 tok/s` (`+41.1%` vs scalar, peak `477.6`, `+15.0%` vs MTP, `4/4` bit-exact)**.
  - **A800-SXM4 (`sm_80`, `Q4_K_M`)**: DFlash2 **`193.9 → 316.8 tok/s` (`+63.4%`, peak `386.4`, `+28.4%` vs MTP)**.
  - Verified **`182/182` local host tests** and **`11/11` `qwen4_apex_tests`** (including `test_8`, `test_9`, `test_10`, `test_11`) across `sm_80`, `sm_89`, and `sm_120a`.

## [0.2.0] - 2026-12-27

### Native Multimodal Vision & Video (`--mmproj mmproj-BF16.gguf`) + 3D Interleaved M-RoPE + Multimodal `POST /v1/decide`

- **Custom-Rewritten 27-Layer BF16 Tensor-Core ViT (`qwen4_vision.cu`, `1.20 GiB` VRAM)**:
  - Implemented zero-Python native CUDA ViT-27 (`hidden=1152`, `16` heads, `head_dim=72` padded to `80`, `ff=4304` padded to `4352`, `2×2` spatial merger `mm.0` GELU-tanh → `mm.2` `4608→2048`) with PTX `mma.sync.aligned.m16n8k16` BF16 Tensor-Core GEMMs, online-softmax FlashAttention-2 (`q4v_attn_flash72_bf16_kernel`), support-scaled antialiased Catmull-Rom bicubic GPU resize (`scale > 1.0001`, matching PIL/torchvision `antialias=True`), `align_corners=True` bilinear `48×48` position embedding interpolation, exact `GGML_ROPE_TYPE_VISION` 2D RoPE, and native 2-frame Conv3d temporal tubelets (`v.patch_embd.weight` + `.1`).
  - Numerically verified against PyTorch FP32 golden on real `mmproj-BF16.gguf` (**`cos = 0.9996`**, multi-item batch vs single-item **`max_diff = 0.000000`** across `batch=14/16`) and cross-checked against official `ggml-org/llama.cpp b13723` (`llama-server`).
- **Exact 3D Interleaved M-RoPE (`sections = [11, 11, 10]`) Across Single-Stream, Continuous Batching & Speculative Decoding**:
  - Wired 3D M-RoPE (`pos_t`, `pos_h`, `pos_w`) + per-slot scalar `mrope_delta` across `q4a_qsa_kvwrite_paged_mrope`, `q4a_qsa_indexer_update_paged_mrope`, `q4a_qsa_indexer_score_paged_mrope`, `q4a_qsa_indexer_update_ragged_mrope`, `CudaQwen4Engine` (including DFlash2 & MTP), and `BatchQwen4Engine` (`C=16` concurrent multimodal batching with **16/16** zero cross-slot contamination), mapping `<|video_pad|>` to `ple_image_token_id` (`248056`) for PLE hashing.
- **Full OpenAI, Anthropic & Multimodal `0-Decode` `POST /v1/decide` Support**:
  - OpenAI `/v1/chat/completions`: `image_url`, multi-image turns, `video_url` / `video` (H.264/WebM MP4 via `ffmpeg` & animated GIF), and raw `video_frames`.
  - Anthropic `/v1/messages`: native `type: "image"` base64 blocks.
  - Multimodal `POST /v1/decide`: `images`, `videos`, and `video_frames` with shared radix prefix caching up to the first visual token (`3,557` cached policy tokens reused at `0` cost across images & videos) + `< 0.05 ms` System-2 `<think>` rollback cascade.
  - Added built-in `loopy pull qwen4-35b-mmproj` alias (`unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf`), `ENABLE_VISION=1` in `scripts/deploy_local_gpu.sh`, `ffmpeg` in `Dockerfile`, `LOOPY_MMPROJ` in `docker-compose.yml`, and multimodal checks in `benchmarks/verify_e2e.py` & `benchmarks/verify_decide.py`.
- **Real-Hardware Verified on RTX 4090 48 GB (`sm_89`) & RTX 5090 32 GB (`sm_120a`) Using the Same 5-Arch CUDA 12.8 Fat Binary**:
  - **RTX 4090 48 GB (`UD-Q6_K_XL + engram-Q8_0 + DFlash2 + mmproj-BF16`, `35.86 GiB` ready)**: `640×360` OCR `253.4 tok/s`, `1280×720` `308.4 tok/s`, `1920×1080` FullHD (`2,082` tok) `225.4 tok/s`, Multi-Image **`391.4 tok/s`**, 6s 3-Scene MP4 **`359.1 tok/s`**, GIF `337.0 tok/s`, `C=16` Multimodal Batch **`16/16` (`384.4 agg tok/s`)**, Image `/v1/decide` **`8/8` (`58.4 ms` avg, `18.26/s` = `65.7K/h`)**, MP4 Video `/v1/decide` **`6/6` (`11.32/s` = `40.8K/h`)**, Multimodal Cascade PASS (`s1 = 77.4 ms`), Pure-Text DFlash2 `396.1 tok/s` (zero regression).
  - **RTX 5090 32 GB (`Q4_K_M + DFlash2 + mmproj-BF16`, `29.13 GiB` ready)**: `640×360` OCR `393.4 tok/s`, `1280×720` **`595.8 tok/s`**, `1920×1080` FullHD `344.9 tok/s`, Multi-Image **`602.2 tok/s`**, 6s 3-Scene MP4 **`598.5 tok/s`**, GIF **`632.9 tok/s`**, `C=16` Multimodal Batch **`16/16` (`604.3 agg tok/s`)**, Image `/v1/decide` **`40.4 ms` avg, `28.59/s` = `102.9K/h`** (`7/8` System-1 on `Q4_K_M`), MP4 Video `/v1/decide` **`6/6` (`15.38/s` = `55.4K/h`)**, Multimodal Cascade PASS (`s1 = 67.5 ms`), Pure-Text DFlash2 `614.9 tok/s`.
  - Unit tests: **`7/7` `qwen4_apex_tests`** on `sm_89` (including new `test_7_qwen4_mrope_vision_and_multimodal_decide_parity`) + **`108/108`** local host unit tests (`52` CLI + `2` `qwen4_mm` + `54` GGUF).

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
