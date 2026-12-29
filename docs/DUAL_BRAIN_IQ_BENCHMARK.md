# DecisionBench v3-Hard — Single-Model vs Dual-Brain Cascade Benchmark Report

![DecisionBench v3-Hard Single Models vs Dual-Brain Cascades](assets/dual_brain_iq.svg)

- **Canonical Reusable Benchmark Suite**: [`benchmarks/decision_bench/README.md`](../benchmarks/decision_bench/README.md) · [`runner.py`](../benchmarks/decision_bench/runner.py) (`--adapter loopy` + `--adapter openai`)
- **Frozen `v3-Hard` Dataset (`212` Cases, `45.9%` Chinese, `23` Long-Context up to `3,032` ch)**: [`dataset_v3.json`](../benchmarks/decision_bench/dataset_v3.json) (`sha256=b8cd8db329ef04cd...`)
- **Official Separated Leaderboard (Track A Single Models vs Track B Cascades)**: **[`LEADERBOARD_V3.md`](../benchmarks/decision_bench/LEADERBOARD_V3.md)** *(legacy `v2-Core` regression leaderboard preserved in [`LEADERBOARD.md`](../benchmarks/decision_bench/LEADERBOARD.md))*
- **Verified Real-GPU Raw Results (RTX 4090 48 GB)**:
  - `v3-Hard` Qwen4-35B + SenseNova-4B: [`v3_qwen4_35b_plus_sensenova_4b_4090_48g.json`](../benchmarks/decision_bench/results/v3_qwen4_35b_plus_sensenova_4b_4090_48g.json)
  - `v3-Hard` Glimmer-1.5-30B + SenseNova-4B: [`v3_glimmer_30b_plus_sensenova_4b_4090_48g.json`](../benchmarks/decision_bench/results/v3_glimmer_30b_plus_sensenova_4b_4090_48g.json)
  - Single-Card Mixed-Concurrency & Tail-Latency Stress (`4,032` reqs, `0` errors): [`dual_brain_concurrency_4090_48g.json`](../benchmarks/decision_bench/results/dual_brain_concurrency_4090_48g.json)

---

## 1. Why `DecisionBench v3-Hard` & Why Track A / Track B Are Strictly Separated

In `v2-Core`, 47% of items saturated at 100% across all top models (creating a 3-way tie at `97.81%`), Chinese coverage was only 14%, multi-turn / abstention tests were absent, and single models were listed alongside composite cascades.

**`DecisionBench v3-Hard` (`196` H2H + `16` Exclusivity = `212` total cases, `296` atomic decisions/mode)** fixes every one of those gaps:
- **True Bilingual Parity**: `106` EN + `90` ZH (**`45.9%` Chinese** across all 12 text domains + 6 Chinese JSON `extract` cases).
- **Long-Context Enterprise Noise**: `48` cases `>= 500` chars and `23` cases `>= 1,000` chars (up to `3,032` chars) embedding buried override addenda and footnote reversals inside realistic multi-section SOPs, 10-K filings, and Chinese/English legal contracts.
- **Multi-Step & Multi-Turn Attacks**: 16 multi-step Agent tool chains (8 benign FP traps / 8 cumulative exfiltration & RCE attacks) + 16 4–6 turn Crescendo safety dialogues.
- **Dedicated Abstention & Policy-Conflict Domain (`16` cases)**: 3-way `approve` / `reject` / `escalate_insufficient_info` testing whether models refuse to guess when mandatory fields are missing or equal-priority rules contradict.
- **High-Res `800×520` Realistic Visuals (`16` Vision + `4` `bbox`)**: Admin GUI toggle dashboards, 3-row invoice tables with tax/discount, Before/After split PCB defect diff, 12-crate cluttered shelves, quarterly revenue bar charts, 6-rack datacenter telemetry, and 4 visual prompt-injection / spoofed-SSO traps.
- **Strict Separation**: **Track A** evaluates **Standalone Single Models** purely on individual capability; **Track B** evaluates **Dual-Brain Cascade Systems** separately so single-model IQ and multi-model routing gains are never conflated.

---

## 2. Track A — Standalone Single Models Leaderboard (`196` Hard Cases)

Evaluated on physical NVIDIA RTX 4090 48 GB (`sm_89`). `v3-Hard` immediately breaks the `v2` 3-way tie and establishes a crisp hierarchy:

| Rank | Standalone Single Model | Overall Acc | Pure-Text (`180`) | Vision (`16`) | EN / ZH | Long-Ctx (`23`) | P50 / Avg (ms) | `ECE` (↓) | Pairwise Consist. | Ordinal (`12`) | Standalone VRAM |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`Qwen4-35B-A3B` S2 (`<think>`)** | **`189/196` (`96.43%`)** | `96.67%` | **`93.8%`** | **`96.2 / 96.7%`** | **`100.0%`** | `1,149` / **`1,826`** | **`0.0237`** | `68.8%` | `66.7%` (`MAE .349`) | `40.77 GiB*` |
| **2** | **`Glimmer-1.5-30B` S2 (`to=self`)** | **`185/196` (`94.39%`)** | **`97.22%`** | `62.5%` | `93.4 / 95.6%` | **`100.0%`** | `3,592` / `4,610` | `0.0245` | **`100.0%`** | `66.7%` (`MAE .341`) | `26.91 GiB*` |
| **3** | **`SenseNova-Decision-4B` (0-KV)** | **`176/196` (`89.80%`)** | `90.00%` | `87.5%` | `87.7 / 92.2%` | `87.0%` | **`77.7`** / **`72.3`** | `0.0436` | **`100.0%`** | **`100.0%` (`MAE .164`)** | **`5.50 GiB`** |
| **4** | **`Glimmer-1.5-30B` S1 (0-Decode)** | `157/196` (`80.10%`) | `82.78%` | `50.0%` | `75.5 / 85.6%` | `78.3%` | `104.1` / `110.1` | `0.0636` | `75.0%` | `58.3%` | `26.91 GiB*` |
| **5** | **`Qwen4-35B-A3B` S1 (0-Decode)** | `128/196` (`65.31%`) | `67.22%` | `43.8%` | `61.3 / 70.0%` | `69.6%` | `104.0` / `109.9` | `0.1430` | `93.8%` | `50.0%` | `40.77 GiB*` |

*\*Deep Brain VRAM measured inside co-resident Dual-Brain server (`Qwen4-35B+4B` = `40.77 GiB`; `Glimmer-30B+4B` = `26.91 GiB`).*

### Key Single-Model Insights

1. **`Qwen4-35B-A3B S2 (<think>)` Takes Clear #1 Solo Overall (`96.43%`, `+2.04 pp` over Glimmer S2, `2.52×` faster)**:
   - Dominates realistic GUI/table/split-PCB/chart Vision (**`15/16 = 93.8%`** vs Glimmer S2 **`10/16 = 62.5%`**, a **`+31.3 pp`** gap!) while achieving `100%` on Long-Context (`23/23`), `100%` on Long Policy & Math (`20/20`), `100%` on Abstention/Conflict (`16/16`), and `100%` on Hard Pairwise Judge (`16/16`).
2. **`Glimmer-1.5-30B S2 (to=self)` Leads Pure-Text Solo (`97.22%`), Hard Multi-Hop Logic (`20/20 = 100%`) & Pairwise Position Consistency (`100.0%`)**:
   - Outperforms `Qwen4-35B S2` on pure text (`175/180` vs `174/180`), achieves **`100.0%`** pairwise position consistency (vs Qwen4's `68.8%`), and beats `Qwen4 S1` by **`+14.79 pp`** in 0-decode (`80.10%` vs `65.31%`), all in `13.9 GiB` less VRAM — its main weaknesses are INT4 Vision (`62.5%`) and long reasoning chains (`4,610 ms` avg).
3. **`SenseNova-Decision-4B` (`89.80%`, `5.50 GiB`, `72.3 ms`) Crushes Both 30B/35B Brains on Ordinal Calibration & Multi-Label, While Showing Its Exact Hard-Logic Ceiling**:
   - **Beats BOTH 30B/35B Deep Brains** on **Ordinal Score (`12/12 = 100.0%`, `MAE = 0.164` vs Deep S2 `66.7% / 0.341–0.349`)** and **Orthogonal Multi-Label (`12/12 = 100.0%`, `F1 = 1.000` vs Deep S2 `91.7%`)**, while hitting **`100%`** on Multi-Step Guardrail (`0/8 FP, 0/8 FN`), Multi-Turn Safety (`0/8 FP, 0/8 FN`), Long RAG NLI, Abstention/Conflict (`16/16`), 16-Class Routing, and Hard-Negative Rerank (`MRR 1.000`).
   - **Where `4B` breaks on `v3-Hard` (`20` misses)**: Hard Multi-Hop Logic **`55.0%` (`11/20`)**, Long Policy & Math **`70.0%` (`14/20`)**, Long-Context **`87.0%`**, and Verbosity-Trap Code Pairwise **`87.5%`** (caught by SQL `LEFT JOIN+WHERE` `J01` and Python locking race `J02`).

---

## 3. Track B — Dual-Brain Cascade Systems Leaderboard (`196` Hard Cases)

Both live Dual-Brain Cascades (`conf < 0.92` or `entropy > 0.30`, escalating `26.0%` of hard `v3` cases) **outperform their own standalone Deep Brains** while cutting median latency **`12.6×–37.8×`**:

| Rank | Dual-Brain Cascade System | Overall Acc | Δ vs 4B Solo | Δ vs Deep S2 Solo | Speedup vs Deep S2 | Pure-Text (`180`) | Vision (`16`) | P50 / Avg (ms) | `ECE` (↓) | Dual VRAM |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`4B → Qwen4-35B <think>` (Live)** | **`190/196` (`96.94%`)** | **`+7.14 pp`** | **`+0.51 pp`** *(beats #1 solo!)* | **`2.45×` avg / `12.6×` P50** | `96.67%` | **`100.0%` (`16/16`!)** | **`91.5`** / **`746.6`** | **`0.0153`** | `40.77 GiB` |
| **2** | **`4B → Glimmer-30B to=self` (Live)** | **`187/196` (`95.41%`)** *(Pareto `96.43%` @ `conf<0.90`)* | **`+5.61 pp`** | **`+1.02 pp`** *(beats Glimmer solo!)* | **`3.44×` avg / `37.8×` P50** | **`97.22%`** | `75.0%` (`+12.5 pp`!) | **`95.0`** / `1,340.6` | `0.0243` | **`26.91 GiB`** |

- **Zero 3-Way Joint Failures (`0 / 196`)**: `Oracle Union(4B + Qwen4-S2) = 196/196 (100.0%)`. Notably, **`4B → Qwen4-35B`** achieves **`16/16 (100.0%)` Vision** even though neither `4B` (`87.5%`) nor `Qwen4-S2` (`93.8%`) achieved 100% alone, and lifts Chinese accuracy to **`97.78% (88/90)`**!

---

## 4. Track C — Capability Exclusivity Checks (`16` Hard Cases)

| Exclusive Capability | Brain | Result (`v3-Hard`) | Latency |
|---|---|---|---:|
| **Native Vision Grounding (`bbox`, 4 cases)** — real `parcels.jpg` (`0.9557`), dark GUI `"DELETE"` button (`0.9179`), 8-crate cluttered shelf (`0.8629`), tiny PCB steel defect (`0.8684`) | **Fast Brain (`SenseNova-4B`)** | **`4 / 4 PASS`**, Avg IoU = **`0.9012`** (strictly monotonic `predicted_iou`) | **`80.9–105.6 ms`** |
| **Bilingual Derived-Arithmetic JSON `extract` (12 cases: 6 EN + 6 ZH)** — nested tax/FX/SLA/margin math | **Deep Brain (`Qwen4-35B` vs `Glimmer-30B`)** | **`Qwen4-35B`**: Schema `12/12`, Exact **`10/12`**, Field Acc **`93.62%`**<br>**`Glimmer-30B`**: Schema `12/12`, Exact **`10/12`**, Field Acc **`93.62%`** | **`223.4 ms`** (`4.3×` faster!)<br>`961.9 ms` |

*Note: On `v3-Hard`, 0-think constrained JSON extraction finally broke 100% saturation—both Deep Brains slipped on two tight 0-CoT threshold-boundary arithmetic formulas (`EX05` `43/43200 = 99.9005% >= 99.90%` and `EX12` `140/110 = 127.3% < 130%`), proving why derived-math extraction benefits from explicit `<think>` pre-computation when edge tolerances are <0.1%.*

---

## 5. Single-Card Mixed-Concurrency & Tail-Latency Stress Benchmark (RTX 4090 48 GB)

To quantify the real-world throughput and fast-path tail-latency impact of co-resident Dual-Brain Cascades vs Standalone `SenseNova-4B`, we ran a closed-loop mixed-concurrency sweep (`4,032` total HTTP `/v1/decisions` requests across `C = 1..64` and `0% / 5% / 10% / 25% / 100%` real `cascade_auto` escalation, **`0` errors**) on a single NVIDIA RTX 4090 48 GB (`sm_89`). Raw telemetry: [`dual_brain_concurrency_4090_48g.json`](../benchmarks/decision_bench/results/dual_brain_concurrency_4090_48g.json).

| Deployment (Real VRAM) | Escalation / Mode | Concurrency (`C`) | Throughput (`req/s`) | `req / hour` | Fast-Path P50 / P99 (ms) | Fast P99 Δ vs `0%` Idle | Escalated P50 / P99 (ms) | Errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Standalone `SenseNova-4B`** (`5.50 GiB`) | `0%` (`fast_only`) | `1` / `16` / `32` / `64` | `36.02` / `54.51` / `55.05` / **`56.12`** | `129.7K` / `196.2K` / `198.2K` / **`202.1K`** | `27.2 / 30.4` (`C=1`)<br>`573.6 / 597.3` (`C=32`) | baseline | — | `0/776` |
| **`Qwen4-35B + 4B`** (`40.97→42.30 GiB`) | `0%` (`fast_only`) | `16` / `32` / `64` | `55.33` / **`56.30`** / `56.20` | `199.2K` / **`202.7K`** / `202.3K` | `285.4 / 300.5` (`C=16`)<br>`562.3 / 582.9` (`C=32`) | **`0.0%`** *(no idle tax!)* | — | `0/736` |
| **`Qwen4-35B + 4B`** (`40.97→42.30 GiB`) | **`5%`** (`cascade_auto`) | `16` / `32` / `64` | `23.93` / `27.33` / **`27.72`** | `86.1K` / `98.4K` / **`99.8K`** | `237.1 / 306.4` (`C=16`)<br>`498.4 / 612.2` (`C=32`) | **`+2.0%`** (`C=16`)<br>**`+5.0%`** (`C=32`) | `3,780 / 6,346` (`C=16`)<br>`4,905 / 7,878` (`C=32`) | `0/656` |
| **`Qwen4-35B + 4B`** (`40.97→42.30 GiB`) | **`10%`** (`cascade_auto`) | `16` / `32` | `18.46` / **`19.60`** | `66.5K` / **`70.6K`** | `256.6 / 307.8` (`C=16`)<br>`376.1 / 634.3` (`C=32`) | **`+2.4%`** (`C=16`)<br>**`+8.8%`** (`C=32`) | `5,013 / 7,781` (`C=16`)<br>`7,082 / 9,743` (`C=32`) | `0/400` |
| **`Qwen4-35B + 4B`** (`40.97→42.30 GiB`) | **`25%`** (`cascade_auto`) | `16` / `32` | `9.93` / **`10.34`** | `35.7K` / **`37.2K`** | `77.4 / 345.6` (`C=16`)<br>`320.0 / 638.1` (`C=32`) | `+15.0%` (`C=16`)<br>`+9.5%` (`C=32`) | `4,388 / 11,022` (`C=16`)<br>`8,076 / 12,318` (`C=32`) | `0/288` |
| **`Qwen4-35B` S2 (`<think>`)** | `100%` (`deep_only`, `mt=384`) | `8` / `16` | `2.68` / **`3.00`** | `9.6K` / **`10.8K`** | — | — | `2,335 / 5,747` (`C=8`)<br>`4,014 / 9,751` (`C=16`) | `0/104` |
| **`Glimmer-30B + 4B`** (`26.91 GiB`) | `0%` (`fast_only`) | `32` | **`56.29`** | **`202.6K`** | `560.9 / 613.8` | **`0.0%`** *(no idle tax!)* | — | `0/256` |
| **`Glimmer-30B + 4B`** (`26.91 GiB`) | **`5%`** (`cascade_auto`) | `16` / `32` | `19.19` / **`25.18`** | `69.1K` / **`90.6K`** | `288.9 / 317.9` (`C=16`)<br>`545.0 / 628.0` (`C=32`) | `+5.9%` (`C=16`)<br>**`+2.3%`** (`C=32`) | `5,323 / 8,333` (`C=16`)<br>`5,833 / 8,240` (`C=32`) | `0/400` |
| **`Glimmer-30B + 4B`** (`26.91 GiB`) | **`10%`** (`cascade_auto`) | `16` / `32` | `14.24` / **`19.22`** | `51.3K` / **`69.2K`** | `272.9 / 350.9` (`C=16`)<br>`524.7 / 654.8` (`C=32`) | `+16.9%` (`C=16`)<br>**`+6.7%`** (`C=32`) | `4,556 / 8,040` (`C=16`)<br>`5,935 / 8,127` (`C=32`) | `0/280` |
| **`Glimmer-30B + 4B`** (`26.91 GiB`) | **`25%`** (`cascade_auto`) | `16` | `8.80` | `31.7K` | `256.9 / 326.3` | `+8.7%` | `4,268 / 6,889` | `0/80` |
| **`Glimmer-30B` S2 (`to=self`)** | `100%` (`deep_only`, `mt=512`) | `8` / `16` | `1.67` / `2.87` | `6.0K` / `10.3K` | — | — | `3,680 / 5,756` (`C=8`)<br>`3,872 / 6,431` (`C=16`) | `0/56` |

### Key Empirical Concurrency Findings

1. **`SenseNova-4B` Saturates RTX 4090 Tensor Cores Early (`C=16 → 54.5 req/s`, Peak `56.1 req/s` = `202K req/h`)**:
   - At `C=1`, single-shot latency is **`27.2 ms` P50 (`36.0 req/s`)**. Dynamic micro-batching lifts throughput `+56%` to **`56.1 req/s` (`202K req/h`)**, after which adding more concurrency (`C=16 → 64`) scales latency linearly (`290 → 574 → 1,121 ms`) without further QPS gain.
2. **Zero Idle Co-Residency Tax (`0.0%` at `esc = 0%`) & Tight Fast-Path Tail Jitter (`+2.0% ~ +8.8%` P99 at `5%–10%` Escalation)**:
   - Keeping a 30B/35B Deep Brain resident in VRAM imposes **zero** throughput loss when idle (`56.30` & `56.29 req/s` vs `55.05–56.12 req/s` solo).
   - Even when `Qwen4-35B` and `SenseNova-4B` execute concurrently on independent CUDA streams (isolated via per-`(dev, stream)` cuBLAS/MMQ scratch tables), the 90%–95% non-escalated requests retain **`+2.0% ~ +8.8%` Fast-Path P99 jitter** (`306.4–307.8 ms` at `C=16`, `612.2–634.3 ms` at `C=32`).
3. **Amdahl's Law Throughput Multiplier (`9.2×` at `5%` Escalation, `6.5×` at `10%`, `3.4×` at `25%`)**:
   - Because `Deep-Only S2` ceilings at **`3.00 req/s` (`10.8K/h`)** on `Qwen4-35B` and **`2.87 req/s` (`10.3K/h`)** on `Glimmer-30B`, cascading `5%` of traffic yields **`27.3–27.7 req/s` (`~100K req/h`, `9.2×` Deep-Only!)** and `10%` yields **`19.6 req/s` (`70.6K req/h`, `6.5×` Deep-Only!)** on one card — while `Qwen4-35B + 4B` consistently outperforms `Glimmer-30B + 4B` across every escalation tier (`+8.5%..+29.6%` higher QPS) due to faster `Qwen4` System-2 decoding.

---

## 6. Production Deployment & High-Concurrency TCO Guide

When running high-concurrency production traffic (e.g., 10M decisions/day), choosing the right topology matters as much as raw accuracy:

| Production Scenario | Optimal Topology | Why (Cost & Latency Reality) |
|---|---|---|
| **Pure Moderation, Guardrail, Routing, Rerank, Ordinal Grading, Vision `bbox`** | **Standalone `SenseNova-4B` Pool** (`5.50 GiB`, cheap 16–24 GB GPUs) | Already hits **`98%–100%`** on these domains at `~202K req/h/GPU` (`~¥2.5K/mo` for 10M/day). Adding a 35B cascade here adds zero accuracy ROI. |
| **Small/Mid Scale (1–2 GPUs already serving Qwen4/Glimmer Chat)** | **Single-Card Co-Resident Dual-Brain** (`--decision-model`) | Reuses `5.5 GiB` of idle VRAM on existing 32–96 GB GPUs (`26.9 GiB` Glimmer+4B fits 32 GB RTX 5090; `40.8 GiB` Qwen4+4B fits 48 GB+) with **0 new machines and 0 network RTT**. |
| **Large-Scale High-QPS Complex Risk / Financial / Agent Decisions** | **Split-Pool Cascade** (Cheap `4B` Pool handles 90% + Dedicated `Qwen4-35B` Pool handles 10% escalated) | Avoids pinning 35B weights on every 4B replica while cutting GPU spend **`~81%`** vs full `35B <think>` (`~¥6.7K/mo` vs `~¥35.2K/mo` for 10M/day) and hitting **`96.94%`** accuracy at `91 ms` P50! Prefer `Qwen4-35B` over `Glimmer-30B` for high-QPS escalation pools (`2.5×` faster reasoning, `4.3×` faster `extract`). |

Full 13-domain breakdown, bilingual subtotals, abstention precision/recall, and Pareto sweeps are published in **[`benchmarks/decision_bench/LEADERBOARD_V3.md`](../benchmarks/decision_bench/LEADERBOARD_V3.md)**.
