# DecisionBench v3-Hard — Single-Model vs Dual-Brain Cascade Benchmark Report

![DecisionBench v3-Hard Single Models vs Dual-Brain Cascades](assets/dual_brain_iq.svg)

- **Canonical Reusable Benchmark Suite**: [`benchmarks/decision_bench/README.md`](../benchmarks/decision_bench/README.md) · [`runner.py`](../benchmarks/decision_bench/runner.py) (`--adapter loopy` + `--adapter openai`)
- **Frozen `v3-Hard` Dataset (`212` Cases, `45.9%` Chinese, `23` Long-Context up to `3,032` ch)**: [`dataset_v3.json`](../benchmarks/decision_bench/dataset_v3.json) (`sha256=b8cd8db329ef04cd...`)
- **Official Separated Leaderboard (Track A Single Models vs Track B Cascades)**: **[`LEADERBOARD_V3.md`](../benchmarks/decision_bench/LEADERBOARD_V3.md)** *(legacy `v2-Core` regression leaderboard preserved in [`LEADERBOARD.md`](../benchmarks/decision_bench/LEADERBOARD.md))*
- **Verified Real-GPU Raw Results (RTX 4090 48 GB)**:
  - `v3-Hard` Qwen4-35B + SenseNova-4B: [`v3_qwen4_35b_plus_sensenova_4b_4090_48g.json`](../benchmarks/decision_bench/results/v3_qwen4_35b_plus_sensenova_4b_4090_48g.json)
  - `v3-Hard` Glimmer-1.5-30B + SenseNova-4B: [`v3_glimmer_30b_plus_sensenova_4b_4090_48g.json`](../benchmarks/decision_bench/results/v3_glimmer_30b_plus_sensenova_4b_4090_48g.json)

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

## 5. Production Deployment & High-Concurrency TCO Guide

When running high-concurrency production traffic (e.g., 10M decisions/day), choosing the right topology matters as much as raw accuracy:

| Production Scenario | Optimal Topology | Why (Cost & Latency Reality) |
|---|---|---|
| **Pure Moderation, Guardrail, Routing, Rerank, Ordinal Grading, Vision `bbox`** | **Standalone `SenseNova-4B` Pool** (`5.50 GiB`, cheap 16–24 GB GPUs) | Already hits **`98%–100%`** on these domains at `~202K req/h/GPU` (`~¥2.5K/mo` for 10M/day). Adding a 35B cascade here adds zero accuracy ROI. |
| **Small/Mid Scale (1–2 GPUs already serving Qwen4/Glimmer Chat)** | **Single-Card Co-Resident Dual-Brain** (`--decision-model`) | Reuses `5.5 GiB` of idle VRAM on existing 32–96 GB GPUs (`26.9 GiB` Glimmer+4B fits 32 GB RTX 5090; `40.8 GiB` Qwen4+4B fits 48 GB+) with **0 new machines and 0 network RTT**. |
| **Large-Scale High-QPS Complex Risk / Financial / Agent Decisions** | **Split-Pool Cascade** (Cheap `4B` Pool handles 90% + Dedicated `Qwen4-35B` Pool handles 10% escalated) | Avoids pinning 35B weights on every 4B replica while cutting GPU spend **`~81%`** vs full `35B <think>` (`~¥6.7K/mo` vs `~¥35.2K/mo` for 10M/day) and hitting **`96.94%`** accuracy at `91 ms` P50! Prefer `Qwen4-35B` over `Glimmer-30B` for high-QPS escalation pools (`2.5×` faster reasoning, `4.3×` faster `extract`). |

Full 13-domain breakdown, bilingual subtotals, abstention precision/recall, and Pareto sweeps are published in **[`benchmarks/decision_bench/LEADERBOARD_V3.md`](../benchmarks/decision_bench/LEADERBOARD_V3.md)**.
