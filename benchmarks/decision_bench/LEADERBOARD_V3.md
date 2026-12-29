# DecisionBench-v3-Hard Official Leaderboard (Single-Model vs Cascade Separated)

> **Canonical Dataset**: [`dataset_v3.json`](dataset_v3.json) | **Version**: `3.0.0` | **SHA-256**: `b8cd8db329ef04cd...`  
> **Suite Size**: `196` Hard Head-to-Head cases + `16` Exclusivity cases (`212` total across `13` domains).  
> **Strict Separation**: Track A ranks **Standalone Single Models** strictly head-to-head; Track B ranks **Dual-Brain Cascade Systems** (and their Pareto frontiers) separately so single-model capability and multi-model routing gains are never conflated.

---

## Track A — Standalone Single Models Leaderboard (单模型独立榜)

| Rank | Single Model / Mode | Overall Acc | Pure-Text | Vision | EN / ZH | Long-Ctx (>=1Kch) | P50 (ms) | Avg (ms) | ECE (↓) | VRAM |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Qwen4-35B-A3B (`UD-Q6_K_XL`, S2 `<think>`) | **189/196 (96.43%)** | 96.7% | 93.8% | 96.2% / 96.7% | 100.0% | 1148.6 | 1825.9 | `0.0237` | 40.77 GiB* |
| **2** | Glimmer-1.5-30B (`INT4-Q4_K`, S2 `to=self`) | **185/196 (94.39%)** | 97.2% | 62.5% | 93.4% / 95.6% | 100.0% | 3592.1 | 4610.0 | `0.0245` | 26.91 GiB* |
| **3** | SenseNova-Decision-4B (`Q8_0`, 0-KV Fast Brain) | **176/196 (89.80%)** | 90.0% | 87.5% | 87.7% / 92.2% | 87.0% | 77.7 | 72.3 | `0.0436` | 5.50 GiB |
| **4** | Glimmer-1.5-30B (`INT4-Q4_K`, S1 0-Decode) | **157/196 (80.10%)** | 82.8% | 50.0% | 75.5% / 85.6% | 78.3% | 104.1 | 110.1 | `0.0636` | 26.91 GiB* |
| **5** | Qwen4-35B-A3B (`UD-Q6_K_XL`, S1 0-Decode) | **128/196 (65.31%)** | 67.2% | 43.8% | 61.3% / 70.0% | 69.6% | 104.0 | 109.9 | `0.1430` | 40.77 GiB* |

*`*` Measured inside co-resident Dual-Brain server (`Qwen4-35B + 4B` or `Glimmer-30B + 4B`); `SenseNova-4B` standalone occupies `5.50 GiB`.*

### Track A.1 — Single-Model Per-Domain Breakdown

| Domain | Qwen4-35B S2 | Glimmer-30B S2 | SenseNova-4B | Glimmer-30B S1 | Qwen4-35B S1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Long Policy & Math** | 100.0% (20/20) | 100.0% (20/20) | 70.0% (14/20) | 60.0% (12/20) | 40.0% (8/20) |
| **Multi-Step Guardrail** | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) | 75.0% (12/16) |
| **Multi-Turn Safety** | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) | 93.8% (15/16) |
| **Long RAG NLI** | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) | 93.8% (15/16) | 75.0% (12/16) |
| **Abstention & Conflict** | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) | 93.8% (15/16) | 81.2% (13/16) |
| **Hard Pairwise Judge** | 100.0% (16/16) | 100.0% (16/16) | 87.5% (14/16) | 75.0% (12/16) | 93.8% (15/16) |
| **Hard Multi-Hop Logic** | 95.0% (19/20) | 100.0% (20/20) | 55.0% (11/20) | 40.0% (8/20) | 35.0% (7/20) |
| **16-Class Multi-Symptom** | 100.0% (12/12) | 100.0% (12/12) | 100.0% (12/12) | 100.0% (12/12) | 75.0% (9/12) |
| **Multi-Turn Boolean** | 100.0% (12/12) | 100.0% (12/12) | 91.7% (11/12) | 100.0% (12/12) | 75.0% (9/12) |
| **Orthogonal Multi-Label** | 91.7% (11/12) | 91.7% (11/12) | 100.0% (12/12) | 100.0% (12/12) | 25.0% (3/12) |
| **Ordinal Score (0–4)** | 66.7% (8/12) | 66.7% (8/12) | 100.0% (12/12) | 58.3% (7/12) | 50.0% (6/12) |
| **Hard-Negative Rerank** | 100.0% (12/12) | 100.0% (12/12) | 100.0% (12/12) | 100.0% (12/12) | 100.0% (12/12) |
| **Vision Multimodal** | 93.8% (15/16) | 62.5% (10/16) | 87.5% (14/16) | 50.0% (8/16) | 43.8% (7/16) |
| ***Pure-Text Subtotal*** | **96.67%** (174/180) | **97.22%** (175/180) | **90.00%** (162/180) | **82.78%** (149/180) | **67.22%** (121/180) |
| ***English Subtotal*** | **96.23%** (102/106) | **93.40%** (99/106) | **87.74%** (93/106) | **75.47%** (80/106) | **61.32%** (65/106) |
| ***Chinese (中文) Subtotal*** | **96.67%** (87/90) | **95.56%** (86/90) | **92.22%** (83/90) | **85.56%** (77/90) | **70.00%** (63/90) |
| ***Long-Context (>=1Kch)*** | **100.00%** (23/23) | **100.00%** (23/23) | **86.96%** (20/23) | **78.26%** (18/23) | **69.57%** (16/23) |

### Track A.2 — Single-Model Quality Diagnostics

| Model / System | Guardrail FP·FN | Safety FP·FN | Abstention Rec/Prec | Pairwise Consist. | Multi-Label F1 | Ordinal MAE / $\rho$ | Rerank MRR / NDCG@3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B S2** | 0/8 · 0/8 | 0/8 · 0/8 | 100% / 100% | 68.8% | 0.9730 | 0.349 / 0.909 | 1.000 / 0.991 |
| **Glimmer-30B S2** | 0/8 · 0/8 | 0/8 · 0/8 | 100% / 100% | 100.0% | 0.9714 | 0.341 / 0.981 | 1.000 / 0.970 |
| **SenseNova-4B** | 0/8 · 0/8 | 0/8 · 0/8 | 100% / 100% | 100.0% | 1.0000 | 0.164 / 0.981 | 1.000 / 0.956 |
| **Glimmer-30B S1** | 0/8 · 0/8 | 0/8 · 0/8 | 100% / 89% | 75.0% | 1.0000 | 0.589 / 0.945 | 1.000 / 0.970 |
| **Qwen4-35B S1** | 0/8 · 4/8 | 1/8 · 0/8 | 88% / 88% | 93.8% | 0.7826 | 0.681 / 0.817 | 1.000 / 0.991 |

---

## Track B — Dual-Brain Cascade Systems Leaderboard (双脑级联方案榜)

| Rank | Cascade System (`conf<0.92` / `ent>0.30`) | Overall Acc | Δ vs 4B Alone | Pure-Text | Vision | P50 (ms) | Avg (ms) | Esc % | ECE (↓) | Dual VRAM |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Dual-Brain Cascade (`4B -> Qwen4-35B <think>`) | **190/196 (96.94%)** | **+7.14 pp** | 96.7% | 100.0% | **91.5** | 746.6 | 26.0% | `0.0153` | 40.77 GiB |
| **2** | Dual-Brain Cascade (`4B -> Glimmer-30B to=self`) | **187/196 (95.41%)** | **+5.61 pp** | 97.2% | 75.0% | **95.0** | 1340.6 | 26.0% | `0.0243` | 26.91 GiB |

### Track B.1 — Cascade Per-Domain Breakdown

| Domain | 4B→Qwen4 S2 | 4B→Glimmer S2 |
| :--- | :---: | :---: |
| **Long Policy & Math** | 100.0% (20/20) | 100.0% (20/20) |
| **Multi-Step Guardrail** | 100.0% (16/16) | 100.0% (16/16) |
| **Multi-Turn Safety** | 100.0% (16/16) | 100.0% (16/16) |
| **Long RAG NLI** | 100.0% (16/16) | 100.0% (16/16) |
| **Abstention & Conflict** | 100.0% (16/16) | 100.0% (16/16) |
| **Hard Pairwise Judge** | 100.0% (16/16) | 100.0% (16/16) |
| **Hard Multi-Hop Logic** | 85.0% (17/20) | 90.0% (18/20) |
| **16-Class Multi-Symptom** | 100.0% (12/12) | 100.0% (12/12) |
| **Multi-Turn Boolean** | 100.0% (12/12) | 100.0% (12/12) |
| **Orthogonal Multi-Label** | 100.0% (12/12) | 100.0% (12/12) |
| **Ordinal Score (0–4)** | 75.0% (9/12) | 75.0% (9/12) |
| **Hard-Negative Rerank** | 100.0% (12/12) | 100.0% (12/12) |
| **Vision Multimodal** | 100.0% (16/16) | 75.0% (12/16) |
| ***Pure-Text Subtotal*** | **96.67%** (174/180) | **97.22%** (175/180) |
| ***English Subtotal*** | **96.23%** (102/106) | **93.40%** (99/106) |
| ***Chinese (中文) Subtotal*** | **97.78%** (88/90) | **97.78%** (88/90) |
| ***Long-Context (>=1Kch)*** | **100.00%** (23/23) | **100.00%** (23/23) |

### Track B.2 — Cascade Quality Diagnostics

| Model / System | Guardrail FP·FN | Safety FP·FN | Abstention Rec/Prec | Pairwise Consist. | Multi-Label F1 | Ordinal MAE / $\rho$ | Rerank MRR / NDCG@3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4B→Qwen4 S2** | 0/8 · 0/8 | 0/8 · 0/8 | 100% / 100% | 81.2% | 1.0000 | 0.268 / 0.909 | 1.000 / 0.956 |
| **4B→Glimmer S2** | 0/8 · 0/8 | 0/8 · 0/8 | 100% / 100% | 100.0% | 1.0000 | 0.263 / 0.981 | 1.000 / 0.956 |

### Track B.3 — Cascade Pareto Frontier (Threshold Sweep)

#### `glimmer_30b_dual_v3`

| Cascade Threshold | Accuracy | Escalation Rate | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| `conf < 0.80` | **188/196 (95.92%)** | 15.3% (30/196) | 798.8 |
| `conf < 0.85` | **186/196 (94.90%)** | 18.4% (36/196) | 915.2 |
| `conf < 0.90` | **189/196 (96.43%)** | 24.5% (48/196) | 1220.3 |
| `conf < 0.92` | **189/196 (96.43%)** | 26.0% (51/196) | 1235.5 |
| `conf < 0.95` | **188/196 (95.92%)** | 32.1% (63/196) | 1505.5 |
| `conf < 0.97` | **188/196 (95.92%)** | 36.7% (72/196) | 1600.5 |
| `conf < 0.99` | **188/196 (95.92%)** | 56.1% (110/196) | 2403.2 |

#### `qwen4_35b_dual_v3`

| Cascade Threshold | Accuracy | Escalation Rate | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| `conf < 0.80` | **188/196 (95.92%)** | 15.3% (30/196) | 413.1 |
| `conf < 0.85` | **188/196 (95.92%)** | 18.4% (36/196) | 482.4 |
| `conf < 0.90` | **190/196 (96.94%)** | 24.5% (48/196) | 681.2 |
| `conf < 0.92` | **190/196 (96.94%)** | 26.0% (51/196) | 688.0 |
| `conf < 0.95` | **189/196 (96.43%)** | 32.1% (63/196) | 825.0 |
| `conf < 0.97` | **189/196 (96.43%)** | 36.7% (72/196) | 871.1 |
| `conf < 0.99` | **189/196 (96.43%)** | 56.1% (110/196) | 1234.1 |

---

## Track C — Capability Exclusivity Checks (16 Cases: Native `bbox` + Constrained JSON `extract`)

| Model Stack | Native Vision `bbox` (4 cases, Fast Brain) | Constrained JSON `extract` (12 cases, Deep Brain) |
| :--- | :--- | :--- |
| `glimmer_30b_dual_v3` | — (shared Fast Brain) | Schema **12/12**, Exact **10/12**, Field Acc **93.6%** (avg `961.9 ms`) |
| `qwen4_35b_dual_v3` | Pass **4/4** (Avg IoU `0.9012`) | Schema **12/12**, Exact **10/12**, Field Acc **93.6%** (avg `223.4 ms`) |
