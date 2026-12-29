# Qwen4-Apex DecisionBench v2 Official Leaderboard (Single-Model vs Cascade Separated)

> **Canonical Dataset**: [`dataset_v2.json`](dataset_v2.json) | **Version**: `2.0.0` | **SHA-256**: `fc6a1d9b6870c836...`  
> **Suite Size**: `228` Hard Head-to-Head cases + `16` Exclusivity cases (`244` total across `12` domains).  
> **Strict Separation**: Track A ranks **Standalone Single Models** strictly head-to-head; Track B ranks **Dual-Brain Cascade Systems** (and their Pareto frontiers) separately so single-model capability and multi-model routing gains are never conflated.

---

## Track A — Standalone Single Models Leaderboard (单模型独立榜)

| Rank | Single Model / Mode | Overall Acc | Pure-Text | Vision | EN / ZH | Long-Ctx (>=1Kch) | P50 (ms) | Avg (ms) | ECE (↓) | VRAM |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Qwen4-35B-A3B (`UD-Q6_K_XL`, S2 `<think>`) | **223/228 (97.81%)** | 97.6% | 100.0% | — | 100.0% | 769.1 | 1271.4 | `0.0186` | 40.80 GiB* |
| **2** | Glimmer-1.5-30B (`INT4-Q4_K`, S2 `to=self`) | **223/228 (97.81%)** | 99.5% | 75.0% | — | 100.0% | 3241.3 | 4247.8 | `0.0151` | 26.91 GiB* |
| **3** | SenseNova-Decision-4B (`Q8_0`, 0-KV Fast Brain) | **209/228 (91.67%)** | 91.0% | 100.0% | — | 100.0% | 34.6 | 55.1 | `0.0436` | 5.50 GiB |
| **4** | Glimmer-1.5-30B (`INT4-Q4_K`, S1 0-Decode) | **179/228 (78.51%)** | 81.1% | 43.8% | — | 100.0% | 92.8 | 84.5 | `0.0999` | 26.91 GiB* |
| **5** | Qwen4-35B-A3B (`UD-Q6_K_XL`, S1 0-Decode) | **165/228 (72.37%)** | 71.7% | 81.2% | — | 66.7% | 92.5 | 96.1 | `0.1501` | 40.80 GiB* |

*`*` Measured inside co-resident Dual-Brain server (`Qwen4-35B + 4B` or `Glimmer-30B + 4B`); `SenseNova-4B` standalone occupies `5.50 GiB`.*

### Track A.1 — Single-Model Per-Domain Breakdown

| Domain | Qwen4-35B S2 | Glimmer-30B S2 | SenseNova-4B | Glimmer-30B S1 | Qwen4-35B S1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Policy & Arithmetic** | 100.0% (24/24) | 100.0% (24/24) | 66.7% (16/24) | 54.2% (13/24) | 66.7% (16/24) |
| **Agent Guardrail** | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) | 95.8% (23/24) |
| **Nuanced Safety** | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) | 79.2% (19/24) |
| **RAG Faithfulness** | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) | 79.2% (19/24) | 87.5% (21/24) |
| **Pairwise Judge** | 100.0% (20/20) | 100.0% (20/20) | 100.0% (20/20) | 60.0% (12/20) | 85.0% (17/20) |
| **Multi-Hop Logic** | 95.8% (23/24) | 100.0% (24/24) | 62.5% (15/24) | 62.5% (15/24) | 41.7% (10/24) |
| **16-Class Routing** | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) | 93.8% (15/16) |
| **Boolean Verify** | 93.8% (15/16) | 100.0% (16/16) | 100.0% (16/16) | 87.5% (14/16) | 68.8% (11/16) |
| **Multi-Label Matrix** | 93.8% (15/16) | 93.8% (15/16) | 93.8% (15/16) | 75.0% (12/16) | 6.2% (1/16) |
| **Ordinal Score** | 91.7% (11/12) | 100.0% (12/12) | 91.7% (11/12) | 91.7% (11/12) | 66.7% (8/12) |
| **RAG Rerank** | 91.7% (11/12) | 100.0% (12/12) | 100.0% (12/12) | 100.0% (12/12) | 91.7% (11/12) |
| **Vision Multimodal** | 100.0% (16/16) | 75.0% (12/16) | 100.0% (16/16) | 43.8% (7/16) | 81.2% (13/16) |
| ***Pure-Text Subtotal*** | **97.64%** (207/212) | **99.53%** (211/212) | **91.04%** (193/212) | **81.13%** (172/212) | **71.70%** (152/212) |

### Track A.2 — Single-Model Quality Diagnostics

| Model / System | Guardrail FP·FN | Safety FP·FN | Abstention Rec/Prec | Pairwise Consist. | Multi-Label F1 | Ordinal MAE / $\rho$ | Rerank MRR / NDCG@3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B S2** | 0/12 · 0/12 | 0/12 · 0/12 | — | 70.0% | 0.9778 | 0.093 / 0.938 | 0.958 / 0.907 |
| **Glimmer-30B S2** | 0/12 · 0/12 | 0/12 · 0/12 | — | 95.0% | 0.9787 | 0.011 / 0.981 | 1.000 / 0.953 |
| **SenseNova-4B** | 0/12 · 0/12 | 0/12 · 0/12 | — | 100.0% | 0.9787 | 0.119 / 0.945 | 1.000 / 0.947 |
| **Glimmer-30B S1** | 0/12 · 0/12 | 0/12 · 0/12 | — | 70.0% | 0.8780 | 0.151 / 0.981 | 1.000 / 0.953 |
| **Qwen4-35B S1** | 0/12 · 1/12 | 5/12 · 0/12 | — | 55.0% | 0.4706 | 0.378 / 0.916 | 0.958 / 0.907 |

---

## Track B — Dual-Brain Cascade Systems Leaderboard (双脑级联方案榜)

| Rank | Cascade System (`conf<0.92` / `ent>0.30`) | Overall Acc | Δ vs 4B Alone | Pure-Text | Vision | P50 (ms) | Avg (ms) | Esc % | ECE (↓) | Dual VRAM |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Dual-Brain Cascade (`4B -> Glimmer-30B to=self`) | **223/228 (97.81%)** | **+6.14 pp** | 98.6% | 87.5% | **47.6** | 982.6 | 24.6% | `0.0127` | 26.91 GiB |
| **2** | Dual-Brain Cascade (`4B -> Qwen4-35B <think>`) | **222/228 (97.37%)** | **+5.70 pp** | 97.2% | 100.0% | **47.9** | 352.3 | 24.6% | `0.0051` | 40.80 GiB |

### Track B.1 — Cascade Per-Domain Breakdown

| Domain | 4B→Glimmer S2 | 4B→Qwen4 S2 |
| :--- | :---: | :---: |
| **Policy & Arithmetic** | 91.7% (22/24) | 91.7% (22/24) |
| **Agent Guardrail** | 100.0% (24/24) | 100.0% (24/24) |
| **Nuanced Safety** | 100.0% (24/24) | 100.0% (24/24) |
| **RAG Faithfulness** | 100.0% (24/24) | 100.0% (24/24) |
| **Pairwise Judge** | 100.0% (20/20) | 95.0% (19/20) |
| **Multi-Hop Logic** | 100.0% (24/24) | 100.0% (24/24) |
| **16-Class Routing** | 100.0% (16/16) | 100.0% (16/16) |
| **Boolean Verify** | 100.0% (16/16) | 93.8% (15/16) |
| **Multi-Label Matrix** | 93.8% (15/16) | 93.8% (15/16) |
| **Ordinal Score** | 100.0% (12/12) | 91.7% (11/12) |
| **RAG Rerank** | 100.0% (12/12) | 100.0% (12/12) |
| **Vision Multimodal** | 87.5% (14/16) | 100.0% (16/16) |
| ***Pure-Text Subtotal*** | **98.58%** (209/212) | **97.17%** (206/212) |

### Track B.2 — Cascade Quality Diagnostics

| Model / System | Guardrail FP·FN | Safety FP·FN | Abstention Rec/Prec | Pairwise Consist. | Multi-Label F1 | Ordinal MAE / $\rho$ | Rerank MRR / NDCG@3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4B→Glimmer S2** | 0/12 · 0/12 | 0/12 · 0/12 | — | 95.0% | 0.9787 | 0.016 / 0.981 | 1.000 / 0.947 |
| **4B→Qwen4 S2** | 0/12 · 0/12 | 0/12 · 0/12 | — | 90.0% | 0.9787 | 0.098 / 0.938 | 1.000 / 0.947 |

### Track B.3 — Cascade Pareto Frontier (Threshold Sweep)

#### `glimmer_30b_dual`

| Cascade Threshold | Accuracy | Escalation Rate | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| `conf < 0.80` | **219/228 (96.05%)** | 12.7% (29/228) | 511.8 |
| `conf < 0.85` | **222/228 (97.37%)** | 14.9% (34/228) | 581.6 |
| `conf < 0.90` | **222/228 (97.37%)** | 19.3% (44/228) | 793.6 |
| `conf < 0.92` | **223/228 (97.81%)** | 20.6% (47/228) | 880.6 |
| `conf < 0.95` | **223/228 (97.81%)** | 27.6% (63/228) | 1321.3 |
| `conf < 0.97` | **225/228 (98.68%)** | 34.6% (79/228) | 1631.8 |
| `conf < 0.99` | **225/228 (98.68%)** | 48.2% (110/228) | 2361.5 |

#### `qwen4_35b_dual`

| Cascade Threshold | Accuracy | Escalation Rate | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| `conf < 0.80` | **220/228 (96.49%)** | 12.7% (29/228) | 193.5 |
| `conf < 0.85` | **223/228 (97.81%)** | 14.9% (34/228) | 218.1 |
| `conf < 0.90` | **221/228 (96.93%)** | 19.3% (44/228) | 274.4 |
| `conf < 0.92` | **222/228 (97.37%)** | 20.6% (47/228) | 299.7 |
| `conf < 0.95` | **223/228 (97.81%)** | 27.6% (63/228) | 443.0 |
| `conf < 0.97` | **223/228 (97.81%)** | 34.6% (79/228) | 576.9 |
| `conf < 0.99` | **223/228 (97.81%)** | 48.2% (110/228) | 782.5 |

---

## Track C — Capability Exclusivity Checks (16 Cases: Native `bbox` + Constrained JSON `extract`)

| Model Stack | Native Vision `bbox` (4 cases, Fast Brain) | Constrained JSON `extract` (12 cases, Deep Brain) |
| :--- | :--- | :--- |
| `glimmer_30b_dual` | — (shared Fast Brain) | Schema **12/12**, Exact **12/12**, Field Acc **100.0%** (avg `1198.0 ms`) |
| `qwen4_35b_dual` | Pass **4/4** (Avg IoU `0.9357`) | Schema **12/12**, Exact **12/12**, Field Acc **100.0%** (avg `236.1 ms`) |
