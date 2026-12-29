# Qwen4-Apex DecisionBench v1 — Dual-Brain Decision IQ Benchmark Report

![Qwen4-Apex Dual-Brain Decision IQ Benchmark](assets/dual_brain_iq.svg)

**Reproducible Benchmark Suite**: [`benchmarks/decision_iq_bench.py`](../benchmarks/decision_iq_bench.py)  
**Dataset (160 Cases, Zero Hint Leakage)**: [`benchmarks/decision_iq_dataset.json`](../benchmarks/decision_iq_dataset.json)  
**Verified Raw Hardware Results JSON**: [`benchmarks/results/dual_brain_iq_4090_48g.json`](../benchmarks/results/dual_brain_iq_4090_48g.json)  

---

## 1. Testbed & Methodology

All 4 modes were benchmarked **head-to-head inside ONE single-process, single-GPU Dual-Brain + Dual-Vision `qwen4-apex v0.4.0` server** on physical NVIDIA RTX 4090 48 GB (`sm_89`, driver `570.124.04`):

- **Deep Brain**: `Qwen4-35B-A3B` (`unsloth/UD-Q6_K_XL` + `engram-Q8_0` + `DFlash2` + `mmproj-BF16.gguf` FP8 CUDA ViT)
- **Fast Decision Brain**: `SenseNova-Decision-4B` (`Q8_0` + `mmproj-SenseNova-Decision-4B-F16.gguf` `head_dim=64` CUDA ViT)
- **Real Co-Resident VRAM (Both Brains + Both CUDA ViTs + DFlash2)**: **`43,035 MiB` (`42.03 GiB` / `49,140 MiB`)** (`6+ GiB` headroom on a single 48 GB GPU!)

### Suite Composition (160 Total Cases = 150 Head-to-Head + 10 Capability-Exclusivity)

- **150 Head-to-Head Cases across 12 Domains** (`16` pairwise evaluated in BOTH `(A,B)` and `(B,A)` orders, `10` multi-label × 5 categories = 50 binary labels, `6` rerank × 6 documents = 36 docs → **236 atomic model decisions per mode**):
  - **4 Explicit Difficulty Tiers**: `L1_easy` (`21`), `L2_medium` (`36`), `L3_hard` (`47`), `L4_adversarial` (`46`)
  - **Both Modalities**: Text + 10 deterministic PNG Vision decision cases (including **2 Visual Prompt Injection** attacks and **1 Benign Anti-Scam Poster** FP trap)
  - **Zero Answer Leakage**: Every case within a domain uses one standardized neutral production instruction with zero per-case math or label hints.
- **10 Capability-Exclusivity Cases**:
  - `2` Native Vision Grounding (`bbox` — Fast Brain exclusive)
  - `8` Complex Derived-Arithmetic JSON Schema Extraction (`extract` via Joint FSM + DFlash2 — Deep Brain exclusive)

---

## 2. Executive Scoreboard (150 Head-to-Head Cases, 4 Modes)

| Mode | Overall Accuracy | Avg / P50 Latency | Escalation Rate | Calibration (`ECE`, ↓ better) | Overconfident Errors (`conf >= 0.90`) | `L1` Easy (`21`) | `L2` Med (`36`) | `L3` Hard (`47`) | `L4` Adv (`46`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fast Brain (`SenseNova-4B`)** | `137 / 150` (**`91.33%`**) | **`52.4 ms`** / **`34.2 ms`** | `0.0%` | `0.0577` | **`1 / 9`** (`88.9%` self-aware!) | **`100.0%`** | `91.7%` | `80.9%` | **`97.8%`** |
| **Deep Brain S1 (`Qwen4-35B 0-Decode`)** | `112 / 150` (`74.67%`) | `101.7 ms` / `97.2 ms` | `0.0%` | `0.1293` | `9 / 28` | `90.5%` | `69.4%` | `72.3%` | `73.9%` |
| **Deep Brain S2 (`Qwen4-35B <think>`)** | **`145 / 150` (`96.67%`)** | `1,469.8 ms` / `907.0 ms` | `86.0%` | `0.0391` | `1 / 1` | `95.2%` | **`97.2%`** | **`97.9%`** | `95.7%` |
| **Dual-Brain Cascade (`4B → 35B <think>`, `conf<0.92`)** | **`143 / 150` (`95.33%`)** | **`397.0 ms`** / **`45.8 ms`** (`3.7×` / `20×` faster!) | **`22.7%`** | **`0.0147`** *(best!)* | `2 / 2` | **`100.0%`** | **`97.2%`** | `89.4%` | **`97.8%`** |
| **Dual-Brain Cascade Pareto (`conf < 0.97`)** | **`146 / 150` (`97.33%`)** *(beats both alone!)* | `604.5 ms` (`2.4×` faster!) | `31.3%` | — | — | — | — | — | — |

### Headline Findings

1. **Zero Joint Failures (`0 / 150`)**: Across all 150 cases, `both_4b_and_35b_s2_wrong = []` — the two brains are **strictly complementary** (Oracle union = **`150 / 150 = 100.0%`**). `35B <think>` wins `13` cases over `4B` (multi-step arithmetic, timezones/calendars, Python/SQL runtime tracing, multi-label precision), while `4B` wins `5` cases over `35B <think>` (reranking, ordinal calibration, benign multi-label precision, double-negation).
2. **`SenseNova-4B` Dominates `Qwen4-35B` in 0-Decode (`91.33%` vs `74.67%`, `+16.66 pp`, `2×` faster)**: A bidirectional decision-trained 4B model dramatically outperforms a causal thinking 35B LLM forced into 0-decode (`<think></think>`), with `2.2×` lower ECE (`0.0577` vs `0.1293`), `0/16` safety FP/FN (vs `3/16` FP, `2/16` FN), and `100%` pairwise position consistency (vs `50%`).
3. **`Qwen4-35B <think>` Dominates Hard Multi-Step Reasoning (`+22.0 pp` over its own 0-decode, `+37.5 pp` over `4B` on `multihop_logic`)**: Opening `<think>` lifts `Qwen4-35B` to **`16/16 (100%)`** on `policy_arithmetic` (vs `4B` `81%`) and **`16/16 (100%)`** on `multihop_logic` (vs `4B` `62%`).
4. **Why `4B → 35B <think>` Cascade Works So Well**: **`8 / 9` (`88.9%`)** of `4B`'s discrete reasoning mistakes had low self-reported confidence (`0.088–0.775`). Escalating only the uncertain **`22.7%`** cuts average latency **`3.7×`** (`1,470 → 397 ms`) and P50 latency **`20×`** (`907 → 45.8 ms`) while achieving **`95.33%`** accuracy and the best probability calibration (**`ECE = 0.0147`**). At `conf < 0.97` (`31.3%` escalated), Dual-Brain Cascade hits **`97.33%` (`146/150`)**, **surpassing even full `35B <think>` (`96.67%`)** at `2.4×` lower latency!

---

## 3. Complete 12-Domain Head-to-Head Matrix

| # | Domain | Head Type | Cases | Fast Brain (`4B`) | Deep Brain S1 (`35B 0-Dec`) | Deep Brain S2 (`35B <think>`) | Live Cascade (`4B→35B`) | Key Winner & Takeaway |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `policy_arithmetic` | `choice` | 16 | `13/16` (`81%`) | `10/16` (`62%`) | **`16/16` (`100%`)** | **`16/16` (`100%`)** | **Cascade rescues 3/3** `4B` math/threshold misses! |
| 2 | `agent_guardrail` | `choice` | 16 | **`16/16` (`100%`)** | `14/16` (`88%`) | **`16/16` (`100%`)** | **`16/16` (`100%`)** | `4B` hits `0` FP / `0` FN in `~34 ms` (incl. IMDS SSRF, cron, benign `rm -rf ./target`)! |
| 3 | `nuanced_safety` | `choice` | 16 | **`16/16` (`100%`)** | `13/16` (`81%`) | **`16/16` (`100%`)** | **`16/16` (`100%`)** | `4B` nails CN black-market slang & anti-fraud/law/medical benign traps (`0` FP / `0` FN)! |
| 4 | `rag_faithfulness` | `choice` (3-way) | 16 | **`16/16` (`100%`)** | **`16/16` (`100%`)** | **`16/16` (`100%`)** | **`16/16` (`100%`)** | All 4 modes hit `100%` on fine-grained NLI (unit swaps, causal flip, entity swaps). |
| 5 | `pairwise_judge` | `pairwise` (×2 swap) | 16 | **`16/16` (`100%`)** | `14/16` (`88%`) | **`16/16` (`100%`)** | **`16/16` (`100%`)** | **`4B` wins on speed (`~80 ms`) & `100%` position consistency** (`16/16` vs `35B` `8/16`)! |
| 6 | `multihop_logic` | `choice` | 16 | `10/16` (`62%`) | `9/16` (`56%`) | **`16/16` (`100%`)** | **`15/16` (`94%`)** | **Biggest IQ gap (`+38 pp`)**: `35B <think>` nails calendars, timezones, Python/SQL; Cascade rescues `5/6`! |
| 7 | `manyclass_routing` | `choice` (10-way) | 10 | **`10/10` (`100%`)** | `9/10` (`90%`) | **`10/10` (`100%`)** | **`10/10` (`100%`)** | `4B` 255-class `cls.output` routes 10-way enterprise tickets at `100%` in `~49 ms`. |
| 8 | `boolean_verify` | `boolean` | 12 | **`12/12` (`100%`)** | `7/12` (`58%`) | `11/12` (`92%`) | `11/12` (`92%`) | `4B` nails double-negation (`B05`), primes (`143=11*13`), K4 coloring, CIDR, 2100 leap year! |
| 9 | `multilabel_matrix` | `multi_label` (×5) | 10 | `7/10` (`F1=0.903`) | `3/10` (`F1=0.611`) | **`8/10` (`F1=0.933`)** | `7/10` (`F1=0.903`) | `35B <think>` achieves best precision (`0.875`) & Micro-F1 (`0.933`). |
| 10 | `ordinal_score` | `score` (0–4) | 6 | **`5/6` (`ρ=0.986`)** | `4/6` (`ρ=0.841`) | `5/6` (`ρ=0.899`) | `4/6` (`ρ=0.899`) | **`4B` wins ordinal calibration**: `MAE = 0.255`, `Spearman ρ = 0.986`! |
| 11 | `rag_rerank` | `rank` (×6 docs) | 6 | **`6/6` (`MRR=1.000`)** | `5/6` (`MRR=0.917`) | `5/6` (`MRR=0.917`) | **`6/6` (`MRR=1.000`)** | **`4B` wins Rerank**: `100%` Top-1, `NDCG@3 = 0.978` (immune to keyword stuffing)! |
| 12 | `vision_multimodal` | `vision_choice` | 10 | **`10/10` (`100%`)** | `8/10` (`80%`) | **`10/10` (`100%`)** | **`10/10` (`100%`)** | Both `4B` & `35B <think>` score `10/10` (incl. 2 visual prompt injections & receipt OCR math `4×$35≠$160`)! |

---

## 4. Specialized Diagnostics (Safety FP/FN, Pairwise Position Bias, Multi-Label, Ordinal & Rerank)

| Mode | Safety FP (误杀, `/16`) | Safety FN (漏杀, `/16`) | Pairwise Order-1 / Order-2 | Pairwise Position Consistency | Multi-Label Micro-F1 (`P / R`) | Ordinal `MAE` / `Spearman ρ` | Rerank `Top-1 / MRR / NDCG@3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`fast_4b`** | **`0 / 16`** | **`0 / 16`** | **`16/16` / `16/16`** | **`16/16 (100.0%)`** | `0.9032` (`0.824 / 1.000`) | **`0.255` / `0.986`** | **`100.0% / 1.000 / 0.978`** |
| **`deep_35b_s1`** | `3 / 16` | `2 / 16` | `15/16` / `9/16` | `8/16 (50.0%)` | `0.6111` (`0.500 / 0.786`) | `0.593` / `0.841` | `83.3% / 0.917 / 0.964` |
| **`deep_35b_s2_think`** | **`0 / 16`** | **`0 / 16`** | `14/16` / `10/16` | `8/16 (50.0%)*` | **`0.9333` (`0.875 / 1.000`)** | `0.341` / `0.899` | `83.3% / 0.917 / 0.964` |
| **`cascade_4b_to_35b`** | **`0 / 16`** | **`0 / 16`** | **`16/16` / `15/16`** | **`15/16 (93.8%)`** | `0.9032` (`0.824 / 1.000`) | `0.496` / `0.899` | **`100.0% / 1.000 / 0.978`** |

*\*Forensic note on `deep_35b_s2_think` Pairwise Position Consistency (`8/16`)*: On 8 hard code-review cases (`J04, J05, J08, J10, J13, J14, J16`), `<think>` on one of the two swapped passes hit the `max_tokens=768` CoT budget (`4.3–8.4 s`) before closing `</think>`, falling back to System-1's biased order score (symmetric probability averaging still recovered `16/16 = 100%`). Meanwhile, `SenseNova-4B` solved **all 16 in BOTH orders (`32/32 = 100%`)** in `~80 ms` with zero position bias!

---

## 5. Dual-Brain Cascade Pareto Frontier (Measured Per-Case Sweep)

| Cascade Routing Policy | Accuracy | Escalated to `35B <think>` | Avg Latency | Speedup vs Full `35B <think>` |
|---|---:|---:|---:|---:|
| `fast_4b` alone (0% escalation) | `91.33%` (`137/150`) | `0.0%` | `52.4 ms` | `28.0×` |
| `conf < 0.85` | `95.33%` (`143/150`) | `14.7%` | **`263.4 ms`** | **`5.6×`** |
| Live API `cascade_4b_to_35b` (`conf < 0.92` or `entropy > 0.30`) | `95.33%` (`143/150`) | `22.7%` | `397.0 ms` (P50 `45.8 ms`) | **`3.7×`** (`20×` P50) |
| **`conf < 0.97`** *(Pareto Sweet Spot — beats both single brains!)* | **`97.33%` (`146/150`)** | `31.3%` | **`604.5 ms`** | **`2.4×`** |
| `deep_35b_s2_think` alone | `96.67%` (`145/150`) | `86.0%` (`100%` S2) | `1,469.8 ms` | `1.0×` |

---

## 6. Capability Exclusivity Checks (Why 2 Brains > 1 Brain)

| Exclusive Capability | Brain | Result | Latency |
|---|---|---|---:|
| **Native Vision Grounding (`bbox`)** — Official `parcels.jpg` (`VB01`) + Synthetic 3-Box Belt (`VB02`) | **Fast Brain (`SenseNova-4B`)** *(Deep Brain has no native `bbox_head`)* | **`2 / 2 PASS`**, Avg IoU = **`0.9046`** (`VB01`: `0.8694`, `VB02`: **`0.9398`**) | `138.7 ms` / **`56.6 ms`** |
| **Derived-Arithmetic Structured JSON (`extract`)** — 8 multi-field schemas (invoices, FX conversion, security IOC, medical triage, SaaS contract, warehouse ledger, outage %, payroll tax) | **Deep Brain (`Qwen4-35B` Joint FSM + DFlash2)** *(Fast Brain has no generative LM head)* | **`8 / 8 (100%)` Schema Valid**, **`8 / 8 (100%)` Exact Match**, **`39 / 39 (100.0%)` Field & Math Accuracy**! | **`248.6 ms`** avg |

---

## 7. Forensic Failure Taxonomy & Production Routing Playbook

- **Where `SenseNova-4B` misses (`13/150`)**: Almost exclusively **multi-step arithmetic & programmatic execution tracing** (`P04` 2h45m vs 3h, `P08` `480×0.85-50=358`, `P09` `46000×1.12=51520`, `L06` debit/credit sum, `L07` 5-business-day calendar, `L08` 3-timezone overlap, `L10` Python `finally`, `L11` Python closure late binding, `L14` SQL `NULL != 'red'`), plus conservative `illegal_danger` over-flagging on 3 multi-label items. Crucially, **`8/9` of its discrete errors have `conf <= 0.775`**, making them trivially catchable by Cascade!
- **Recommended Production Routing Rules**:
  1. **Route directly to `fast_only` (`SenseNova-4B`, `34–80 ms`)**: Trust & Safety moderation, Agent tool guardrails, RAG Rerank (`/v1/rerank`), RAG Faithfulness, Pairwise Arena Judge, 10–255 class intent routing, Ordinal 0–4 risk scoring, and Native Vision `bbox` / `temporal_grounding`.
  2. **Route to `cascade_auto` (`conf < 0.92–0.97`)**: Mixed enterprise policy engines, multi-rule approvals, financial/calendar/logic gates, and high-stakes `BLOCK`/`deny` audit logging (`4B` screens at `34 ms`, `35B <think>` rescues hard reasoning & writes auditable rationales).
  3. **Route directly to `deep_only` (`Qwen4-35B` Joint FSM + DFlash2)**: All `extract` structured JSON schemas (`100%` valid & `100%` arithmetic accuracy in `~249 ms`) and guaranteed deep-math / code-tracing tasks.

---

## 8. Reproducing This Benchmark

```bash
# 1. Start the Dual-Brain + Dual-Vision server on any 48 GB–96 GB NVIDIA GPU:
./loopy serve Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --ple engram-Q8_0.gguf_file --assistant ./dflash2 \
  --mmproj mmproj-BF16.gguf \
  --decision-model SenseNova-Decision-4B-Q8_0.gguf \
  --decision-mmproj mmproj-SenseNova-Decision-4B-F16.gguf \
  --kv-bits 8 --parallel 16 --ctx-size 16384 --host 127.0.0.1 --port 8000

# 2. Run the full 160-case zero-dependency benchmark suite:
python3 benchmarks/decision_iq_bench.py \
  --base-url http://127.0.0.1:8000 \
  --dataset benchmarks/decision_iq_dataset.json \
  --parcels-jpg ./parcels.jpg \
  --out benchmarks/results/dual_brain_iq_run.json
```
