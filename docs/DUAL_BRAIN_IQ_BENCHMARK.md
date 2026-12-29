# DecisionBench v2 — 7-Mode Dual-Brain Decision IQ Benchmark Report

![DecisionBench v2 7-Mode Decision IQ Benchmark](assets/dual_brain_iq.svg)

- **Canonical Reusable Benchmark Suite**: [`benchmarks/decision_bench/README.md`](../benchmarks/decision_bench/README.md) · [`runner.py`](../benchmarks/decision_bench/runner.py) (`--adapter loopy` + `--adapter openai`)
- **Frozen SHA-256 Dataset (`244` Cases, `372` Atomic Decisions/Mode)**: [`benchmarks/decision_bench/dataset_v2.json`](../benchmarks/decision_bench/dataset_v2.json) (`sha256=fc6a1d9b6870c836...`)
- **Auto-Generated Official Leaderboard**: [`benchmarks/decision_bench/LEADERBOARD.md`](../benchmarks/decision_bench/LEADERBOARD.md)
- **Verified Real-GPU Raw Results**:
  - Qwen4-35B + SenseNova-4B Dual-Brain: [`v2_qwen4_35b_plus_sensenova_4b_4090_48g.json`](../benchmarks/decision_bench/results/v2_qwen4_35b_plus_sensenova_4b_4090_48g.json)
  - Glimmer-1.5-30B + SenseNova-4B Dual-Brain: [`v2_glimmer_30b_plus_sensenova_4b_4090_48g.json`](../benchmarks/decision_bench/results/v2_glimmer_30b_plus_sensenova_4b_4090_48g.json)

---

## 1. Testbed & Methodology

All **7 modes** were evaluated on the **exact same frozen SHA-256 `DecisionBench v2` dataset** on a single physical NVIDIA RTX 4090 48 GB (`sm_89`, 49,140 MiB VRAM) inside two single-process Dual-Brain `loopy serve` configurations:

| Dual-Brain Server Stack | Deep Brain | Fast Decision Brain | Measured Co-Resident VRAM |
|---|---|---|---:|
| **Phase A — Qwen4 Dual-Brain** | `Qwen4-35B-A3B` (`UD-Q6_K_XL` + `engram-Q8_0` + `DFlash2` + `mmproj-BF16`) | `SenseNova-Decision-4B` (`Q8_0` + `mmproj-F16`) | **`40.80 GiB`** (`41,775 MiB`) |
| **Phase B — Glimmer Dual-Brain** | `Muse-Glimmer-1.5-30B` (`INT4-Q4_K` + `dflash` + `mmproj-INT4`) | `SenseNova-Decision-4B` (`Q8_0` + `mmproj-F16`) | **`26.91 GiB`** (`27,557 MiB` — fits even a 32 GB RTX 5090!) |

### Suite Hardening (`DecisionBench v2` vs `v1`)

- **228 Head-to-Head Cases (`372` atomic decisions/mode) + 16 Capability-Exclusivity Cases = 244 Total Cases** across 12 enterprise domains and 9 head types (`choice`, `boolean`, `score`, `multi_label`, `pairwise`, `rank`, `vision_choice`, `bbox`, `extract`).
- **De-Contaminated & Harder Tail**: `L1_easy` (`23`), `L2_medium` (`47`), `L3_hard` (`81`), `L4_adversarial` (`77`) — over 69% of cases are L3/L4, featuring long-context enterprise SOP/RAG/stealth-injection documents (up to ~1.5K chars), de-contaminated Bayesian/Simpson/DAG/code-review puzzles, mutually orthogonal 4-axis multi-label criteria, sensor-noisy & cluttered visual scenes, and **3 distinct visual prompt-injection attacks**.
- **Reusable for Future Models**: `runner.py` supports both `--adapter loopy` and standard OpenAI `--adapter openai`, and `build_leaderboard.py` verifies `dataset_sha256` before ranking so every future decision model is compared apples-to-apples.

---

## 2. Executive 7-Mode Leaderboard (228 Head-to-Head Cases)

| Rank | Model / Mode | Overall Acc | Pure-Text (`212`) | Vision (`16`) | `L1` / `L2` / `L3` / `L4` | P50 / Avg Latency | Esc % | `ECE` (↓) | Stack VRAM |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Dual-Brain Cascade (`4B → Glimmer-30B to=self`)** | **`223/228` (`97.81%`)** | `98.58%` (`209/212`) | `87.5%` (`14/16`) | `100.0 / 95.7 / 98.8 / 97.4%` | **`47.6 ms`** / `982.6 ms` | `24.6%` | `0.0127` | **`26.91 GiB`** |
| **2** | **`Qwen4-35B-A3B` S2 (`<think>`)** | **`223/228` (`97.81%`)** | `97.64%` (`207/212`) | **`100.0%` (`16/16`)** | `91.3 / 97.9 / 97.5 / 100.0%` | `769.1 ms` / `1,271.4 ms` | `94.7%` | `0.0186` | `40.80 GiB` |
| **3** | **`Glimmer-1.5-30B` S2 (`to=self`)** | **`223/228` (`97.81%`)** | **`99.53%` (`211/212`)** | `75.0%` (`12/16`) | `100.0 / 95.7 / 96.3 / 100.0%` | `3,241.3 ms` / `4,247.8 ms` | `94.7%` | `0.0151` | **`26.91 GiB`** |
| **4** | **Dual-Brain Cascade (`4B → Qwen4-35B <think>`)** | **`222/228` (`97.37%`)** | `97.17%` (`206/212`) | **`100.0%` (`16/16`)** | `100.0 / 97.9 / 97.5 / 96.1%` | **`47.9 ms`** / **`352.3 ms`** | `24.6%` | **`0.0051`** | `40.80 GiB` |
| **5** | **`SenseNova-Decision-4B` (`Q8_0`, 0-KV)** | **`209/228` (`91.67%`)** | `91.04%` (`193/212`) | **`100.0%` (`16/16`)** | `100.0 / 93.6 / 91.4 / 88.3%` | **`34.6 ms`** / **`55.1 ms`** | `0.0%` | `0.0436` | **`5.50 GiB`** |
| **6** | **`Glimmer-1.5-30B` S1 (0-Decode)** | `179/228` (`78.51%`) | `81.13%` (`172/212`) | `43.8%` (`7/16`) | `91.3 / 78.7 / 76.5 / 76.6%` | `92.8 ms` / `84.5 ms` | `0.0%` | `0.0999` | `26.91 GiB` |
| **7** | **`Qwen4-35B-A3B` S1 (0-Decode)** | `165/228` (`72.37%`) | `71.70%` (`152/212`) | `81.2%` (`13/16`) | `78.3 / 70.2 / 72.8 / 71.4%` | `92.5 ms` / `96.1 ms` | `0.0%` | `0.1501` | `40.80 GiB` |

### Pareto Cascade Frontier (Offline Threshold Sweep on Same 228 Cases)

| Cascade Stack | `conf < 0.85` (`14.9%` esc) | Live API `conf < 0.92` (`24.6%` esc) | `conf < 0.97` (`34.6%` esc) |
|---|---:|---:|---:|
| **`4B → Glimmer-30B to=self`** | `222/228` (`97.37%`, `581.6 ms`) | **`223/228` (`97.81%`, P50 `47.6 ms`)** | **`225/228` (`98.68%`**, `1,631.8 ms` — **beats every single model!**) |
| **`4B → Qwen4-35B <think>`** | **`223/228` (`97.81%`, `218.1 ms` — `5.8×` faster!)** | `222/228` (`97.37%`, `352.3 ms`, **`ECE 0.0051`**) | `223/228` (`97.81%`, `576.9 ms`) |

---

## 3. Five Key Scientific Takeaways

1. **Zero 3-Way Joint Failures (`0 / 228`) & Perfect 2-Brain Complementarity (`228 / 228 = 100%`)**:
   - Not a single case in the entire 228-case suite stumped all three models simultaneously (`Oracle Union(4B + Glimmer-S2) = 228/228 = 100.0%`; `Oracle Union(4B + Qwen4-S2) = 226/228 = 99.12%`).
   - Even more striking: `Glimmer-30B S2` (`223/228`) and `Qwen4-35B S2` (`223/228`) have **completely disjoint error sets (`0` shared misses!)**:
     - **`Glimmer-1.5-30B S2` beats `Qwen4-35B S2` on `5` text/reasoning cases** (`L01, B05, ML05, SC08, RK01`), scoring **`211/212 (99.53%)` on pure text** (`100%` on 10 of 11 text domains, `95.0%` pairwise position consistency, `MRR 1.000` rerank, `Spearman ρ = 0.981` ordinal score)!
     - **`Qwen4-35B S2` beats `Glimmer-1.5-30B S2` on `5` cases (`ML06` + `4` noisy Vision cases `V03, V10, V11, V12`)**, scoring **`16/16 (100.0%)` on Vision Multimodal**, AND running **`3.34×` faster** on System-2 reasoning (`1,271 ms` vs `4,248 ms` avg) and **`5.07×` faster** on constrained JSON extraction (`236 ms` vs `1,198 ms`)!
2. **Pairing `SenseNova-4B` Fixes Glimmer's Vision Weakness AND Slashes Latency `68×`**:
   - Standalone `Glimmer-1.5-30B S2` scored `12/16 (75.0%)` on noisy/cluttered Vision at `P50 = 3,241 ms`.
   - Co-mounting `SenseNova-4B` (`16/16 = 100%` Vision, `P50 = 34.6 ms`) in **`Dual-Brain Cascade (4B → Glimmer-30B to=self)`** immediately rescues Vision to `14/16 (87.5%)`, slashes P50 latency **`68×`** (`3,241 ms → 47.6 ms`), improves calibration (`ECE 0.0151 → 0.0127`), fits in only **`26.91 GiB` VRAM**, and reaches **`98.68% (225/228)`** at `conf < 0.97`!
3. **`4B → Qwen4-35B <think>` Achieves Best Calibration (`ECE = 0.0051`) & Fastest High-IQ Throughput (`352.3 ms` avg)**:
   - Because `Qwen4-35B-A3B` reasons `3.34×` faster than `Glimmer-1.5-30B`, `4B → Qwen4-35B` achieves **`352.3 ms` average latency** (`P50 47.9 ms`, `100%` Vision, `100%` Multi-Hop Logic, `0` Safety FP/FN, **`ECE = 0.0051`**), and hits **`223/228 (97.81%)` in just `218.1 ms`** at `conf < 0.85`!
4. **In 0-Decode (`S1`), Specialized `SenseNova-4B` Still Dominates Both 30B/35B Deep Brains**:
   - `SenseNova-4B` (`91.67%`, `P50 34.6 ms`, `100%` pairwise consistency, `0/24` safety FP/FN) outperforms `Glimmer-30B S1` (`78.51%`, `+13.16 pp`) and `Qwen4-35B S1` (`72.37%`, `+19.30 pp`) at `2.7×` lower latency — confirming that bidirectional decision training is irreplaceable for single-forward screening.
   - Between the two Deep Brains' S1 paths, `Glimmer-30B S1` beats `Qwen4-35B S1` by **`+6.14 pp`** (`78.51%` vs `72.37%`, `ECE 0.0999` vs `0.1501`).
5. **All Engine Bugfixes Verified Live on Hardware**:
   - **`BboxHead` `predicted_iou` fix**: **`4/4 PASS` (`Avg IoU = 0.9357`)** with strictly monotonic `predicted_iou` across real parcel photo (`0.9439` / `pred 0.9063`), 3-box belt (`0.9669` / `pred 0.8951`), 5-object cluttered shelf (`0.9213` / `pred 0.8535`), and small steel defect (`0.9108` / `pred 0.8164`).
   - **Joint-FSM Constrained JSON `extract` (`12` hard cases)**: BOTH `Qwen4-35B` (`12/12 = 100%`, **`236.1 ms`** avg) and `Glimmer-1.5-30B` (`12/12 = 100%`, `1,198.0 ms` avg) achieved **100% schema validity and 100% exact field/arithmetic accuracy**.
   - **Concise-reasoning rubric + `max_tokens=1024`**: Lifted `Qwen4-35B S2` pairwise position consistency from `50.0%` (`v1`) to `70.0%` (`v2`), while `Glimmer-30B S2` achieved **`95.0%`** and `SenseNova-4B` achieved **`100.0%`**.

---

## 4. Complete 12-Domain Matrix & Diagnostics

See the auto-generated, SHA-256-verified full tables in **[`benchmarks/decision_bench/LEADERBOARD.md`](../benchmarks/decision_bench/LEADERBOARD.md)** (Section 2: 12-Domain Accuracy + Pure-Text Subtotal; Section 3: Safety FP/FN, Pairwise Consistency, Multi-Label Micro-F1, Ordinal MAE/$\rho$, Rerank MRR/NDCG@3; Section 4: Exclusivity `bbox` & `extract`; Section 5: Cascade Pareto Sweeps).

---

## 5. Production Stack Selection Guide

| Production Workload | Recommended Single-GPU Stack | Why |
|---|---|---|
| **Lowest-latency Multimodal Decision Gateway (Vision + Text + Fast Extract + Best Calibration)** | **`Qwen4-35B-A3B` + `SenseNova-4B`** (`40.80 GiB` on 48 GB+ GPU) | **`100%` Vision**, **`352 ms` avg (`P50 48 ms`)**, **`ECE = 0.0051`**, **`236 ms`** 100%-exact JSON `extract`, `4/4` native `bbox` (`IoU 0.936`). |
| **32 GB GPU / Pure-Text Peak IQ & Position-Unbiased Judge** | **`Glimmer-1.5-30B` + `SenseNova-4B`** (`26.91 GiB` — fits RTX 5090 32 GB!) | **`99.53%` pure-text IQ**, **`97.81%` live / `98.68%` Pareto Cascade** (`P50 47.6 ms`), **`95%` pairwise consistency**, **`13.9 GiB` less VRAM** than Qwen4 Dual-Brain! |
| **Ultra-High-Throughput Edge Guardrail / Rerank / Moderation (`8 GB+` GPU)** | **`SenseNova-Decision-4B` alone** (`5.50 GiB`) | **`91.67%`** overall, **`100%`** Safety/Guardrail/RAG/Pairwise/Vision/Rerank at **`34.6 ms` P50** (`202K req/h`), plus native `bbox` (`IoU 0.936`). |

---

## 6. Reproducing & Adding New Decision Models

```bash
# Run on any qwen4-apex / loopy Dual-Brain server (Qwen4, Glimmer, or SenseNova-4B):
python3 benchmarks/decision_bench/runner.py \
  --adapter loopy --base-url http://127.0.0.1:8000 \
  --model-tag my_model_stack \
  --modes fast_4b,deep_s1,deep_s2_think,cascade_4b_to_deep \
  --max-think-tokens 1024 --run-bbox --run-extract \
  --out benchmarks/decision_bench/results/v2_my_model.json

# Or benchmark any external OpenAI-compatible model on the exact same frozen dataset_v2.json:
python3 benchmarks/decision_bench/runner.py \
  --adapter openai --base-url https://api.openai.com \
  --openai-model gpt-4o --api-key "$OPENAI_API_KEY" \
  --model-tag gpt4o \
  --out benchmarks/decision_bench/results/v2_gpt4o.json

# Rebuild the SHA-256-verified leaderboard:
python3 benchmarks/decision_bench/build_leaderboard.py
```
