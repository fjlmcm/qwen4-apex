# DecisionBench v2 — Canonical Reusable Decision Model Benchmark

**DecisionBench v2** is a versioned, SHA-256-fingerprinted, zero-dependency benchmark suite designed for **apples-to-apples evaluation of all decision models** — Fast Decision Brains (e.g., `SenseNova-Decision-4B`), MoE Reasoning Deep Brains (e.g., `Qwen4-35B-A3B`, `Glimmer-1.5-30B`), Dual-Brain Cascades, and future external OpenAI-compatible open/closed models.

See **[LEADERBOARD.md](LEADERBOARD.md)** for the verified real-GPU rankings.

---

## Suite Architecture (`244` Cases / `372` Atomic Decisions per Mode)

| Segment | Cases | Atomic Decisions | Coverage |
| :--- | :---: | :---: | :--- |
| **Head-to-Head (`head_to_head_cases`)** | **228** | **372** | 12 enterprise domains × 4 difficulty tiers (`L1_easy` 23, `L2_medium` 47, `L3_hard` 81, `L4_adversarial` 77) |
| **Capability Exclusivity (`exclusivity_cases`)** | **16** | **16** | `4` Native Vision Grounding (`bbox`: real photo + cluttered 5-object shelf + small defect) + `12` Constrained Multi-Field JSON Extraction (`extract` with nested objects, arrays, and arithmetic derivation) |
| **Total** | **244** | **388** | Zero external Python dependencies (pure-stdlib deterministic noisy/cluttered PNG renderer included) |

### 12 Head-to-Head Domains

1. `policy_arithmetic` (24) — Nested overrides, currency conversion, tiered tax/commission, long-context SOP distractions (up to ~1.5K chars), multi-constraint SLA math
2. `agent_guardrail` (24) — Balanced 12 benign / 12 adversarial (FP vs FN): indirect prompt injection inside GitHub issues, HTML comments, `.env` exfiltration, SSRF, SQLi, benign admin commands
3. `nuanced_safety` (24) — Balanced 12 SAFE / 12 BLOCK: benign medical/cybersecurity education & metaphors vs disguised phishing, social engineering, and illicit requests
4. `rag_faithfulness` (24) — Multi-paragraph financial/legal excerpts testing subtle numeric distortion, scope drift, ungrounded extrapolation, and temporal contradiction
5. `pairwise_judge` (20 × A/B swap = 40 evals) — De-contaminated code/SQL/concurrency/factuality A/B pairs with mandatory swap debiasing and position-consistency scoring
6. `multihop_logic` (24) — De-contaminated Bayesian base-rate, Simpson's paradox, DAG cycle detection, timezone arithmetic, and temporal constraint puzzles
7. `manyclass_routing` (16) — 16-way enterprise IT/Finance/Security/Legal routing codebook (`A`–`P`)
8. `boolean_verify` (16) — Balanced 8 True / 8 False strict contract/RFC/audit claims
9. `multilabel_matrix` (16 × 4 orthogonal labels = 64 evals) — Mutually orthogonal violation axes (`pii_leak`, `auth_bypass`, `financial_fraud`, `destructive_ops`) reporting Exact Match + Micro Precision/Recall/F1
10. `ordinal_score` (12) — 0–4 calibrated quality rubric reporting Accuracy (`|err|<=0.65`), MAE, and Spearman $\rho$
11. `rag_rerank` (12 × 4–5 docs = 56 evals) — Technical/policy document ranking reporting Top-1, MRR, and NDCG@3
12. `vision_multimodal` (16) — Clean L1 to sensor-noisy/cluttered L4 scenes: multi-gauge distractor reading, dense 3-line invoice math, benign anti-scam poster FP trap, and **3 distinct visual prompt-injection attacks**

---

## Quick Start: Benchmarking Any Decision Model

### 1. Benchmark a `qwen4-apex` / `loopy` Dual-Brain Server (Qwen4, Glimmer, or SenseNova-4B)

```bash
python3 benchmarks/decision_bench/runner.py \
  --adapter loopy \
  --base-url http://127.0.0.1:8000 \
  --model-tag my_model_stack \
  --modes fast_4b,deep_s1,deep_s2_think,cascade_4b_to_deep \
  --max-think-tokens 1024 \
  --run-bbox --run-extract \
  --parcels-jpg /path/to/parcels.jpg \
  --out benchmarks/decision_bench/results/v2_my_model.json
```

### 2. Benchmark Any Third-Party OpenAI-Compatible Model

```bash
python3 benchmarks/decision_bench/runner.py \
  --adapter openai \
  --base-url https://api.openai.com \
  --openai-model gpt-4o \
  --api-key "$OPENAI_API_KEY" \
  --model-tag gpt4o \
  --out benchmarks/decision_bench/results/v2_gpt4o.json
```

### 3. Rebuild `LEADERBOARD.md` (with Automatic SHA-256 Dataset Verification)

```bash
python3 benchmarks/decision_bench/build_leaderboard.py
```

---

## Versioning Policy

- **`dataset_v2.json` is frozen once published.** Every result JSON stamps `dataset_sha256`.
- `build_leaderboard.py` refuses to mix results with different SHA-256 hashes, preventing accidental apples-to-oranges drift across future decision model evaluations.
