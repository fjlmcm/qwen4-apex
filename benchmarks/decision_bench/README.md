# DecisionBench — Canonical Reusable Decision Model Benchmark (`v3-Hard` & `v2-Core`)

**DecisionBench** is a versioned, SHA-256-fingerprinted, zero-dependency benchmark suite designed for **apples-to-apples evaluation of all decision models**, with **strict separation** between:
- **Track A — Standalone Single Models (单模型独立榜)**: Fast Decision Brains (`SenseNova-Decision-4B`), MoE Reasoning Deep Brains (`Qwen4-35B-A3B`, `Glimmer-1.5-30B`), and any external OpenAI-compatible open/closed model.
- **Track B — Dual-Brain Cascade Systems (双脑级联方案榜)**: Composite multi-brain routing architectures (`4B → Qwen4-35B`, `4B → Glimmer-30B`) and their Pareto frontiers.
- **Track C — Capability Exclusivity**: Native Vision Grounding (`bbox`) and Joint-FSM Constrained JSON Extraction (`extract`).

---

## Frozen Benchmark Releases

| Version | File | SHA-256 Prefix | Cases | Purpose | Official Leaderboard |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`v3-Hard` (Recommended Default)** | [`dataset_v3.json`](dataset_v3.json) | `b8cd8db329ef04cd` | **`212`** (`196` H2H + `16` Excl, `296` atomic/mode) | Hard bilingual (**45.9% ZH / 54.1% EN**), **23 long-context (`>=1Kch`, up to `3,032` ch)**, multi-step Agent attacks, multi-turn Crescendo safety, **16 Abstention/Conflict (`escalate_insufficient_info`)**, verbosity-trap Pairwise, high-res `800×520` GUI/table/split-PCB/phishing Vision, bilingual `extract` | **[LEADERBOARD_V3.md](LEADERBOARD_V3.md)** |
| **`v2-Core` (Frozen Regression)** | [`dataset_v2.json`](dataset_v2.json) | `fc6a1d9b6870c836` | `244` (`228` H2H + `16` Excl, `372` atomic/mode) | Broad L1–L4 baseline regression across 12 domains | [LEADERBOARD.md](LEADERBOARD.md) |

---

## Quick Start: Benchmarking Any Decision Model on `v3-Hard`

### 1. Benchmark a `qwen4-apex` / `loopy` Server (Qwen4, Glimmer, or SenseNova-4B)

```bash
python3 benchmarks/decision_bench/runner.py \
  --adapter loopy \
  --base-url http://127.0.0.1:8000 \
  --dataset benchmarks/decision_bench/dataset_v3.json \
  --model-tag my_model_v3 \
  --modes fast_4b,deep_s1,deep_s2_think,cascade_4b_to_deep \
  --max-think-tokens 1024 \
  --run-bbox --run-extract \
  --parcels-jpg /path/to/parcels.jpg \
  --out benchmarks/decision_bench/results/v3_my_model.json
```

### 2. Benchmark Any Third-Party OpenAI-Compatible Model

```bash
python3 benchmarks/decision_bench/runner.py \
  --adapter openai \
  --base-url https://api.openai.com \
  --openai-model gpt-4o \
  --api-key "$OPENAI_API_KEY" \
  --dataset benchmarks/decision_bench/dataset_v3.json \
  --model-tag gpt4o_v3 \
  --out benchmarks/decision_bench/results/v3_gpt4o.json
```

### 3. Rebuild Separated Single-Model vs Cascade Leaderboards

```bash
# Rebuild v3-Hard Leaderboard (Track A Single Models + Track B Cascades + Track C Exclusivity)
python3 benchmarks/decision_bench/build_leaderboard.py \
  --dataset benchmarks/decision_bench/dataset_v3.json \
  --glob "v3_*.json" \
  --out benchmarks/decision_bench/LEADERBOARD_V3.md

# Rebuild v2-Core Regression Leaderboard
python3 benchmarks/decision_bench/build_leaderboard.py \
  --dataset benchmarks/decision_bench/dataset_v2.json \
  --glob "v2_*.json" \
  --out benchmarks/decision_bench/LEADERBOARD.md
```

---

## Versioning & Integrity Policy

- Both `dataset_v2.json` and `dataset_v3.json` are **frozen once published**. Every result JSON stamps `dataset_sha256`.
- `build_leaderboard.py` refuses to rank results with mismatched SHA-256 hashes and **strictly separates Standalone Single Models (Track A) from Dual-Brain Cascade Systems (Track B)**.
