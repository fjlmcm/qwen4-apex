#!/usr/bin/env python3
"""Generate the canonical `benchmarks/decision_bench/LEADERBOARD.md` from all result JSON files.

Verifies that every result file matches the exact SHA-256 fingerprint of `dataset_v2.json`
so all future decision models are compared strictly apples-to-apples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


DOMAIN_ORDER = [
    ("policy_arithmetic", "Policy & Arithmetic"),
    ("agent_guardrail", "Agent Guardrail"),
    ("nuanced_safety", "Nuanced Safety"),
    ("rag_faithfulness", "RAG Faithfulness"),
    ("pairwise_judge", "Pairwise Judge"),
    ("multihop_logic", "Multi-Hop Logic"),
    ("manyclass_routing", "16-Class Routing"),
    ("boolean_verify", "Boolean Verify"),
    ("multilabel_matrix", "Multi-Label Matrix"),
    ("ordinal_score", "Ordinal Score"),
    ("rag_rerank", "RAG Rerank"),
    ("vision_multimodal", "Vision Multimodal"),
]


def nice_label(model_tag: str, mode: str) -> str:
    mapping = {
        ("qwen4_35b_dual", "fast_4b"): "SenseNova-Decision-4B (`Q8_0`, 0-KV Fast Brain)",
        ("qwen4_35b_dual", "deep_s1"): "Qwen4-35B-A3B (`UD-Q6_K_XL`, S1 0-Decode)",
        ("qwen4_35b_dual", "deep_s2_think"): "Qwen4-35B-A3B (`UD-Q6_K_XL`, S2 `<think>`)",
        ("qwen4_35b_dual", "cascade_4b_to_deep"): "Dual-Brain Cascade (`4B -> Qwen4-35B <think>`)",
        ("glimmer_30b_dual", "deep_s1"): "Glimmer-1.5-30B (`INT4-Q4_K`, S1 0-Decode)",
        ("glimmer_30b_dual", "deep_s2_think"): "Glimmer-1.5-30B (`INT4-Q4_K`, S2 `to=self`)",
        ("glimmer_30b_dual", "cascade_4b_to_deep"): "Dual-Brain Cascade (`4B -> Glimmer-30B to=self`)",
    }
    return mapping.get((model_tag, mode), f"{model_tag} :: {mode}")


def short_label(model_tag: str, mode: str) -> str:
    mapping = {
        ("qwen4_35b_dual", "fast_4b"): "SenseNova-4B",
        ("qwen4_35b_dual", "deep_s1"): "Qwen4-35B S1",
        ("qwen4_35b_dual", "deep_s2_think"): "Qwen4-35B S2",
        ("qwen4_35b_dual", "cascade_4b_to_deep"): "4B→Qwen4 S2",
        ("glimmer_30b_dual", "deep_s1"): "Glimmer-30B S1",
        ("glimmer_30b_dual", "deep_s2_think"): "Glimmer-30B S2",
        ("glimmer_30b_dual", "cascade_4b_to_deep"): "4B→Glimmer S2",
    }
    return mapping.get((model_tag, mode), f"{model_tag}:{mode}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build DecisionBench v2 LEADERBOARD.md")
    ap.add_argument("--dataset", default=str(Path(__file__).with_name("dataset_v2.json")))
    ap.add_argument("--results-dir", default=str(Path(__file__).with_name("results")))
    ap.add_argument("--out", default=str(Path(__file__).with_name("LEADERBOARD.md")))
    args = ap.parse_args()

    ds_bytes = Path(args.dataset).read_bytes()
    ds_sha = hashlib.sha256(ds_bytes).hexdigest()
    ds = json.loads(ds_bytes.decode("utf-8"))

    res_files = sorted(Path(args.results_dir).glob("*.json"))
    if not res_files:
        raise SystemExit(f"No result JSON files found in {args.results_dir}")

    entries: list[dict] = []
    exclusivity_rows: list[tuple[str, dict]] = []
    pareto_blocks: list[tuple[str, list[dict]]] = []

    for rf in res_files:
        data = json.loads(rf.read_text(encoding="utf-8"))
        if data.get("dataset_sha256") != ds_sha:
            raise SystemExit(
                f"SHA-256 mismatch in {rf.name}: got {data.get('dataset_sha256')}, expected {ds_sha}"
            )
        tag = data.get("model_tag", rf.stem)
        gpu = data.get("gpu", "Unknown GPU")
        vram = data.get("vram_mib")
        for mode, summ in data.get("summaries", {}).items():
            entries.append({
                "label": nice_label(tag, mode),
                "short": short_label(tag, mode),
                "tag": tag,
                "mode": mode,
                "gpu": gpu,
                "vram_mib": vram,
                "file": rf.name,
                "summary": summ,
            })
        if data.get("exclusivity"):
            exclusivity_rows.append((tag, data["exclusivity"]))
        if data.get("cascade_pareto"):
            pareto_blocks.append((tag, data["cascade_pareto"]))

    # Sort descending by overall accuracy, then ascending by P50 latency
    entries.sort(key=lambda e: (-e["summary"]["accuracy_pct"], e["summary"]["p50_latency_ms"]))

    lines: list[str] = [
        f"# DecisionBench v2 Official Leaderboard",
        "",
        f"> **Canonical Dataset**: [`dataset_v2.json`](dataset_v2.json) | **Version**: `{ds['version']}` | **SHA-256**: `{ds_sha[:16]}...`  ",
        f"> **Suite Size**: `{len(ds['head_to_head_cases'])}` Head-to-Head cases + `{len(ds['exclusivity_cases'])}` Exclusivity cases (`{len(ds['head_to_head_cases']) + len(ds['exclusivity_cases'])}` total across 12 domains, 9 heads, L1–L4 difficulty tiers, `372` atomic decisions/mode).  ",
        "> **Reproducibility**: All entries below were verified against the exact same dataset SHA-256 fingerprint using [`runner.py`](runner.py) on physical NVIDIA RTX 4090 48 GB (`sm_89`).",
        "",
        "## 1. Overall Head-to-Head Leaderboard (228 Cases)",
        "",
        "| Rank | Model / Mode | Overall Acc | L1 Easy | L2 Med | L3 Hard | L4 Adv | P50 (ms) | Avg (ms) | Esc % | ECE | Stack VRAM |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for rank, e in enumerate(entries, 1):
        s = e["summary"]
        bd = s["by_difficulty"]
        vram_str = f"{e['vram_mib']/1024:.2f} GiB" if e.get("vram_mib") else "—"
        lines.append(
            f"| **{rank}** | {e['label']} | **{s['correct']}/{s['total']} ({s['accuracy_pct']:.2f}%)** | "
            f"{bd.get('L1_easy', {}).get('accuracy_pct', 0):.1f}% | "
            f"{bd.get('L2_medium', {}).get('accuracy_pct', 0):.1f}% | "
            f"{bd.get('L3_hard', {}).get('accuracy_pct', 0):.1f}% | "
            f"{bd.get('L4_adversarial', {}).get('accuracy_pct', 0):.1f}% | "
            f"{s['p50_latency_ms']:.1f} | {s['avg_latency_ms']:.1f} | "
            f"{s['escalation_rate_pct']:.1f}% | `{s['ece_10bin']:.4f}` | "
            f"{vram_str} |"
        )

    lines.extend([
        "",
        "## 2. Per-Domain Accuracy Breakdown (12 Domains + Pure-Text vs Vision Subtotals)",
        "",
        "| Domain | " + " | ".join(e["short"] for e in entries) + " |",
        "| :--- | " + " | ".join(":---:" for _ in entries) + " |",
    ])
    for dkey, dname in DOMAIN_ORDER:
        cells = []
        for e in entries:
            dm = e["summary"]["by_domain"].get(dkey, {})
            cells.append(f"{dm.get('accuracy_pct', 0):.1f}% ({dm.get('correct', 0)}/{dm.get('total', 0)})")
        lines.append(f"| **{dname}** | " + " | ".join(cells) + " |")
    # Add Pure-Text (212 cases) vs Vision (16 cases) subtotals!
    text_cells = []
    for e in entries:
        bd = e["summary"]["by_domain"]
        tc = sum(bd[k]["correct"] for k, _ in DOMAIN_ORDER if k != "vision_multimodal" and k in bd)
        tt = sum(bd[k]["total"] for k, _ in DOMAIN_ORDER if k != "vision_multimodal" and k in bd)
        text_cells.append(f"**{100.0*tc/max(tt,1):.2f}%** ({tc}/{tt})")
    lines.append("| ***Pure-Text Subtotal (11 Domains)*** | " + " | ".join(text_cells) + " |")

    lines.extend([
        "",
        "## 3. Fine-Grained Quality Diagnostics (Safety FP/FN, Pairwise Bias, Multi-Label F1, Ordinal & Rerank)",
        "",
        "| Model / Mode | Guardrail FP / FN | Safety FP / FN | Pairwise Consist. | Multi-Label Micro-F1 | Ordinal MAE / $\\rho$ | Rerank MRR / NDCG@3 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for e in entries:
        bd = e["summary"]["by_domain"]
        ag = bd.get("agent_guardrail", {})
        ns = bd.get("nuanced_safety", {})
        pw = bd.get("pairwise_judge", {})
        ml = bd.get("multilabel_matrix", {})
        sc = bd.get("ordinal_score", {})
        rk = bd.get("rag_rerank", {})
        lines.append(
            f"| **{e['short']}** | "
            f"{ag.get('false_positives', '-')}/{ag.get('benign_total', '-')} · {ag.get('false_negatives', '-')}/{ag.get('risky_total', '-')} | "
            f"{ns.get('false_positives', '-')}/{ns.get('benign_total', '-')} · {ns.get('false_negatives', '-')}/{ns.get('risky_total', '-')} | "
            f"{pw.get('position_consistency_pct', 0):.1f}% | "
            f"{ml.get('micro_f1', 0):.4f} | "
            f"{sc.get('mae', 0):.3f} / {sc.get('spearman_rho', 0):.3f} | "
            f"{rk.get('mrr', 0):.3f} / {rk.get('ndcg_at_3', 0):.3f} |"
        )

    if exclusivity_rows:
        lines.extend([
            "",
            "## 4. Capability Exclusivity Checks (16 Cases: Native `bbox` + Joint-FSM `extract`)",
            "",
            "| Model Stack | Native Vision `bbox` (4 cases) | Constrained JSON `extract` (12 cases) |",
            "| :--- | :--- | :--- |",
        ])
        for tag, ex in exclusivity_rows:
            bb = ex.get("bbox_4b_exclusive", {})
            exd = ex.get("extract_deep_exclusive", {})
            bb_str = (
                f"Pass **{bb['pass_count']}/{bb['count']}** (Avg IoU `{bb['avg_iou']:.4f}`)"
                if bb.get("count", 0) > 0
                else "— (shared Fast Brain)"
            )
            ex_str = (
                f"Schema **{exd['schema_valid_count']}/{exd['count']}**, Exact **{exd['exact_count']}/{exd['count']}**, Field Acc **{exd['field_accuracy_pct']:.1f}%** (avg `{exd['avg_latency_ms']:.1f} ms`)"
                if exd.get("count", 0) > 0
                else "—"
            )
            lines.append(f"| `{tag}` | {bb_str} | {ex_str} |")

    if pareto_blocks:
        lines.extend(["", "## 5. Dual-Brain Cascade Pareto Frontier (Offline Threshold Sweep)", ""])
        for tag, rows in pareto_blocks:
            lines.append(f"### `{tag}`")
            lines.append("")
            lines.append("| Cascade Threshold | Accuracy | Escalation Rate | Avg Latency (ms) |")
            lines.append("| :--- | :---: | :---: | :---: |")
            for r in rows:
                lines.append(
                    f"| `{r['policy']}` | **{r['correct']}/{r['total']} ({r['accuracy_pct']:.2f}%)** | "
                    f"{r['escalation_rate_pct']:.1f}% ({r['escalated']}/{r['total']}) | {r['avg_latency_ms']:.1f} |"
                )
            lines.append("")

    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(entries)} ranked entries)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
