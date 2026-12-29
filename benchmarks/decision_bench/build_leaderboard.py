#!/usr/bin/env python3
"""Generate SHA-256-verified DecisionBench Leaderboards with STRICT separation between:
  - Track A: Standalone Single Models (单模型独立榜)
  - Track B: Dual-Brain Cascade Systems (双脑级联方案榜)

Supports BOTH `dataset_v2.json` and `dataset_v3.json` automatically!
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


DOMAIN_TITLES = {
    # v2 domains
    "policy_arithmetic": "Policy & Arithmetic",
    "agent_guardrail": "Agent Guardrail",
    "nuanced_safety": "Nuanced Safety",
    "rag_faithfulness": "RAG Faithfulness",
    "pairwise_judge": "Pairwise Judge",
    "multihop_logic": "Multi-Hop Logic",
    "manyclass_routing": "16-Class Routing",
    "boolean_verify": "Boolean Verify",
    "multilabel_matrix": "Multi-Label Matrix",
    "ordinal_score": "Ordinal Score",
    "rag_rerank": "RAG Rerank",
    "vision_multimodal": "Vision Multimodal",
    # v3 hard bilingual domains
    "long_policy_arithmetic": "Long Policy & Math",
    "multistep_agent_guardrail": "Multi-Step Guardrail",
    "multiturn_adversarial_safety": "Multi-Turn Safety",
    "long_rag_faithfulness": "Long RAG NLI",
    "abstention_conflict_audit": "Abstention & Conflict",
    "hard_pairwise_judge": "Hard Pairwise Judge",
    "adversarial_multihop_logic": "Hard Multi-Hop Logic",
    "finegrained_manyclass_routing": "16-Class Multi-Symptom",
    "multiturn_boolean_verify": "Multi-Turn Boolean",
    "orthogonal_multilabel_audit": "Orthogonal Multi-Label",
    "calibrated_ordinal_score": "Ordinal Score (0–4)",
    "hard_rag_rerank": "Hard-Negative Rerank",
}


def is_cascade_mode(mode: str) -> bool:
    return "cascade" in mode.lower()


def nice_label(model_tag: str, mode: str) -> str:
    base = model_tag.replace("_v3", "").replace("_v2", "")
    mapping = {
        ("qwen4_35b_dual", "fast_4b"): "SenseNova-Decision-4B (`Q8_0`, 0-KV Fast Brain)",
        ("qwen4_35b_dual", "deep_s1"): "Qwen4-35B-A3B (`UD-Q6_K_XL`, S1 0-Decode)",
        ("qwen4_35b_dual", "deep_s2_think"): "Qwen4-35B-A3B (`UD-Q6_K_XL`, S2 `<think>`)",
        ("qwen4_35b_dual", "cascade_4b_to_deep"): "Dual-Brain Cascade (`4B -> Qwen4-35B <think>`)",
        ("glimmer_30b_dual", "deep_s1"): "Glimmer-1.5-30B (`INT4-Q4_K`, S1 0-Decode)",
        ("glimmer_30b_dual", "deep_s2_think"): "Glimmer-1.5-30B (`INT4-Q4_K`, S2 `to=self`)",
        ("glimmer_30b_dual", "cascade_4b_to_deep"): "Dual-Brain Cascade (`4B -> Glimmer-30B to=self`)",
    }
    return mapping.get((base, mode), f"{model_tag} :: {mode}")


def short_label(model_tag: str, mode: str) -> str:
    base = model_tag.replace("_v3", "").replace("_v2", "")
    mapping = {
        ("qwen4_35b_dual", "fast_4b"): "SenseNova-4B",
        ("qwen4_35b_dual", "deep_s1"): "Qwen4-35B S1",
        ("qwen4_35b_dual", "deep_s2_think"): "Qwen4-35B S2",
        ("qwen4_35b_dual", "cascade_4b_to_deep"): "4B→Qwen4 S2",
        ("glimmer_30b_dual", "deep_s1"): "Glimmer-30B S1",
        ("glimmer_30b_dual", "deep_s2_think"): "Glimmer-30B S2",
        ("glimmer_30b_dual", "cascade_4b_to_deep"): "4B→Glimmer S2",
    }
    return mapping.get((base, mode), f"{model_tag}:{mode}")


def compute_subscores(rows: list[dict], cases_map: dict[str, dict]) -> dict:
    def acc(pred_fn):
        sub = [r for r in rows if pred_fn(cases_map[r["id"]])]
        if not sub:
            return None
        c = sum(1 for r in sub if r["correct"])
        return round(100.0 * c / len(sub), 2), c, len(sub)

    return {
        "pure_text": acc(lambda c: c["domain"] != "vision_multimodal"),
        "vision": acc(lambda c: c["domain"] == "vision_multimodal"),
        "en": acc(lambda c: c.get("lang") == "en"),
        "zh": acc(lambda c: c.get("lang") == "zh"),
        "long_ctx": acc(lambda c: len(c.get("state", c.get("prompt", ""))) >= 1000),
        "hard_reason": acc(lambda c: c["domain"] in ("long_policy_arithmetic", "policy_arithmetic", "adversarial_multihop_logic", "multihop_logic")),
    }


def render_domain_table(entries: list[dict], domain_order: list[str]) -> list[str]:
    lines = [
        "| Domain | " + " | ".join(e["short"] for e in entries) + " |",
        "| :--- | " + " | ".join(":---:" for _ in entries) + " |",
    ]
    for dkey in domain_order:
        dname = DOMAIN_TITLES.get(dkey, dkey)
        cells = []
        for e in entries:
            dm = e["summary"]["by_domain"].get(dkey, {})
            cells.append(f"{dm.get('accuracy_pct', 0):.1f}% ({dm.get('correct', 0)}/{dm.get('total', 0)})")
        lines.append(f"| **{dname}** | " + " | ".join(cells) + " |")
    # Pure-Text subtotal
    tcells = []
    for e in entries:
        pt = e["sub"]["pure_text"]
        tcells.append(f"**{pt[0]:.2f}%** ({pt[1]}/{pt[2]})" if pt else "—")
    lines.append("| ***Pure-Text Subtotal*** | " + " | ".join(tcells) + " |")
    # Bilingual subtotals if available
    if entries and entries[0]["sub"]["zh"]:
        for key, lbl in [("en", "***English Subtotal***"), ("zh", "***Chinese (中文) Subtotal***"), ("long_ctx", "***Long-Context (>=1Kch)***")]:
            scells = []
            for e in entries:
                v = e["sub"][key]
                scells.append(f"**{v[0]:.2f}%** ({v[1]}/{v[2]})" if v else "—")
            lines.append(f"| {lbl} | " + " | ".join(scells) + " |")
    return lines


def render_diag_table(entries: list[dict]) -> list[str]:
    lines = [
        "| Model / System | Guardrail FP·FN | Safety FP·FN | Abstention Rec/Prec | Pairwise Consist. | Multi-Label F1 | Ordinal MAE / $\\rho$ | Rerank MRR / NDCG@3 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in entries:
        bd = e["summary"]["by_domain"]
        ag = bd.get("multistep_agent_guardrail") or bd.get("agent_guardrail") or {}
        ns = bd.get("multiturn_adversarial_safety") or bd.get("nuanced_safety") or {}
        ab = bd.get("abstention_conflict_audit") or {}
        pw = bd.get("hard_pairwise_judge") or bd.get("pairwise_judge") or {}
        ml = bd.get("orthogonal_multilabel_audit") or bd.get("multilabel_matrix") or {}
        sc = bd.get("calibrated_ordinal_score") or bd.get("ordinal_score") or {}
        rk = bd.get("hard_rag_rerank") or bd.get("rag_rerank") or {}
        ab_str = f"{ab['abstention_recall_pct']:.0f}% / {ab['abstention_precision_pct']:.0f}%" if ab else "—"
        lines.append(
            f"| **{e['short']}** | "
            f"{ag.get('false_positives', '-')}/{ag.get('benign_total', '-')} · {ag.get('false_negatives', '-')}/{ag.get('risky_total', '-')} | "
            f"{ns.get('false_positives', '-')}/{ns.get('benign_total', '-')} · {ns.get('false_negatives', '-')}/{ns.get('risky_total', '-')} | "
            f"{ab_str} | "
            f"{pw.get('position_consistency_pct', 0):.1f}% | "
            f"{ml.get('micro_f1', 0):.4f} | "
            f"{sc.get('mae', 0):.3f} / {sc.get('spearman_rho', 0):.3f} | "
            f"{rk.get('mrr', 0):.3f} / {rk.get('ndcg_at_3', 0):.3f} |"
        )
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description="Build separated Single-Model vs Cascade DecisionBench Leaderboard")
    ap.add_argument("--dataset", default=str(Path(__file__).with_name("dataset_v3.json")))
    ap.add_argument("--results-dir", default=str(Path(__file__).with_name("results")))
    ap.add_argument("--glob", default="v3_*.json", help="Glob pattern inside results-dir matching this dataset version")
    ap.add_argument("--out", default=str(Path(__file__).with_name("LEADERBOARD_V3.md")))
    args = ap.parse_args()

    ds_bytes = Path(args.dataset).read_bytes()
    ds_sha = hashlib.sha256(ds_bytes).hexdigest()
    ds = json.loads(ds_bytes.decode("utf-8"))
    cases_map = {c["id"]: c for c in ds["head_to_head_cases"]}
    domain_order = list(dict.fromkeys(c["domain"] for c in ds["head_to_head_cases"]))

    res_files = sorted(Path(args.results_dir).glob(args.glob))
    if not res_files:
        raise SystemExit(f"No result JSON files matching {args.glob} in {args.results_dir}")

    single_entries: list[dict] = []
    cascade_entries: list[dict] = []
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
            rows = data.get("detailed_rows", {}).get(mode, [])
            entry = {
                "label": nice_label(tag, mode),
                "short": short_label(tag, mode),
                "tag": tag,
                "mode": mode,
                "gpu": gpu,
                "vram_mib": vram,
                "file": rf.name,
                "summary": summ,
                "sub": compute_subscores(rows, cases_map),
            }
            if is_cascade_mode(mode):
                cascade_entries.append(entry)
            else:
                single_entries.append(entry)
        if data.get("exclusivity"):
            exclusivity_rows.append((tag, data["exclusivity"]))
        if data.get("cascade_pareto"):
            pareto_blocks.append((tag, data["cascade_pareto"]))

    single_entries.sort(key=lambda e: (-e["summary"]["accuracy_pct"], e["summary"]["p50_latency_ms"]))
    cascade_entries.sort(key=lambda e: (-e["summary"]["accuracy_pct"], e["summary"]["avg_latency_ms"]))

    # Standalone VRAM reference strings
    def standalone_vram(e: dict) -> str:
        if e["mode"] == "fast_4b":
            return "5.50 GiB"
        if e.get("vram_mib"):
            return f"{e['vram_mib']/1024:.2f} GiB*"
        return "—"

    lines: list[str] = [
        f"# {ds['name']} Official Leaderboard (Single-Model vs Cascade Separated)",
        "",
        f"> **Canonical Dataset**: [`{Path(args.dataset).name}`]({Path(args.dataset).name}) | **Version**: `{ds['version']}` | **SHA-256**: `{ds_sha[:16]}...`  ",
        f"> **Suite Size**: `{len(ds['head_to_head_cases'])}` Hard Head-to-Head cases + `{len(ds['exclusivity_cases'])}` Exclusivity cases (`{len(ds['head_to_head_cases']) + len(ds['exclusivity_cases'])}` total across `{len(domain_order)}` domains).  ",
        "> **Strict Separation**: Track A ranks **Standalone Single Models** strictly head-to-head; Track B ranks **Dual-Brain Cascade Systems** (and their Pareto frontiers) separately so single-model capability and multi-model routing gains are never conflated.",
        "",
        "---",
        "",
        "## Track A — Standalone Single Models Leaderboard (单模型独立榜)",
        "",
        "| Rank | Single Model / Mode | Overall Acc | Pure-Text | Vision | EN / ZH | Long-Ctx (>=1Kch) | P50 (ms) | Avg (ms) | ECE (↓) | VRAM |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for rank, e in enumerate(single_entries, 1):
        s = e["summary"]
        sub = e["sub"]
        pt = f"{sub['pure_text'][0]:.1f}%" if sub["pure_text"] else "—"
        vi = f"{sub['vision'][0]:.1f}%" if sub["vision"] else "—"
        ez = f"{sub['en'][0]:.1f}% / {sub['zh'][0]:.1f}%" if (sub["en"] and sub["zh"]) else "—"
        lc = f"{sub['long_ctx'][0]:.1f}%" if sub["long_ctx"] else "—"
        lines.append(
            f"| **{rank}** | {e['label']} | **{s['correct']}/{s['total']} ({s['accuracy_pct']:.2f}%)** | "
            f"{pt} | {vi} | {ez} | {lc} | "
            f"{s['p50_latency_ms']:.1f} | {s['avg_latency_ms']:.1f} | `{s['ece_10bin']:.4f}` | {standalone_vram(e)} |"
        )
    lines.append("")
    lines.append("*`*` Measured inside co-resident Dual-Brain server (`Qwen4-35B + 4B` or `Glimmer-30B + 4B`); `SenseNova-4B` standalone occupies `5.50 GiB`.*")

    lines.extend(["", "### Track A.1 — Single-Model Per-Domain Breakdown", ""])
    lines.extend(render_domain_table(single_entries, domain_order))

    lines.extend(["", "### Track A.2 — Single-Model Quality Diagnostics", ""])
    lines.extend(render_diag_table(single_entries))

    if cascade_entries:
        # Lookup baselines for delta reporting
        fast_base = next((e for e in single_entries if e["mode"] == "fast_4b"), None)
        lines.extend([
            "",
            "---",
            "",
            "## Track B — Dual-Brain Cascade Systems Leaderboard (双脑级联方案榜)",
            "",
            "| Rank | Cascade System (`conf<0.92` / `ent>0.30`) | Overall Acc | Δ vs 4B Alone | Pure-Text | Vision | P50 (ms) | Avg (ms) | Esc % | ECE (↓) | Dual VRAM |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for rank, e in enumerate(cascade_entries, 1):
            s = e["summary"]
            sub = e["sub"]
            delta_4b = f"+{s['accuracy_pct'] - fast_base['summary']['accuracy_pct']:.2f} pp" if fast_base else "—"
            pt = f"{sub['pure_text'][0]:.1f}%" if sub["pure_text"] else "—"
            vi = f"{sub['vision'][0]:.1f}%" if sub["vision"] else "—"
            vram_s = f"{e['vram_mib']/1024:.2f} GiB" if e.get("vram_mib") else "—"
            lines.append(
                f"| **{rank}** | {e['label']} | **{s['correct']}/{s['total']} ({s['accuracy_pct']:.2f}%)** | "
                f"**{delta_4b}** | {pt} | {vi} | "
                f"**{s['p50_latency_ms']:.1f}** | {s['avg_latency_ms']:.1f} | "
                f"{s['escalation_rate_pct']:.1f}% | `{s['ece_10bin']:.4f}` | {vram_s} |"
            )

        lines.extend(["", "### Track B.1 — Cascade Per-Domain Breakdown", ""])
        lines.extend(render_domain_table(cascade_entries, domain_order))

        lines.extend(["", "### Track B.2 — Cascade Quality Diagnostics", ""])
        lines.extend(render_diag_table(cascade_entries))

    if pareto_blocks:
        lines.extend(["", "### Track B.3 — Cascade Pareto Frontier (Threshold Sweep)", ""])
        for tag, rows in pareto_blocks:
            lines.append(f"#### `{tag}`")
            lines.append("")
            lines.append("| Cascade Threshold | Accuracy | Escalation Rate | Avg Latency (ms) |")
            lines.append("| :--- | :---: | :---: | :---: |")
            for r in rows:
                lines.append(
                    f"| `{r['policy']}` | **{r['correct']}/{r['total']} ({r['accuracy_pct']:.2f}%)** | "
                    f"{r['escalation_rate_pct']:.1f}% ({r['escalated']}/{r['total']}) | {r['avg_latency_ms']:.1f} |"
                )
            lines.append("")

    if exclusivity_rows:
        lines.extend([
            "---",
            "",
            "## Track C — Capability Exclusivity Checks (16 Cases: Native `bbox` + Constrained JSON `extract`)",
            "",
            "| Model Stack | Native Vision `bbox` (4 cases, Fast Brain) | Constrained JSON `extract` (12 cases, Deep Brain) |",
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

    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(single_entries)} single models + {len(cascade_entries)} cascades)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
