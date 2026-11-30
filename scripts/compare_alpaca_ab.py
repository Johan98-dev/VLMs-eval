#!/usr/bin/env python3
"""Compare ALPaCA Baseline (legacy_topk24) vs Stratified512 (v2) results.

Reads summary JSON files from results/stage1_vqa/ and results/stage2_caption/
and outputs a consolidated side-by-side comparison table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.paths import ProjectPaths


def load_json(p: Path) -> Optional[Dict[str, Any]]:
    if not p.is_file():
        return None
    try:
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def format_delta(v2: float, v1: float, is_pct: bool = False) -> str:
    diff = v2 - v1
    sign = "+" if diff > 0 else ""
    if is_pct:
        return f"{sign}{diff:.2f}%"
    return f"{sign}{diff:.4f}"


def compare_stage2_caption(paths: ProjectPaths, cohorts=("cptac", "tcga_stratified152", "histai")) -> None:
    results_dir = paths.results_dir / "stage2_caption"
    print("\n" + "=" * 92)
    print("STAGE 2 CAPTIONING: ALPaCA v1 (legacy_topk24) vs v2 (stratified512)")
    print("=" * 92)

    found_any = False
    metrics_to_show = [
        ("BLEU-1", "bleu_1"),
        ("BLEU-4", "bleu_4"),
        ("ROUGE-1", "rouge_1"),
        ("ROUGE-L", "rouge_l"),
        ("METEOR", "meteor"),
        ("CIDEr", "cider"),
        ("BERTScore-F1", "bertscore_f1"),
    ]

    for cohort in cohorts:
        # Check potential summary filenames
        cand_v1 = [
            results_dir / f"alpaca_{cohort}_summary.json",
            results_dir / f"alpaca_{cohort}_all38_summary.json",
            results_dir / f"alpaca_{cohort}_full_summary.json",
        ]
        cand_v2 = [
            results_dir / f"alpaca_stratified512_{cohort}_summary.json",
            results_dir / f"alpaca_stratified512_{cohort}_all38_summary.json",
            results_dir / f"alpaca_stratified512_{cohort}_full_summary.json",
        ]

        v1_path = next((p for p in cand_v1 if p.is_file()), None)
        v2_path = next((p for p in cand_v2 if p.is_file()), None)

        if not v1_path and not v2_path:
            continue

        found_any = True
        print(f"\nCohort: {cohort.upper()}")
        print(f"  v1 Summary: {v1_path.name if v1_path else '[Not found]'}")
        print(f"  v2 Summary: {v2_path.name if v2_path else '[Not evaluated yet]'}")

        v1_data = load_json(v1_path) if v1_path else None
        v2_data = load_json(v2_path) if v2_path else None

        v1_metrics = v1_data.get("metrics", {}) if v1_data else {}
        v2_metrics = v2_data.get("metrics", {}) if v2_data else {}

        print("-" * 72)
        print(f"{'Metric':<18} | {'v1 (legacy_topk24)':<18} | {'v2 (stratified512)':<18} | {'Delta':<12}")
        print("-" * 72)

        for name, key in metrics_to_show:
            val1 = v1_metrics.get(key)
            val2 = v2_metrics.get(key)

            str1 = f"{val1:.4f}" if isinstance(val1, (int, float)) else "N/A"
            str2 = f"{val2:.4f}" if isinstance(val2, (int, float)) else "Pending"
            delta = (
                format_delta(float(val2), float(val1))
                if isinstance(val1, (int, float)) and isinstance(val2, (int, float))
                else "-"
            )
            print(f"{name:<18} | {str1:<18} | {str2:<18} | {delta:<12}")

    if not found_any:
        print("No Stage 2 ALPaCA summary files found under results/stage2_caption/.")


def compare_stage1_vqa(paths: ProjectPaths, cohorts=("cptac", "bcnb", "tcga", "histai")) -> None:
    results_dir = paths.results_dir / "stage1_vqa"
    print("\n" + "=" * 92)
    print("STAGE 1 VQA: ALPaCA v1 (legacy_topk24) vs v2 (stratified512)")
    print("=" * 92)

    found_any = False
    for cohort in cohorts:
        cand_v1 = [
            results_dir / f"alpaca_{cohort}_full_summary.json",
            results_dir / f"alpaca_{cohort}_pilot20_summary.json",
            results_dir / f"alpaca_{cohort}_summary.json",
        ]
        cand_v2 = [
            results_dir / f"alpaca_stratified512_{cohort}_full_summary.json",
            results_dir / f"alpaca_stratified512_{cohort}_pilot20_summary.json",
            results_dir / f"alpaca_stratified512_{cohort}_summary.json",
        ]

        v1_path = next((p for p in cand_v1 if p.is_file()), None)
        v2_path = next((p for p in cand_v2 if p.is_file()), None)

        if not v1_path and not v2_path:
            continue

        found_any = True
        print(f"\nCohort: {cohort.upper()}")
        print(f"  v1 Summary: {v1_path.name if v1_path else '[Not found]'}")
        print(f"  v2 Summary: {v2_path.name if v2_path else '[Not evaluated yet]'}")

        v1_data = load_json(v1_path) if v1_path else None
        v2_data = load_json(v2_path) if v2_path else None

        v1_metrics = v1_data.get("metrics", {}) if v1_data else {}
        v2_metrics = v2_data.get("metrics", {}) if v2_data else {}

        print("-" * 72)
        print(f"{'Metric':<22} | {'v1 (legacy_topk24)':<18} | {'v2 (stratified512)':<18} | {'Delta':<12}")
        print("-" * 72)

        for name, key in [
            ("Overall Accuracy", "overall_accuracy"),
            ("Multiple Choice Acc", "mc_accuracy"),
            ("Binary (Yes/No) Acc", "binary_accuracy"),
        ]:
            val1 = v1_metrics.get(key)
            val2 = v2_metrics.get(key)

            str1 = f"{val1 * 100:.2f}%" if isinstance(val1, (int, float)) else "N/A"
            str2 = f"{val2 * 100:.2f}%" if isinstance(val2, (int, float)) else "Pending"
            delta = (
                format_delta(float(val2) * 100, float(val1) * 100, is_pct=True)
                if isinstance(val1, (int, float)) and isinstance(val2, (int, float))
                else "-"
            )
            print(f"{name:<22} | {str1:<18} | {str2:<18} | {delta:<12}")

    if not found_any:
        print("No Stage 1 ALPaCA summary files found under results/stage1_vqa/.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["1", "2", "all"], default="all", help="Evaluation stage to compare."
    )
    args = parser.parse_args()

    paths = ProjectPaths()
    if args.stage in ("2", "all"):
        compare_stage2_caption(paths)
    if args.stage in ("1", "all"):
        compare_stage1_vqa(paths)

    print("\n" + "=" * 92 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
