#!/usr/bin/env python3
"""ALPaCA author demo parity verification script.

Runs ALPaCAAdapter against the official ZeyuGaoAi/ALPaCA reference sample set
(`demo/slides_sample.csv`) using the official 40-slide pre-extracted CONCH
features (`sample_features/`). Evaluates closed-ended Multiple Choice (close-mc)
and True/False (close-tf) questions directly against the author's ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.alpaca import ALPaCAAdapter
from src.utils.paths import ProjectPaths


def extract_choice(pred_text: str, mode: str) -> str:
    """Extract standard letter (A-D) or boolean (Yes/No) from raw model output."""
    cleaned = pred_text.strip()
    if mode == "close-tf":
        # Check Yes/No
        match = re.search(r"\b(yes|no)\b", cleaned, re.IGNORECASE)
        if match:
            return match.group(1).capitalize()
        return cleaned[:10]

    # close-mc: extract single option letter
    # 1. Exact match / single letter
    if len(cleaned) == 1 and cleaned.upper() in "ABCD":
        return cleaned.upper()
    # 2. Leading letter like "B." or "B:" or "(B)"
    lead_match = re.match(r"^\(?([A-D])[\).:]", cleaned, re.IGNORECASE)
    if lead_match:
        return lead_match.group(1).upper()
    # 3. Word search
    word_match = re.search(r"\b([A-D])\b", cleaned)
    if word_match:
        return word_match.group(1).upper()
    return cleaned[:10]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--slides-csv",
        type=Path,
        default=None,
        help="Path to author slides_sample.csv (default: Models/ALPaCA/repo/demo/slides_sample.csv).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device to run inference on (default: cuda:0).",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="alpaca_author_demo_parity",
        help="Filename prefix for output JSON and JSONL under results/stage1_vqa/.",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="stratified512",
        choices=["stratified512", "legacy_topk24"],
        help="Feature extraction/caching strategy (default: stratified512).",
    )
    args = parser.parse_args()

    paths = ProjectPaths()
    slides_csv = args.slides_csv or (
        paths.alpaca_repo_dir / "demo" / "slides_sample.csv"
    )
    if not slides_csv.is_file():
        raise FileNotFoundError(f"Missing slides_sample.csv at {slides_csv}")

    results_dir = paths.results_dir / "stage1_vqa"
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / f"{args.output_prefix}_predictions.jsonl"
    summary_path = results_dir / f"{args.output_prefix}_summary.json"

    print(f"Loading author sample CSV: {slides_csv}")
    samples: List[Dict[str, Any]] = []
    with slides_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            mode = row.get("mode", "").strip()
            if mode not in ("close-mc", "close-tf"):
                continue
            samples.append(
                {
                    "sample_idx": idx,
                    "slide_id": row["slide_id"].strip(),
                    "dataset": row.get("dataset", "TCGA").strip(),
                    "question": row["question"].strip(),
                    "ground_truth": row["answer"].strip(),
                    "mode": mode,
                    "slide_url": row.get("slide_url", "").strip(),
                }
            )

    print(f"Selected {len(samples)} closed-ended author samples (MC & TF).")

    print(f"\nInitializing ALPaCAAdapter (strategy={args.strategy})...")
    adapter = ALPaCAAdapter(paths=paths, device=args.device, strategy=args.strategy)
    adapter.load()

    records: List[Dict[str, Any]] = []
    correct_count = 0

    print(f"\nRunning parity evaluation across {len(samples)} samples...")
    t_start = time.time()

    with jsonl_path.open("w", encoding="utf-8") as jsonl_file:
        for i, s in enumerate(samples, 1):
            t0 = time.time()
            payload = adapter._get_slide_features(
                slide_id=s["slide_id"], cohort=s["dataset"]
            )
            raw_pred = adapter.generate_answer(
                question=s["question"],
                mode=s["mode"],
                slide_payload=payload,
                max_new_tokens=16,
                do_sample=False,
                repetition_penalty=1.0,
            )
            elapsed = time.time() - t0

            extracted = extract_choice(raw_pred, mode=s["mode"])
            gt = s["ground_truth"].strip()
            if s["mode"] == "close-tf":
                is_correct = extracted.lower() == gt.lower()
            else:
                is_correct = extracted.upper() == gt.upper()

            if is_correct:
                correct_count += 1

            record = {
                "sample_idx": s["sample_idx"],
                "slide_id": s["slide_id"],
                "dataset": s["dataset"],
                "mode": s["mode"],
                "question": s["question"],
                "ground_truth": gt,
                "raw_prediction": raw_pred,
                "extracted_prediction": extracted,
                "is_correct": is_correct,
                "latency_sec": round(elapsed, 3),
            }
            records.append(record)
            jsonl_file.write(json.dumps(record) + "\n")
            jsonl_file.flush()

            status_sym = "✅" if is_correct else "❌"
            print(
                f"[{i:02d}/{len(samples):02d}] {status_sym} "
                f"Slide: {s['slide_id'][:20]}... | Mode: {s['mode']} | "
                f"GT: {gt} | Pred: {extracted} (Raw: {raw_pred!r}) | {elapsed:.2f}s"
            )

    total_time = time.time() - t_start
    total = len(records)
    acc = correct_count / total if total > 0 else 0.0

    # Stratified breakdown
    by_mode: Dict[str, Dict[str, Any]] = {}
    for m in ("close-mc", "close-tf"):
        subset = [r for r in records if r["mode"] == m]
        c = sum(1 for r in subset if r["is_correct"])
        t = len(subset)
        by_mode[m] = {
            "correct": c,
            "total": t,
            "accuracy": round(c / t if t > 0 else 0.0, 4),
        }

    by_dataset: Dict[str, Dict[str, Any]] = {}
    for d in sorted(set(r["dataset"] for r in records)):
        subset = [r for r in records if r["dataset"] == d]
        c = sum(1 for r in subset if r["is_correct"])
        t = len(subset)
        by_dataset[d] = {
            "correct": c,
            "total": t,
            "accuracy": round(c / t if t > 0 else 0.0, 4),
        }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_samples": total,
        "correct_samples": correct_count,
        "overall_accuracy": round(acc, 4),
        "total_runtime_seconds": round(total_time, 2),
        "by_mode": by_mode,
        "by_dataset": by_dataset,
        "model_metadata": adapter.metadata(),
        "predictions_file": str(jsonl_path),
    }

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("ALPaCA AUTHOR DEMO PARITY VERIFICATION SUMMARY")
    print("=" * 60)
    print(f"Total Samples Evaluated: {total}")
    print(f"Overall Accuracy:        {correct_count}/{total} ({acc * 100:.2f}%)")
    print(f"Total Runtime:           {total_time:.2f}s ({total_time / total:.2f}s / sample)")
    print("\nBreakdown by Question Mode:")
    for m, stats in by_mode.items():
        print(f"  {m:<12}: {stats['correct']:>2}/{stats['total']:<2} ({stats['accuracy'] * 100:.2f}%)")
    print("\nBreakdown by Cohort / Dataset:")
    for d, stats in by_dataset.items():
        print(f"  {d:<12}: {stats['correct']:>2}/{stats['total']:<2} ({stats['accuracy'] * 100:.2f}%)")
    print("=" * 60)
    print(f"Summary written to:     {summary_path}")
    print(f"Predictions written to: {jsonl_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
