#!/usr/bin/env python3
"""Pre-extract 3-scale CONCH + GMM features for ALPaCA on CPTAC and TCGA unseen cohorts."""

import argparse
from pathlib import Path
import sys
import time
from typing import List, Tuple

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.feature_extractor import ALPaCAConchFeatureExtractor
from src.utils.paths import ProjectPaths


def _get_feat_subfolder(strategy: str) -> str:
    return "ALPaCA_CONCH_stratified512" if strategy == "stratified512" else "ALPaCA_CONCH"


def get_cptac_targets(
    paths: ProjectPaths, strategy: str = "stratified512", overwrite: bool = False
) -> List[Tuple[str, str, Path]]:
    cptac_df = pd.read_csv(paths.datasets_dir / "CPTAC" / "SlideBench-Caption-CPTAC.csv")
    wsi_dir = paths.datasets_dir / "CPTAC" / "WSI"
    feat_dir = paths.datasets_dir / "CPTAC" / "Feat" / _get_feat_subfolder(strategy)
    feat_dir.mkdir(parents=True, exist_ok=True)

    targets: List[Tuple[str, str, Path]] = []
    for _, row in cptac_df.iterrows():
        s = row["Slide"]
        tumor = row["Tumor"]
        pt_path = feat_dir / f"{s}.pt"
        if overwrite or not pt_path.exists():
            wsi_path = wsi_dir / tumor / f"{s}.svs"
            if not wsi_path.exists():
                wsi_path = wsi_dir / f"{s}.svs"
            if wsi_path.exists():
                targets.append((s, tumor, wsi_path))
    return targets


def get_tcga_unseen_targets(
    paths: ProjectPaths, strategy: str = "stratified512", overwrite: bool = False
) -> List[Tuple[str, str, Path]]:
    csv_path = paths.datasets_dir / "TCGA" / "SlideBench-Caption-TCGA-unseen-alpaca.csv"
    tcga_df = pd.read_csv(csv_path)
    tcga_dir = paths.datasets_dir / "TCGA"
    feat_dir = tcga_dir / "Feat" / _get_feat_subfolder(strategy)
    feat_dir.mkdir(parents=True, exist_ok=True)

    wsi_dirs = [
        tcga_dir / "WSI_unseen_alpaca",
        tcga_dir / "WSI_unseen_mllm",
        tcga_dir / "WSI",
    ]

    targets: List[Tuple[str, str, Path]] = []
    for _, row in tcga_df.iterrows():
        s = row["Slide"]
        tumor = row["Tumor"]
        pt_path = feat_dir / f"{s}.pt"
        if overwrite or not pt_path.exists():
            found_wsi: Path | None = None
            for base in wsi_dirs:
                cand = base / tumor / f"{s}.svs"
                if cand.exists():
                    found_wsi = cand
                    break
                cand2 = base / f"{s}.svs"
                if cand2.exists():
                    found_wsi = cand2
                    break
            if found_wsi:
                targets.append((s, tumor, found_wsi))
    return targets


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-extract ALPaCA CONCH+GMM features.")
    parser.add_argument("--cohort", choices=["CPTAC", "TCGA_UNSEEN", "ALL"], default="CPTAC")
    parser.add_argument(
        "--strategy",
        choices=["stratified512", "legacy_topk24"],
        default="stratified512",
        help="ALPaCA patch sampling strategy (default: stratified512).",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract and overwrite existing cached .pt feature files.",
    )
    args = parser.parse_args()

    paths = ProjectPaths()
    extractor = ALPaCAConchFeatureExtractor(paths=paths, device=args.device, strategy=args.strategy)

    tasks: List[Tuple[str, str, Path, str]] = []
    if args.cohort in ("CPTAC", "ALL"):
        for s, tumor, wsi in get_cptac_targets(paths, strategy=args.strategy, overwrite=args.overwrite):
            tasks.append((s, tumor, wsi, "CPTAC"))
    if args.cohort in ("TCGA_UNSEEN", "ALL"):
        for s, tumor, wsi in get_tcga_unseen_targets(paths, strategy=args.strategy, overwrite=args.overwrite):
            tasks.append((s, tumor, wsi, "TCGA"))

    print(
        f"=== ALPaCA Feature Pre-Extraction [strategy={args.strategy}] "
        f"({len(tasks)} slides pending) on {args.device} ==="
    )
    if not tasks:
        print("All features are already extracted and cached.")
        return 0

    for idx, (slide_id, tumor, wsi_path, cohort) in enumerate(tqdm(tasks, desc="Extracting features"), 1):
        t0 = time.time()
        try:
            extractor.extract_or_load(
                slide_id=slide_id,
                cohort=cohort,
                wsi_path=wsi_path,
                strategy=args.strategy,
                force_reextract=args.overwrite,
            )
            dur = time.time() - t0
            print(f"  [{idx}/{len(tasks)}] {cohort}/{tumor}/{slide_id} extracted in {dur:.1f}s")
        except Exception as e:
            print(f"  [ERROR] {cohort}/{tumor}/{slide_id}: {e}")

    print("\nFeature extraction completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
