#!/usr/bin/env python3
"""Download the 35 held-out TCGA WSIs unseen by ALPaCA from NCI GDC API."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.paths import ProjectPaths

GDC_DATA_API_URL = "https://api.gdc.cancer.gov/data"


def download_http_file(
    url: str, dest: Path, timeout: int = 300, retries: int = 4
) -> Tuple[bool, str]:
    """Download file with chunked streaming and atomic temp file rename."""
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return True, f"Skipped (already exists): {dest.name}"

    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_dest = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                if r.status_code != 200:
                    continue
                with temp_dest.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            if temp_dest.exists() and temp_dest.stat().st_size > 1_000_000:
                temp_dest.rename(dest)
                return True, f"Downloaded: {dest.name}"
        except Exception:
            if temp_dest.exists():
                temp_dest.unlink()
    return False, f"Failed after {retries} attempts: {dest.name}"


def main() -> int:
    paths = ProjectPaths()
    tcga_dir = paths.datasets_dir / "TCGA"
    manifest_path = tcga_dir / "gdc_manifest_unseen_alpaca.json"
    if not manifest_path.exists():
        print(f"Error: manifest not found at {manifest_path}")
        return 1

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest: Dict[str, Dict[str, str]] = json.load(f)

    target_dir = tcga_dir / "WSI_unseen_alpaca"
    target_dir.mkdir(parents=True, exist_ok=True)

    # Check already existing
    wsi_dir = tcga_dir / "WSI"
    wsi_mllm = tcga_dir / "WSI_unseen_mllm"

    to_download: List[Tuple[str, str, str, Path]] = []
    already_have = 0

    for slide_id, info in manifest.items():
        tumor = info.get("tumor", "TCGA")
        file_id = info["file_id"]
        dest = target_dir / tumor / f"{slide_id}.svs"

        # Check existing in any location
        found = False
        for cand in [
            dest,
            target_dir / f"{slide_id}.svs",
            wsi_dir / tumor / f"{slide_id}.svs",
            wsi_dir / f"{slide_id}.svs",
            wsi_mllm / tumor / f"{slide_id}.svs",
            wsi_mllm / f"{slide_id}.svs",
        ]:
            if cand.exists() and cand.stat().st_size > 1_000_000:
                found = True
                break

        if found:
            already_have += 1
        else:
            url = f"{GDC_DATA_API_URL}/{file_id}"
            to_download.append((slide_id, tumor, url, dest))

    print(f"Total unseen ALPaCA slides: {len(manifest)}")
    print(f"Already available locally:  {already_have}")
    print(f"Pending download:           {len(to_download)}")

    if not to_download:
        print("All slides are already available locally.")
        return 0

    print(f"\nStarting download of {len(to_download)} WSIs with 4 concurrent workers...")
    failures = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(download_http_file, url, dest): (slide_id, tumor)
            for slide_id, tumor, url, dest in to_download
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading WSIs"):
            slide_id, tumor = futures[future]
            ok, msg = future.result()
            if not ok:
                failures.append((slide_id, tumor, msg))
            else:
                print(f"  [OK] {tumor}/{slide_id}")

    if failures:
        print(f"\nEncountered {len(failures)} failures:")
        for s, t, m in failures:
            print(f"  - {t}/{s}: {m}")
        return 1

    print("\nAll 35 held-out TCGA WSIs downloaded successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
