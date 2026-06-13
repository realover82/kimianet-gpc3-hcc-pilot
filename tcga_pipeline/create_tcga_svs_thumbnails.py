#!/usr/bin/env python3
"""Create lightweight thumbnail PNGs from TCGA SVS slides for the 7910 site."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/openslide_pkgs")

import openslide

ROOT = Path("/mnt/d/ai_study_2/260326")
SUMMARY_CSV = ROOT / "tcga_lihc_download" / "tcga_lihc_10_gpc3_summary.csv"
DOWNLOAD_DIR = Path(os.environ.get("TCGA_DOWNLOAD_DIR", str(ROOT / "tcga_lihc_download" / "downloads")))
ASSET_DIR = ROOT / "report03" / "tcga10_sim_site" / "assets"


def main() -> int:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_CSV, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        case_id = row["case_submitter_id"]
        svs_path = DOWNLOAD_DIR / row["svs_file_name"]
        out_path = ASSET_DIR / f"thumb_{case_id}.png"
        if not svs_path.exists():
            print(f"missing {case_id}: {svs_path}", flush=True)
            continue
        print(f"thumbnail {case_id}", flush=True)
        slide = openslide.OpenSlide(str(svs_path))
        w, h = slide.dimensions
        max_side = 720
        if w >= h:
            size = (max_side, max(1, int(h * max_side / w)))
        else:
            size = (max(1, int(w * max_side / h)), max_side)
        img = slide.get_thumbnail(size).convert("RGB")
        img.save(out_path)
        slide.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
