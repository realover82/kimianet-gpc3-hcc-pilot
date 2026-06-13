#!/usr/bin/env python3
"""Create patch thumbnails, overlays, and a merged JSON payload for the TCGA site."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/openslide_pkgs")
sys.path.insert(0, str(Path(__file__).resolve().parent / "python_pkgs"))

import openslide
from PIL import Image, ImageDraw


ROOT = Path("/mnt/d/ai_study_2/260326")
BASE = ROOT / "tcga_lihc_download"
SITE = ROOT / "report03" / "tcga10_sim_site"
ASSETS = SITE / "assets"
PATCH_DIR = ASSETS / "patches"
DOWNLOADS = Path(os.environ.get("TCGA_DOWNLOAD_DIR", str(BASE / "downloads")))

SUMMARY_CSV = BASE / "tcga_lihc_10_gpc3_summary.csv"
RESULT_JSON = ASSETS / "tcga_gpc3_wsi_actual_results.json"
FINETUNE_JSON = BASE / "actual_wsi_training" / "tcga_gpc3_kimianet_finetuned_summary.json"
SITE_JSON = ASSETS / "tcga_site_integrated_data.json"


def score_color(score: float) -> tuple[int, int, int]:
    score = max(0.0, min(1.0, score))
    red = int(70 + 185 * score)
    green = int(175 - 100 * score)
    blue = int(190 - 145 * score)
    return red, green, blue


def choose_level(slide: openslide.OpenSlide, target_downsample: float) -> int:
    downs = [float(x) for x in slide.level_downsamples]
    return min(range(len(downs)), key=lambda i: abs(downs[i] - target_downsample))


def load_rows() -> list[dict]:
    with open(SUMMARY_CSV, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    PATCH_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_rows()
    result = json.loads(RESULT_JSON.read_text(encoding="utf-8"))
    finetune = json.loads(FINETUNE_JSON.read_text(encoding="utf-8"))
    pred_by_case = {row["case_id"]: row for row in result["predictions"]}
    patch_maps = result.get("patch_maps", {})

    cases = []
    for row in rows:
        case_id = row["case_submitter_id"]
        svs_path = DOWNLOADS / row["svs_file_name"]
        if not svs_path.exists():
            continue

        print(f"assets {case_id}", flush=True)
        slide = openslide.OpenSlide(str(svs_path))
        level = choose_level(slide, float(result.get("target_downsample", 16.0)))
        down = float(slide.level_downsamples[level])
        level_w, level_h = slide.level_dimensions[level]

        thumb_path = ASSETS / f"thumb_{case_id}.png"
        if thumb_path.exists():
            thumb = Image.open(thumb_path).convert("RGB")
        else:
            thumb = slide.get_thumbnail((720, 720)).convert("RGB")
            thumb.save(thumb_path)

        overlay = thumb.copy().convert("RGBA")
        draw = ImageDraw.Draw(overlay)
        thumb_w, thumb_h = overlay.size
        case_patches = []
        for i, rec in enumerate(patch_maps.get(case_id, []), start=1):
            x_l = int(rec["x_level"])
            y_l = int(rec["y_level"])
            score = float(rec.get("score") or 0.0)
            patch = slide.read_region(
                (int(x_l * down), int(y_l * down)),
                level,
                (int(result.get("patch_size", 224)), int(result.get("patch_size", 224))),
            ).convert("RGB")
            patch_name = f"{case_id}_patch_{i:02d}.png"
            patch_path = PATCH_DIR / patch_name
            patch.save(patch_path)

            x0 = int(x_l / max(1, level_w) * thumb_w)
            y0 = int(y_l / max(1, level_h) * thumb_h)
            x1 = int((x_l + int(result.get("patch_size", 224))) / max(1, level_w) * thumb_w)
            y1 = int((y_l + int(result.get("patch_size", 224))) / max(1, level_h) * thumb_h)
            color = score_color(score)
            draw.rectangle([x0, y0, x1, y1], outline=color + (255,), width=3)
            draw.text((x0 + 3, y0 + 3), f"{i}:{score:.2f}", fill=color + (255,))
            case_patches.append(
                {
                    "index": i,
                    "x_level": x_l,
                    "y_level": y_l,
                    "score": score,
                    "image": f"assets/patches/{patch_name}",
                }
            )

        overlay_name = f"overlay_{case_id}.png"
        overlay.convert("RGB").save(ASSETS / overlay_name)
        pred = pred_by_case.get(case_id, {})
        cases.append(
            {
                "case_id": case_id,
                "case_uuid": row["case_id"],
                "svs_file": row["svs_file_name"],
                "svs_size_mb": float(row["svs_size_mb_actual"]),
                "rna_file": row["rna_file_name"],
                "gene_id": row["gene_id"],
                "gene_name": row["gene_name"],
                "unstranded_count": float(row["unstranded_count"]),
                "tpm": float(row["tpm_unstranded"]),
                "fpkm": float(row["fpkm_unstranded"]),
                "label": row["gpc3_group"],
                "predicted": pred.get("predicted"),
                "prob_high": pred.get("prob_high"),
                "correct": pred.get("correct"),
                "thumbnail": f"assets/thumb_{case_id}.png",
                "overlay": f"assets/{overlay_name}",
                "patches": case_patches,
                "level": level,
                "level_downsample": down,
            }
        )
        slide.close()

    payload = {
        "note": "TCGA RNA-seq is bulk RNA. GPC3 TPM is slide-level, not patch-coordinate expression.",
        "actual_results": result,
        "finetune_summary": finetune,
        "cases": cases,
    }
    SITE_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {SITE_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
