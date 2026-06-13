#!/usr/bin/env python
"""Windows native CUDA KimiaNet TCGA-LIHC GPC3-high/low training.

Run this from Windows, not WSL:

    cd /d D:\ai_study_2\260326\tcga_lihc_download
    python train_tcga_gpc3_kimianet_windows.py --n-patches 16 --batch-size 8

What it does:
1. Opens downloaded TCGA-LIHC SVS slides.
2. Samples tissue patches from each slide.
3. Extracts KimiaNet DenseNet-121 1024-dim features on CUDA if available.
4. Pools patch features to slide-level features.
5. Evaluates GPC3-high/low with leave-one-slide-out validation.
6. Saves CSV/JSON results for the presentation site.

Important:
- TCGA RNA-seq is bulk RNA. This predicts slide-level GPC3-high/low.
- It does not compute spatial GPC3 correlation because TCGA has no spatial RNA coordinates.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
DOWNLOAD_DIR = SCRIPT_DIR / "downloads"
SUMMARY_CSV = SCRIPT_DIR / "tcga_lihc_10_gpc3_summary.csv"
OUT_DIR = SCRIPT_DIR / "actual_wsi_training"
SITE_ASSETS = ROOT / "report03" / "tcga10_sim_site" / "assets"
KIMIA_WEIGHTS = ROOT / "KimiaNet-main" / "KimiaNet-main" / "KimiaNet_Weights" / "weights" / "KimiaNetPyTorchWeights.pth"


@dataclass
class SlideItem:
    case_id: str
    svs_path: Path
    tpm: float
    label_name: str
    label: int


def require_imports():
    try:
        import openslide
    except Exception as exc:
        print("\n[ERROR] openslide import failed.")
        print("Install it in Windows Python, then try again:")
        print("  pip install openslide-python openslide-bin")
        print("If that still fails, install OpenSlide Windows binaries and add its bin folder to PATH.")
        raise exc

    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torchvision import models, transforms
    except Exception as exc:
        print("\n[ERROR] PyTorch / torchvision import failed.")
        print("Install CUDA PyTorch in Windows Python first.")
        raise exc

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:
        print("\n[ERROR] scikit-learn import failed. Run: pip install scikit-learn")
        raise exc

    return {
        "openslide": openslide,
        "torch": torch,
        "nn": nn,
        "F": F,
        "models": models,
        "transforms": transforms,
        "LogisticRegression": LogisticRegression,
        "accuracy_score": accuracy_score,
        "confusion_matrix": confusion_matrix,
        "f1_score": f1_score,
        "precision_score": precision_score,
        "recall_score": recall_score,
        "roc_auc_score": roc_auc_score,
        "make_pipeline": make_pipeline,
        "StandardScaler": StandardScaler,
    }


def read_items(max_slides: int = 0) -> list[SlideItem]:
    items: list[SlideItem] = []
    with open(SUMMARY_CSV, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            svs_path = DOWNLOAD_DIR / row["svs_file_name"]
            if not svs_path.exists():
                continue
            label_name = row["gpc3_group"]
            items.append(
                SlideItem(
                    case_id=row["case_submitter_id"],
                    svs_path=svs_path,
                    tpm=float(row["tpm_unstranded"]),
                    label_name=label_name,
                    label=1 if label_name == "GPC3-high" else 0,
                )
            )
    if max_slides and len(items) > max_slides:
        highs = [x for x in items if x.label == 1]
        lows = [x for x in items if x.label == 0]
        items = highs[: max_slides // 2] + lows[: max_slides - max_slides // 2]
    if len(items) < 4 or len({x.label for x in items}) < 2:
        raise RuntimeError("Need at least 4 matched slides with both GPC3-high and GPC3-low labels.")
    return items


def choose_level(slide, target_downsample: float) -> int:
    downs = [float(x) for x in slide.level_downsamples]
    return int(np.argmin([abs(d - target_downsample) for d in downs]))


def sample_patch_locations(slide, level: int, n_patches: int, patch_size: int, seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    width, height = slide.level_dimensions[level]
    thumb = np.asarray(slide.read_region((0, 0), level, (width, height)).convert("RGB"), dtype=np.float32) / 255.0
    maxc = thumb.max(axis=2)
    minc = thumb.min(axis=2)
    tissue = ((maxc - minc) > 0.06) & (maxc < 0.93)
    grid = max(128, patch_size)
    candidates: list[tuple[int, int, float]] = []
    for y in range(0, max(1, height - grid), grid):
        for x in range(0, max(1, width - grid), grid):
            frac = float(tissue[y : y + grid, x : x + grid].mean())
            if frac >= 0.20:
                candidates.append((x, y, frac))
    if not candidates:
        candidates = [(width // 2, height // 2, 1.0)]
    candidates = sorted(candidates, key=lambda v: v[2], reverse=True)[: max(n_patches * 4, n_patches)]
    if len(candidates) > n_patches:
        candidates = rng.sample(candidates, n_patches)
    return [(x, y) for x, y, _ in candidates]


def load_kimianet(mods, allow_cpu: bool):
    torch = mods["torch"]
    nn = mods["nn"]
    F = mods["F"]
    models = mods["models"]
    transforms = mods["transforms"]

    cuda_ok = torch.cuda.is_available()
    if not cuda_ok and not allow_cpu:
        raise RuntimeError("CUDA is not available in this Windows Python. Run with --allow-cpu to force CPU.")
    device = torch.device("cuda" if cuda_ok else "cpu")
    print(f"[device] {device}")
    if cuda_ok:
        print(f"[gpu] {torch.cuda.get_device_name(0)}")

    model = models.densenet121(num_classes=30)
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False

    checkpoint = torch.load(str(KIMIA_WEIGHTS), map_location="cpu")
    state = {
        k.replace("module.model.0.", "features.").replace("module.fc_4.", "classifier."): v
        for k, v in checkpoint.items()
    }
    model.load_state_dict(state, strict=True)
    model.eval().to(device)

    class FeatureExtractor(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.features = base.features
            self.pool = nn.AdaptiveAvgPool2d((1, 1))

        def forward(self, x):
            f = self.features(x)
            f = F.relu(f, inplace=False)
            return self.pool(f).flatten(1)

    extractor = FeatureExtractor(model).eval().to(device)
    preprocess = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return extractor, preprocess, device


def extract_kimianet_features(mods, extractor, preprocess, device, patches: list[np.ndarray], batch_size: int) -> np.ndarray:
    torch = mods["torch"]
    tensors = [preprocess(Image.fromarray(p).convert("RGB")) for p in patches]
    features = []
    with torch.no_grad():
        for i in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[i : i + batch_size]).to(device)
            out = extractor(batch).detach().cpu().numpy()
            features.append(out)
    return np.vstack(features).astype(np.float32)


def pool_patch_features(patch_features: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            patch_features.mean(axis=0),
            patch_features.std(axis=0),
            patch_features.max(axis=0),
            patch_features.min(axis=0),
        ]
    ).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-patches", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--target-downsample", type=float, default=16.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-slides", type=int, default=0)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    mods = require_imports()
    openslide = mods["openslide"]
    extractor, preprocess, device = load_kimianet(mods, allow_cpu=args.allow_cpu)
    items = read_items(args.max_slides)

    slide_features = []
    patch_records: dict[str, list[dict]] = {}
    patch_features_by_case: dict[str, np.ndarray] = {}

    for idx, item in enumerate(items):
        print(f"[{idx+1}/{len(items)}] {item.case_id} {item.label_name} TPM={item.tpm:.2f}")
        slide = openslide.OpenSlide(str(item.svs_path))
        level = choose_level(slide, args.target_downsample)
        down = float(slide.level_downsamples[level])
        locations = sample_patch_locations(slide, level, args.n_patches, args.patch_size, args.seed + idx)
        patches = []
        patch_records[item.case_id] = []
        for x_l, y_l in locations:
            patch = slide.read_region(
                (int(x_l * down), int(y_l * down)), level, (args.patch_size, args.patch_size)
            ).convert("RGB")
            patches.append(np.asarray(patch))
            patch_records[item.case_id].append({"x_level": int(x_l), "y_level": int(y_l), "score": None})
        slide.close()
        patch_feat = extract_kimianet_features(mods, extractor, preprocess, device, patches, args.batch_size)
        patch_features_by_case[item.case_id] = patch_feat
        slide_features.append(pool_patch_features(patch_feat))
        print(f"  patches={len(patches)}, level={level}, feature={patch_feat.shape}")

    X = np.vstack(slide_features)
    y = np.array([x.label for x in items], dtype=int)

    make_pipeline = mods["make_pipeline"]
    StandardScaler = mods["StandardScaler"]
    LogisticRegression = mods["LogisticRegression"]
    predictions = []
    probas = []
    preds = []

    for test_i, item in enumerate(items):
        train_idx = [i for i in range(len(items)) if i != test_i]
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", C=0.3, max_iter=2000, solver="liblinear"),
        )
        clf.fit(X[train_idx], y[train_idx])
        proba = float(clf.predict_proba(X[[test_i]])[0, 1])
        pred = int(proba >= 0.5)
        preds.append(pred)
        probas.append(proba)
        predictions.append(
            {
                "case_id": item.case_id,
                "gpc3_tpm": item.tpm,
                "actual": item.label_name,
                "predicted": "GPC3-high" if pred else "GPC3-low",
                "prob_high": proba,
                "correct": bool(pred == item.label),
                "svs_file": item.svs_path.name,
            }
        )

    accuracy_score = mods["accuracy_score"]
    precision_score = mods["precision_score"]
    recall_score = mods["recall_score"]
    f1_score = mods["f1_score"]
    roc_auc_score = mods["roc_auc_score"]
    confusion_matrix = mods["confusion_matrix"]

    acc = float(accuracy_score(y, preds))
    precision = float(precision_score(y, preds, zero_division=0))
    recall = float(recall_score(y, preds, zero_division=0))
    f1 = float(f1_score(y, preds, zero_division=0))
    try:
        auroc = float(roc_auc_score(y, probas))
    except Exception:
        auroc = None
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel().tolist()

    # Patch-level display scores using a final all-slide classifier.
    final_clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", C=0.3, max_iter=2000, solver="liblinear"),
    )
    final_clf.fit(X, y)
    for item in items:
        pf = patch_features_by_case[item.case_id]
        pooled_like = np.vstack([pool_patch_features(pf[[j]]) for j in range(len(pf))])
        scores = final_clf.predict_proba(pooled_like)[:, 1]
        for rec, score in zip(patch_records[item.case_id], scores):
            rec["score"] = float(score)

    result = {
        "analysis_type": "windows_native_cuda_kimianet_patch_slide_level_training",
        "feature_mode_used": "KimiaNet DenseNet121 1024-dim features",
        "device": str(device),
        "cuda_available": bool(str(device) == "cuda"),
        "n_cases": len(items),
        "n_patches_per_slide": args.n_patches,
        "patch_size": args.patch_size,
        "target_downsample": args.target_downsample,
        "metrics": {
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auroc": auroc,
            "confusion_matrix": {"tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn)},
        },
        "predictions": predictions,
        "patch_maps": patch_records,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SITE_ASSETS.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "tcga_gpc3_kimianet_windows_results.json"
    out_csv = OUT_DIR / "tcga_gpc3_kimianet_windows_predictions.csv"
    site_json = SITE_ASSETS / "tcga_gpc3_wsi_actual_results.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    site_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0].keys()))
        writer.writeheader()
        writer.writerows(predictions)

    print("\n=== KimiaNet Windows CUDA result ===")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"saved json: {out_json}")
    print(f"saved csv : {out_csv}")
    print(f"site json : {site_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
