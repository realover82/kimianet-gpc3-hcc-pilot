#!/usr/bin/env python
"""Weakly supervised KimiaNet fine-tuning for TCGA-LIHC GPC3-high/low.

This creates a new PyTorch checkpoint:
  actual_wsi_training/tcga_gpc3_kimianet_finetuned.pth

TCGA has bulk RNA-seq, not patch-level RNA. Therefore every patch inherits the
slide-level GPC3-high/low label. This is weak supervision and can overfit with
only 10 slides, but it creates the requested fine-tuned DenseNet121 .pth.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import openslide
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
DOWNLOAD_DIR = SCRIPT_DIR / "downloads"
SUMMARY_CSV = SCRIPT_DIR / "tcga_lihc_10_gpc3_summary.csv"
OUT_DIR = SCRIPT_DIR / "actual_wsi_training"
KIMIA_WEIGHTS = ROOT / "KimiaNet-main" / "KimiaNet-main" / "KimiaNet_Weights" / "weights" / "KimiaNetPyTorchWeights.pth"


def read_rows():
    rows = []
    with open(SUMMARY_CSV, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            svs = DOWNLOAD_DIR / row["svs_file_name"]
            if svs.exists():
                rows.append({
                    "case_id": row["case_submitter_id"],
                    "svs_path": svs,
                    "tpm": float(row["tpm_unstranded"]),
                    "label_name": row["gpc3_group"],
                    "label": 1 if row["gpc3_group"] == "GPC3-high" else 0,
                })
    return rows


def choose_level(slide, target_downsample):
    downs = [float(x) for x in slide.level_downsamples]
    return int(np.argmin([abs(d - target_downsample) for d in downs]))


def tissue_locations(slide, level, n_patches, patch_size, seed):
    rng = random.Random(seed)
    w, h = slide.level_dimensions[level]
    thumb = np.asarray(slide.read_region((0, 0), level, (w, h)).convert("RGB"), dtype=np.float32) / 255.0
    maxc = thumb.max(axis=2)
    minc = thumb.min(axis=2)
    tissue = ((maxc - minc) > 0.06) & (maxc < 0.93)
    grid = max(128, patch_size)
    candidates = []
    for y in range(0, max(1, h - grid), grid):
        for x in range(0, max(1, w - grid), grid):
            frac = float(tissue[y:y + grid, x:x + grid].mean())
            if frac >= 0.20:
                candidates.append((x, y, frac))
    if not candidates:
        candidates = [(w // 2, h // 2, 1.0)]
    candidates = sorted(candidates, key=lambda v: v[2], reverse=True)[:max(n_patches * 4, n_patches)]
    if len(candidates) > n_patches:
        candidates = rng.sample(candidates, n_patches)
    return [(x, y) for x, y, _ in candidates]


def build_patch_manifest(rows, n_patches, patch_size, target_downsample):
    manifest = []
    for i, row in enumerate(rows):
        print(f"sample {row['case_id']} {row['label_name']}", flush=True)
        slide = openslide.OpenSlide(str(row["svs_path"]))
        level = choose_level(slide, target_downsample)
        down = float(slide.level_downsamples[level])
        locs = tissue_locations(slide, level, n_patches, patch_size, 100 + i)
        slide.close()
        for x_l, y_l in locs:
            manifest.append({
                "case_id": row["case_id"],
                "svs_path": row["svs_path"],
                "x0": int(x_l * down),
                "y0": int(y_l * down),
                "level": level,
                "label": row["label"],
                "label_name": row["label_name"],
            })
    return manifest


class PatchDataset(Dataset):
    def __init__(self, manifest, patch_size, transform):
        self.manifest = manifest
        self.patch_size = patch_size
        self.transform = transform
        self._slide_cache = {}

    def __len__(self):
        return len(self.manifest)

    def _slide(self, path):
        key = str(path)
        if key not in self._slide_cache:
            self._slide_cache[key] = openslide.OpenSlide(key)
        return self._slide_cache[key]

    def __getitem__(self, idx):
        rec = self.manifest[idx]
        slide = self._slide(rec["svs_path"])
        img = slide.read_region((rec["x0"], rec["y0"]), rec["level"], (self.patch_size, self.patch_size)).convert("RGB")
        return self.transform(img), torch.tensor(rec["label"], dtype=torch.long)

    def close(self):
        for slide in self._slide_cache.values():
            slide.close()
        self._slide_cache.clear()


def load_model(freeze_backbone=True):
    model = models.densenet121(num_classes=30)
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
    ckpt = torch.load(str(KIMIA_WEIGHTS), map_location="cpu")
    state = {
        k.replace("module.model.0.", "features.").replace("module.fc_4.", "classifier."): v
        for k, v in ckpt.items()
    }
    model.load_state_dict(state, strict=True)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, 2)
    if freeze_backbone:
        for p in model.features.parameters():
            p.requires_grad = False
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-patches", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--target-downsample", type=float, default=16.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--unfreeze", action="store_true", help="also train DenseNet backbone; not recommended for GTX 960")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in Windows Python.")
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    rows = read_rows()
    manifest = build_patch_manifest(rows, args.n_patches, args.patch_size, args.target_downsample)
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = PatchDataset(manifest, args.patch_size, transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = load_model(freeze_backbone=not args.unfreeze).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.train()
    history = []
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
            correct += int((logits.argmax(1) == y).sum().item())
            total += int(x.size(0))
        row = {"epoch": epoch, "loss": total_loss / max(1, total), "patch_accuracy": correct / max(1, total)}
        history.append(row)
        print(f"epoch {epoch}/{args.epochs} loss={row['loss']:.4f} patch_acc={row['patch_accuracy']:.3f}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pth = OUT_DIR / "tcga_gpc3_kimianet_finetuned.pth"
    payload = {
        "model_state_dict": model.state_dict(),
        "base_model": "KimiaNet DenseNet121",
        "task": "TCGA-LIHC GPC3-high-low weakly supervised patch classifier",
        "n_slides": len(rows),
        "n_patches_per_slide": args.n_patches,
        "patch_size": args.patch_size,
        "target_downsample": args.target_downsample,
        "epochs": args.epochs,
        "freeze_backbone": not args.unfreeze,
        "label_note": "Patch labels inherited from slide-level bulk RNA-seq GPC3-high/low labels.",
        "history": history,
    }
    torch.save(payload, out_pth)
    (OUT_DIR / "tcga_gpc3_kimianet_finetuned_summary.json").write_text(
        json.dumps({k: v for k, v in payload.items() if k != "model_state_dict"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    dataset.close()
    print("saved:", out_pth, flush=True)


if __name__ == "__main__":
    main()
