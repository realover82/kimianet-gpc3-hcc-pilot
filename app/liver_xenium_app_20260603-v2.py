"""
Human Liver Xenium 공간전사체 + KimiaNet Grad-CAM 상관분석 통합 앱
생성일: 2026-06-03

Tab 1~6 : Xenium 공간전사체 분석 (정상 간 vs 간암, H&E 오버레이)
Tab 7   : KimiaNet (DenseNet-121) 전이학습 기반 Grad-CAM 히트맵
Tab 8   : Grad-CAM 활성화 영역 × 유전자 발현 공간 상관분석
Tab 9   : 다중 타일/샘플 Grad-CAM × 유전자 반복 검증
Tab 10  : KimiaNet 전이학습 유전자 발현 예측 (90% 상관분석 연구)
"""

import os, json, socket, zipfile, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import tifffile
import scipy.sparse as sp
import scipy.stats as sst
import zarr
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import gradio as gr

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ─── 경로 설정 ────────────────────────────────────────────────────────────────
NORMAL_DIR       = Path("/mnt/d/ai_study_2/260326/xenium_nondiseased")
CANCER_DIR       = Path("/mnt/d/ai_study_2/260326/xenium_cancer")
NORMAL_TIF       = "/mnt/d/ai_study_2/260326/Xenium_V1_hLiver_nondiseased_section_FFPE_he_image.ome.tif"
CANCER_TIF       = "/mnt/d/ai_study_2/260326/Xenium_V1_hLiver_cancer_section_FFPE_he_image.ome.tif"
NORMAL_ALIGN_CSV = "/mnt/d/ai_study_2/260326/Xenium_V1_hLiver_nondiseased_section_FFPE_he_imagealignment.csv"
CANCER_ALIGN_CSV = "/mnt/d/ai_study_2/260326/Xenium_V1_hLiver_cancer_section_FFPE_he_imagealignment.csv"
KIMIA_WEIGHTS    = "/mnt/d/ai_study_2/260326/KimiaNet-main/KimiaNet-main/KimiaNet_Weights/weights/KimiaNetPyTorchWeights.pth"
HE_LEVEL  = 4
SUBSAMPLE = 25_000

# ─── KimiaNet 로드 ─────────────────────────────────────────────────────────
print("KimiaNet 모델 로드 중...")
_KIMIA = models.densenet121(num_classes=30)
for _m in _KIMIA.modules():
    if isinstance(_m, nn.ReLU):
        _m.inplace = False

try:
    _ckpt = torch.load(KIMIA_WEIGHTS, map_location='cpu')
    _new_sd = {}
    for k, v in _ckpt.items():
        name = k.replace('module.model.0.', 'features.').replace('module.fc_4.', 'classifier.')
        _new_sd[name] = v
    _KIMIA.load_state_dict(_new_sd, strict=True)
    print("✅ KimiaNet 가중치 로드 완료 (30 Classes)")
except Exception as _e:
    print(f"⚠️ KimiaNet 가중치 로드 실패 (무작위 초기화): {_e}")

_KIMIA.eval()

PREPROCESS = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ─── KimiaNet Feature Extractor (1024-dim) ────────────────────────────────
class _KimiaFeatExtractor(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.features = model.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        f = F.relu(f, inplace=False)
        return self.pool(f).flatten(1)   # (B, 1024)

_FEAT_EXTRACTOR = _KimiaFeatExtractor(_KIMIA)
_FEAT_EXTRACTOR.eval()


# ─── Grad-CAM ─────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model: nn.Module):
        self.model = model
        self._act = None
        self._grad = None
        tgt = model.features.denseblock4
        tgt.register_forward_hook(self._fwd)
        tgt.register_full_backward_hook(self._bwd)

    def _fwd(self, module, inp, out):
        self._act = out.detach()

    def _bwd(self, module, grad_in, grad_out):
        self._grad = grad_out[0].detach()

    def compute(self, img_tensor: torch.Tensor, class_idx=None):
        self.model.zero_grad()
        out  = self.model(img_tensor)
        prob = F.softmax(out, dim=1)
        if class_idx is None:
            class_idx = int(prob.argmax(dim=1))
        confidence = float(prob[0, class_idx])
        out[0, class_idx].backward()
        weights = self._grad.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self._act).sum(dim=1).squeeze()
        cam = F.relu(torch.tensor(cam.numpy())).numpy()
        vmin, vmax = cam.min(), cam.max()
        cam = (cam - vmin) / (vmax - vmin + 1e-8)
        return cam, class_idx, confidence

_GRADCAM = GradCAM(_KIMIA)


# ─── Xenium 데이터 로드 ───────────────────────────────────────────────────
def load_sample(base_dir: Path, name: str) -> dict:
    print(f"  [{name}] 로딩 중...")
    with open(base_dir / "experiment.xenium") as f:
        exp_info = json.load(f)

    cells_root = zarr.open(zarr.storage.ZipStore(str(base_dir / "cells.zarr.zip"), mode='r'), mode='r')
    summary = cells_root['cell_summary'][:]
    cell_x  = summary[:, 0].astype(np.float32)
    cell_y  = summary[:, 1].astype(np.float32)
    n_cells = len(cell_x)

    feat_root = zarr.open(zarr.storage.ZipStore(str(base_dir / "cell_feature_matrix.zarr.zip"), mode='r'), mode='r')
    cf      = feat_root['cell_features']
    indptr  = cf['indptr'][:]
    indices = cf['indices'][:]
    data    = cf['data'][:]

    with zipfile.ZipFile(str(base_dir / "cell_feature_matrix.zarr.zip"), 'r') as z:
        with z.open('cell_features/.zattrs') as f:
            attrs = json.load(f)

    feature_names = attrs['feature_keys']
    feature_types = attrs['feature_types']
    gene_indices  = [i for i, t in enumerate(feature_types) if t == 'gene']
    gene_names    = [feature_names[i] for i in gene_indices]

    expr_matrix = sp.csr_matrix(
        (data, indices, indptr),
        shape=(len(feature_names), n_cells), dtype=np.float32
    )

    ana_root    = zarr.open(zarr.storage.ZipStore(str(base_dir / "analysis.zarr.zip"), mode='r'), mode='r')
    g0          = ana_root['cell_groups']['0']
    indptr_c    = g0['indptr'][:]
    indices_c   = g0['indices'][:]
    cluster_ids = np.zeros(n_cells, dtype=np.int32)
    for k in range(len(indptr_c) - 1):
        cluster_ids[indices_c[indptr_c[k]:indptr_c[k+1]]] = k
    n_clusters = len(indptr_c) - 1

    total_tx = np.array(expr_matrix[gene_indices, :].sum(axis=0)).flatten()
    print(f"  [{name}] 완료: 세포 {n_cells:,}개, 유전자 {len(gene_names)}개, 클러스터 {n_clusters}개")
    return dict(name=name, exp_info=exp_info,
                cell_x=cell_x, cell_y=cell_y, n_cells=n_cells,
                gene_names=gene_names, gene_indices=gene_indices,
                expr_matrix=expr_matrix, cluster_ids=cluster_ids,
                n_clusters=n_clusters, total_tx=total_tx)


def load_he_image(tif_path: str, level: int = HE_LEVEL) -> np.ndarray:
    with tifffile.TiffFile(tif_path) as t:
        return t.series[0].levels[level].asarray()


def parse_alignment(csv_path: str) -> np.ndarray:
    rows = open(csv_path).read().strip().split('\n')
    return np.array([[float(v) for v in r.split(',')] for r in rows])


def xenium_to_he_pixel(x_um, y_um, align, level=HE_LEVEL):
    s  = 2 ** level
    px = (align[0,0]*x_um + align[0,1]*y_um + align[0,2]) / s
    py = (align[1,0]*x_um + align[1,1]*y_um + align[1,2]) / s
    return px.astype(np.float32), py.astype(np.float32)


print("Xenium 데이터 로딩 중...")
NORMAL = load_sample(NORMAL_DIR, "정상 간")
CANCER = load_sample(CANCER_DIR, "간암")

print("H&E 이미지 로딩 중...")
NORMAL_HE    = load_he_image(NORMAL_TIF)
CANCER_HE    = load_he_image(CANCER_TIF)
NORMAL_ALIGN = parse_alignment(NORMAL_ALIGN_CSV)
CANCER_ALIGN = parse_alignment(CANCER_ALIGN_CSV)

NORMAL_HE_X, NORMAL_HE_Y = xenium_to_he_pixel(NORMAL['cell_x'], NORMAL['cell_y'], NORMAL_ALIGN)
CANCER_HE_X, CANCER_HE_Y = xenium_to_he_pixel(CANCER['cell_x'], CANCER['cell_y'], CANCER_ALIGN)

COMMON_GENES = sorted(set(NORMAL['gene_names']) & set(CANCER['gene_names']))

rng        = np.random.default_rng(42)
NORMAL_IDX = rng.choice(NORMAL['n_cells'], SUBSAMPLE, replace=False)
CANCER_IDX = rng.choice(CANCER['n_cells'], SUBSAMPLE, replace=False)

print(f"로딩 완료! 정상 H&E {NORMAL_HE.shape}, 간암 H&E {CANCER_HE.shape}")


# ─── 유전자 그룹 ──────────────────────────────────────────────────────────
GENE_GROUPS = {
    "간암 마커 (HCC)":  ["GPC3", "MET", "MKI67", "TOP2A", "CDK1", "MYC", "MDM2"],
    "간세포 마커":      ["CYP3A4", "CYP2B6", "HMGCS2", "TAT"],
    "T 세포":          ["CD3D", "CD3E", "CD4", "CD8A", "CD2"],
    "B 세포":          ["CD19", "MS4A1", "CD79A"],
    "대식세포":         ["CD68", "CD163", "MRC1", "MARCO", "TREM2"],
    "NK 세포":         ["NKG7", "GNLY", "KLRB1", "KLRD1"],
    "내피 세포":        ["PECAM1", "VWF", "LYVE1", "RAMP2"],
    "섬유화 마커":      ["ACTA2", "COL5A2", "ASPN", "FBN1"],
    "세포 증식":        ["MKI67", "TOP2A", "CDK1", "PCNA", "CCNB2"],
    "종양 면역 억제":   ["CD274", "PDCD1", "CTLA4", "HAVCR2", "LAG3"],
}


# ─── 공통 유틸 ───────────────────────────────────────────────────────────
def get_expr(sample: dict, gene: str):
    if gene not in sample['gene_names']:
        return None
    gi       = sample['gene_names'].index(gene)
    feat_idx = sample['gene_indices'][gi]
    return sample['expr_matrix'][feat_idx, :].toarray().flatten()


def safe_vmax(arr):
    v = np.percentile(arr, 98)
    return max(v if v > 0 else float(arr.max()), 0.01)


def apply_dark(ax):
    ax.set_facecolor('#111111')
    ax.tick_params(colors='#888888')
    for sp in ax.spines.values():
        sp.set_color('#444444')


def dark_fig(rows=1, cols=1, w=9, h=8, dpi=90):
    fig, axes = plt.subplots(rows, cols, figsize=(w*cols, h*rows), dpi=dpi)
    fig.patch.set_facecolor('#1a1a2e')
    for ax in (np.array(axes).flatten() if rows*cols > 1 else [axes]):
        apply_dark(ax)
    return fig, axes


def he_expr_overlay(ax, he, px, py, expr, title, cmap='hot', s=2, alpha=0.7):
    ax.imshow(he, aspect='equal', origin='upper', alpha=0.85)
    ax.set_xlim(0, he.shape[1]); ax.set_ylim(he.shape[0], 0)
    vm = safe_vmax(expr)
    sc = ax.scatter(px, py, s=s, c=expr, cmap=cmap, alpha=alpha, linewidths=0, vmin=0, vmax=vm)
    cb = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.01)
    cb.set_label('발현량', color='white', fontsize=8)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color='white')
    ax.set_title(title, color='white', fontsize=11, fontweight='bold', pad=6)
    ax.axis('off')


def he_cluster_overlay(ax, he, px, py, cluster_ids, n_clusters, title):
    ax.imshow(he, aspect='equal', origin='upper', alpha=0.85)
    ax.set_xlim(0, he.shape[1]); ax.set_ylim(he.shape[0], 0)
    cmap_c = plt.get_cmap('tab20', n_clusters)
    for k in range(n_clusters):
        m = cluster_ids == k
        ax.scatter(px[m], py[m], s=2, alpha=0.6, linewidths=0,
                   color=cmap_c(k/n_clusters), label=f"C{k}")
    ax.set_title(title, color='white', fontsize=11, fontweight='bold', pad=6)
    ax.legend(loc='upper right', fontsize=6, ncol=3,
              facecolor='#333', edgecolor='#555', labelcolor='white', markerscale=3)
    ax.axis('off')


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 : 실험 개요
# ════════════════════════════════════════════════════════════════════════════
def get_overview():
    n, c = NORMAL['exp_info'], CANCER['exp_info']
    def row(lb, nv, cv):
        return (f"<tr style='border-bottom:1px solid #2a2a4a;'>"
                f"<td style='padding:8px;color:#aaa;'>{lb}</td>"
                f"<td style='padding:8px;color:#4ecdc4;font-weight:bold;'>{nv}</td>"
                f"<td style='padding:8px;color:#ff6b6b;font-weight:bold;'>{cv}</td></tr>")
    return f"""
    <div style="font-family:sans-serif;padding:16px;background:#1a1a2e;color:#e0e0e0;border-radius:10px;">
      <h2 style="color:#ffd93d;">Human Liver Xenium 데이터셋 비교</h2>
      <table style="width:100%;border-collapse:collapse;margin-top:10px;">
        <thead><tr style="background:#2a2a4a;">
          <th style="padding:10px;text-align:left;color:#aaa;">항목</th>
          <th style="padding:10px;text-align:left;color:#4ecdc4;">정상 간 (Non-diseased)</th>
          <th style="padding:10px;text-align:left;color:#ff6b6b;">간암 (Liver Cancer)</th>
        </tr></thead><tbody>
          {row("샘플명", n['run_name'], c['run_name'])}
          {row("총 세포 수", f"{n['num_cells']:,}", f"{c['num_cells']:,}")}
          {row("세포당 전사체", f"{n['transcripts_per_cell']:.1f}", f"{c['transcripts_per_cell']:.1f}")}
          {row("클러스터 수", NORMAL['n_clusters'], CANCER['n_clusters'])}
          {row("보존 방법", n['preservation_method'].upper(), c['preservation_method'].upper())}
          {row("H&E 이미지", f"{NORMAL_HE.shape[1]}x{NORMAL_HE.shape[0]} px",
                             f"{CANCER_HE.shape[1]}x{CANCER_HE.shape[0]} px")}
          {row("공통 유전자", len(COMMON_GENES), "패널 기준")}
        </tbody>
      </table>
      <p style="color:#aaa;margin-top:14px;font-size:12px;">
        H&E: OME-TIFF 레벨 {HE_LEVEL} (원본의 1/{2**HE_LEVEL} 해상도) | 시각화 서브샘플: 각 {SUBSAMPLE:,}개 세포<br>
        AI 모델: KimiaNet (DenseNet-121, 30 classes) | Grad-CAM: denseblock4 기반
      </p>
    </div>"""


# ════════════════════════════════════════════════════════════════════════════
# TAB 2
# ════════════════════════════════════════════════════════════════════════════
def plot_spatial_he(color_by):
    fig, axes = plt.subplots(1, 2, figsize=(20, 9), dpi=90)
    fig.patch.set_facecolor('#1a1a2e')
    datasets = [
        (NORMAL, NORMAL_IDX, NORMAL_HE, NORMAL_HE_X, NORMAL_HE_Y, '정상 간'),
        (CANCER, CANCER_IDX, CANCER_HE, CANCER_HE_X, CANCER_HE_Y, '간암'),
    ]
    for ax, (s, idx, he, hx, hy, label) in zip(axes, datasets):
        apply_dark(ax)
        px, py = hx[idx], hy[idx]
        if color_by == "전사체 수":
            he_expr_overlay(ax, he, px, py, s['total_tx'][idx],
                            f"{label} – 전사체 수", cmap='plasma')
        else:
            he_cluster_overlay(ax, he, px, py, s['cluster_ids'][idx],
                               s['n_clusters'], f"{label} – 클러스터 ({s['n_clusters']}개)")
    plt.tight_layout(pad=0.5)
    return fig


# ════════════════════════════════════════════════════════════════════════════
# TAB 3
# ════════════════════════════════════════════════════════════════════════════
def plot_gene_spatial(gene_name):
    gene_name = gene_name.strip().upper()
    if not gene_name:
        return None, "유전자 이름을 입력하세요."
    en, ec = get_expr(NORMAL, gene_name), get_expr(CANCER, gene_name)
    if en is None and ec is None:
        sim = [g for g in COMMON_GENES if gene_name.lower() in g.lower()][:6]
        msg = f"**'{gene_name}'** 을(를) 두 샘플 모두에서 찾을 수 없습니다."
        if sim: msg += f"\n\n유사 유전자: {', '.join(sim)}"
        return None, msg
    vmax_val = max(
        safe_vmax(en[NORMAL_IDX]) if en is not None else 0,
        safe_vmax(ec[CANCER_IDX]) if ec is not None else 0)
    fig, axes = plt.subplots(1, 2, figsize=(20, 9), dpi=90)
    fig.patch.set_facecolor('#1a1a2e')
    for ax, (s, idx, he, hx, hy, label, expr) in zip(axes, [
        (NORMAL, NORMAL_IDX, NORMAL_HE, NORMAL_HE_X, NORMAL_HE_Y, '정상 간', en),
        (CANCER, CANCER_IDX, CANCER_HE, CANCER_HE_X, CANCER_HE_Y, '간암',    ec),
    ]):
        apply_dark(ax)
        if expr is None:
            ax.imshow(he, aspect='equal', origin='upper', alpha=0.9)
            ax.set_title(f"{label} – {gene_name} (패널 없음)", color='#888', fontsize=11)
            ax.axis('off')
        else:
            e = expr[idx]
            ax.imshow(he, aspect='equal', origin='upper', alpha=0.8)
            ax.set_xlim(0, he.shape[1]); ax.set_ylim(he.shape[0], 0)
            sc = ax.scatter(hx[idx], hy[idx], s=3, c=e, cmap='hot',
                            alpha=0.7, linewidths=0, vmin=0, vmax=vmax_val)
            cb = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.01)
            cb.set_label('발현량', color='white', fontsize=8)
            plt.setp(cb.ax.yaxis.get_ticklabels(), color='white')
            n_pos = int((expr > 0).sum())
            ax.set_title(f"{label} – {gene_name}\n발현 세포: {n_pos:,}개 ({n_pos/s['n_cells']*100:.1f}%)",
                         color='white', fontsize=11, fontweight='bold', pad=6)
            ax.axis('off')
    fig.suptitle(f"유전자 발현 공간 지도 (H&E 오버레이): {gene_name}",
                 color='#ffd93d', fontsize=14, fontweight='bold')
    plt.tight_layout(pad=0.5)
    lines = []
    for s, expr, label in [(NORMAL, en, '정상 간'), (CANCER, ec, '간암')]:
        if expr is not None:
            n_pos = int((expr > 0).sum())
            mv    = float(expr[expr > 0].mean()) if n_pos > 0 else 0.0
            lines.append(f"**{label}**: 발현 세포 {n_pos:,}개 ({n_pos/s['n_cells']*100:.1f}%), "
                         f"평균 {mv:.2f}, 최대 {float(expr.max()):.0f}")
    return fig, "\n\n".join(lines)


def plot_gene_group(group_name):
    genes = [g for g in GENE_GROUPS.get(group_name, []) if g in COMMON_GENES]
    if not genes:
        return None, "해당 그룹의 유전자가 패널에 없습니다."
    n = len(genes)
    fig, axes = plt.subplots(n, 2, figsize=(18, 4.5*n), dpi=80)
    fig.patch.set_facecolor('#1a1a2e')
    if n == 1: axes = [axes]
    for i, gene in enumerate(genes):
        en, ec = get_expr(NORMAL, gene), get_expr(CANCER, gene)
        vmax   = max(safe_vmax(en[NORMAL_IDX]) if en is not None else 0,
                     safe_vmax(ec[CANCER_IDX]) if ec is not None else 0)
        for j, (s, idx, he, hx, hy, label, expr) in enumerate([
            (NORMAL, NORMAL_IDX, NORMAL_HE, NORMAL_HE_X, NORMAL_HE_Y, '정상 간', en),
            (CANCER, CANCER_IDX, CANCER_HE, CANCER_HE_X, CANCER_HE_Y, '간암',    ec),
        ]):
            ax = axes[i][j]
            apply_dark(ax)
            ax.imshow(he, aspect='equal', origin='upper', alpha=0.8)
            ax.set_xlim(0, he.shape[1]); ax.set_ylim(he.shape[0], 0)
            if expr is not None:
                sc = ax.scatter(hx[idx], hy[idx], s=1.5, c=expr[idx], cmap='hot',
                                alpha=0.7, linewidths=0, vmin=0, vmax=vmax)
                plt.colorbar(sc, ax=ax, shrink=0.7)
            ax.set_title(f"{gene} – {label}", color='white', fontsize=10, fontweight='bold')
            ax.axis('off')
    fig.suptitle(group_name, color='#4ecdc4', fontsize=13, fontweight='bold', y=1.005)
    plt.tight_layout(pad=0.5)
    return fig, f"{group_name}: {len(genes)}개 유전자 (정상 vs 암, H&E 오버레이)"


# ════════════════════════════════════════════════════════════════════════════
# TAB 4
# ════════════════════════════════════════════════════════════════════════════
def compare_violin(gene_name):
    gene_name = gene_name.strip().upper()
    if not gene_name: return None, "유전자 이름을 입력하세요."
    en, ec = get_expr(NORMAL, gene_name), get_expr(CANCER, gene_name)
    if en is None and ec is None:
        return None, f"**'{gene_name}'** 이(가) 패널에 없습니다."
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), dpi=90)
    fig.patch.set_facecolor('#1a1a2e')
    for ax in axes:
        ax.set_facecolor('#1a1a2e'); ax.tick_params(colors='white')
        for sp in ax.spines.values(): sp.set_color('#444')
    dl, lb, cv = [], [], []
    if en is not None:
        v = en[en > 0]
        dl.append(v if len(v) > 0 else np.array([0.0])); lb.append('정상 간'); cv.append('#4ecdc4')
    if ec is not None:
        v = ec[ec > 0]
        dl.append(v if len(v) > 0 else np.array([0.0])); lb.append('간암');   cv.append('#ff6b6b')
    parts = axes[0].violinplot(dl, positions=range(len(dl)), showmedians=True)
    for pc, col in zip(parts['bodies'], cv): pc.set_facecolor(col); pc.set_alpha(0.7)
    for k in ('cmedians','cmaxes','cmins','cbars'):
        if k in parts: parts[k].set_color('white')
    axes[0].set_xticks(range(len(lb))); axes[0].set_xticklabels(lb, color='white', fontsize=11)
    axes[0].set_ylabel("발현량 (발현 세포)", color='white')
    axes[0].set_title(f"{gene_name} 발현 분포", color='white', fontsize=12, fontweight='bold')
    bv = [(en>0).sum()/NORMAL['n_cells']*100 if en is not None else 0,
          (ec>0).sum()/CANCER['n_cells']*100  if ec is not None else 0]
    bl = [l for l,e in [('정상 간',en),('간암',ec)] if e is not None]
    bv = [v for v,e in zip(bv,[en,ec]) if e is not None]
    bars = axes[1].bar(bl, bv, color=cv, width=0.5)
    for bar, val in zip(bars, bv):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
                     f'{val:.1f}%', ha='center', color='white', fontsize=12, fontweight='bold')
    axes[1].set_ylabel("발현 세포 비율 (%)", color='white')
    axes[1].set_title(f"{gene_name} 발현 세포 비율", color='white', fontsize=12, fontweight='bold')
    axes[1].set_ylim(0, max(bv+[1])*1.3)
    ms, ss, ml = [], [], []
    for e, label in [(en,'정상 간'),(ec,'간암')]:
        if e is not None:
            pos = e[e > 0]
            ms.append(float(pos.mean()) if len(pos)>0 else 0.0)
            ss.append(float(pos.std())  if len(pos)>0 else 0.0)
            ml.append(label)
    mc = [c for c,e in zip(cv,[en,ec]) if e is not None]
    bars3 = axes[2].bar(ml, ms, yerr=ss, color=mc, width=0.5,
                        capsize=6, error_kw={'ecolor':'white','elinewidth':1.5})
    for bar, m in zip(bars3, ms):
        axes[2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(ss+[0.01])*0.1,
                     f'{m:.2f}', ha='center', color='white', fontsize=12)
    axes[2].set_ylabel("평균 발현량 (±std)", color='white')
    axes[2].set_title(f"{gene_name} 평균 발현량", color='white', fontsize=12, fontweight='bold')
    fig.suptitle(f"정상 간 vs 간암 – {gene_name} 발현 비교",
                 color='#ffd93d', fontsize=14, fontweight='bold')
    plt.tight_layout()
    stats_txt = []
    if en is not None and ec is not None:
        m_n = float(en[en>0].mean()) if (en>0).any() else 0.0
        m_c = float(ec[ec>0].mean()) if (ec>0).any() else 0.0
        fc  = m_c/m_n if m_n > 0 else float('inf')
        pn, pc = (en>0).sum()/NORMAL['n_cells']*100, (ec>0).sum()/CANCER['n_cells']*100
        stats_txt = [
            f"**Fold Change (암/정상)**: {'∞' if fc==float('inf') else f'{fc:.2f}x'}  →  {'상향' if fc>1 else '하향'}",
            f"**발현 비율**: 정상 {pn:.1f}% → 암 {pc:.1f}%",
            f"**정상 평균**: {m_n:.2f}  |  **암 평균**: {m_c:.2f}",
        ]
    return fig, "\n\n".join(stats_txt)


def compare_top_deg(top_n):
    top_n = int(top_n)
    gm_n  = NORMAL['expr_matrix'][NORMAL['gene_indices'], :]
    gm_c  = CANCER['expr_matrix'][CANCER['gene_indices'], :]
    n_mu  = {g: float(v) for g,v in zip(NORMAL['gene_names'], np.array(gm_n.mean(axis=1)).flatten())}
    c_mu  = {g: float(v) for g,v in zip(CANCER['gene_names'], np.array(gm_c.mean(axis=1)).flatten())}
    fc_list = [(g, np.log2((c_mu.get(g,0)+0.001)/(n_mu.get(g,0)+0.001)))
               for g in COMMON_GENES if n_mu.get(g,0) > 0.005]
    fc_list.sort(key=lambda x: x[1])
    down_top, up_top = fc_list[:top_n], fc_list[-top_n:][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=90)
    fig.patch.set_facecolor('#1a1a2e')
    for ax, data, title, cm_name in [
        (axes[0], up_top,   f"암에서 상향 발현 상위 {top_n}개 (↑)", 'Reds'),
        (axes[1], down_top, f"암에서 하향 발현 상위 {top_n}개 (↓)", 'Blues'),
    ]:
        ax.set_facecolor('#1a1a2e')
        gs, fcs = [d[0] for d in data], [d[1] for d in data]
        inten = [abs(f) for f in fcs]; mi = max(inten) if inten else 1
        bar_c = [getattr(plt.cm, cm_name)(v/mi*0.8+0.2) for v in inten]
        ax.barh(range(len(gs)), fcs, color=bar_c)
        ax.set_yticks(range(len(gs))); ax.set_yticklabels(gs, fontsize=9, color='white')
        ax.axvline(0, color='white', linewidth=0.8, linestyle='--')
        ax.set_xlabel("log2 Fold Change (암/정상)", color='white')
        ax.set_title(title, color='white', fontsize=12, fontweight='bold')
        ax.tick_params(colors='white')
        for sp in ax.spines.values(): sp.set_color('#444')
    fig.suptitle("정상 vs 간암 – 차등 발현 유전자 (DEG)",
                 color='#ffd93d', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════════════════════
# TAB 5
# ════════════════════════════════════════════════════════════════════════════
def cluster_count_both():
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), dpi=90)
    fig.patch.set_facecolor('#1a1a2e')
    for ax, (s, label) in zip(axes, [(NORMAL,'정상 간'),(CANCER,'간암')]):
        apply_dark(ax)
        nc = s['n_clusters']
        counts = [(s['cluster_ids']==k).sum() for k in range(nc)]
        cmap   = plt.get_cmap('tab20', nc)
        bars   = ax.bar(range(nc), counts, color=[cmap(k/nc) for k in range(nc)])
        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+100,
                    f'{cnt/1000:.1f}k', ha='center', color='white', fontsize=7)
        ax.set_title(f"{label} – 클러스터별 세포 수", color='white', fontsize=12, fontweight='bold')
        ax.set_xlabel("클러스터", color='#aaa'); ax.set_ylabel("세포 수", color='#aaa')
        ax.set_xticks(range(nc)); ax.set_xticklabels([f'C{k}' for k in range(nc)], color='white', fontsize=8)
    plt.tight_layout()
    return fig


def cluster_heatmap(sample_label, top_n):
    s  = NORMAL if sample_label == "정상 간" else CANCER
    gm = s['expr_matrix'][s['gene_indices'], :]
    nc = s['n_clusters']
    cl_means = np.zeros((nc, len(s['gene_names'])), dtype=np.float32)
    for k in range(nc):
        mask = s['cluster_ids'] == k
        if mask.sum() > 0:
            cl_means[k] = np.array(gm[:, mask].mean(axis=1)).flatten()
    fc = cl_means / (cl_means.mean(axis=0) + 1e-6)
    top_set = set()
    for k in range(nc):
        top_set.update(np.argsort(fc[k])[-int(top_n):].tolist())
    top_genes = sorted(list(top_set))
    hm = cl_means[:, top_genes]
    hm_norm = (hm - hm.min(0)) / (hm.max(0) - hm.min(0) + 1e-9)
    fig, ax = plt.subplots(figsize=(max(14, len(top_genes)*0.38), 7), dpi=90)
    fig.patch.set_facecolor('#1a1a2e'); ax.set_facecolor('#111111')
    im = ax.imshow(hm_norm, aspect='auto', cmap='RdYlBu_r', vmin=0, vmax=1)
    ax.set_xticks(range(len(top_genes)))
    ax.set_xticklabels([s['gene_names'][i] for i in top_genes], rotation=90, fontsize=7, color='white')
    ax.set_yticks(range(nc))
    ax.set_yticklabels([f"C{k} ({int((s['cluster_ids']==k).sum()/1000)}k)" for k in range(nc)],
                       fontsize=9, color='white')
    ax.set_title(f"{sample_label} – 클러스터 x 유전자 히트맵", color='white', fontsize=13, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.7).ax.yaxis.set_tick_params(color='white')
    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════════════════════
# TAB 6
# ════════════════════════════════════════════════════════════════════════════
def gene_search(query):
    query = query.strip().upper()
    if not query: return pd.DataFrame()
    matches = [g for g in COMMON_GENES if query in g][:20]
    if not matches:
        return pd.DataFrame({'결과': [f"'{query}' 검색 결과 없음"]})
    rows = []
    for g in matches:
        en, ec = get_expr(NORMAL, g), get_expr(CANCER, g)
        pn  = (en>0).sum()/NORMAL['n_cells']*100 if en is not None else 0
        pc  = (ec>0).sum()/CANCER['n_cells']*100  if ec is not None else 0
        mn  = float(en[en>0].mean()) if (en is not None and (en>0).any()) else 0.0
        mc  = float(ec[ec>0].mean()) if (ec is not None and (ec>0).any()) else 0.0
        fc  = mc/mn if mn > 0 else float('inf')
        rows.append({'유전자':g,
                     '정상 발현(%)':f'{pn:.1f}%','정상 평균':f'{mn:.2f}',
                     '암 발현(%)':f'{pc:.1f}%','암 평균':f'{mc:.2f}',
                     'Fold Change':'∞' if fc==float('inf') else f'{fc:.2f}x'})
    return pd.DataFrame(rows)


def compare_two_genes(gene1, gene2):
    g1, g2 = gene1.strip().upper(), gene2.strip().upper()
    e1n, e2n = get_expr(NORMAL, g1), get_expr(NORMAL, g2)
    e1c, e2c = get_expr(CANCER, g1), get_expr(CANCER, g2)
    if e1n is None or e2n is None:
        miss = [g for g,e in [(g1,e1n),(g2,e2n)] if e is None]
        return None, f"정상 샘플에서 찾을 수 없음: {', '.join(miss)}"
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=85)
    fig.patch.set_facecolor('#1a1a2e')
    for ri, (s, idx, hx, hy, label, ea, eb) in enumerate([
        (NORMAL, NORMAL_IDX, NORMAL_HE_X, NORMAL_HE_Y, '정상 간', e1n, e2n),
        (CANCER, CANCER_IDX, CANCER_HE_X, CANCER_HE_Y, '간암',    e1c, e2c),
    ]):
        if ea is None or eb is None: continue
        xa, xb   = ea[idx], eb[idx]
        both     = (xa>0)&(xb>0); only1 = (xa>0)&(xb==0)
        only2    = (xa==0)&(xb>0); neither = (xa==0)&(xb==0)
        ax = axes[ri][0]; apply_dark(ax)
        ax.scatter(xa[neither], xb[neither], s=1, c='#222', alpha=0.2)
        ax.scatter(xa[only1],   xb[only1],   s=3, c='#ff6b6b', alpha=0.6, label=f'{g1}만')
        ax.scatter(xa[only2],   xb[only2],   s=3, c='#4ecdc4', alpha=0.6, label=f'{g2}만')
        ax.scatter(xa[both],    xb[both],    s=5, c='#ffd93d', alpha=0.9, label='동시발현')
        ax.set_xlabel(g1, color='white'); ax.set_ylabel(g2, color='white')
        ax.set_title(f"{label} – 발현 산점도", color='white', fontsize=11)
        ax.legend(facecolor='#333', edgecolor='#555', labelcolor='white', fontsize=8)
        ax2 = axes[ri][1]; apply_dark(ax2)
        he = NORMAL_HE if ri == 0 else CANCER_HE
        ax2.imshow(he, aspect='equal', origin='upper', alpha=0.8)
        ax2.scatter(hx[idx][neither], hy[idx][neither], s=1, c='#111', alpha=0.1)
        ax2.scatter(hx[idx][only1],   hy[idx][only1],   s=2, c='#ff6b6b', alpha=0.6, label=f'{g1}만')
        ax2.scatter(hx[idx][only2],   hy[idx][only2],   s=2, c='#4ecdc4', alpha=0.6, label=f'{g2}만')
        ax2.scatter(hx[idx][both],    hy[idx][both],    s=5, c='#ffd93d', alpha=0.9, label='동시발현')
        ax2.set_title(f"{label} – H&E 공간 분포", color='white', fontsize=11)
        ax2.legend(facecolor='#333', edgecolor='#555', labelcolor='white', fontsize=8)
        ax2.axis('off')
    fig.suptitle(f"{g1}  vs  {g2}  –  정상 / 간암 비교",
                 color='#ffd93d', fontsize=13, fontweight='bold')
    plt.tight_layout()
    stats_txt = []
    for s, ea, eb, label in [(NORMAL,e1n,e2n,'정상'),(CANCER,e1c,e2c,'암')]:
        if ea is not None and eb is not None:
            bc = int(((ea>0)&(eb>0)).sum())
            stats_txt.append(f"**{label}** 동시발현: {bc:,}개 ({bc/s['n_cells']*100:.1f}%)")
    return fig, "\n\n".join(stats_txt)


# ════════════════════════════════════════════════════════════════════════════
# TAB 7 : KimiaNet Grad-CAM
# ════════════════════════════════════════════════════════════════════════════
def _extract_tile(he_img, cx_pct, cy_pct, tile_size):
    h, w = he_img.shape[:2]
    cx = int(cx_pct / 100 * w); cy = int(cy_pct / 100 * h)
    half = tile_size // 2
    x0 = max(0, cx - half); y0 = max(0, cy - half)
    x1 = min(w, x0 + tile_size); y1 = min(h, y0 + tile_size)
    return he_img[y0:y1, x0:x1], x0, y0, x1, y1


def run_gradcam_tile(sample_label, cx_pct, cy_pct, tile_size):
    he = NORMAL_HE if sample_label == "정상 간" else CANCER_HE
    tile, x0, y0, x1, y1 = _extract_tile(he, cx_pct, cy_pct, tile_size)
    if tile.size == 0:
        return None, "유효하지 않은 타일 영역입니다."
    tile_rgb = Image.fromarray(tile).convert('RGB')
    img_t    = PREPROCESS(tile_rgb).unsqueeze(0)
    cam, class_idx, confidence = _GRADCAM.compute(img_t)
    th, tw = tile.shape[:2]
    cam_up = np.array(Image.fromarray((cam*255).astype(np.uint8)).resize((tw, th),
                      resample=Image.BILINEAR)) / 255.0
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=90)
    fig.patch.set_facecolor('#1a1a2e')
    axes[0].imshow(tile, aspect='equal', origin='upper')
    axes[0].set_title("H&E 원본 타일", color='white', fontsize=11, fontweight='bold')
    axes[0].axis('off')
    im_cam = axes[1].imshow(cam_up, cmap='jet', aspect='equal', origin='upper', vmin=0, vmax=1)
    plt.colorbar(im_cam, ax=axes[1], shrink=0.8).set_label('Grad-CAM 강도', color='white', fontsize=8)
    axes[1].set_title("Grad-CAM 히트맵 (denseblock4)", color='white', fontsize=11, fontweight='bold')
    axes[1].axis('off')
    axes[2].imshow(tile, aspect='equal', origin='upper')
    axes[2].imshow(cam_up, cmap='jet', alpha=0.45, aspect='equal', origin='upper', vmin=0, vmax=1)
    axes[2].set_title(f"Grad-CAM 오버레이\n예측 클래스: {class_idx} | 확신도: {confidence:.1%}",
                      color='white', fontsize=11, fontweight='bold')
    axes[2].axis('off')
    fig.suptitle(f"KimiaNet Grad-CAM [{sample_label}]  타일 ({x0},{y0})~({x1},{y1})",
                 color='#ffd93d', fontsize=13, fontweight='bold')
    plt.tight_layout()
    report = (f"**예측 클래스**: {class_idx}  |  **확신도**: {confidence:.1%}\n\n"
              f"**타일 위치**: ({x0}, {y0}) ~ ({x1}, {y1}) 픽셀  (HE_LEVEL={HE_LEVEL})\n\n"
              f"> Grad-CAM: DenseNet-121 `features.denseblock4` 활성화 가중 합산 → ReLU → 정규화")
    return fig, report


# ════════════════════════════════════════════════════════════════════════════
# TAB 8 : Grad-CAM × 유전자 발현 상관분석
# ════════════════════════════════════════════════════════════════════════════
def _sample_context(sample_label):
    if sample_label == "정상 간":
        return NORMAL, NORMAL_HE, NORMAL_HE_X, NORMAL_HE_Y
    return CANCER, CANCER_HE, CANCER_HE_X, CANCER_HE_Y


def _gradcam_gene_corr_metrics(sample_label, gene_name, cx_pct, cy_pct, tile_size, grid_res):
    s, he, hx, hy = _sample_context(sample_label)
    expr = get_expr(s, gene_name)
    if expr is None:
        sim = [g for g in s['gene_names'] if gene_name.lower() in g.lower()][:5]
        msg = f"유전자 '{gene_name}'을 찾을 수 없습니다."
        if sim:
            msg += f" 유사 유전자: {', '.join(sim)}"
        return None, msg

    tile, x0, y0, x1, y1 = _extract_tile(he, cx_pct, cy_pct, tile_size)
    if tile.size == 0:
        return None, "유효하지 않은 타일 영역입니다."

    th, tw = tile.shape[:2]
    img_t = PREPROCESS(Image.fromarray(tile).convert('RGB')).unsqueeze(0)
    cam, class_idx, confidence = _GRADCAM.compute(img_t)
    cam_grid = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (grid_res, grid_res), resample=Image.BILINEAR)
    ) / 255.0

    in_tile = (hx >= x0) & (hx < x1) & (hy >= y0) & (hy < y1)
    n_in = int(in_tile.sum())
    if n_in < 5:
        return None, f"타일 내 세포 수가 너무 적습니다 ({n_in}개)."

    expr_grid = np.zeros((grid_res, grid_res), dtype=np.float32)
    count_grid = np.zeros((grid_res, grid_res), dtype=np.int32)
    cx_rel = np.clip(((hx[in_tile] - x0) / tw * grid_res).astype(int), 0, grid_res - 1)
    cy_rel = np.clip(((hy[in_tile] - y0) / th * grid_res).astype(int), 0, grid_res - 1)
    expr_in = expr[in_tile]
    for i in range(n_in):
        expr_grid[cy_rel[i], cx_rel[i]] += expr_in[i]
        count_grid[cy_rel[i], cx_rel[i]] += 1

    with np.errstate(divide='ignore', invalid='ignore'):
        expr_avg = np.where(count_grid > 0, expr_grid / count_grid, np.nan)

    valid = count_grid.flatten() > 0
    cam_v = cam_grid.flatten()[valid]
    expr_v = expr_avg.flatten()[valid]
    valid_grids = int(valid.sum())
    if valid_grids < 4:
        return None, "상관분석을 위한 유효 격자 셀이 부족합니다 (최소 4개 필요)."

    pr, pp = sst.pearsonr(cam_v, expr_v)
    sr, spv = sst.spearmanr(cam_v, expr_v)
    return dict(
        sample_label=sample_label, gene_name=gene_name,
        cx_pct=float(cx_pct), cy_pct=float(cy_pct), tile_size=int(tile_size), grid_res=int(grid_res),
        x0=int(x0), y0=int(y0), x1=int(x1), y1=int(y1), th=int(th), tw=int(tw),
        tile=tile, hx=hx, hy=hy, expr=expr, expr_in=expr_in, in_tile=in_tile,
        cam=cam, cam_grid=cam_grid, expr_avg=expr_avg, count_grid=count_grid,
        cam_v=cam_v, expr_v=expr_v, pearson_r=float(pr), pearson_p=float(pp),
        spearman_rho=float(sr), spearman_p=float(spv), n_cells=int(n_in),
        valid_grids=valid_grids, total_grids=int(grid_res * grid_res),
        class_idx=int(class_idx), confidence=float(confidence),
    ), None


def run_gradcam_correlation(sample_label, gene_name, cx_pct, cy_pct, tile_size, grid_res):
    gene_name = gene_name.strip().upper()
    if not gene_name:
        return None, "유전자 이름을 입력하세요."
    s   = NORMAL if sample_label == "정상 간" else CANCER
    he  = NORMAL_HE if sample_label == "정상 간" else CANCER_HE
    hx  = NORMAL_HE_X if sample_label == "정상 간" else CANCER_HE_X
    hy  = NORMAL_HE_Y if sample_label == "정상 간" else CANCER_HE_Y
    expr = get_expr(s, gene_name)
    if expr is None:
        sim = [g for g in s['gene_names'] if gene_name.lower() in g.lower()][:5]
        return None, f"유전자 '{gene_name}'을 찾을 수 없습니다." + (
            f"\n\n유사 유전자: {', '.join(sim)}" if sim else "")
    tile, x0, y0, x1, y1 = _extract_tile(he, cx_pct, cy_pct, tile_size)
    if tile.size == 0:
        return None, "유효하지 않은 타일 영역입니다."
    th, tw = tile.shape[:2]
    img_t = PREPROCESS(Image.fromarray(tile).convert('RGB')).unsqueeze(0)
    cam, class_idx, confidence = _GRADCAM.compute(img_t)
    cam_grid = np.array(
        Image.fromarray((cam*255).astype(np.uint8)).resize(
            (grid_res, grid_res), resample=Image.BILINEAR)
    ) / 255.0
    in_tile = (hx >= x0) & (hx < x1) & (hy >= y0) & (hy < y1)
    n_in = int(in_tile.sum())
    if n_in < 5:
        return None, (f"타일 내 세포 수가 너무 적습니다 ({n_in}개).\n"
                      "타일 크기를 늘리거나 다른 위치를 시도하세요.")
    expr_grid  = np.zeros((grid_res, grid_res), dtype=np.float32)
    count_grid = np.zeros((grid_res, grid_res), dtype=np.int32)
    cx_rel = np.clip(((hx[in_tile] - x0) / tw * grid_res).astype(int), 0, grid_res-1)
    cy_rel = np.clip(((hy[in_tile] - y0) / th * grid_res).astype(int), 0, grid_res-1)
    expr_in = expr[in_tile]
    for i in range(n_in):
        expr_grid[cy_rel[i], cx_rel[i]]  += expr_in[i]
        count_grid[cy_rel[i], cx_rel[i]] += 1
    with np.errstate(divide='ignore', invalid='ignore'):
        expr_avg = np.where(count_grid > 0, expr_grid / count_grid, np.nan)
    valid = count_grid.flatten() > 0
    cam_v  = cam_grid.flatten()[valid]
    expr_v = expr_avg.flatten()[valid]
    if len(cam_v) < 4:
        return None, "상관분석을 위한 유효 격자 셀이 부족합니다 (최소 4개 필요)."
    pr, pp = sst.pearsonr(cam_v, expr_v)
    sr, sp = sst.spearmanr(cam_v, expr_v)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=90)
    fig.patch.set_facecolor('#1a1a2e')
    ax1 = axes[0, 0]; apply_dark(ax1)
    ax1.imshow(tile, aspect='equal', origin='upper')
    sc = ax1.scatter(hx[in_tile]-x0, hy[in_tile]-y0, s=8, c=expr_in, cmap='hot',
                     alpha=0.8, linewidths=0, vmin=0,
                     vmax=safe_vmax(expr_in) if (expr_in>0).any() else 1)
    cb1 = plt.colorbar(sc, ax=ax1, shrink=0.8)
    cb1.set_label('발현량', color='white', fontsize=8)
    plt.setp(cb1.ax.yaxis.get_ticklabels(), color='white')
    ax1.set_title(f"H&E + {gene_name} 발현 ({n_in}개 세포)", color='white', fontsize=11, fontweight='bold')
    ax1.set_xlim(0, tw); ax1.set_ylim(th, 0); ax1.axis('off')
    ax2 = axes[0, 1]; apply_dark(ax2)
    cam_up = np.array(Image.fromarray((cam*255).astype(np.uint8)).resize((tw, th), Image.BILINEAR)) / 255.0
    ax2.imshow(tile, aspect='equal', origin='upper')
    ax2.imshow(cam_up, cmap='jet', alpha=0.5, aspect='equal', origin='upper', vmin=0, vmax=1)
    ax2.set_title(f"KimiaNet Grad-CAM\n클래스: {class_idx} | 확신도: {confidence:.1%}",
                  color='white', fontsize=11, fontweight='bold')
    ax2.axis('off')
    ax3 = axes[1, 0]; apply_dark(ax3)
    expr_disp_grid = np.where(count_grid > 0, expr_avg, 0)
    im3 = ax3.imshow(expr_disp_grid, cmap='hot', aspect='auto', origin='upper')
    cb3 = plt.colorbar(im3, ax=ax3, shrink=0.8)
    cb3.set_label('평균 발현량', color='white', fontsize=8)
    plt.setp(cb3.ax.yaxis.get_ticklabels(), color='white')
    ax3.set_title(f"{gene_name} 공간 발현 밀도 ({grid_res}x{grid_res} 격자)",
                  color='white', fontsize=11, fontweight='bold')
    ax3.tick_params(colors='white')
    ax4 = axes[1, 1]; apply_dark(ax4)
    ax4.scatter(cam_v, expr_v, s=30, c='#4ecdc4', alpha=0.75, edgecolors='none')
    if len(cam_v) > 2:
        z = np.polyfit(cam_v, expr_v, 1)
        xr = np.linspace(cam_v.min(), cam_v.max(), 60)
        ax4.plot(xr, np.polyval(z, xr), '--', color='#ffd93d', linewidth=1.8, label='회귀선')
        ax4.legend(facecolor='#333', edgecolor='#555', labelcolor='white', fontsize=9)
    ax4.set_xlabel("Grad-CAM 활성화 강도", color='white', fontsize=10)
    ax4.set_ylabel(f"{gene_name} 평균 발현량", color='white', fontsize=10)
    r_interp = ("강한 양의 상관" if pr > 0.5 else
                "중간 양의 상관" if pr > 0.3 else
                "강한 음의 상관" if pr < -0.5 else
                "중간 음의 상관" if pr < -0.3 else "약한/무 상관")
    ax4.set_title(f"공간 상관분석\nPearson r = {pr:.3f}  (p = {pp:.2e})\nSpearman ρ = {sr:.3f}  (p = {sp:.2e})",
                  color='white', fontsize=10, fontweight='bold')
    ax4.tick_params(colors='white')
    fig.suptitle(f"KimiaNet Grad-CAM  x  {gene_name} 발현 공간 상관분석  [{sample_label}]",
                 color='#ffd93d', fontsize=14, fontweight='bold')
    plt.tight_layout()
    sig_p = lambda p: "유의 (p < 0.05)" if p < 0.05 else "비유의 (p >= 0.05)"
    report = (
        f"### Grad-CAM x {gene_name} 공간 상관분석 결과  [{sample_label}]\n\n"
        f"| 분석 | 계수 | p-value | 유의성 |\n"
        f"|------|------|---------|--------|\n"
        f"| **Pearson r** | `{pr:.4f}` | `{pp:.3e}` | {sig_p(pp)} |\n"
        f"| **Spearman ρ** | `{sr:.4f}` | `{sp:.3e}` | {sig_p(sp)} |\n\n"
        f"**해석**: Grad-CAM 활성 영역과 `{gene_name}` 발현량의 공간 상관은 **{r_interp}** 입니다.\n\n"
        f"타일 내 세포 수: **{n_in}개** | 유효 격자: **{int(valid.sum())} / {grid_res*grid_res}개** | "
        f"격자 해상도: **{grid_res}x{grid_res}**\n\n"
        f"> 격자 셀에 세포가 없는 경우 상관 계산에서 제외됩니다."
    )
    return fig, report


# ════════════════════════════════════════════════════════════════════════════
# TAB 9 : 다중 타일/샘플 반복 검증
# ════════════════════════════════════════════════════════════════════════════
def _fisher_mean_r(r_values):
    vals = np.asarray([r for r in r_values if np.isfinite(r)], dtype=np.float64)
    if len(vals) == 0:
        return np.nan, np.nan
    vals = np.clip(vals, -0.999999, 0.999999)
    mean_z = float(np.mean(np.arctanh(vals)))
    return mean_z, float(np.tanh(mean_z))


def _one_sample_stats(z_values):
    vals = np.asarray([z for z in z_values if np.isfinite(z)], dtype=np.float64)
    if len(vals) < 3:
        return np.nan, np.nan
    try:
        t_p = float(sst.ttest_1samp(vals, 0.0, alternative='less').pvalue)
    except TypeError:
        t_p = float(sst.ttest_1samp(vals, 0.0).pvalue / 2)
    try:
        w_p = float(sst.wilcoxon(vals, alternative='less').pvalue)
    except Exception:
        w_p = np.nan
    return t_p, w_p


def run_gradcam_batch_correlation(sample_choice, gene_name, tile_size, grid_res,
                                  tiles_per_axis, min_valid_grids, min_cells):
    gene_name = gene_name.strip().upper()
    if not gene_name:
        return None, None, "유전자 이름을 입력하세요."

    sample_labels = ["정상 간", "간암"] if sample_choice == "둘 다" else [sample_choice]
    centers = np.linspace(10, 90, int(tiles_per_axis))
    rows = []
    skipped = []

    for sample_label in sample_labels:
        for cy_pct in centers:
            for cx_pct in centers:
                metrics, err = _gradcam_gene_corr_metrics(
                    sample_label, gene_name, cx_pct, cy_pct, int(tile_size), int(grid_res))
                tile_id = f"{sample_label}_{cx_pct:.0f}_{cy_pct:.0f}"
                if metrics is None:
                    skipped.append(dict(sample=sample_label, tile_id=tile_id, reason=err))
                    continue

                pass_qc = (
                    metrics['valid_grids'] >= int(min_valid_grids)
                    and metrics['n_cells'] >= int(min_cells)
                )
                r = metrics['pearson_r']
                fisher_z = float(np.arctanh(np.clip(r, -0.999999, 0.999999)))
                rows.append(dict(
                    sample=sample_label,
                    patient_id=sample_label,
                    tile_id=tile_id,
                    center_x_pct=round(metrics['cx_pct'], 1),
                    center_y_pct=round(metrics['cy_pct'], 1),
                    n_cells=metrics['n_cells'],
                    valid_grids=metrics['valid_grids'],
                    valid_grid_ratio=round(metrics['valid_grids'] / metrics['total_grids'], 4),
                    pearson_r=round(metrics['pearson_r'], 4),
                    pearson_p=metrics['pearson_p'],
                    spearman_rho=round(metrics['spearman_rho'], 4),
                    spearman_p=metrics['spearman_p'],
                    fisher_z=round(fisher_z, 4),
                    negative_corr=bool(metrics['pearson_r'] < 0),
                    pass_qc=bool(pass_qc),
                    class_idx=metrics['class_idx'],
                    confidence=round(metrics['confidence'], 4),
                ))

    df = pd.DataFrame(rows)
    if df.empty:
        msg = "분석 가능한 타일이 없습니다. 타일 크기를 늘리거나 격자/품질 기준을 낮춰보세요."
        if skipped:
            msg += f"\n\n스킵된 타일: {len(skipped)}개"
        return None, df, msg

    qc_df = df[df['pass_qc']].copy()
    summary_rows = []
    for sample_label, grp in qc_df.groupby('sample'):
        z_vals = grp['fisher_z'].astype(float).values
        mean_z, mean_r = _fisher_mean_r(grp['pearson_r'].astype(float).values)
        t_p, w_p = _one_sample_stats(z_vals)
        summary_rows.append(dict(
            sample=sample_label,
            n_tiles=int(len(grp)),
            mean_fisher_z=mean_z,
            fisher_mean_r=mean_r,
            median_r=float(grp['pearson_r'].median()),
            negative_tile_ratio=float((grp['pearson_r'] < 0).mean()),
            median_valid_grids=float(grp['valid_grids'].median()),
            median_cells=float(grp['n_cells'].median()),
            one_sided_t_p=t_p,
            wilcoxon_p=w_p,
        ))
    summary = pd.DataFrame(summary_rows)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=90)
    fig.patch.set_facecolor('#1a1a2e')
    for ax in axes.flatten():
        apply_dark(ax)

    ax = axes[0, 0]
    if not qc_df.empty:
        colors = {'정상 간': '#4ecdc4', '간암': '#ff6b6b'}
        for sample_label, grp in qc_df.groupby('sample'):
            ax.scatter(grp['valid_grids'], grp['pearson_r'], s=55,
                       color=colors.get(sample_label, '#ffd93d'), alpha=0.8,
                       label=sample_label, edgecolors='none')
        ax.axhline(0, color='#aaaaaa', linewidth=1)
        ax.set_xlabel("유효 격자 수", color='white')
        ax.set_ylabel("타일별 Pearson r", color='white')
        ax.set_title("품질 통과 타일의 상관계수", color='white', fontweight='bold')
        ax.legend(facecolor='#333', edgecolor='#555', labelcolor='white')
    else:
        ax.text(0.5, 0.5, "품질 기준을 통과한 타일이 없습니다", ha='center', va='center',
                color='white', transform=ax.transAxes)

    ax = axes[0, 1]
    if not summary.empty:
        bar_colors = ['#4ecdc4' if s == '정상 간' else '#ff6b6b' for s in summary['sample']]
        ax.bar(summary['sample'], summary['fisher_mean_r'], color=bar_colors, alpha=0.85)
        ax.axhline(0, color='#aaaaaa', linewidth=1)
        ax.set_ylabel("Fisher z 평균 -> r", color='white')
        ax.set_title("샘플/환자 단위 요약 상관", color='white', fontweight='bold')
        ax.tick_params(axis='x', colors='white')
    else:
        ax.text(0.5, 0.5, "요약 없음", ha='center', va='center', color='white', transform=ax.transAxes)

    ax = axes[1, 0]
    if not qc_df.empty:
        bins = np.linspace(-1, 1, 17)
        for sample_label, grp in qc_df.groupby('sample'):
            ax.hist(grp['pearson_r'], bins=bins, alpha=0.55, label=sample_label)
        ax.axvline(0, color='#aaaaaa', linewidth=1)
        ax.set_xlabel("Pearson r", color='white')
        ax.set_ylabel("타일 수", color='white')
        ax.set_title("상관계수 분포", color='white', fontweight='bold')
        ax.legend(facecolor='#333', edgecolor='#555', labelcolor='white')
    else:
        ax.text(0.5, 0.5, "분포 없음", ha='center', va='center', color='white', transform=ax.transAxes)

    ax = axes[1, 1]
    if not qc_df.empty:
        plot_df = qc_df if len(sample_labels) == 1 else qc_df[qc_df['sample'] == sample_labels[-1]]
        pivot = plot_df.pivot_table(index='center_y_pct', columns='center_x_pct',
                                    values='pearson_r', aggfunc='mean')
        im = ax.imshow(pivot.values, cmap='coolwarm', vmin=-1, vmax=1, origin='upper', aspect='auto')
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{c:.0f}" for c in pivot.columns], color='white', fontsize=8)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"{c:.0f}" for c in pivot.index], color='white', fontsize=8)
        ax.set_xlabel("타일 중심 X (%)", color='white')
        ax.set_ylabel("타일 중심 Y (%)", color='white')
        ax.set_title(f"공간별 r 히트맵 [{plot_df['sample'].iloc[0]}]", color='white', fontweight='bold')
        cb = plt.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label('Pearson r', color='white')
        plt.setp(cb.ax.yaxis.get_ticklabels(), color='white')
    else:
        ax.text(0.5, 0.5, "히트맵 없음", ha='center', va='center', color='white', transform=ax.transAxes)

    fig.suptitle(f"다중 타일 Grad-CAM x {gene_name} 반복 검증", color='#ffd93d',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    if summary.empty:
        report = (
            f"### 다중 타일/샘플 반복 검증 결과: {gene_name}\n\n"
            f"총 분석 타일: **{len(df)}개** | 품질 통과: **0개**\n\n"
            f"> 현재 기준: 유효 격자 >= {int(min_valid_grids)}, 세포 수 >= {int(min_cells)}"
        )
    else:
        table_lines = [
            "| 샘플/환자 | QC 타일 | Fisher 평균 r | 중앙값 r | 음의 상관 타일 비율 | t-test p | Wilcoxon p |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for _, row in summary.iterrows():
            table_lines.append(
                f"| {row['sample']} | {int(row['n_tiles'])} | {row['fisher_mean_r']:.4f} | "
                f"{row['median_r']:.4f} | {row['negative_tile_ratio']*100:.1f}% | "
                f"{row['one_sided_t_p']:.3e} | {row['wilcoxon_p']:.3e} |"
            )
        strongest = summary.iloc[int(np.nanargmin(summary['fisher_mean_r'].values))]
        report = (
            f"### 다중 타일/샘플 반복 검증 결과: {gene_name}\n\n"
            f"총 분석 타일: **{len(df)}개** | 품질 통과: **{len(qc_df)}개** | "
            f"스킵: **{len(skipped)}개**\n\n"
            + "\n".join(table_lines) +
            "\n\n"
            f"**해석 가이드**: Fisher 평균 r가 0보다 작고, 음의 상관 타일 비율이 높으며, "
            f"one-sided p-value가 0.05 미만이면 여러 타일에서 Grad-CAM과 `{gene_name}` 발현의 "
            f"공간적 불일치가 반복된다고 볼 수 있습니다.\n\n"
            f"가장 음의 경향이 큰 샘플: **{strongest['sample']}** "
            f"(Fisher 평균 r = **{strongest['fisher_mean_r']:.4f}**).\n\n"
            f"> 현재 QC 기준: 유효 격자 >= {int(min_valid_grids)}, 세포 수 >= {int(min_cells)}. "
            f"타일은 환자/샘플 내부에 중첩되어 있으므로 최종 논문용 통계는 환자 단위 요약을 우선하세요."
        )

    display_df = df.sort_values(['sample', 'pass_qc', 'pearson_r'], ascending=[True, False, True])
    return fig, display_df, report


# ════════════════════════════════════════════════════════════════════════════
# TAB 10 : KimiaNet 전이학습 유전자 발현 예측 (90% 상관분석)
# ════════════════════════════════════════════════════════════════════════════
def _extract_features_batch(he: np.ndarray, px: np.ndarray, py: np.ndarray,
                             patch_px: int = 112, batch_size: int = 32) -> np.ndarray:
    """각 세포 좌표에서 패치 추출 → KimiaNet 1024-dim 특징벡터 반환"""
    h, w = he.shape[:2]
    half = patch_px // 2
    preprocessed = []

    for cx, cy in zip(px.astype(int), py.astype(int)):
        x0 = max(0, cx - half); y0 = max(0, cy - half)
        x1 = min(w, x0 + patch_px); y1 = min(h, y0 + patch_px)
        patch = he[y0:y1, x0:x1]
        if patch.shape[0] < 4 or patch.shape[1] < 4:
            patch = np.ones((patch_px, patch_px, 3), dtype=np.uint8) * 230
        pil = Image.fromarray(patch).convert('RGB')
        preprocessed.append(PREPROCESS(pil))

    all_feats = []
    with torch.no_grad():
        for i in range(0, len(preprocessed), batch_size):
            batch = torch.stack(preprocessed[i:i+batch_size])
            f = _FEAT_EXTRACTOR(batch)   # (B, 1024)
            all_feats.append(f.numpy())

    return np.vstack(all_feats)


def run_expression_prediction(sample_label: str, gene_name: str,
                               n_cells: int, patch_px: int):
    """
    KimiaNet 전이학습 → Ridge Regression → 유전자 발현 예측 → 상관분석

    결과:
      - 5-fold CV Pearson r / R²
      - 이진 분류 정확도 (발현 / 미발현)
      - 실제 vs 예측 공간 분포 비교
    """
    try:
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import cross_val_predict
        from sklearn.metrics import r2_score
    except ImportError:
        return None, ("**scikit-learn 미설치**\n\n"
                      "`pip install scikit-learn` 후 재시도하세요.")

    gene_name = gene_name.strip().upper()
    n_cells   = int(n_cells)
    patch_px  = int(patch_px)

    s   = NORMAL if "정상" in sample_label else CANCER
    he  = NORMAL_HE  if "정상" in sample_label else CANCER_HE
    hx  = NORMAL_HE_X if "정상" in sample_label else CANCER_HE_X
    hy  = NORMAL_HE_Y if "정상" in sample_label else CANCER_HE_Y

    expr = get_expr(s, gene_name)
    if expr is None:
        sim = [g for g in s['gene_names'] if gene_name.lower() in g.lower()][:5]
        return None, (f"유전자 **'{gene_name}'** 을 찾을 수 없습니다." +
                      (f"\n\n유사 유전자: {', '.join(sim)}" if sim else ""))

    # ── 층화 샘플링 (발현 세포 : 미발현 세포 = 1 : 2) ──────────────────
    rng_l   = np.random.default_rng(42)
    pos_idx = np.where(expr > 0)[0]
    neg_idx = np.where(expr == 0)[0]
    n_pos   = min(n_cells // 3, len(pos_idx))
    n_neg   = min(n_cells - n_pos, len(neg_idx))

    if n_pos < 20:
        return None, (f"**'{gene_name}'** 의 발현 세포가 너무 적습니다 ({len(pos_idx)}개).\n"
                      "다른 유전자나 샘플을 시도하세요. 추천: GPC3, MKI67, TOP2A")

    sel = np.concatenate([
        rng_l.choice(pos_idx, n_pos, replace=False),
        rng_l.choice(neg_idx, n_neg, replace=False),
    ])
    rng_l.shuffle(sel)

    # ── KimiaNet 특징 추출 ──────────────────────────────────────────────
    print(f"  [예측] {len(sel)}개 패치 특징 추출 중 (patch={patch_px}px)...")
    feats = _extract_features_batch(he, hx[sel], hy[sel], patch_px)

    scaler = StandardScaler()
    X = scaler.fit_transform(feats)
    y = expr[sel].astype(np.float32)
    y_bin = (y > 0).astype(int)

    # ── Ridge Regression 5-fold CV ─────────────────────────────────────
    ridge    = Ridge(alpha=10.0)
    y_pred   = cross_val_predict(ridge, X, y, cv=5)

    r_val, p_val = sst.pearsonr(y, y_pred)
    r2_val       = r2_score(y, y_pred)

    # 이진 분류 정확도 (예측값 > pos_rate 분위수 → 발현)
    pos_rate    = n_pos / len(sel)
    threshold   = np.percentile(y_pred, (1 - pos_rate) * 100)
    y_pred_bin  = (y_pred >= threshold).astype(int)
    accuracy    = float((y_pred_bin == y_bin).mean()) * 100

    # ── 전체 공간에 예측 적용 (최대 2000개) ───────────────────────────
    n_sp   = min(2000, s['n_cells'])
    sp_idx = rng_l.choice(s['n_cells'], n_sp, replace=False)
    print(f"  [예측] 공간 예측 {n_sp}개 추출 중...")
    feats_sp  = _extract_features_batch(he, hx[sp_idx], hy[sp_idx], patch_px, batch_size=64)
    X_sp      = scaler.transform(feats_sp)

    ridge_final = Ridge(alpha=10.0)
    ridge_final.fit(X, y)
    y_pred_sp = ridge_final.predict(X_sp)
    y_actual_sp = expr[sp_idx]

    sp_r, sp_p = sst.pearsonr(y_actual_sp, y_pred_sp)

    # ── 4-패널 시각화 ──────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 14), dpi=90)
    fig.patch.set_facecolor('#1a1a2e')

    # [1] 실제 vs 예측 산점도
    ax1 = axes[0, 0]; apply_dark(ax1)
    colors_cv = np.where(y_bin == 1, '#ff6b6b', '#4ecdc4')
    ax1.scatter(y, y_pred, s=15, c=colors_cv, alpha=0.6, edgecolors='none')
    if len(y) > 2:
        z = np.polyfit(y, y_pred, 1)
        xr = np.linspace(y.min(), y.max(), 100)
        ax1.plot(xr, np.polyval(z, xr), '--', color='#ffd93d', lw=2, label='회귀선')
    ax1.legend(facecolor='#333', edgecolor='#555', labelcolor='white')
    ax1.set_xlabel(f"실제 {gene_name} 발현량", color='white', fontsize=10)
    ax1.set_ylabel("KimiaNet 예측 발현량", color='white', fontsize=10)
    ax1.set_title(
        f"실제 vs 예측 발현량 (5-fold CV)\n"
        f"Pearson r = {r_val:.3f}  |  R² = {r2_val:.3f}",
        color='white', fontsize=11, fontweight='bold')
    ax1.tick_params(colors='white')
    # 범례
    from matplotlib.patches import Patch
    ax1.legend(handles=[
        Patch(facecolor='#ff6b6b', label='발현 세포'),
        Patch(facecolor='#4ecdc4', label='미발현 세포'),
    ], facecolor='#333', edgecolor='#555', labelcolor='white', fontsize=9)

    # [2] 성능 지표 막대
    ax2 = axes[0, 1]; apply_dark(ax2)
    metric_vals  = [abs(r_val)*100, max(r2_val*100, 0), accuracy, abs(sp_r)*100]
    metric_names = ['Pearson |r|\n(CV, %)', 'R²\n(CV, %)', '이진분류\n정확도 (%)', '공간 Pearson\n|r| (%)']
    bar_colors   = ['#4ecdc4', '#45b7d1', '#ff6b6b', '#ffd93d']
    bars = ax2.bar(metric_names, metric_vals, color=bar_colors, width=0.55)
    for bar, val in zip(bars, metric_vals):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.8,
                 f'{val:.1f}%', ha='center', color='white', fontsize=11, fontweight='bold')
    ax2.axhline(y=90, color='#ff4444', linestyle='--', lw=1.5, alpha=0.8, label='목표 90%')
    ax2.axhline(y=70, color='#ffa500', linestyle=':', lw=1.2, alpha=0.6, label='참고 70%')
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("성능 (%)", color='white', fontsize=10)
    ax2.set_title("KimiaNet 전이학습 예측 성능 요약", color='white', fontsize=11, fontweight='bold')
    ax2.legend(facecolor='#333', edgecolor='#555', labelcolor='white', fontsize=9)
    ax2.tick_params(colors='white', axis='y')
    ax2.tick_params(colors='white', axis='x', labelsize=8)

    # [3] 실제 발현 공간 지도
    ax3 = axes[1, 0]; apply_dark(ax3)
    ax3.imshow(he, aspect='equal', origin='upper', alpha=0.85)
    ax3.set_xlim(0, he.shape[1]); ax3.set_ylim(he.shape[0], 0)
    vm_actual = safe_vmax(y_actual_sp) if y_actual_sp.max() > 0 else 1.0
    sc3 = ax3.scatter(hx[sp_idx], hy[sp_idx], s=3, c=y_actual_sp,
                      cmap='hot', alpha=0.7, linewidths=0, vmin=0, vmax=vm_actual)
    cb3 = plt.colorbar(sc3, ax=ax3, shrink=0.7)
    cb3.set_label('실제 발현량', color='white', fontsize=8)
    plt.setp(cb3.ax.yaxis.get_ticklabels(), color='white')
    ax3.set_title(f"실제 {gene_name} 발현 공간 분포\n(Ground Truth)", color='white', fontsize=11, fontweight='bold')
    ax3.axis('off')

    # [4] 예측 발현 공간 지도
    ax4 = axes[1, 1]; apply_dark(ax4)
    ax4.imshow(he, aspect='equal', origin='upper', alpha=0.85)
    ax4.set_xlim(0, he.shape[1]); ax4.set_ylim(he.shape[0], 0)
    vm_pred = np.percentile(y_pred_sp, 98) if y_pred_sp.max() > 0 else 1.0
    sc4 = ax4.scatter(hx[sp_idx], hy[sp_idx], s=3, c=y_pred_sp,
                      cmap='hot', alpha=0.7, linewidths=0,
                      vmin=y_pred_sp.min(), vmax=vm_pred)
    cb4 = plt.colorbar(sc4, ax=ax4, shrink=0.7)
    cb4.set_label('예측 발현량', color='white', fontsize=8)
    plt.setp(cb4.ax.yaxis.get_ticklabels(), color='white')
    ax4.set_title(f"KimiaNet 예측 {gene_name} 발현 공간 분포\n(AI Prediction)", color='white', fontsize=11, fontweight='bold')
    ax4.axis('off')

    fig.suptitle(
        f"KimiaNet 전이학습 유전자 발현 예측: {gene_name} [{sample_label}]  "
        f"(이진 정확도 {accuracy:.1f}%)",
        color='#ffd93d', fontsize=13, fontweight='bold')
    plt.tight_layout()

    # ── 결과 리포트 ──────────────────────────────────────────────────
    perf = ("✅ 목표 90% 달성!" if accuracy >= 90 else
            "🔶 80% 이상 (양호)" if accuracy >= 80 else
            "⚠️ 추가 개선 필요")

    report = f"""
### KimiaNet 전이학습 유전자 발현 예측 결과: **{gene_name}** [{sample_label}]

| 지표 | 값 | 해석 |
|------|-----|------|
| **Pearson r** (5-fold CV) | `{r_val:.4f}` (`{abs(r_val)*100:.1f}%`) | {'강한 상관' if abs(r_val)>0.5 else '중간 상관' if abs(r_val)>0.3 else '약한 상관'} |
| **R²** (5-fold CV) | `{r2_val:.4f}` | 발현량 분산의 {max(r2_val*100,0):.1f}% 설명 |
| **이진 분류 정확도** | `{accuracy:.1f}%` | {perf} |
| **공간 Pearson r** | `{sp_r:.4f}` (`{abs(sp_r)*100:.1f}%`) | 공간 분포 상관 (p={sp_p:.2e}) |

**학습 조건**:
- 훈련 세포: {len(sel)}개 (발현 {n_pos}개 + 미발현 {n_neg}개, 층화 샘플링)
- 패치 크기: {patch_px}×{patch_px}px → 실제 조직 {patch_px*16}×{patch_px*16}µm
- KimiaNet 특징: **1,024차원** (DenseNet-121 `features` Global Avg Pool)
- 모델: **Ridge Regression** (α=10, 5-fold Cross-Validation)
- 공간 예측: {n_sp}개 세포

**방법론 요약**:
> H&E 타일 → KimiaNet DenseNet-121 특징 추출 (1024-dim) → Ridge Regression 학습 → 공간 발현 예측 → Ground Truth와 상관분석

**교수님께 드리는 결과 요약**:
> WSI H&E 형태학 정보만으로 {gene_name} 발현 세포를 **{accuracy:.1f}%** 정확도로 예측할 수 있었습니다.
> 실제 공간전사체(Ground Truth)와 예측 발현 지도의 Pearson r = **{sp_r:.3f}**으로,
> 형태학-유전자 발현 간 {'강한' if abs(sp_r)>0.5 else '중간 수준의'} 공간 상관관계가 확인됩니다.
"""
    return fig, report


# ════════════════════════════════════════════════════════════════════════════
# Gradio UI
# ════════════════════════════════════════════════════════════════════════════
css = """
.tab-nav button { background:#f0f0f0; color:#333; border:none; padding:8px 16px; }
.tab-nav button.selected { background:#1d4ed8; color:#fff; font-weight:bold; }
.gradio-container * { box-sizing: border-box; }
input, textarea, select, .wrap { border: 1px solid #000 !important; border-radius: 4px !important; }
.block, .panel, .form, .box { border: 1px solid #000 !important; border-radius: 4px !important; }
.tabs, .tab-nav { border: 1px solid #000 !important; }
button { border: 1px solid #000 !important; }
table, th, td { border: 1px solid #000 !important; border-collapse: collapse !important; }
"""

with gr.Blocks(
    title="Human Liver Xenium + KimiaNet (2026-06-03 v2)",
    theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate").set(
        body_background_fill="white", body_text_color="black"),
    css=css
) as demo:

    gr.Markdown("""
    # Human Liver Xenium 공간전사체 + KimiaNet 유전자 발현 예측
    **정상 간 vs 간암 | DenseNet-121 전이학습 | Grad-CAM | 다중 타일 반복검증 | 유전자 발현 예측**
    """)

    with gr.Tabs():

        with gr.Tab("실험 개요"):
            gr.HTML(get_overview())

        with gr.Tab("H&E 세포 분포"):
            gr.Markdown("### H&E 슬라이드 위에 세포 공간 분포 시각화")
            color_radio  = gr.Radio(["전사체 수", "클러스터"], value="전사체 수", label="색상 기준")
            spatial_btn  = gr.Button("시각화 생성", variant="primary")
            spatial_plot = gr.Plot()
            spatial_btn.click(fn=plot_spatial_he, inputs=color_radio, outputs=spatial_plot)

        with gr.Tab("유전자 발현 지도"):
            gr.Markdown("### H&E 배경 위에 유전자 발현 오버레이 – 정상 vs 암")
            with gr.Row():
                gene_in  = gr.Textbox(label="유전자 (예: GPC3, CD8A, CYP3A4)", placeholder="GENE_NAME", scale=3)
                gene_btn = gr.Button("발현 지도", variant="primary", scale=1)
            gene_stats = gr.Markdown()
            gene_plot  = gr.Plot()
            gene_btn.click(fn=plot_gene_spatial, inputs=gene_in, outputs=[gene_plot, gene_stats])
            gene_in.submit(fn=plot_gene_spatial, inputs=gene_in, outputs=[gene_plot, gene_stats])
            gr.Markdown("---\n### 유전자 그룹 일괄 시각화")
            with gr.Row():
                grp_dd  = gr.Dropdown(choices=list(GENE_GROUPS.keys()), value="간암 마커 (HCC)", label="유전자 그룹")
                grp_btn = gr.Button("그룹 시각화", variant="secondary")
            grp_status = gr.Markdown()
            grp_plot   = gr.Plot()
            grp_btn.click(fn=plot_gene_group, inputs=grp_dd, outputs=[grp_plot, grp_status])

        with gr.Tab("정상 vs 암 비교"):
            gr.Markdown("### 단일 유전자 발현 비교")
            with gr.Row():
                cmp_gene = gr.Textbox(label="비교 유전자", placeholder="GENE_NAME", scale=3)
                cmp_btn  = gr.Button("비교 분석", variant="primary", scale=1)
            cmp_stats = gr.Markdown()
            cmp_plot  = gr.Plot()
            cmp_btn.click(fn=compare_violin, inputs=cmp_gene, outputs=[cmp_plot, cmp_stats])
            cmp_gene.submit(fn=compare_violin, inputs=cmp_gene, outputs=[cmp_plot, cmp_stats])
            gr.Markdown("---\n### 차등 발현 유전자 (DEG)")
            with gr.Row():
                deg_n   = gr.Slider(10, 30, value=20, step=5, label="상위 유전자 수")
                deg_btn = gr.Button("DEG 분석 실행", variant="primary")
            deg_plot = gr.Plot()
            deg_btn.click(fn=compare_top_deg, inputs=deg_n, outputs=deg_plot)

        with gr.Tab("클러스터 분석"):
            cnt_btn  = gr.Button("클러스터별 세포 수 비교", variant="primary")
            cnt_plot = gr.Plot()
            cnt_btn.click(fn=cluster_count_both, outputs=cnt_plot)
            gr.Markdown("---\n### 클러스터 x 유전자 히트맵")
            with gr.Row():
                smp_r  = gr.Radio(["정상 간", "간암"], value="간암", label="샘플")
                topn_s = gr.Slider(5, 20, value=10, step=1, label="클러스터당 상위 유전자 수")
                hm_btn = gr.Button("히트맵 생성", variant="primary")
            hm_plot = gr.Plot()
            hm_btn.click(fn=cluster_heatmap, inputs=[smp_r, topn_s], outputs=hm_plot)

        with gr.Tab("유전자 검색"):
            with gr.Row():
                srch_in  = gr.Textbox(label="검색어 (부분 일치)", placeholder="CD8, GPC, CYP...")
                srch_btn = gr.Button("검색", variant="primary")
            srch_out = gr.Dataframe()
            srch_btn.click(fn=gene_search, inputs=srch_in, outputs=srch_out)
            srch_in.submit(fn=gene_search, inputs=srch_in, outputs=srch_out)
            gr.Markdown("---\n### 두 유전자 공동발현 비교")
            with gr.Row():
                g1_in  = gr.Textbox(label="유전자 1", placeholder="GPC3")
                g2_in  = gr.Textbox(label="유전자 2", placeholder="CD8A")
                co_btn = gr.Button("공동발현 분석", variant="primary")
            co_stats = gr.Markdown()
            co_plot  = gr.Plot()
            co_btn.click(fn=compare_two_genes, inputs=[g1_in, g2_in], outputs=[co_plot, co_stats])

        with gr.Tab("KimiaNet Grad-CAM"):
            gr.Markdown("""
            ### KimiaNet (DenseNet-121) Grad-CAM 히트맵
            H&E 타일에서 KimiaNet이 병리 특징을 어느 영역에서 포착하는지 시각화합니다.
            """)
            with gr.Row():
                gc_sample = gr.Radio(["정상 간", "간암"], value="간암", label="샘플")
            with gr.Row():
                gc_cx   = gr.Slider(0, 100, value=50, step=1, label="타일 중심 X (%)")
                gc_cy   = gr.Slider(0, 100, value=50, step=1, label="타일 중심 Y (%)")
                gc_size = gr.Slider(128, 1024, value=448, step=64, label="타일 크기 (px, HE_LEVEL=4 기준)")
            gc_btn    = gr.Button("Grad-CAM 분석 실행", variant="primary")
            gc_report = gr.Markdown()
            gc_plot   = gr.Plot()
            gc_btn.click(fn=run_gradcam_tile,
                         inputs=[gc_sample, gc_cx, gc_cy, gc_size],
                         outputs=[gc_plot, gc_report])

        with gr.Tab("Grad-CAM x 유전자 발현 상관분석"):
            gr.Markdown("""
            ### Grad-CAM 활성화 영역 × 유전자 발현 공간 상관분석
            1. KimiaNet Grad-CAM 히트맵 생성  2. Xenium 발현 밀도 격자  3. Pearson/Spearman 상관계수

            > 높은 양의 상관 = AI 모델이 집중하는 영역과 해당 유전자 발현이 일치
            """)
            with gr.Row():
                corr_sample = gr.Radio(["정상 간", "간암"], value="간암", label="샘플")
                corr_gene   = gr.Textbox(label="유전자", placeholder="GENE_NAME", value="GPC3")
            with gr.Row():
                corr_cx   = gr.Slider(0, 100, value=50, step=1, label="타일 중심 X (%)")
                corr_cy   = gr.Slider(0, 100, value=50, step=1, label="타일 중심 Y (%)")
                corr_size = gr.Slider(256, 2048, value=512, step=64, label="타일 크기 (px)")
                corr_grid = gr.Slider(8, 32, value=16, step=4, label="격자 해상도 (NxN)")
            corr_btn    = gr.Button("상관분석 실행", variant="primary")
            corr_report = gr.Markdown()
            corr_plot   = gr.Plot()
            corr_btn.click(fn=run_gradcam_correlation,
                           inputs=[corr_sample, corr_gene, corr_cx, corr_cy, corr_size, corr_grid],
                           outputs=[corr_plot, corr_report])

        with gr.Tab("다중 타일/샘플 반복검증"):
            gr.Markdown("""
            ### 여러 타일에서 Grad-CAM × 유전자 발현 공간 상관 반복 분석
            단일 타일 결과가 재현되는지 확인하기 위해 격자형으로 여러 타일을 분석하고, 샘플/환자 단위 Fisher z 평균으로 요약합니다.

            > 권장: 먼저 3x3 또는 4x4로 빠르게 확인한 뒤, 품질 통과 타일이 충분하면 5x5 이상으로 확장하세요.
            """)
            with gr.Row():
                batch_sample = gr.Radio(["간암", "정상 간", "둘 다"], value="간암", label="샘플/환자")
                batch_gene = gr.Textbox(label="유전자", placeholder="GENE_NAME", value="GPC3")
            with gr.Row():
                batch_size = gr.Slider(256, 2048, value=512, step=64, label="타일 크기 (px)")
                batch_grid = gr.Slider(8, 32, value=16, step=4, label="격자 해상도 (NxN)")
                batch_axis = gr.Slider(2, 6, value=4, step=1, label="축당 타일 수")
            with gr.Row():
                batch_min_grids = gr.Slider(4, 80, value=20, step=1, label="최소 유효 격자 수")
                batch_min_cells = gr.Slider(5, 500, value=100, step=5, label="최소 세포 수")
            batch_btn = gr.Button("다중 타일 반복검증 실행", variant="primary")
            batch_report = gr.Markdown()
            batch_plot = gr.Plot()
            batch_table = gr.Dataframe(label="타일별 결과", wrap=True)
            batch_btn.click(
                fn=run_gradcam_batch_correlation,
                inputs=[batch_sample, batch_gene, batch_size, batch_grid,
                        batch_axis, batch_min_grids, batch_min_cells],
                outputs=[batch_plot, batch_table, batch_report]
            )

        # ── Tab 10 : KimiaNet 전이학습 유전자 발현 예측 ─────────────────
        with gr.Tab("🔬 유전자 발현 예측 (AI 학습)"):
            gr.Markdown("""
            ### KimiaNet DenseNet-121 전이학습 기반 유전자 발현 예측

            **연구 질문**: WSI H&E 이미지의 형태학 특징만으로 유전자 발현 패턴을 예측할 수 있는가?

            **방법론**:
            1. 각 세포 위치에서 H&E 패치 추출
            2. KimiaNet (DenseNet-121, 병리 전이학습) 특징 추출 → **1,024차원 벡터**
            3. **Ridge Regression** 학습 (5-fold Cross-Validation)
            4. 실제 Xenium 발현 (Ground Truth) vs KimiaNet 예측 발현 → 공간 상관분석

            > 목표: 이진 분류 정확도 ≥ 90%  |  공간 Pearson r ≥ 0.7
            > 추천 유전자: **GPC3** (간암 마커), **MKI67** (증식), **TOP2A** (종양)
            """)
            with gr.Row():
                pred_sample = gr.Radio(["정상 간", "간암"], value="간암", label="샘플")
                pred_gene   = gr.Textbox(label="유전자 (예: GPC3, MKI67, TOP2A)", value="GPC3")
            with gr.Row():
                pred_ncells = gr.Slider(50, 500, value=200, step=50,
                                        label="학습 세포 수 (많을수록 정확하지만 느림)")
                pred_patch  = gr.Slider(56, 224, value=112, step=28,
                                        label="패치 크기 (px, HE_LEVEL=4 기준 / ×16 = 실제 µm)")
            pred_btn    = gr.Button("🚀 KimiaNet 학습 & 발현 예측 실행 (1~3분 소요)", variant="primary")
            pred_report = gr.Markdown(value="""
> **사용 방법**: 유전자 입력 → 세포 수 설정 → 버튼 클릭
>
> - 200개 세포 기준 약 **1~2분** 소요
> - **GPC3** (간암 HCC 마커): 형태학 상관 높아 권장
> - **MKI67**: 세포 증식 마커, 종양 영역과 상관
> - patch 112px = 실제 조직 1,792µm × 1,792µm 영역 참고
            """)
            pred_plot   = gr.Plot()
            pred_btn.click(
                fn=run_expression_prediction,
                inputs=[pred_sample, pred_gene, pred_ncells, pred_patch],
                outputs=[pred_plot, pred_report]
            )

    gr.Markdown("""
    ---
    > 데이터: **10x Genomics Xenium Human Multi-Tissue and Cancer Panel** |
    정상 간 239,271 세포 | 간암 162,628 세포 | Xenium Onboard Analysis 1.9.0
    > AI 모델: **KimiaNet** (DenseNet-121, 병리 전이학습) | 생성일: **2026-06-03**
    """)


def _pick_gradio_port(start=8000, tries=50):
    env_port = os.environ.get("GRADIO_SERVER_PORT")
    if env_port:
        return int(env_port)
    for port in range(int(start), int(start) + int(tries)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    raise OSError(f"Cannot find empty port in range: {start}-{start + tries - 1}")


if __name__ == "__main__":
    server_port = _pick_gradio_port(8000, 50)
    print(f"Gradio 서버 시작: http://127.0.0.1:{server_port}")
    demo.launch(
        server_name="0.0.0.0",
        server_port=server_port,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate").set(
            body_background_fill="white", body_text_color="black"),
        debug=True,
        auth=None,
        inbrowser=False,
        share=False
    )
