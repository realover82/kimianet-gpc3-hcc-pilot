# KimiaNet GPC3 HCC Pilot

KimiaNet(DenseNet121) 기반 병리 이미지 분석으로 간암(HCC) marker gene인 `GPC3` 발현과의 관련성을 탐색한 프로젝트입니다.

이 repository는 GitHub 형상관리를 위한 경량 버전입니다. 원본 WSI, 10x Xenium 이미지, TCGA SVS/RNA 다운로드 파일, KimiaNet weight, fine-tuned PTH는 용량과 라이선스 문제로 포함하지 않습니다.

## 핵심 질문

H&E 병리 이미지 WSI에서 KimiaNet이 추출한 형태학적 feature 또는 Grad-CAM 관심 영역이 GPC3 발현과 관련이 있는가?

## 주요 결과 요약

### 10x Xenium 단일 간암 슬라이드

| 분석 | 결과 |
|---|---:|
| GPC3 예측 Pearson r, 5-fold CV | 0.2908 |
| GPC3 이진 분류 정확도 | 67.0% |
| 실제/예측 공간 Pearson r | 0.0812 |
| Grad-CAM x GPC3 Pearson r | -0.5836, p=0.0087 |
| Grad-CAM x GPC3 Spearman rho | -0.4530, p=0.0515 |

해석: 단일 tile에서는 Grad-CAM 관심 영역과 GPC3 고발현 영역이 공간적으로 일치하지 않고, 오히려 유의한 음의 상관이 관찰되었습니다. 단, 유효 grid가 19개로 제한적이므로 추가 tile/환자 검증이 필요합니다.

### TCGA-LIHC 10-case pilot

10x 단일 슬라이드 한계를 보완하기 위해 TCGA-LIHC에서 WSI(SVS)와 RNA-seq TSV가 매칭되는 10개 case를 구성했습니다.

| 지표 | 결과 |
|---|---:|
| cases | 10 |
| patches / slide | 16 |
| feature extractor | KimiaNet DenseNet121 |
| device | Windows native CUDA |
| slide-level accuracy | 70.0% |
| precision | 75.0% |
| recall | 60.0% |
| F1-score | 66.7% |
| AUROC | 0.56 |

주의: TCGA RNA-seq는 bulk 데이터입니다. 따라서 위치별 GPC3 발현 지도나 Grad-CAM x GPC3 공간 상관은 직접 계산할 수 없습니다. TCGA 분석은 slide-level GPC3-high/low weak supervision pilot입니다.

## Repository 구조

```text
app/
  liver_xenium_app_20260603-v2.py

tcga_pipeline/
  make_tcga_lihc_manifest.py
  download_gdc_manifest.py
  create_tcga10_outputs.py
  create_tcga_svs_thumbnails.py
  create_tcga_site_patch_assets.py
  train_tcga_gpc3_kimianet_windows.py
  train_tcga_gpc3_kimianet_finetune_windows.py
  windows_install_kimianet_cuda_env.bat
  windows_run_kimianet_cuda_training.bat
  windows_run_kimianet_finetune_pth.bat
  tcga_lihc_10_case_matching.csv
  tcga_lihc_10_gpc3_summary.csv
  tcga_lihc_manifest_summary.json

site/
  index.html
  Dockerfile
  assets/

docs/
  README_TCGA_LIHC_DOWNLOAD.md
  README_WINDOWS_KIMIANET_CUDA.md

reports/
  KimiaNet_GPC3_HCC_전체작업_과정및결과_정리.md
  KimiaNet_GPC3_HCC_연구결과_v2_light_21slide-v2-tcga10.pptx
```

## GitHub에 포함하지 않는 파일

다음 파일은 `.gitignore`로 제외합니다.

- TCGA SVS WSI: `*.svs`
- 10x H&E OME-TIF: `*.ome.tif`
- RNA-seq raw TSV: `*.rna_seq.augmented_star_gene_counts.tsv`
- Xenium raw folders: `*.zarr`, `xenium_*`
- Python virtual environments
- KimiaNet pretrained weights
- fine-tuned model weights: `*.pth`
- 생성된 WSI patch images: `site/assets/patches/`
- `.env`, API key, token, secret 파일

## 재현 흐름

1. TCGA-LIHC WSI/RNA manifest 생성
2. GDC에서 SVS/RNA TSV 다운로드
3. RNA TSV에서 GPC3 TPM 추출
4. median split으로 GPC3-high/low label 생성
5. OpenSlide로 WSI tissue patch 추출
6. KimiaNet DenseNet121에서 patch feature 계산
7. patch feature를 slide-level로 pooling
8. leave-one-slide-out으로 GPC3-high/low 평가
9. 웹 대시보드용 thumbnail/patch/overlay asset 생성

## Windows CUDA 실행

```bat
cd /d D:\ai_study_2\260326\tcga_lihc_download
windows_install_kimianet_cuda_env.bat
windows_run_kimianet_cuda_training.bat
windows_run_kimianet_finetune_pth.bat
```

## 웹 대시보드

로컬에서 정적 사이트로 확인:

```bash
cd site
python3 -m http.server 7910
```

도커:

```bash
cd site
docker build -t tcga-gpc3-sim:latest .
docker run -d --name tcga-gpc3-sim-7910 -p 7910:80 tcga-gpc3-sim:latest
```

## 최종 해석

본 pilot은 H&E 병리 이미지에 GPC3 발현과 관련된 일부 형태학적 신호가 있을 가능성을 보여줍니다. 그러나 10x 공간전사체 분석에서는 Grad-CAM 관심 영역과 GPC3 고발현 영역이 일치하지 않았고, TCGA 분석은 bulk RNA 기반 slide-level 예측이므로 patch-level spatial truth가 아닙니다.

향후에는 TCGA-LIHC 100개 이상 case로 확장하고, 가능하다면 다중 환자 Xenium/Visium 공간전사체 데이터에서 Grad-CAM x GPC3 공간 상관의 재현성을 검증해야 합니다.

