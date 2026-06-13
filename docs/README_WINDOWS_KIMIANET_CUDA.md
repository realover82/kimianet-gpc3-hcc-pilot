# Windows Native CUDA KimiaNet 실행 방법

WSL에서 CUDA가 잡히지 않을 때는 Windows native Python에서 실행하는 것이 더 현실적입니다.

## 1. 준비 확인

Windows CMD 또는 PowerShell에서:

```bat
nvidia-smi
```

GPU 정보가 보여야 합니다.

## 2. 환경 설치

관리자 권한이 아니어도 보통 됩니다.

```bat
cd /d D:\ai_study_2\260326\tcga_lihc_download
windows_install_kimianet_cuda_env.bat
```

설치 후 마지막에 아래처럼 나와야 합니다.

```text
cuda: True
GPU 이름 출력
```

## 3. 실제 KimiaNet 학습 실행

```bat
cd /d D:\ai_study_2\260326\tcga_lihc_download
windows_run_kimianet_cuda_training.bat
```

실행 내용:

- TCGA-LIHC SVS 10개 읽기
- slide당 patch 16개 추출
- KimiaNet DenseNet121 CUDA feature 추출
- patch feature를 slide-level로 pooling
- GPC3-high/low leave-one-slide-out 평가
- 결과 CSV/JSON 저장

## 4. 결과 파일

```text
D:\ai_study_2\260326\tcga_lihc_download\actual_wsi_training\tcga_gpc3_kimianet_windows_results.json
D:\ai_study_2\260326\tcga_lihc_download\actual_wsi_training\tcga_gpc3_kimianet_windows_predictions.csv
```

사이트용 JSON도 같이 업데이트됩니다.

```text
D:\ai_study_2\260326\report03\tcga10_sim_site\assets\tcga_gpc3_wsi_actual_results.json
```

## 주의

TCGA RNA-seq는 bulk 데이터입니다. 따라서 이 분석은 `WSI -> GPC3-high/low` slide-level 예측입니다.
`Grad-CAM x GPC3 위치별 공간 상관`은 Xenium/Visium 같은 공간전사체에서만 가능합니다.

Windows에서 OpenSlide import가 실패하면:

```bat
pip install openslide-python openslide-bin
```

그래도 실패하면 OpenSlide Windows binary를 설치하고 `bin` 폴더를 PATH에 추가해야 합니다.
