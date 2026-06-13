# KimiaNet 기반 HCC GPC3 예측 및 Grad-CAM 분석 전체 작업 정리

작성일: 2026-06-14  
프로젝트 경로: `D:\ai_study_2\260326`

## 1. 연구 질문

이번 작업의 핵심 질문은 다음과 같다.

> 병리 이미지 H&E WSI를 KimiaNet DenseNet121 기반 모델로 분석했을 때, 간암 marker gene인 GPC3 발현과 어느 정도 관련된 형태학적 신호를 찾을 수 있는가?

구체적으로는 두 가지 방향으로 진행했다.

1. 10x Xenium 공간전사체 데이터에서 GPC3 발현 위치와 Grad-CAM 모델 관심 영역이 공간적으로 일치하는지 분석했다.
2. 10x 데이터가 간암 슬라이드 1개라는 한계가 있어, TCGA-LIHC WSI와 bulk RNA-seq를 10개 case로 확장해 slide-level GPC3-high/low 예측 pilot을 구성했다.

## 2. 10x Xenium 단일 슬라이드 분석

사용 데이터:

- 10x Genomics Xenium Human Liver dataset
- 정상 간 1개 영역
- 간암 1개 영역
- H&E 이미지와 Xenium gene expression data
- 주요 target gene: `GPC3`

기존 앱:

- 원본: `D:\ai_study_2\260326\liver_xenium_app_20260603.py`
- 수정본: `D:\ai_study_2\260326\liver_xenium_app_20260603-v2.py`

수정한 주요 내용:

- Grad-CAM과 gene expression map을 같은 grid로 맞춰 Pearson/Spearman 공간 상관 계산
- 여러 tile 반복 분석을 위한 구조 추가
- 유효 grid 수, 세포 수, QC 조건 표시
- Fisher z 기반 tile/환자 단위 요약 아이디어 반영
- Gradio 포트 충돌을 줄이기 위한 자동 포트 처리

## 3. 10x GPC3 예측 결과

KimiaNet 전이학습 기반 GPC3 발현 예측 결과는 다음과 같았다.

| 지표 | 값 | 해석 |
|---|---:|---|
| Pearson r, 5-fold CV | 0.2908 | 약한 양의 상관 |
| R², 5-fold CV | -0.1504 | 설명력 낮음 |
| 이진 분류 정확도 | 67.0% | 일부 신호는 있으나 개선 필요 |
| 공간 Pearson r | 0.0812 | 공간 분포 재현성 낮음 |

학습 조건:

- 훈련 세포: 200개
- patch 크기: 112 x 112 px
- KimiaNet feature: 1024차원
- 모델: Ridge Regression, alpha=10

해석:

병리 이미지 형태학 정보만으로 GPC3 발현 세포를 어느 정도 구분하는 신호는 있었지만, 실제 공간적 발현 지도를 정밀하게 재현하기에는 부족했다. 따라서 “GPC3와 관련된 약한 형태학적 신호가 존재한다” 정도로 표현하는 것이 안전하다.

## 4. Grad-CAM x GPC3 공간 상관분석 결과

10x Xenium 간암 tile에서 Grad-CAM 활성 map과 GPC3 expression density map을 16 x 16 grid로 맞춰 분석했다.

| 분석 | 계수 | p-value | 유의성 |
|---|---:|---:|---|
| Pearson r | -0.5836 | 8.711e-03 | 유의 |
| Spearman rho | -0.4530 | 5.146e-02 | 비유의, 경향성 |

기타 조건:

- tile 내 세포 수: 6,982개
- 유효 grid: 19 / 256개
- grid 해상도: 16 x 16
- 세포가 없는 grid는 상관분석에서 제외

핵심 해석:

이 tile에서는 KimiaNet Grad-CAM이 강하게 본 영역과 GPC3 고발현 영역이 공간적으로 일치하지 않았다. Pearson 기준으로는 유의한 음의 상관이 관찰되었으며, 모델이 GPC3 양성 영역보다는 다른 조직학적 구조를 보고 간암 판단을 했을 가능성이 있다.

주의점:

- 유효 grid가 19개뿐이라 표본 수가 작다.
- GPC3 발현이 좌측 경계부에 치우쳐 있어 artifact, tissue boundary, segmentation bias 가능성이 있다.
- 따라서 단일 tile 결과를 전체 간암 일반 결론으로 말하면 위험하다.

발표용 결론 문장:

> 이 tile에서는 Grad-CAM 활성도와 GPC3 발현 밀도 사이에 유의한 음의 공간 상관이 관찰되었으며, 모델의 관심 영역은 GPC3 고발현 영역과 공간적으로 일치하지 않는 경향을 보였다. 단, 유효 grid가 제한적이므로 여러 tile과 여러 환자에서 재현성 검증이 필요하다.

## 5. 단일 슬라이드 한계와 TCGA-LIHC 확장 이유

10x Xenium 데이터는 공간적으로 정밀하지만, 간암 슬라이드가 사실상 1개이기 때문에 연구 결과를 일반화하기 어렵다.

그래서 TCGA-LIHC에서 다음 자료를 추가로 확보했다.

- WSI diagnostic slide, SVS format
- RNA-seq Gene Expression Quantification TSV
- case ID 기준 WSI와 RNA-seq 매칭

중요한 차이:

| 구분 | 10x Xenium | TCGA-LIHC |
|---|---|---|
| RNA 형태 | 공간전사체 | bulk RNA-seq |
| 위치별 GPC3 map | 가능 | 불가능 |
| Grad-CAM x GPC3 공간 상관 | 가능 | 불가능 |
| 환자 수 확장 | 제한적 | 가능 |
| 가능한 분석 | 위치별 공간 상관 | slide-level GPC3-high/low 예측 |

TCGA에서는 위치별 GPC3 expression coordinate가 없으므로 patch 단위 GPC3 정답을 직접 알 수 없다. 대신 slide 전체 bulk GPC3 TPM을 기준으로 GPC3-high/low label을 만들고, WSI 전체 형태학이 GPC3-high/low를 예측할 수 있는지 보는 weak supervision pilot으로 정의했다.

## 6. TCGA-LIHC 10개 case 수집 결과

작업 폴더:

- `D:\ai_study_2\260326\tcga_lihc_download`

생성 파일:

- `tcga_lihc_10_svs_manifest.txt`
- `tcga_lihc_10_augmented_star_counts_manifest.txt`
- `tcga_lihc_10_combined_manifest.txt`
- `tcga_lihc_10_case_matching.csv`
- `tcga_lihc_10_gpc3_summary.csv`
- `tcga_lihc_10_gpc3_summary.json`

다운로드 결과:

- SVS WSI 10개
- RNA-seq TSV 10개
- 총 20개 파일
- 다운로드 폴더: `D:\ai_study_2\260326\tcga_lihc_download\downloads`

GPC3 TPM 기준 case 목록:

| Case | GPC3 TPM | Label |
|---|---:|---|
| TCGA-FV-A4ZQ | 1637.1811 | GPC3-high |
| TCGA-GJ-A6C0 | 1566.9519 | GPC3-high |
| TCGA-2V-A95S | 1370.0519 | GPC3-high |
| TCGA-DD-AADP | 1169.8934 | GPC3-high |
| TCGA-FV-A495 | 643.4926 | GPC3-high |
| TCGA-DD-AAEA | 524.8024 | GPC3-low |
| TCGA-DD-AADL | 424.2030 | GPC3-low |
| TCGA-DD-AAEH | 110.9555 | GPC3-low |
| TCGA-MR-A520 | 60.5668 | GPC3-low |
| TCGA-FV-A2QR | 12.0421 | GPC3-low |

라벨 기준:

- median split
- high 5개, low 5개
- median TPM 약 584

## 7. WSI patch 기반 KimiaNet CUDA 분석

처리 흐름:

1. OpenSlide로 SVS WSI 열기
2. 조직 영역을 찾아 배경 patch 제외
3. slide당 16개 tissue patch 추출
4. 각 patch를 KimiaNet DenseNet121에 입력
5. 1024차원 feature 추출
6. patch feature를 slide-level feature로 pooling
7. GPC3 TPM median label과 비교
8. leave-one-slide-out 방식으로 평가

patch 분할과 batch의 차이:

- patch 분할: WSI 큰 이미지를 작은 조직 이미지 조각으로 자르는 과정
- batch: 잘라낸 patch 여러 장을 GPU에 한 번에 넣는 묶음
- 다시 결합: patch 이미지를 이어 붙이는 것이 아니라, patch feature/score를 평균, 표준편차, 최대값, 최소값 등으로 pooling해 slide-level 예측으로 만드는 과정

Windows native CUDA 환경:

- PyTorch: 2.5.1+cu121
- CUDA 사용 가능
- GPU: NVIDIA GeForce GTX 960
- 기존 KimiaNet weight 사용:
  - `D:\ai_study_2\260326\KimiaNet-main\KimiaNet-main\KimiaNet_Weights\weights\KimiaNetPyTorchWeights.pth`

## 8. 실제 KimiaNet CUDA feature 기반 결과

결과 파일:

- `D:\ai_study_2\260326\tcga_lihc_download\actual_wsi_training\tcga_gpc3_kimianet_windows_results.json`
- `D:\ai_study_2\260326\tcga_lihc_download\actual_wsi_training\tcga_gpc3_kimianet_windows_predictions.csv`

조건:

- TCGA-LIHC 10 cases
- 16 patches per slide
- KimiaNet DenseNet121 1024-dimensional feature
- slide-level classifier
- leave-one-slide-out 평가

성능:

| 지표 | 값 |
|---|---:|
| Accuracy | 70.0% |
| Precision | 75.0% |
| Recall | 60.0% |
| F1-score | 66.7% |
| AUROC | 0.56 |
| TP | 3 |
| FN | 2 |
| FP | 1 |
| TN | 4 |

해석:

10개 pilot 기준으로 70% accuracy가 나왔으나, case 수가 매우 작아 성능을 확정적으로 주장할 수는 없다. 다만 단일 10x slide 결과를 보완하기 위해 “TCGA 10-case WSI/RNA matched pilot을 구성했고, 실제 CUDA 기반 KimiaNet feature 분석까지 수행했다”는 의미가 있다.

발표에서 안전한 표현:

> TCGA-LIHC 10개 pilot set에서 WSI patch 기반 KimiaNet feature를 이용해 GPC3-high/low를 slide-level로 예측했을 때 accuracy 70.0%, F1-score 66.7%가 관찰되었다. 다만 표본 수가 10개로 제한적이므로 예비 결과로 해석해야 하며, 향후 100개 이상 case로 확장 검증이 필요하다.

## 9. DenseNet121 fine-tuning PTH 생성

기존 KimiaNet weight를 feature extractor로만 쓰는 단계에서 더 나아가, classifier head를 GPC3-high/low에 맞춰 fine-tuning하는 PTH도 생성했다.

실행 파일:

- `D:\ai_study_2\260326\tcga_lihc_download\windows_run_kimianet_finetune_pth.bat`

생성 파일:

- `D:\ai_study_2\260326\tcga_lihc_download\actual_wsi_training\tcga_gpc3_kimianet_finetuned.pth`
- 파일 크기: 약 28 MB
- summary:
  - `D:\ai_study_2\260326\tcga_lihc_download\actual_wsi_training\tcga_gpc3_kimianet_finetuned_summary.json`

학습 조건:

- base model: KimiaNet DenseNet121
- task: TCGA-LIHC GPC3-high/low weakly supervised patch classifier
- n_slides: 10
- n_patches_per_slide: 16
- patch size: 224
- epochs: 5
- freeze backbone: true
- label: slide-level bulk RNA-seq GPC3-high/low label을 patch에 상속

epoch별 결과:

| Epoch | Loss | Patch accuracy |
|---:|---:|---:|
| 1 | 0.7481 | 56.25% |
| 2 | 0.7067 | 59.38% |
| 3 | 0.6139 | 70.00% |
| 4 | 0.5676 | 71.25% |
| 5 | 0.4780 | 78.75% |

주의점:

이 PTH는 실제로 생성된 모델 파일이지만, patch별 진짜 GPC3 정답을 학습한 것은 아니다. TCGA RNA-seq가 bulk 데이터이므로 slide-level label을 patch에 상속한 weak supervision 모델이다. 10 slides만 사용했기 때문에 과적합 가능성이 크고, 발표에서는 pilot model 또는 experimental model로 표현해야 한다.

## 10. 웹 실습 사이트 제작

사이트 폴더:

- `D:\ai_study_2\260326\report03\tcga10_sim_site`

주요 파일:

- `index.html`
- `Dockerfile`
- `assets\tcga_site_integrated_data.json`
- `assets\tcga_gpc3_wsi_actual_results.json`
- `assets\patches\*.png`
- `assets\overlay_TCGA-*.png`
- `assets\thumb_TCGA-*.png`

생성된 시각 자료:

- GPC3 TPM bar plot
- SVS file size vs GPC3 TPM plot
- 10개 WSI thumbnail
- 10개 WSI patch overlay image
- 160개 실제 patch image
- 실제 KimiaNet CUDA prediction JSON
- RNA/CSV/patch/예측 결과 통합 JSON

웹사이트 기능:

1. TCGA 10-case pilot set 요약
2. GPC3 TPM high/low threshold 확인
3. 실제 KimiaNet CUDA pilot 성능 표시
4. case별 SVS 선택
5. 선택된 WSI thumbnail과 patch 위치 overlay 표시
6. 실제 SVS에서 OpenSlide로 잘라낸 patch image 표시
7. patch별 GPC3-high score 표시
8. patch feature pooling을 통한 slide-level 예측 과정 표시
9. RNA TSV에서 추출한 GPC3 TPM, raw count, gene ID 표시
10. epoch slider와 새 학습 실행 명령 표시

현재 접속 주소:

- 로컬: `http://localhost:50731/`
- 도커: `http://localhost:7910/`
- Cloudflare quick tunnel: `https://cattle-spirit-dennis-totals.trycloudflare.com`

주의:

Cloudflare quick tunnel 주소는 임시 주소라서 프로세스가 종료되면 바뀔 수 있다. 장기적으로는 named tunnel 또는 고정 도메인을 설정하는 것이 좋다.

## 11. PPT 산출물

생성 또는 수정된 발표 자료:

- `D:\ai_study_2\260326\report03\KimiaNet_GPC3_HCC_연구결과_20slides.pptx`
- `D:\ai_study_2\260326\report03\KimiaNet_GPC3_HCC_연구결과_v2_light_21slides.pptx`
- `D:\ai_study_2\260326\report03\KimiaNet_GPC3_HCC_연구결과_v2_light_21slide-v2.pptx`
- `D:\ai_study_2\260326\report03\KimiaNet_GPC3_HCC_연구결과_v2_light_21slide-v2-tcga10.pptx`

PPT에 반영한 방향:

- dark mode 대신 white background, black text 기반 light mode
- AI 느낌을 줄이고 초보 연구자가 직접 정리한 느낌으로 구성
- 핵심 질문에 직접 답하는 slide 추가
- 단일 10x slide 한계 명시
- TCGA 10-case pilot 확장 과정 추가
- 컴퓨터 사양 문제로 10개 pilot부터 수행했고, 향후 100개 이상 확장 예정이라고 정리

## 12. 최종 연구 해석

### 10x Xenium 결과

GPC3 발현과 병리 이미지 기반 KimiaNet feature 사이에는 약한 예측 상관이 있었다. 하지만 실제 공간 발현 분포 재현성은 낮았다. Grad-CAM과 GPC3 공간 분포는 오히려 음의 상관을 보여, 모델 관심 영역과 GPC3 고발현 영역이 일치하지 않는 결과가 관찰되었다.

### TCGA-LIHC 10-case 결과

TCGA 10-case pilot에서는 WSI patch 기반 KimiaNet CUDA feature로 slide-level GPC3-high/low를 70% accuracy로 예측했다. 이는 단일 10x slide 분석을 보완하는 확장 pilot의 의미가 있다. 그러나 TCGA는 bulk RNA-seq이므로 patch별 GPC3 위치 정답이나 Grad-CAM x GPC3 공간 상관은 계산할 수 없다.

### 전체 결론

현재 결과는 “H&E 병리 이미지에 GPC3 발현과 관련된 일부 형태학적 신호가 있을 가능성”을 보여준다. 하지만 10x 공간전사체에서는 모델 관심 영역과 GPC3 고발현 영역이 일치하지 않았고, TCGA 분석은 bulk RNA 기반 slide-level 예측이므로 추가 검증이 필요하다.

가장 안전한 발표 결론:

> 본 연구에서는 KimiaNet 기반 병리 이미지 분석을 통해 GPC3 발현과 관련된 형태학적 신호를 탐색했다. 10x Xenium 단일 간암 슬라이드에서는 GPC3 예측 성능이 제한적이었고, Grad-CAM 관심 영역은 GPC3 고발현 영역과 공간적으로 불일치하는 경향을 보였다. 이를 보완하기 위해 TCGA-LIHC 10개 WSI/RNA matched pilot set을 구성했고, 실제 CUDA 기반 KimiaNet patch feature 분석에서 GPC3-high/low slide-level 예측 accuracy 70.0%를 확인했다. 향후 100개 이상 case로 확장하고, 가능하다면 Visium/Xenium 등 공간전사체가 포함된 다중 환자 데이터로 공간 상관 재현성을 검증할 계획이다.

## 13. 향후 연구 계획

1. TCGA-LIHC case 수를 100개 이상으로 확장
2. train/validation/test를 환자 단위로 분리
3. AUROC, F1, sensitivity, specificity 함께 보고
4. patch 수를 16개에서 64개 또는 128개로 확대
5. multi-scale patch, 예: 224 px, 512 px 조합 실험
6. classifier head뿐 아니라 attention pooling 또는 MIL 구조 적용
7. GPC3 외 marker gene, 예: MKI67, EPCAM, KRT19, CD8A 비교
8. 공간전사체가 있는 추가 liver cancer dataset 확보
9. 병리 annotation과 Grad-CAM hotspot 비교
10. 단일 tile 결과가 여러 tile/환자에서 반복되는지 검증

## 14. 핵심 제한점

- 10x Xenium 간암 공간분석은 사실상 slide 1개에 기반한다.
- Grad-CAM x GPC3 상관분석의 유효 grid가 19개로 작다.
- TCGA는 bulk RNA-seq라 위치별 GPC3 발현 map이 없다.
- TCGA patch label은 slide-level label을 상속한 weak supervision이다.
- 10-case pilot은 표본 수가 작아 성능 일반화가 어렵다.
- GTX 960 환경에서는 patch 수, epoch 수, model size 확장에 한계가 있다.

## 15. 최종 산출물 요약

| 구분 | 산출물 |
|---|---|
| Gradio app | `liver_xenium_app_20260603-v2.py` |
| TCGA manifest/data script | `make_tcga_lihc_manifest.py`, `download_gdc_manifest.py` |
| TCGA summary | `tcga_lihc_10_gpc3_summary.csv` |
| KimiaNet CUDA result | `tcga_gpc3_kimianet_windows_results.json` |
| Prediction CSV | `tcga_gpc3_kimianet_windows_predictions.csv` |
| Fine-tuned PTH | `tcga_gpc3_kimianet_finetuned.pth` |
| Web dashboard | `report03\tcga10_sim_site\index.html` |
| Integrated web data | `assets\tcga_site_integrated_data.json` |
| Patch images | `assets\patches\*.png`, 160개 |
| WSI overlay | `assets\overlay_TCGA-*.png`, 10개 |
| PPT | `KimiaNet_GPC3_HCC_연구결과_v2_light_21slide-v2-tcga10.pptx` |

