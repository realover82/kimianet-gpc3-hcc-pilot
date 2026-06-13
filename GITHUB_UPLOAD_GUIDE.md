# GitHub 업로드 방법

이 폴더는 GitHub 업로드용으로 정리된 경량 repository입니다.

로컬 repo 경로:

```text
D:\ai_study_2\260326\github_kimianet_gpc3_hcc
```

WSL 경로:

```text
/mnt/d/ai_study_2/260326/github_kimianet_gpc3_hcc
```

## 1. GitHub에서 새 repository 만들기

GitHub 웹사이트에서 새 repository를 만든다.

추천 이름:

```text
kimianet-gpc3-hcc-pilot
```

Public 또는 Private은 상황에 맞게 선택한다.  
수업/발표용이면 Private으로 만들고, 교수님에게만 공유하는 방식이 안전하다.

## 2. 원격 저장소 연결

GitHub에서 만든 repo 주소가 아래와 같다고 가정한다.

```text
https://github.com/YOUR_ID/kimianet-gpc3-hcc-pilot.git
```

터미널에서 실행:

```bash
cd /mnt/d/ai_study_2/260326/github_kimianet_gpc3_hcc
git remote add origin https://github.com/YOUR_ID/kimianet-gpc3-hcc-pilot.git
git push -u origin main
```

Windows CMD 또는 PowerShell에서는:

```bat
cd /d D:\ai_study_2\260326\github_kimianet_gpc3_hcc
git remote add origin https://github.com/YOUR_ID/kimianet-gpc3-hcc-pilot.git
git push -u origin main
```

## 3. 이미 remote가 있을 때

remote 확인:

```bash
git remote -v
```

remote 주소 변경:

```bash
git remote set-url origin https://github.com/YOUR_ID/kimianet-gpc3-hcc-pilot.git
```

## 4. 절대 올리지 말아야 할 파일

이 repo의 `.gitignore`가 막고 있지만, 그래도 아래 파일은 GitHub에 올리지 않는다.

- `*.svs`
- `*.ome.tif`
- `*.tif`, `*.tiff`
- `*.rna_seq.augmented_star_gene_counts.tsv`
- `*.pth`, `*.pt`, `*.ckpt`
- `venv`, `.venv`, `venv312_linux`
- `downloads/`
- `xenium_cancer/`, `xenium_normal/`
- `.env`
- API key, token, password가 들어 있는 파일

## 5. 새 변경사항 저장 방법

```bash
git status
git add README.md app/ tcga_pipeline/ site/ docs/ reports/
git commit -m "Update analysis workflow"
git push
```

대용량 파일이 실수로 들어갔는지 확인:

```bash
find . -type f -size +50M
```

아무 것도 나오지 않아야 안전하다.

## 6. 현재 포함된 것

- Gradio 분석 앱 코드
- TCGA manifest/download/summary script
- Windows CUDA KimiaNet 학습 script
- 웹 대시보드 HTML/Dockerfile
- 가벼운 결과 CSV/JSON/plot
- 최종 정리 Markdown
- 발표 PPT 경량본

## 7. 현재 제외된 것

- 원본 WSI
- 원본 Xenium H&E image
- 원본 RNA TSV
- KimiaNet pretrained weight
- fine-tuned PTH
- 실제 patch PNG 160개

