@echo off
setlocal
cd /d D:\ai_study_2\260326\tcga_lihc_download

echo ============================================================
echo TCGA-LIHC GPC3 KimiaNet Windows CUDA training
echo ============================================================
echo.

if not exist venv_kimianet_cuda\Scripts\activate.bat (
  echo [ERROR] venv_kimianet_cuda not found.
  echo Run windows_install_kimianet_cuda_env.bat first.
  pause
  exit /b 1
)

call venv_kimianet_cuda\Scripts\activate.bat

echo CUDA check:
python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
if errorlevel 1 (
  echo [ERROR] PyTorch check failed.
  pause
  exit /b 1
)

echo.
echo Running KimiaNet feature extraction and GPC3-high/low training...
echo Default: 10 slides, 16 patches/slide, batch size 8.
echo.

python train_tcga_gpc3_kimianet_windows.py --n-patches 16 --batch-size 8

echo.
echo Done. Results:
echo D:\ai_study_2\260326\tcga_lihc_download\actual_wsi_training\tcga_gpc3_kimianet_windows_results.json
echo D:\ai_study_2\260326\tcga_lihc_download\actual_wsi_training\tcga_gpc3_kimianet_windows_predictions.csv
echo.
echo If the 7910 Docker site is running, rebuild/restart it to include the new JSON.
pause
