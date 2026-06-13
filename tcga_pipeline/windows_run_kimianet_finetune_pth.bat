@echo off
setlocal
cd /d D:\ai_study_2\260326\tcga_lihc_download

echo ============================================================
echo TCGA-LIHC GPC3 KimiaNet fine-tuning to PTH
echo ============================================================
echo.

if not exist venv_kimianet_cuda\Scripts\activate.bat (
  echo [ERROR] venv_kimianet_cuda not found.
  echo Run windows_install_kimianet_cuda_env.bat first.
  pause
  exit /b 1
)

call venv_kimianet_cuda\Scripts\activate.bat

python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
if errorlevel 1 (
  echo [ERROR] PyTorch check failed.
  pause
  exit /b 1
)

echo.
echo Fine-tuning classifier head only.
echo GTX 960 VRAM is small, so default batch size is 4.
echo.

python train_tcga_gpc3_kimianet_finetune_windows.py --n-patches 16 --batch-size 4 --epochs 5

echo.
echo Output PTH:
echo D:\ai_study_2\260326\tcga_lihc_download\actual_wsi_training\tcga_gpc3_kimianet_finetuned.pth
pause
