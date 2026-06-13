@echo off
setlocal
cd /d D:\ai_study_2\260326\tcga_lihc_download

echo ============================================================
echo Windows native CUDA KimiaNet environment install
echo ============================================================
echo.
echo 1. Windows nvidia-smi check
nvidia-smi
if errorlevel 1 (
  echo.
  echo [ERROR] Windows nvidia-smi failed. Install/update NVIDIA driver first.
  pause
  exit /b 1
)

echo.
echo 2. Create virtual environment: venv_kimianet_cuda
if not exist venv_kimianet_cuda (
  py -3.12 -m venv venv_kimianet_cuda
  if errorlevel 1 py -3.11 -m venv venv_kimianet_cuda
  if errorlevel 1 python -m venv venv_kimianet_cuda
)

call venv_kimianet_cuda\Scripts\activate.bat
python -m pip install --upgrade pip

echo.
echo 3. Install PyTorch CUDA wheel
echo    If this fails, check https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

echo.
echo 4. Install WSI / ML dependencies
pip install numpy pillow scikit-learn openslide-python openslide-bin

echo.
echo 5. CUDA check inside Python
python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"

echo.
echo Install finished.
pause
