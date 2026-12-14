@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
chcp 65001 >nul
if not exist .venv\Scripts\python.exe (
  py -3 -c "import sys; assert sys.version_info >= (3,11)" >nul 2>&1
  if errorlevel 1 (
    echo Python 3.11 以降と py ランチャーを確認してください。
    pause
    exit /b 1
  )
  py -3 -m venv .venv
  if errorlevel 1 (
    echo Python 3.11 以降の64bit版と Python Launcher をインストールしてください。
    pause
    exit /b 1
  )
)
.venv\Scripts\python.exe -c "import sys; sys.exit(0 if sys.version_info >= (3,11) and sys.maxsize > 2**32 else 1)" >nul 2>&1
if errorlevel 1 (
  echo Python 3.11 以降の64bit版が必要です。
  pause
  exit /b 1
)
.venv\Scripts\python.exe -c "import torch; assert (2,6) <= tuple(map(int,torch.__version__.split('.')[:2])) < (3,0)" >nul 2>&1
if errorlevel 1 (
  .venv\Scripts\python.exe -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
  if errorlevel 1 exit /b 1
)
.venv\Scripts\python.exe -c "import flask,numpy,psutil,gymnasium; from importlib.metadata import version; v=lambda n: tuple(map(int,version(n).split('.')[:2])); assert (3,0)<=v('flask')<(4,0) and (1,26)<=v('numpy')<(3,0) and (1,0)<=v('gymnasium')<(2,0) and v('psutil')>=(5,9)" >nul 2>&1
if errorlevel 1 (
  .venv\Scripts\python.exe -m pip install "flask>=3,<4" "numpy>=1.26,<3" "psutil>=5.9" "gymnasium>=1,<2"
  if errorlevel 1 exit /b 1
)
set "PYTHONPATH=%CD%"
echo ブラウザで http://127.0.0.1:3000 を開いてください。学習は停止状態で起動します。
.venv\Scripts\python.exe -m genesis.cli serve
pause
