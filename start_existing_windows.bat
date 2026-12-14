@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
chcp 65001 >nul
if "%~1"=="" (
  echo 既存のPython実行ファイルを指定してください。
  echo 例: start_existing_windows.bat "..\GENESIS-V0.3\.venv\Scripts\python.exe"
  pause
  exit /b 1
)
set "GENESIS_PYTHON=%~1"
if not exist "%GENESIS_PYTHON%" (
  echo 指定したPythonが見つかりません。
  pause
  exit /b 1
)
"%GENESIS_PYTHON%" -c "import sys; sys.exit(0 if sys.version_info >= (3,11) and sys.maxsize > 2**32 else 1)" >nul 2>&1
if errorlevel 1 (
  echo Python 3.11 以降の64bit版が必要です。
  pause
  exit /b 1
)
"%GENESIS_PYTHON%" -c "import torch; assert (2,6) <= tuple(map(int,torch.__version__.split('.')[:2])) < (3,0)" >nul 2>&1
if errorlevel 1 goto missing
"%GENESIS_PYTHON%" -c "import flask,numpy,psutil,gymnasium; from importlib.metadata import version; v=lambda n: tuple(map(int,version(n).split('.')[:2])); assert (3,0)<=v('flask')<(4,0) and (1,26)<=v('numpy')<(3,0) and (1,0)<=v('gymnasium')<(2,0) and v('psutil')>=(5,9)" >nul 2>&1
if errorlevel 1 goto missing
set "PYTHONPATH=%CD%"
echo GENESIS V0.3.1: http://127.0.0.1:3000 を開いてください。
"%GENESIS_PYTHON%" -m genesis.cli serve
pause
exit /b 0

:missing
echo 依存ライブラリを確認してください。このファイルはインストールを実行しません。
pause
exit /b 1
