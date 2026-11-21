@echo off
setlocal

set "PYTHON=D:\AIProject\envs\gaussian_splatting\python.exe"
set "SCRIPT=%~dp0tools\interactive_block_viewer.py"

if not exist "%PYTHON%" (
    echo Python not found: %PYTHON%
    exit /b 1
)
if not exist "%SCRIPT%" (
    echo Viewer script not found: %SCRIPT%
    exit /b 1
)
if /i "%~1"=="--self-test" (
    "%PYTHON%" "%SCRIPT%" --self-test
    exit /b %ERRORLEVEL%
)
if "%~1"=="" (
    echo Usage: %~nx0 MODEL_PATH [viewer options]
    echo Example: %~nx0 output\bicycle_images_30k_view0_every100_20260824 --block_size 1024
    exit /b 2
)

"%PYTHON%" "%SCRIPT%" --ensure-morton %*

