@echo off
setlocal
cd /d "%~dp0"

echo === ClipDev Launcher (Windows) ===

REM Ensure user-level uv bin is on PATH
if exist "%USERPROFILE%\.local\bin\uv.exe" (
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

REM Keep caches, models, temp files, and outputs on D:\ClipDevData when available
if not defined CLIPDEV_HOME (
    if exist "D:\" (
        set "CLIPDEV_HOME=D:\ClipDevData"
    ) else (
        set "CLIPDEV_HOME=%LOCALAPPDATA%\ClipDev"
    )
)
if not defined HF_HOME set "HF_HOME=%CLIPDEV_HOME%\models\hf"
if not defined HUGGINGFACE_HUB_CACHE set "HUGGINGFACE_HUB_CACHE=%CLIPDEV_HOME%\models\hf"
set "TEMP=%CLIPDEV_HOME%\tmp"
set "TMP=%CLIPDEV_HOME%\tmp"

where uv >nul 2>&1
if errorlevel 1 (
    echo [ClipDev] ERROR: 'uv' was not found.
    echo [ClipDev] Install uv from https://docs.astral.sh/uv/ or run:
    echo   powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 ^| iex"
    exit /b 1
)

REM Delegate setup, sync, repair, doctor, and launch to bootstrap.py via the project's uv Python
uv run --no-project python "%~dp0bootstrap.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
exit /b %EXIT_CODE%
