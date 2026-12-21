@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    set "PY_CMD="
    for %%V in (-3.12 -3.11 -3.10 -3.9 -3) do (
        if not defined PY_CMD (
            py %%V -c "import sys" >nul 2>&1 && set "PY_CMD=py %%V"
        )
    )
    if not defined PY_CMD (
        python -c "import sys; raise SystemExit(0 if sys.version_info[:2] >= (3, 9) else 1)" >nul 2>&1 && set "PY_CMD=python"
    )
    if not defined PY_CMD (
        echo [PlantPatho-Vision] Python 3.9 - 3.12 not found.
        echo Please install Python 3.9 - 3.12 from https://www.python.org/downloads/
        echo Make sure to check "Add python.exe to PATH" during installation.
        pause
        exit /b 1
    )
    echo [PlantPatho-Vision] Creating virtual environment .venv...
    %PY_CMD% -m venv .venv
    if errorlevel 1 goto :err
)

call ".venv\Scripts\activate.bat"

if not exist ".venv\.deps_installed" (
    python -c "import streamlit, cv2, skimage, ultralytics, torch" >nul 2>&1
    if errorlevel 1 (
        echo [PlantPatho-Vision] First-time setup: installing dependencies and AI engine...
        echo This may take a few minutes; please stay connected to the internet.
        python -m pip install --upgrade pip
        if errorlevel 1 goto :err
        pip install -r requirements.txt
        if errorlevel 1 goto :err
        pip install -r requirements-dl.txt
        if errorlevel 1 goto :err
        python -c "import streamlit, cv2, skimage, ultralytics, torch"
        if errorlevel 1 goto :err
    )
    type nul > ".venv\.deps_installed"
    echo [PlantPatho-Vision] Setup complete!
)

echo [PlantPatho-Vision] Starting local web app...
streamlit run app.py --server.headless false
if errorlevel 1 goto :err
exit /b 0

:err
echo.
echo [PlantPatho-Vision] Startup or installation failed. Please check the error above.
pause
exit /b 1
