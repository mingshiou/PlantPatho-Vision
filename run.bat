@echo off
cd /d "%~dp0"

if not exist ".venv\" (
    echo [PlantPatho-Vision] Creating virtual environment .venv...
    python -m venv .venv
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)

echo [PlantPatho-Vision] Starting local web app...
streamlit run app.py --server.headless false
pause
