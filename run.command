#!/bin/bash
set -e
cd "$(dirname "$0")"

on_error() {
  echo ""
  echo "[PlantPatho-Vision] 啟動或安裝過程發生錯誤，請檢查上方訊息。"
  echo "[PlantPatho-Vision] Startup or installation failed. See the message above."
  read -r -p "按 Enter 鍵關閉視窗 (Press Enter to close)..." _
}
trap on_error ERR

find_python() {
  for cand in python3.12 python3.11 python3.10 python3.9 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c "import sys; sys.exit(0 if (3, 9) <= sys.version_info[:2] <= (3, 12) else 1)" >/dev/null 2>&1; then
        echo "$cand"
        return 0
      fi
    fi
  done
  if command -v python3 >/dev/null 2>&1; then
    echo "python3"
    return 0
  fi
  return 1
}

if [ ! -d ".venv" ]; then
  PY_BIN="$(find_python)" || {
    echo "[PlantPatho-Vision] 未偵測到 Python 3（建議版本 3.9–3.12）。"
    echo "請先至 https://www.python.org/downloads/ 安裝 Python 3.9–3.12 後再重新執行本腳本。"
    read -r -p "按 Enter 鍵關閉視窗 (Press Enter to close)..." _
    exit 1
  }
  echo "[PlantPatho-Vision] 使用 $PY_BIN 建立虛擬環境 .venv..."
  "$PY_BIN" -m venv .venv
fi

source .venv/bin/activate

if [ ! -f ".venv/.deps_installed" ]; then
  if ! python -c "import streamlit, cv2, skimage, ultralytics, torch" >/dev/null 2>&1; then
    echo "[PlantPatho-Vision] 首次安裝相依套件與 AI 推論引擎（約需數分鐘，請保持網路連線）..."
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    pip install -r requirements-dl.txt
    python -c "import streamlit, cv2, skimage, ultralytics, torch"
  fi
  touch .venv/.deps_installed
  echo "[PlantPatho-Vision] 環境建置完成！"
fi

echo "[PlantPatho-Vision] 正在啟動本地網頁應用程式..."
streamlit run app.py --server.headless false
