#!/bin/bash
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "[PlantPatho-Vision] 未偵測到虛擬環境 .venv，正在建立..."
  python3 -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
else
  source .venv/bin/activate
fi

echo "[PlantPatho-Vision] 正在啟動本地網頁應用程式..."
streamlit run app.py --server.headless false
