# 🌿 PlantPatho-Vision (`v1.0.0`)

**植病研究智慧影像分析與表型量化平台｜Plant Pathology Image Analysis & Phenotyping Platform**

一個專為植物病理學與農業微生物研究設計的**本機離線 Streamlit 網頁應用程式**，整合 **Ultralytics YOLOv8n（detect / seg / pose）** 與 **OpenCV / scikit-image** 幾何演算法，支援比例尺校正、單張微調與批量分析、繁體中文／English 即時切換，以及 CSV / 多分頁 Excel / 標註圖 ZIP 一鍵匯出。

---

## 🔒 本機隱私與離線保證 (Offline & Local-First)

* **100% 本機運算**：所有影像讀取、模型推論與影像處理皆於本機執行，**上傳之研究照片與實驗數據不會傳送至任何外部伺服器或雲端**。
* **零遙測統計**：[`.streamlit/config.toml`](.streamlit/config.toml) 已設定 `gatherUsageStats = false`。
* **可控本機暫存**：已加入實驗紀錄表的資料僅備份於本機 `.cache/`（已列入 `.gitignore`），可於程式內「設定」頁隨時一鍵清除。

---

## 🔬 6 大分析功能

| 模組 | 任務說明 | 核心引擎與預訓練權重 |
| :--- | :--- | :--- |
| **菌落計數 (CFU)** | 偵測菌落、過濾皿外誤判與氣泡、估算 `>2.5×` 中位面積融合團塊，並支援依塗盤體積與稀釋倍數換算 `CFU/mL` | YOLOv8n (`weights/cfu_yolov8n.pt`) |
| **抑菌圈測量** | 支援濾紙片、培養基打孔、直接點接生防菌與單盤多點量測，計算外徑、寬度與純抑菌面積 | YOLOv8n-seg (`weights/halo_yolov8n_seg.pt`) + OpenCV 雙引擎 |
| **菌絲生長測量** | 乾淨洋菜 CIELAB 對比 + 細絲強化 + 360° 盤緣反光防呆，計算等效圓直徑與生長抑制率 | 純 OpenCV（免權重） |
| **病害指數分析 (DSI)** | 切葉片後於 HSV + CIELAB 區分健康 / 黃化 / 壞疽，搭配自訂 0–5 級門檻與批次 DSI | YOLOv8n-seg (`weights/leaf_yolov8n_seg.pt`) / 純白黑底自動去背 |
| **Callose 螢光點計數** | White Top-Hat 去除背景與葉脈自發螢光，以 LoG + 長寬比過濾計數斑點密度 (`foci/mm²`) | 純 OpenCV + scikit-image（免權重） |
| **氣孔開度測量** | 預測 4 個孔隙關鍵點計算長軸 $L$、短軸 $W$ 與開閉比 $W/L$，附單顆放大核對與明細匯出 | YOLOv8n-pose (`weights/stomata_pose.pt`, `imgsz=1024`) |

---

## 🚀 安裝與啟動方式

### 環境需求
* Python `3.9` – `3.12`（Windows 安裝時請勾選 **`Add python.exe to PATH`**）

### 方式 A：新手一鍵安裝與啟動（推薦）
1. 至 GitHub 右上角點 **`<> Code` → `Download ZIP`** 並解壓縮（或 `git clone https://github.com/mingshiou/PlantPatho-Vision.git`）。
2. **macOS**：對 [`run.command`](run.command) 按右鍵 →「**打開**」（首次使用需通過系統安全性確認，之後直接雙擊即可）；若下載 ZIP 後權限遺失，可在終端機執行一次 `chmod +x run.command`。
   **Windows**：直接雙擊 [`run.bat`](run.bat)。
3. 首次執行會自動建立 `.venv` 並一次安裝 `requirements.txt` 與 `requirements-dl.txt`（含 AI 模型推論套件，約需數分鐘並需保持網路連線）；安裝完成後即自動開啟瀏覽器，**之後每次啟動皆可完全離線秒開**。

### 方式 B：終端機手動安裝
```bash
git clone https://github.com/mingshiou/PlantPatho-Vision.git
cd PlantPatho-Vision

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dl.txt
streamlit run app.py --server.headless false
```

瀏覽器開啟後將預設進入「**🏠 總覽與使用指南**」，內含 4 步驟 SOP 與拍照取景注意事項；右上側「**⚙️ 設定**」頁可隨時切換 **繁體中文 / English** 及 **Light / Dark** 主題。

---

## 🧪 執行測試

```bash
.venv/bin/python -m pytest -v tests/
```

---

## 📂 詳細文件與授權

* 詳細功能規格與目錄結構請見 [`PlantPatho-Vision.md`](PlantPatho-Vision.md)
* 模型權重說明請見 [`weights/README.md`](weights/README.md)
* 授權條款：**MIT License** — `© 2026 MingShiou`（詳見 [`LICENSE`](LICENSE)）
* **Research Use Only**：本工具僅供科學研究與實驗室定量輔助分析使用。
