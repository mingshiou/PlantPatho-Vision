# PlantPatho-Vision —— 植病研究智慧影像分析與表型量化平台

---

## 一、 專案概述 (Project Overview)

### 1. 背景與痛點
植物病理學、農業微生物學與作物育種研究高度依賴影像定量數據（如菌落數、抑菌圈面積、菌絲生長直徑、病斑佔比、胼胝質斑點數與氣孔開度等）。傳統作法需靠人眼手動計數，或使用傳統影像分析軟體（如 ImageJ）進行全域閾值切割（Thresholding）。然而，實驗影像常受**培養皿盤緣反光、培養基氣泡與液面彎月反光、葉脈自發螢光、葉片陰影與漸層菌苔邊界**干擾，導致傳統閾值法誤判率高，研究人員仍需耗費大量人力手動修圖與量測。

### 2. 專案目標與系統定位
以 **Python** 打造一套可於一般個人電腦本機運行、免連網、雙擊一鍵啟動的獨立網頁應用程式（Streamlit Local Web App）。結合現代電腦視覺演算法（OpenCV / scikit-image）與輕量級深度學習模型（Ultralytics YOLOv8n detect / seg / pose），將 **6 項實驗室高頻分析任務**自動化，並整合：
* **雙模式比例尺校正**（培養皿自動偵測 / 兩點拉線 / 手動係數）。
* **單張互動微調 & 多張批量分析**。
* **中英文雙語介面切換**（繁體中文 / English，設定頁即時切換，含紀錄表與匯出欄位同步翻譯）。
* **Light / Dark 雙主題風格**（淺色科研 / 深色護眼森林綠）。
* **分類別實驗紀錄表、單筆/多筆刪除、防遺失確認機制、本機 `.cache/` 自動暫存備份**，以及 **CSV / 多分頁 Excel / 含標註圖 ZIP** 一鍵匯出。

---

## 二、 6 大核心分析任務與實際實作規格

### 模組 A：培養皿巨觀分析 (Petri Dish Macro-Analytics)

#### 1. 菌落計數 (`cfu`｜`modules/cfu_counter.py`)
* **任務說明**：計算塗抹培養皿上的菌落形成單位（CFU），並支援可選的塗盤體積（$\mu\text{L}$）與稀釋倍率換算原液菌液濃度（$\text{CFU/mL}$）。
* **核心模型與演算法**：
  * **AI 偵測模型**：使用 `weights/cfu_yolov8n.pt`（YOLOv8n-detect）識別菌落局部紋理與輪廓，忽略培養基氣泡與局部反光。
  * **盤外誤判過濾**：配合培養皿圓框校正自動剔除落於培養皿外的桌面雜訊或陰影框（`filter_outside_dish`）。
  * **融合大菌落顆數估算**：當單一偵測框面積超過正常單顆菌落中位面積的 **2.5 倍** 時，透過局部前景／凸包等效面積推算融合菌落顆數（可於右側參數開關，並選擇是否顯示編號標籤）。
  * **原液濃度換算（可選）**：支援切換「$10^{-d}$ 序列稀釋」與「自訂總稀釋倍數」，依公式 $\text{CFU/mL} = \text{CFU} \times \frac{1000}{V_{\mu\text{L}}} \times \text{稀釋倍數}$ 計算；介面指標顯示科學記號，實驗紀錄表與匯出檔則保留純數值以利統計分析。

#### 2. 抑菌圈測量 (`halo`｜`modules/halo_meter.py`)
* **任務說明**：量測抗生素濾紙片（Filter Paper Disc）、培養基打孔（Agar Well）或直接點接生防菌（Direct Colony）周圍的透明抑菌圈直徑、抑菌帶寬度與扣除中央來源後的純抑菌面積（$\text{mm}^2$）。
* **雙引擎設計（AI 分割 + 免訓練純 OpenCV）**：
  * **AI 實例分割引擎（`weights/halo_yolov8n_seg.pt`，YOLOv8n-seg）**：偵測 `source` 與 `halo` 遮罩；**每一個辨識到的 `source` 皆會獨立配對並量測數值**（即使無明顯 `halo` 亦保留紀錄並記為 $0\ \text{mm}^2$），支援單盤多點位同時量化。
  * **免訓練純 OpenCV 引擎**：自動判定透明圈明暗極性（`auto` / `dark_zone` / `bright_zone`）、沿中央外緣進行 $360^\circ$ 徑向梯度與紋理／明暗加權掃描，並支援使用者點擊影像手動指定中央提示位置（適用多點位樣本）。
* **多型態中央來源支援**：支援濾紙片、培養基打孔與直接點接生防菌三種型態；濾紙片與打孔模式可選擇自動量測或輸入固定直徑（例如 `6 mm`）覆寫計算。

#### 3. 菌絲生長測量 (`mycelium`｜`modules/mycelium_growth.py`)
* **任務說明**：擷取不規則或羽毛狀真菌菌絲覆蓋面積 $A$，換算等效圓直徑 $D_{\text{eq}} = 2 \times \sqrt{\frac{A}{\pi}}$，並可依對照組（Control）直徑與可選接種菌塊直徑（Agar Plug）計算生長抑制率：
  $$\text{Inhibition Rate (\%)} = \frac{(D_{\text{control}} - D_{\text{plug}}) - \max(0, D_{\text{treatment}} - D_{\text{plug}})}{D_{\text{control}} - D_{\text{plug}}} \times 100\%$$
* **核心演算法（純演算法，無需模型權重）**：
  * **乾淨洋菜基底參考 + 細絲增強**：於培養皿外圍低梯度區（第 20 百分位）建立乾淨洋菜 CIELAB 參考色彩，計算色差 $\Delta E$ 並結合依明暗極性過濾之 Top-Hat / Black-Hat 形態學細絲強化（避免誤填白色菌絲間的暗色乾淨培養基縫隙）。
  * **安全對比門檻與防盤緣誤判**：採用非線性 MAD 靈敏度門檻曲線（`sensitivity` 範圍 $0.0\sim1.0$，預設 $0.55$）並收斂皿內分析安全半徑（`margin_ratio = 0.83`），搭配開運算斷橋與 **360° 徑向間隙防呆（`_apply_rim_radial_gap_guard`）**，防止盤緣塑膠反光或液面彎月弧線被連入菌落輪廓。

---

### 模組 B：植株病害與表型分析 (Plant Phenotyping)

#### 4. 病害指數分析 (`lesion`｜`modules/lesion_profiler.py`)
* **任務說明**：切分葉片上的健康葉肉、黃化（Chlorosis）與壞疽（Necrosis）區域，計算受害面積佔比並判定 0–5 級嚴重度等級與批次整體病害指數（DSI）。
* **混合式分工架構**：
  * **階段一（切葉片）**：支援 **單類別 AI 模型（`weights/leaf_yolov8n_seg.pt`，`leaf`）** 與 **純背景自動去背（HSV/LAB，自動支援純白與純黑背景）** 兩種葉片前景擷取引擎；可選擇僅保留最大主葉片。
  * **階段二（HSV + CIELAB 色彩空間切分病徵）**：於葉片遮罩內依 `Hue`、`LAB b*`（黃化）與 `LAB L*`、`HSV S`、`LAB a*`（壞疽）門檻一致化切分病斑，避免人工描邊主觀差異；可選擇在標示圖疊加健康葉肉淡綠遮罩。
* **計算公式與分級設定**：
  $$\text{總病害佔比 (\%)} = \frac{\text{黃化面積} + \text{壞疽面積}}{\text{葉片總面積}} \times 100\%$$
  使用者可直接於「病害指數分析 (DSI)」頁面頂部的摺疊設定區自訂 **0–5 級百分比門檻**，批次分析時自動計算整體 DSI。

---

### 模組 C：顯微微觀量化 (Microscopic Analysis)

#### 5. Callose 螢光點計數 (`callose`｜`modules/callose_counter.py`)
* **任務說明**：量化苯胺藍（Aniline Blue）染色螢光顯微視野中的 Callose 沉積點數量、平均斑點直徑與視野密度（$\text{foci/mm}^2$）。
* **核心演算法（純演算法，無需模型權重）**：
  * 支援選擇色彩通道（`green` / `gray` / `max`），以 **White Top-Hat 形態學濾波** 抹除大面積背景光暈與寬葉脈自發螢光。
  * 透過 **LoG（Laplacian of Gaussian）斑點偵測** 結合 **長寬比（Aspect Ratio）過濾** 剔除細長條狀葉脈殘留訊號；介面並提供「檢視 White Top-Hat 濾波特徵圖」核對濾波效果。

#### 6. 氣孔開度測量 (`stomata`｜`modules/stomata_analyzer.py`)
* **任務說明**：定量植物表皮顯微影像內每個氣孔的孔隙長軸 $L$、短軸 $W$ 與開閉比（$W/L$）。
* **核心模型與輔助工具**：
  * **AI 關鍵點模型**：使用 `weights/stomata_pose.pt`（YOLOv8n-pose，預設推論解析度 `imgsz=1024`）偵測氣孔並預測 4 個孔隙端點。
  * **無順序相依軸配對**：預設採 `(1,2)` 與 `(3,4)` 各自連線（亦支援 `auto` 幾何交叉軸或 `(1,3)` 與 `(2,4)` 配對），不限制標註時的兩點順序，自動取較長為長軸 $L$、較短為短軸 $W$；另附 `scripts/reorder_stomata_pose_labels.py` 協助重整訓練標籤格式。
  * **可視化與複核功能**：提供「軸線 + 小編號」、「僅細緻軸線」、「軸線 + 編號與 W/L」三種標籤樣式與外框開關；下方具備 **單顆氣孔放大檢視（並排原圖與 4 關鍵點軸線圖）** 及 **單顆氣孔明細表 CSV / 批次 Excel 匯出**。

---

## 三、 系統架構與使用者介面設計

### 1. 分析工作流與介面佈局
```text
[左側功能導覽列] 🏠 總覽與使用指南（預設首頁）、6 項獨立分析頁（含未儲存提示 ●）、實驗紀錄表與匯出、設定
       │           （底部常駐：100% 本機離線運算徽章、版本號 v1.0.0、© 2026 MingShiou / MIT License）
       │
       ├──► [主工作區 (左側 2/3)]
       │      1. 切換「單張分析並逐一紀錄」或「多張批量匯入分析」
       │      2. 上傳影像（單張模式支援隨時移除目前圖片、切換圖檔前防覆蓋確認）
       │      3. 雙模式比例尺校正（培養皿自動偵測 + 微調滑桿 / 兩點拉線點選 / 手動係數）
       │      4. 單一大圖檢視（支援一鍵切換「顯示標示圖 / 檢視原圖」）與量化指標卡片
       │
       └──► [右側跟隨式側欄 (Sticky Panel, 右側 1/3)]
              1. 累積實驗數據即時總覽與一鍵跳轉紀錄表
              2. 參數調整表單（`st.form`）：各項參數皆附 `?` 說明提示，調整完成後點擊「套用參數並執行分析」再統一運算
```

### 2. 安全防護、隱私聲明、紀錄管理與匯出規格
* **新手總覽指南與拍照指引**：預設首頁提供 4 步驟 SOP、6 大模組快速入口卡片，以及針對培養皿、離體葉片與顯微影像的拍照取景注意事項。
* **100% 本機離線與隱私保證**：所有影像載入與推論均於本機完成，不上傳任何雲端或外部伺服器；`.streamlit/config.toml` 已設定 `gatherUsageStats = false` 停用遙測統計。
* **版權與版本（`v1.0.0`）**：採 `MIT License` 授權（`© 2026 MingShiou`，詳見 `LICENSE`），並於首頁與設定頁標示「僅供學術研究輔助使用（For Research Use Only）」及模型權重就緒狀態。
* **資料遺失防護（`@st.dialog` 確認視窗）**：切換含未儲存結果的頁面、覆蓋載入新圖片、移除未加入紀錄表的圖片、刪除實驗紀錄列或清空全部紀錄前，均跳出明確提示框要求確認。
* **本機暫存備份（`utils/session_cache.py`）**：已加入實驗紀錄表的數據與標註圖會同步備份至 `.cache/session_records/`；重新開啟頁面時可選擇一鍵恢復或捨棄暫存。
* **分項目實驗紀錄表與匯出（`utils/exporter.py`）**：
  * 依 6 大分析項目分區呈現可滾動編輯表格，支援勾選刪除單一或多筆紀錄，並一併記錄每次的「比例尺設定」與「當次參數設定」。
  * 匯出支援 **單項 CSV / Excel**、**全項目多分頁 Excel** 與 **ZIP 打包下載**；ZIP 內標註圖統一命名為 `<原檔名>_<功能簡稱>.png`（如 `_CFU`、`_Halo`、`_Mycelium`、`_Lesion`、`_Callose`、`_Stomata`）。

### 3. 專案目錄結構（實際結構）
```text
PlantPatho-Vision/
├── app.py                              # Streamlit 主程式入口、總覽指南、工作區管理與雙語 UI
├── LICENSE                             # MIT License (Copyright (c) 2026 MingShiou)
├── PlantPatho-Vision.md                # 本系統規格與專案說明文件
├── requirements.txt                    # 核心電腦視覺、科學計算與 Streamlit 套件
├── requirements-dl.txt                 # 深度學習推論套件 (ultralytics, torch, torchvision)
├── pytest.ini                          # pytest 測試設定
├── run.bat                             # Windows 一鍵啟動腳本
├── run.command                         # macOS 一鍵啟動腳本
├── .streamlit/
│   └── config.toml                     # Streamlit 主題與離線隱私設定 (gatherUsageStats = false)
├── weights/                            # 已訓練完成之輕量 YOLOv8n 權重檔與說明
│   ├── README.md
│   ├── cfu_yolov8n.pt                  # 菌落計數 (YOLOv8n-detect)
│   ├── halo_yolov8n_seg.pt             # 抑菌圈分割 (YOLOv8n-seg)
│   ├── leaf_yolov8n_seg.pt             # 葉片輪廓分割 (YOLOv8n-seg)
│   └── stomata_pose.pt                 # 氣孔 4 關鍵點偵測 (YOLOv8n-pose)
├── modules/                            # 6 大分析與比例尺校正核心引擎
│   ├── __init__.py
│   ├── calibration.py                  # 培養皿自動偵測與兩點/手動比例尺校正
│   ├── yolo_loader.py                  # Ultralytics YOLO 權重快取載入器
│   ├── cfu_counter.py                  # 菌落計數模組
│   ├── halo_meter.py                   # 抑菌圈測量模組（YOLO-seg + OpenCV 雙引擎）
│   ├── mycelium_growth.py              # 菌絲生長測量模組
│   ├── lesion_profiler.py              # 病害指數分析模組（YOLO/背景切葉 + HSV/LAB + DSI）
│   ├── callose_counter.py              # Callose 螢光斑點計數模組
│   └── stomata_analyzer.py             # 氣孔開度測量模組
├── utils/                              # 共用 UI、翻譯、視覺化、暫存與匯出工具
│   ├── __init__.py
│   ├── i18n.py                         # 繁體中文 / English 雙語字典與表格欄位雙向對應
│   ├── ui_theme.py                     # 淺色科研 / 深色護眼雙主題 CSS 注入
│   ├── session_cache.py                # 本機 .cache/ 紀錄與標註圖自動備份/恢復
│   ├── image_io.py                     # 影像讀寫、PNG 編碼與顯示縮放
│   ├── visualizer.py                   # 標註疊圖繪製與單顆氣孔放大裁剪
│   ├── exporter.py                     # CSV、多分頁 Excel 與標註圖 ZIP 匯出
│   └── demo_samples.py                 # 合成測試影像產生輔助工具
├── scripts/
│   └── reorder_stomata_pose_labels.py  # 氣孔 4 關鍵點資料集長短軸排序前處理腳本
└── tests/                              # 自動化單元與整合測試（共 22 項）
    ├── test_phase1.py
    ├── test_ui_helpers.py
    └── test_yolo_modules.py
```

---

## 四、 執行環境、依賴套件與一鍵啟動

| 類別 | 使用技術 / 檔案 | 說明 |
| :--- | :--- | :--- |
| **核心與介面** | `requirements.txt` | `streamlit>=1.36.0`、`streamlit-image-coordinates>=0.1.6`、`opencv-python>=4.9.0,<4.12`、`scikit-image>=0.22.0`、`scipy>=1.11.0`、`numpy>=1.26.0,<2.0`、`pillow>=10.0.0`、`pandas>=2.1.0`、`openpyxl>=3.1.2`、`pytest>=8.0.0` |
| **深度學習推論** | `requirements-dl.txt` | `ultralytics>=8.2.0`、`torch>=2.1.0,<2.9.0`、`torchvision>=0.16.0` |
| **標註與訓練工作流** | **Roboflow + Google Colab** | 影像標註後匯出 YOLO 資料集，於 Colab（免費 GPU）微調並下載 `.pt` 權重至 `weights/` |
| **本機啟動方式** | `run.command` / `run.bat` | 自動建立／啟用 `.venv`、一次安裝 `requirements.txt` + `requirements-dl.txt` 並啟動 `streamlit run app.py` |

---

## 五、 開發進度與功能完成狀態

* **基礎架構與純演算法任務（已完成）**：完成比例尺校正（`calibration.py`）、抑菌圈 OpenCV 引擎、菌絲生長分析（含防盤緣誤判優化）、Callose 螢光點計數與多種報表匯出功能。
* **深度學習模型整合（已完成）**：完成 `cfu_yolov8n.pt`、`halo_yolov8n_seg.pt`、`leaf_yolov8n_seg.pt` 與 `stomata_pose.pt` 四組模型串接與推論管線（並依需求移除無訓練資料之孢子萌發率項目）。
* **介面優化、雙語與穩定性防護（已完成）**：完成右側跟隨參數確認表單與 `?` 提示、原圖/標示圖切換、氣孔放大核對檢視、內嵌 DSI 門檻設定、淺色/深色主題、繁體中文/English 雙語介面與欄位同步匯出、操作防呆確認框與 `.cache/` 自動備份恢復。
* **自動化驗證（已完成）**：`tests/` 共 22 項測試（涵蓋校正、6 大分析模組、雙語欄位轉換、暫存與多檔匯出）已全數通過驗證。
