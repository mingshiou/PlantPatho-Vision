# 模型權重放置目錄 (Model Weights)

此資料夾用於存放於 Google Colab 微調完成並下載的輕量模型權重檔：

- `cfu_yolov8n.pt` — 任務 1：菌落計數 (YOLOv8n detect，類別：`colony`)
- `halo_yolov8n_seg.pt` — 任務 2：抑菌圈與透明環測量 (YOLOv8n-seg，類別：`halo`, `source`)
- `leaf_yolov8n_seg.pt` — 任務 4：葉片輪廓擷取 (YOLOv8n-seg 單類別：`leaf`，搭配 HSV/LAB 計算黃化與壞疽)
- `stomata_pose.pt` — 任務 6：氣孔開閉狀態量化 (YOLOv8n-pose，類別：`stomata`，4 關鍵點)

> **提示**：任務 2（純 OpenCV 模式）、任務 3（菌絲生長）與任務 5（螢光 Callose 計數）亦支援免權重純電腦視覺演算法。
