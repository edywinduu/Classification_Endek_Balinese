# Laporan Tahap 7: Eksperimen Perbandingan `EfficientNetV2-S` vs `ResNet50`

**Notebook Eksekusi:** `notebooks/07_perbandingan_efficientnetv2s_vs_resnet50.ipynb`  
**Model Terbaik (Berdasarkan Test Macro F1 & Test Accuracy):** **`ResNet50`**

---

## 1. Tabel Ringkasan Perbandingan Kedua Arsitektur

| Kategori | Metrik | EfficientNetV2-S | ResNet50 | Selisih | Model Unggul |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Arsitektur & Kapasitas | **Backbone (timm)** | `tf_efficientnetv2_s.in21k_ft_in1k` | `resnet50.a1_in1k` | `-` | **-** |
| Arsitektur & Kapasitas | **Jumlah Parameter (Juta)** | `20.18` | `23.52` | `-3.34 M` | **EfficientNetV2-S (Lebih Ringan)** |
| Arsitektur & Kapasitas | **Ukuran Checkpoint (MB)** | `232.2` | `269.56` | `-37.36 MB` | **EfficientNetV2-S (Lebih Kecil)** |
| Validation Split (n=105) | **Best Epoch (dari 25)** | `18` | `15` | `+3` | **-** |
| Validation Split (n=105) | **Validation Accuracy (%)** | `82.47` | `76.29` | `+6.19%` | **EfficientNetV2-S** |
| Validation Split (n=105) | **Validation Macro Precision (%)** | `82.83` | `76.27` | `+6.57%` | **EfficientNetV2-S** |
| Validation Split (n=105) | **Validation Macro Recall (%)** | `82.97` | `76.12` | `+6.85%` | **EfficientNetV2-S** |
| Validation Split (n=105) | **Validation Macro F1-Score (%)** | `82.88` | `75.98` | `+6.90%` | **EfficientNetV2-S** |
| Test Split Independen (n=102) | **Test Accuracy (%)** | `78.35` | `79.38` | `-1.03%` | **ResNet50** |
| Test Split Independen (n=102) | **Test Macro Precision (%)** | `78.84` | `79.48` | `-0.64%` | **ResNet50** |
| Test Split Independen (n=102) | **Test Macro Recall (%)** | `78.29` | `79.55` | `-1.26%` | **ResNet50** |
| Test Split Independen (n=102) | **Test Macro F1-Score (%)** | `78.06` | `78.91` | `-0.85%` | **ResNet50** |
| Test Split Independen (n=102) | **Test Weighted Precision (%)** | `78.97` | `80.04` | `-1.07%` | **ResNet50** |
| Test Split Independen (n=102) | **Test Weighted Recall (%)** | `78.35` | `79.38` | `-1.03%` | **ResNet50** |
| Test Split Independen (n=102) | **Test Weighted F1-Score (%)** | `78.09` | `79.14` | `-1.05%` | **ResNet50** |
| Test Split Independen (n=102) | **Test Macro ROC-AUC (%)** | `95.44` | `95.62` | `-0.18%` | **ResNet50** |
| Test Split Independen (n=102) | **Test Macro PR-AUC (%)** | `89.88` | `88.23` | `+1.65%` | **EfficientNetV2-S** |
| Kalibrasi Probabilitas | **Expected Calibration Error / ECE (%)** | `6.37` | `8.92` | `-2.55%` | **EfficientNetV2-S** |
| Kalibrasi Probabilitas | **Multi-class Brier Score** | `0.2765` | `0.2848` | `-0.0083` | **EfficientNetV2-S** |
| Waktu, Latensi & Memori | **Total Durasi Training 25 Epoch (s)** | `628.2` | `620.55` | `+7.7 s` | **ResNet50** |
| Waktu, Latensi & Memori | **Inference Latency Batch=1 (ms/citra)** | `14.43` | `5.4` | `+9.03 ms` | **ResNet50** |
| Waktu, Latensi & Memori | **Inference Latency Batch=16 (ms/citra)** | `5.1` | `4.79` | `+0.31 ms` | **ResNet50** |
| Waktu, Latensi & Memori | **Peak Inference GPU Memory Batch=16 (MB)** | `727.67` | `894.08` | `-166.41 MB` | **EfficientNetV2-S** |

![Perbandingan Metrik Utama](../outputs/comparison/01_overall_metrics_comparison.png)

---

## 2. Tabel Perbandingan Per Kelas pada Split `test` (`n=102`)

| Kelas Motif | Support (`test`) | EffNetV2-S Prec (%) | ResNet50 Prec (%) | EffNetV2-S Recall (%) | ResNet50 Recall (%) | EffNetV2-S F1 (%) | ResNet50 F1 (%) | $\Delta$ F1 (%) | Model Unggul |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dekoratif** | 27 | 75.76% | 80.00% | 92.59% | 88.89% | **83.33%** | **84.21%** | `-0.88%` | **ResNet50** |
| **fauna** | 23 | 73.91% | 78.95% | 73.91% | 65.22% | **73.91%** | **71.43%** | `+2.48%` | **EfficientNetV2-S** |
| **flora** | 27 | 85.71% | 86.96% | 66.67% | 74.07% | **75.00%** | **80.00%** | `-5.00%` | **ResNet50** |
| **geometris** | 20 | 80.00% | 72.00% | 80.00% | 90.00% | **80.00%** | **80.00%** | `+0.00%` | **EfficientNetV2-S** |
| **MACRO AVERAGE** | 97 | 78.84% | 79.48% | 78.29% | 79.55% | **78.06%** | **78.91%** | `-0.85%` | **ResNet50** |
| **WEIGHTED AVERAGE** | 97 | 78.97% | 80.04% | 78.35% | 79.38% | **78.09%** | **79.14%** | `-1.05%` | **ResNet50** |

---

## 3. Kurva Pelatihan & Efisiensi Komputasi

![Kurva Training Overlay](../outputs/comparison/03_training_curves_overlay.png)

![Perbandingan Efisiensi](../outputs/comparison/05_efficiency_latency_memory_comparison.png)
