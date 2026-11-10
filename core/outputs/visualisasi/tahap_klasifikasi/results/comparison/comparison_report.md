# Laporan Tahap 7: Eksperimen Perbandingan `EfficientNetV2-S` vs `ResNet50`

**Notebook Eksekusi:** `notebooks/07_perbandingan_efficientnetv2s_vs_resnet50.ipynb`  
**Model Terbaik (Berdasarkan Test Macro F1 & Test Accuracy):** **`EfficientNetV2-S`**

---

## 1. Tabel Ringkasan Perbandingan Kedua Arsitektur

| Kategori | Metrik | EfficientNetV2-S | ResNet50 | Selisih | Model Unggul |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Arsitektur & Kapasitas | **Backbone (timm)** | `tf_efficientnetv2_s.in21k_ft_in1k` | `resnet50.a1_in1k` | `-` | **-** |
| Arsitektur & Kapasitas | **Jumlah Parameter (Juta)** | `20.18` | `23.52` | `-3.34 M` | **EfficientNetV2-S (Lebih Ringan)** |
| Arsitektur & Kapasitas | **Ukuran Checkpoint (MB)** | `232.2` | `269.56` | `-37.36 MB` | **EfficientNetV2-S (Lebih Kecil)** |
| Validation Split (n=105) | **Best Epoch (dari 25)** | `20` | `22` | `-2` | **-** |
| Validation Split (n=105) | **Validation Accuracy (%)** | `85.71` | `83.81` | `+1.90%` | **EfficientNetV2-S** |
| Validation Split (n=105) | **Validation Macro Precision (%)** | `85.11` | `81.02` | `+4.09%` | **EfficientNetV2-S** |
| Validation Split (n=105) | **Validation Macro Recall (%)** | `87.73` | `86.34` | `+1.39%` | **EfficientNetV2-S** |
| Validation Split (n=105) | **Validation Macro F1-Score (%)** | `85.84` | `83.15` | `+2.69%` | **EfficientNetV2-S** |
| Test Split Independen (n=102) | **Test Accuracy (%)** | `85.29` | `82.35` | `+2.94%` | **EfficientNetV2-S** |
| Test Split Independen (n=102) | **Test Macro Precision (%)** | `83.78` | `79.74` | `+4.04%` | **EfficientNetV2-S** |
| Test Split Independen (n=102) | **Test Macro Recall (%)** | `85.63` | `80.97` | `+4.66%` | **EfficientNetV2-S** |
| Test Split Independen (n=102) | **Test Macro F1-Score (%)** | `84.59` | `80.19` | `+4.40%` | **EfficientNetV2-S** |
| Test Split Independen (n=102) | **Test Weighted Precision (%)** | `85.4` | `82.98` | `+2.42%` | **EfficientNetV2-S** |
| Test Split Independen (n=102) | **Test Weighted Recall (%)** | `85.29` | `82.35` | `+2.94%` | **EfficientNetV2-S** |
| Test Split Independen (n=102) | **Test Weighted F1-Score (%)** | `85.26` | `82.55` | `+2.71%` | **EfficientNetV2-S** |
| Test Split Independen (n=102) | **Test Macro ROC-AUC (%)** | `97.22` | `95.39` | `+1.83%` | **EfficientNetV2-S** |
| Test Split Independen (n=102) | **Test Macro PR-AUC (%)** | `93.48` | `89.75` | `+3.73%` | **EfficientNetV2-S** |
| Kalibrasi Probabilitas | **Expected Calibration Error / ECE (%)** | `10.79` | `6.39` | `+4.40%` | **ResNet50** |
| Kalibrasi Probabilitas | **Multi-class Brier Score** | `0.2113` | `0.2544` | `-0.0431` | **EfficientNetV2-S** |
| Waktu, Latensi & Memori | **Total Durasi Training 25 Epoch (s)** | `807.9` | `868.4` | `-60.5 s` | **EfficientNetV2-S** |
| Waktu, Latensi & Memori | **Inference Latency Batch=1 (ms/citra)** | `17.97` | `10.0` | `+7.97 ms` | **ResNet50** |
| Waktu, Latensi & Memori | **Inference Latency Batch=16 (ms/citra)** | `6.98` | `6.4` | `+0.58 ms` | **ResNet50** |
| Waktu, Latensi & Memori | **Peak Inference GPU Memory Batch=16 (MB)** | `727.67` | `894.08` | `-166.41 MB` | **EfficientNetV2-S** |

![Perbandingan Metrik Utama](../outputs/comparison/01_overall_metrics_comparison.png)

---

## 2. Tabel Perbandingan Per Kelas pada Split `test` (`n=102`)

| Kelas Motif | Support (`test`) | EffNetV2-S Prec (%) | ResNet50 Prec (%) | EffNetV2-S Recall (%) | ResNet50 Recall (%) | EffNetV2-S F1 (%) | ResNet50 F1 (%) | $\Delta$ F1 (%) | Model Unggul |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dekoratif** | 38 | 86.49% | 82.05% | 84.21% | 84.21% | **85.33%** | **83.12%** | `+2.21%` | **EfficientNetV2-S** |
| **fauna** | 11 | 75.00% | 61.54% | 81.82% | 72.73% | **78.26%** | **66.67%** | `+11.59%` | **EfficientNetV2-S** |
| **flora** | 32 | 86.67% | 89.66% | 81.25% | 81.25% | **83.87%** | **85.25%** | `-1.38%` | **ResNet50** |
| **geometris** | 21 | 86.96% | 85.71% | 95.24% | 85.71% | **90.91%** | **85.71%** | `+5.20%` | **EfficientNetV2-S** |
| **MACRO AVERAGE** | 102 | 83.78% | 79.74% | 85.63% | 80.97% | **84.59%** | **80.19%** | `+4.40%` | **EfficientNetV2-S** |
| **WEIGHTED AVERAGE** | 102 | 85.40% | 82.98% | 85.29% | 82.35% | **85.26%** | **82.55%** | `+2.71%` | **EfficientNetV2-S** |

---

## 3. Kurva Pelatihan & Efisiensi Komputasi

![Kurva Training Overlay](../outputs/comparison/03_training_curves_overlay.png)

![Perbandingan Efisiensi](../outputs/comparison/05_efficiency_latency_memory_comparison.png)
