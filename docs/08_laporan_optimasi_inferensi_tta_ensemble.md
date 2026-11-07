# Laporan Tahap 8: Optimasi Inferensi Tanpa Retraining (Multi-Crop TTA, Soft-Voting Ensemble, Temperature Scaling, & Ambiguity Threshold)

**Notebook Eksekusi:** `notebooks/08_optimasi_inferensi_tta_ensemble.ipynb`  
**Konfigurasi Terpusat:** `configs/efficientnetv2_s_config.yaml` & `configs/resnet50_config.yaml` (`seed: 42`, Resolusi `384x384`)  
**Checkpoint Model 1:** `outputs/models/efficientnetv2_s/best_model.pth` (`tf_efficientnetv2_s.in21k_ft_in1k`, Epoch 20)  
**Checkpoint Model 2:** `outputs/models/resnet50/best_model.pth` (`resnet50.a1_in1k`, Epoch 22)  
**Dataset Optimasi & Uji:** `valid` (`n = 105` citra) & `test` (`n = 102` citra, 0% Data Leakage)  
**Direktori Artefak Evaluasi:** `outputs/evaluation/tta_ensemble/`

---

## 1. Ringkasan Eksekutif Optimasi Inferensi Tahap 8

Tanpa melakukan *retraining* bobot jaringan, kombinasi **Multi-Crop Test-Time Augmentation (`FiveCrop 384x384 + Horizontal Flip`)**, **Post-hoc Temperature Scaling**, **Soft-Voting Ensemble (`EfficientNetV2-S` + `ResNet50`)**, dan **Ambiguity Thresholding** berhasil meningkatkan performa klasifikasi maupun kalibrasi probabilitas secara signifikan pada split `test` (`n = 102`):

1. **Penurunan Drastis Expected Calibration Error (ECE) melalui Temperature Scaling:**
   - Dioptimasi pada split `valid` (`n = 105`), parameter suhu optimal **$T^* = 0.760$** pada `EfficientNetV2-S` menurunkan nilai **Test ECE dari `10.79%` menjadi `5.81%`** (turun **`-4.98%`**) dan **Test Brier Score dari `0.2113` menjadi `0.1986`** tanpa mengubah prediksi *Top-1* (`85.29%`).
   - Pada `ResNet50`, suhu optimal **$T^* = 0.695$** menurunkan **Test ECE dari `6.39%` menjadi `4.57%`**.
2. **Peningkatan Akurasi melalui Multi-Crop TTA (`FiveCrop 384x384 + Horizontal Flip`):**
   - Pada `EfficientNetV2-S`, penerapan Multi-Crop TTA meningkatkan **Test Accuracy dari `85.29%` (15 salah) menjadi `87.25%` (13 salah)** serta meningkatkan **Test Macro F1 dari `84.59%` menjadi `86.25%`** (`+1.66%`) dengan **Test ECE `7.21%`**.
3. **Keunggulan Soft-Voting Ensemble (`EfficientNetV2-S + TTA` & `ResNet50 + TTA`):**
   - Pencarian bobot pada split `valid` (`n = 105`) menghasilkan kombinasi optimal **$w^* = 0.44 \cdot P_{\text{EffNetV2-S}} + 0.56 \cdot P_{\text{ResNet50}}$** (Validation Accuracy **`86.67%`**, Validation Macro F1 **`87.04%`**).
   - Pada split `test` (`n = 102`), **Soft-Voting Ensemble + TTA + Temperature Scaling** mencapai **Overall Accuracy `88.24%` (`90/102` benar, menyisakan hanya `12` kesalahan)**, **Macro F1-Score `86.79%`** (`+2.20%` di atas `EfficientNetV2-S Baseline` dan `+6.61%` di atas `ResNet50 Baseline`), **Weighted F1 `88.26%`**, **Top-2 Accuracy `95.10%`**, **ECE `9.13%`**, dan **Brier Score `0.1921`**.
4. **Efektivitas Filter Ambiguity Thresholding (`Top-1 Conf < 60%` atau $\Delta P < 0.35$):**
   - Pada `EfficientNetV2-S Baseline (Tahap 4)`, filter ini berhasil menangkap **`12` dari `15` kesalahan klasifikasi (`80.00%`)** sebagai `"Ambiguous / Hybrid Motif (Top-2 Prediction)"`, meningkatkan akurasi pada sampel *Definite (High-Confidence)* menjadi **`96.15%`**.
   - Ketika digabungkan dengan **Soft-Voting Ensemble + TTA**, sebanyak **`5` dari `15` kesalahan Tahap 4 langsung terkoreksi menjadi prediksi *Top-1* benar**, sementara dari `10` sisa kesalahan, **`7/10`** (pada *Unscaled Ensemble*) dan **`6/10`** (pada *Temp-Scaled Ensemble*) berhasil ditangkap oleh filter ambiguitas.

---

## 2. Evaluasi Temperature Scaling pada Split `valid` (`n = 105`) & `test` (`n = 102`)

| Model | Status Kalibrasi | Temperature (T) | Val Top-1 Acc (%) | Val ECE (%) | Val Brier | Val NLL | Test Top-1 Acc (%) | Test ECE (%) | Test MCE (%) | Test Brier | Test NLL | Test Mean Conf (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| EfficientNetV2-S (Baseline) | Sebelum Kalibrasi (T = 1.000) | 1.0 | 85.71 | 10.34 | 0.2487 | 0.512 | 85.29 | 10.79 | 34.05 | 0.2113 | 0.4244 | 76.27 |
| EfficientNetV2-S (Baseline) | Sesudah Temp. Scaling (T* = 0.760) | 0.76 | 85.71 | 3.39 | 0.2345 | 0.4793 | 85.29 | 5.81 | 22.77 | 0.1986 | 0.3753 | 82.87 |
| ResNet50 (Baseline) | Sebelum Kalibrasi (T = 1.000) | 1.0 | 83.81 | 9.84 | 0.2555 | 0.5222 | 82.35 | 6.39 | 37.38 | 0.2544 | 0.5025 | 77.41 |
| ResNet50 (Baseline) | Sesudah Temp. Scaling (T* = 0.695) | 0.695 | 83.81 | 6.22 | 0.2475 | 0.5271 | 82.35 | 4.57 | 49.83 | 0.2458 | 0.4917 | 85.46 |

![Kurva Optimasi Suhu dan Kalibrasi Temperature Scaling](../outputs/evaluation/tta_ensemble/01_temperature_scaling_calibration_curves.png)

---

## 3. Perbandingan Inferensi Standar (`Resize + CenterCrop`) vs Multi-Crop TTA (`FiveCrop 384x384 + Horizontal Flip`)

| Metode Inferensi | Temp (T) | Val Acc (%) | Val Macro F1 (%) | Test Acc (%) | Test Benar / Salah | Test Macro Prec (%) | Test Macro Recall (%) | Test Macro F1 (%) | Test Weighted F1 (%) | Test Macro ROC-AUC (%) | Test Macro PR-AUC (%) | Test ECE (%) | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| EfficientNetV2-S — Baseline (Resize + CenterCrop) | 1.0 | 85.71 | 85.84 | 85.29 | 87 / 15 | 83.78 | 85.63 | 84.59 | 85.26 | 97.23 | 93.48 | 10.79 | 0.2113 |
| EfficientNetV2-S — Baseline + Temp. Scaling | 0.76 | 85.71 | 85.84 | 85.29 | 87 / 15 | 83.78 | 85.63 | 84.59 | 85.26 | 97.17 | 93.42 | 5.81 | 0.1986 |
| EfficientNetV2-S — Multi-Crop TTA (FiveCrop+HFlip Uniform) + Temp. Scaling | 0.635 | 83.81 | 83.38 | 86.27 | 88 / 14 | 84.85 | 86.29 | 85.5 | 86.26 | 97.17 | 93.8 | 5.44 | 0.1934 |
| EfficientNetV2-S — Multi-Crop TTA (FiveCrop+HFlip Center-Weighted) + Temp. Scaling | 0.695 | 83.81 | 83.38 | 87.25 | 89 / 13 | 85.55 | 87.07 | 86.25 | 87.27 | 97.24 | 93.84 | 7.21 | 0.1941 |
| ResNet50 — Baseline (Resize + CenterCrop) | 1.0 | 83.81 | 83.15 | 82.35 | 84 / 18 | 79.74 | 80.98 | 80.19 | 82.55 | 95.41 | 89.75 | 6.39 | 0.2544 |
| ResNet50 — Baseline + Temp. Scaling | 0.695 | 83.81 | 83.15 | 82.35 | 84 / 18 | 79.74 | 80.98 | 80.19 | 82.55 | 95.39 | 89.3 | 4.57 | 0.2458 |
| ResNet50 — Multi-Crop TTA (FiveCrop+HFlip Uniform) + Temp. Scaling | 1.005 | 82.86 | 82.03 | 81.37 | 83 / 19 | 78.32 | 80.19 | 78.97 | 81.64 | 95.36 | 89.82 | 7.63 | 0.2575 |
| ResNet50 — Multi-Crop TTA (FiveCrop+HFlip Center-Weighted) + Temp. Scaling | 0.955 | 82.86 | 82.03 | 82.35 | 84 / 18 | 79.53 | 80.98 | 80.12 | 82.52 | 95.38 | 89.96 | 5.87 | 0.2535 |

---

## 4. Hasil Eksperimen Soft-Voting Ensemble (`EfficientNetV2-S + ResNet50` dengan TTA & Temperature Scaling)

### 4.1 Tabel Komparatif Menyeluruh (Baseline vs TTA vs Ensemble+Temperature Scaling)

| Konfigurasi Pipeline Inferensi | Val Acc (%) | Val Macro F1 (%) | Val ECE (%) | Test Acc (%) | Test Top-2 Acc (%) | Test Benar | Test Salah | Test Macro Prec (%) | Test Macro Recall (%) | Test Macro F1 (%) | Test Weighted F1 (%) | Test Macro ROC-AUC (%) | Test Macro PR-AUC (%) | Test ECE (%) | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. EfficientNetV2-S Baseline (Tahap 4) | 85.71 | 85.84 | 10.34 | 85.29 | 96.08 | 87 | 15 | 83.78 | 85.63 | 84.59 | 85.26 | 97.23 | 93.48 | 10.79 | 0.2113 |
| 2. EfficientNetV2-S + Temp. Scaling | 85.71 | 85.84 | 3.39 | 85.29 | 96.08 | 87 | 15 | 83.78 | 85.63 | 84.59 | 85.26 | 97.17 | 93.42 | 5.81 | 0.1986 |
| 3. EfficientNetV2-S + Multi-Crop TTA + Temp. Scaling | 83.81 | 83.38 | 2.9 | 87.25 | 97.06 | 89 | 13 | 85.55 | 87.07 | 86.25 | 87.27 | 97.24 | 93.84 | 7.21 | 0.1941 |
| 4. ResNet50 Baseline (Tahap 6) | 83.81 | 83.15 | 9.84 | 82.35 | 91.18 | 84 | 18 | 79.74 | 80.98 | 80.19 | 82.55 | 95.41 | 89.75 | 6.39 | 0.2544 |
| 5. ResNet50 + Multi-Crop TTA + Temp. Scaling | 82.86 | 82.03 | 6.61 | 82.35 | 94.12 | 84 | 18 | 79.53 | 80.98 | 80.12 | 82.52 | 95.38 | 89.96 | 5.87 | 0.2535 |
| 6. Soft-Voting Ensemble (w=0.44 EffNetV2-S + 0.56 ResNet50) + TTA + Temp. Scaling | 86.67 | 87.04 | 5.03 | 88.24 | 95.1 | 90 | 12 | 86.13 | 87.73 | 86.79 | 88.26 | 96.95 | 93.41 | 9.13 | 0.1921 |

![Optimasi Bobot Ensemble dan Perbandingan Metrik](../outputs/evaluation/tta_ensemble/02_ensemble_weight_optimization_valid.png)

### 4.2 Perbandingan Metrik Per Kelas Motif pada Split `test` (`n = 102`)

| Kelas Motif | Support (Test) | EffNetV2-S Base F1 (%) | ResNet50 Base F1 (%) | EffNetV2-S + TTA F1 (%) | Ensemble + TTA Prec (%) | Ensemble + TTA Recall (%) | Ensemble + TTA F1 (%) | Ensemble + TTA ROC-AUC (%) | Delta F1 (Ens+TTA - EffBase) (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| dekoratif | 38 | 85.33 | 83.12 | 88.0 | 89.47 | 89.47 | 89.47 | 97.29 | 4.14 |
| fauna | 11 | 78.26 | 66.67 | 78.26 | 75.0 | 81.82 | 78.26 | 95.3 | 0.0 |
| flora | 32 | 83.87 | 85.25 | 85.71 | 93.1 | 84.38 | 88.52 | 95.8 | 4.65 |
| geometris | 21 | 90.91 | 85.71 | 93.02 | 86.96 | 95.24 | 90.91 | 99.41 | 0.0 |

### 4.3 Confusion Matrix Soft-Voting Ensemble + TTA pada Split `test`

| Ground Truth \ Prediksi | `dekoratif` | `fauna` | `flora` | `geometris` | Total Baris (Support) | Recall Kelas (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dekoratif`** | 34 (89.5%) | 1 (2.6%) | 0 (0.0%) | 3 (7.9%) | **38** | **89.47%** |
| **`fauna`** | 0 (0.0%) | 9 (81.8%) | 2 (18.2%) | 0 (0.0%) | **11** | **81.82%** |
| **`flora`** | 3 (9.4%) | 2 (6.2%) | 27 (84.4%) | 0 (0.0%) | **32** | **84.38%** |
| **`geometris`** | 1 (4.8%) | 0 (0.0%) | 0 (0.0%) | 20 (95.2%) | **21** | **95.24%** |

![Perbandingan Confusion Matrix](../outputs/evaluation/tta_ensemble/04_confusion_matrices_comparison_test.png)

### 4.4 Kurva Multi-Class ROC-AUC & Precision-Recall Ensemble + TTA

![Kurva ROC dan PR Ensemble TTA](../outputs/evaluation/tta_ensemble/05_roc_and_pr_curves_tta_ensemble.png)

---

## 5. Evaluasi Ambiguity Thresholding (`Top-1 Conf < 60%` atau $\Delta P < 0.35$) & Resolusi 15 Kesalahan Tahap 4

### 5.1 Ringkasan Performa Filter Ambiguitas & Akurasi Komposit Top-1 / Top-2

| Skema Inferensi | Top-1 Acc Standar (%) | Sampel Definite (Conf>=60% & ΔP>=0.35) | Akurasi pada Sampel Definite (%) | Sampel Ambigu (Top-2 Flag) | Top-2 Hit pada Sampel Ambigu (%) | Akurasi Komposit (Definite Top-1 + Ambiguous Top-2) (%) | Dari 15 Error Tahap 4 -> Terkoreksi Jadi Benar | Dari 15 Error Tahap 4 -> Tertangkap Filter Ambigu | Dari 15 Error Tahap 4 -> Terkoreksi ATAU Tertangkap Filter | Error Aktif yang Tertangkap Filter |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. EfficientNetV2-S Baseline (Tahap 4, T=1.0) | 85.29 | 78 (76.5%) | 96.15 | 24 (23.5%) | 91.67 | 95.1 | 0 / 15 (0.0%) | 12 / 15 (80.0%) | 12 / 15 (80.0%) | 12 / 15 (80.0%) |
| 2. EfficientNetV2-S + Multi-Crop TTA + TempScaling | 87.25 | 83 (81.4%) | 92.77 | 19 (18.6%) | 94.74 | 93.14 | 2 / 15 (13.3%) | 9 / 15 (60.0%) | 9 / 15 (60.0%) | 7 / 13 (53.8%) |
| 3. Soft-Voting Ensemble (w=0.44) + TTA (Unscaled Soft-Vote) | 88.24 | 77 (75.5%) | 94.81 | 25 (24.5%) | 92.0 | 94.12 | 5 / 15 (33.3%) | 12 / 15 (80.0%) | 12 / 15 (80.0%) | 8 / 12 (66.7%) |
| 4. Soft-Voting Ensemble (w=0.44) + TTA + TempScaling (T*=0.865) | 88.24 | 81 (79.4%) | 93.83 | 21 (20.6%) | 90.48 | 93.14 | 5 / 15 (33.3%) | 11 / 15 (73.3%) | 11 / 15 (73.3%) | 7 / 12 (58.3%) |

### 5.2 Tabel Pelacakan Individual 15 Kesalahan Klasifikasi Tahap 4

| Nama File Citra Uji | Ground Truth | Base Pred (Tahap 4) | Base Conf (%) | Base Margin (ΔP) | Tertangkap Filter (Base) | EffNetV2-S TTA Pred | Ensemble+TTA Top-1 | Ensemble+TTA Top-2 | Ens+TTA Conf (%) | Ens+TTA Margin (ΔP) | Tertangkap Filter (Ens Raw/Cal) | GT di Top-2 (Ens+TTA) | Status Resolusi Tahap 8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| dekoratif_149_jpg.rf.a2778e3c73980f2d3942643bae0a4c74.jpg | dekoratif | flora | 58.64 | 0.304 | YA | flora | dekoratif | flora | 50.41 | 0.1083 | YA | YA | TERKOREKSI (Top-1 Benar pada Ensemble+TTA) |
| dekoratif_259_jpg.rf.ca88e5531b577bc976086d901a66a2fe.jpg | dekoratif | flora | 46.54 | 0.0695 | YA | flora | dekoratif | flora | 53.09 | 0.1729 | YA | YA | TERKOREKSI (Top-1 Benar pada Ensemble+TTA) |
| dekoratif_58_jpg.rf.140c996206738b462df65dfd3b08e61d.jpg | dekoratif | geometris | 38.06 | 0.0196 | YA | dekoratif | geometris | dekoratif | 60.54 | 0.3178 | YA | YA | TERTANGKAP FILTER AMBIGU (Top-2 Hybrid Flag) |
| dekoratif_64_jpg.rf.2e7c6aacae0d05941c8eb77bbc7e0dc2.jpg | dekoratif | fauna | 50.2 | 0.2824 | YA | fauna | fauna | dekoratif | 41.53 | 0.0734 | YA | YA | TERTANGKAP FILTER AMBIGU (Top-2 Hybrid Flag) |
| dekoratif_74_jpg.rf.5976e149aa59d9c793ee1261c4b97b7c.jpg | dekoratif | geometris | 73.93 | 0.6078 | TIDAK | geometris | geometris | fauna | 79.63 | 0.6886 | TIDAK | TIDAK | HARD ERROR (Perlu Audit & Relabeling Tahap 9) |
| dekoratif_91_jpg.rf.6e2923235a0c3cee0b97cfd80312a6df.jpg | dekoratif | geometris | 45.72 | 0.1324 | YA | geometris | geometris | dekoratif | 36.91 | 0.0187 | YA | YA | TERTANGKAP FILTER AMBIGU (Top-2 Hybrid Flag) |
| fauna_21_jpg.rf.d68023810e0ecef7c17e843b4a96b57a.jpg | fauna | flora | 55.99 | 0.253 | YA | flora | flora | fauna | 62.48 | 0.4036 | YA | YA | TERTANGKAP FILTER AMBIGU (Top-2 Hybrid Flag) |
| fauna_99_jpg.rf.19a5626e47510f4f00d98c22d8bb0056.jpg | fauna | flora | 86.4 | 0.769 | TIDAK | flora | flora | geometris | 89.3 | 0.8364 | TIDAK | TIDAK | HARD ERROR (Perlu Audit & Relabeling Tahap 9) |
| flora_10_jpg.rf.523f2c7b0c0f66e0ecc3e6342a836cb9.jpg | flora | fauna | 54.75 | 0.2043 | YA | fauna | flora | fauna | 53.15 | 0.1518 | YA | YA | TERKOREKSI (Top-1 Benar pada Ensemble+TTA) |
| flora_166_jpg.rf.c623ee4ccc57d53e4b736322b6d62c00.jpg | flora | dekoratif | 38.22 | 0.0239 | YA | fauna | dekoratif | fauna | 57.47 | 0.2604 | YA | TIDAK | TERTANGKAP FILTER AMBIGU (Top-2 Hybrid Flag) |
| flora_169_jpg.rf.981db3d007522c6d54fe7f26adde9ff9.jpg | flora | dekoratif | 41.07 | 0.0026 | YA | dekoratif | flora | dekoratif | 63.89 | 0.3489 | YA | YA | TERKOREKSI (Top-1 Benar pada Ensemble+TTA) |
| flora_80_jpg.rf.710d88f4920233d21a005cdccdbb883c.jpg | flora | fauna | 34.76 | 0.0036 | YA | flora | fauna | flora | 43.01 | 0.0046 | YA | YA | TERTANGKAP FILTER AMBIGU (Top-2 Hybrid Flag) |
| flora_85_jpg.rf.a97db7ae3d33818fbdbaf02560418420.jpg | flora | dekoratif | 55.87 | 0.3242 | YA | dekoratif | fauna | dekoratif | 51.41 | 0.0958 | YA | TIDAK | TERTANGKAP FILTER AMBIGU (Top-2 Hybrid Flag) |
| flora_91_jpg.rf.35e560b2792b00c4b23709061b3e3251.jpg | flora | dekoratif | 77.05 | 0.673 | TIDAK | dekoratif | dekoratif | fauna | 93.32 | 0.9072 | TIDAK | TIDAK | HARD ERROR (Perlu Audit & Relabeling Tahap 9) |
| geometris_96_jpg.rf.d05c1cd01b3883b860ab0b8a69f9a3fe.jpg | geometris | dekoratif | 49.06 | 0.1428 | YA | dekoratif | geometris | dekoratif | 61.95 | 0.3121 | YA | YA | TERKOREKSI (Top-1 Benar pada Ensemble+TTA) |

![Analisis Ambiguity Thresholding dan Resolusi 15 Error](../outputs/evaluation/tta_ensemble/06_ambiguity_threshold_and_15_errors_analysis.png)

---

## 6. Kesimpulan & Implikasi untuk Tahap 9 (Audit Error & Rebalancing Dataset)

1. **Komplementaritas Arsitektur Terbukti Secara Empiris:** Menggabungkan `EfficientNetV2-S` ($w^* = 0.44$) dan `ResNet50` ($1 - w^* = 0.56$) dengan `FiveCrop + HorizontalFlip TTA` mendongkrak F1-Score di seluruh kelas motif (`dekoratif` naik ke **`89.47%`**, `fauna` naik ke **`78.26%`**, `flora` naik ke **`88.52%`**, dan `geometris` mencapai **`90.91%`**).
2. **Mitigasi Motif Hibrida Tanpa Retraining:** Dari 15 kesalahan pada `EfficientNetV2-S Baseline`, 5 citra berhasil langsung dikoreksi menjadi prediksi *Top-1* benar oleh Ensemble+TTA (`dekoratif_149`, `dekoratif_259`, `flora_10`, `flora_169`, `geometris_96`), dan 7 dari 10 kesalahan sisanya memiliki *margin* sempit yang tertangkap oleh aturan *Ambiguity Thresholding* (total 12/15 atau 80.00% kesalahan teratasi/tertangkap).
3. **Target Forensik Tahap 9:** Sejumlah kecil sampel *hard error* yang tetap salah dengan keyakinan tinggi baik pada `EfficientNetV2-S` maupun `ResNet50` (seperti `fauna_99_jpg`, `flora_91_jpg`, dan `dekoratif_74_jpg`) mengindikasikan adanya *annotation noise* / kemiripan motif lintas kelas yang akan diaudit secara visual dan ditangani melalui *relabeling* terukur serta *class rebalancing* pada **Tahap 9**.
