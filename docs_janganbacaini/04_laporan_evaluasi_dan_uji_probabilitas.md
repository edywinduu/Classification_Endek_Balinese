# Laporan Tahap 4: Evaluasi Menyeluruh & Uji Probabilitas Klasifikasi (`EfficientNetV2-S`)

**Notebook Eksekusi:** `notebooks/04_evaluasi_dan_uji_probabilitas.ipynb`  
**Konfigurasi Terpusat:** `configs/efficientnetv2_s_config.yaml`  
**Model & Checkpoint:** `tf_efficientnetv2_s.in21k_ft_in1k` (`outputs/models/efficientnetv2_s/best_model.pth`, Epoch 20)  
**Dataset Evaluasi:** `outputs/dataset_classification/test/` (**102 Citra Uji Murni**, 0% Data Leakage)  
**Detail Probabilitas CSV:** `outputs/evaluation/efficientnetv2_s/test_probabilities_detail.csv`

---

## 1. Ringkasan Eksekutif Evaluasi Akhir

Evaluasi independen pada split `test` (**102 citra**) membuktikan bahwa transisi pipeline ke **Pure Single-Label Image Classification menggunakan EfficientNetV2-S** menghasilkan performa klasifikasi dan kalibrasi probabilitas yang sangat kuat:

1. **Performa Klasifikasi Multi-Kelas (`test` Split):**
   - **Overall Accuracy:** **85.29%** (87 prediksi benar dari 102 citra uji; hanya 15 kesalahan).
   - **Macro Precision:** **83.78%** | **Weighted Precision:** **85.40%**
   - **Macro Recall:** **85.63%** | **Weighted Recall:** **85.29%**
   - **Macro F1-Score:** **84.59%** | **Weighted F1-Score:** **85.26%**
   - **Macro ROC-AUC (One-vs-Rest):** **97.22%** | **Weighted ROC-AUC:** **97.17%**
   - **Macro PR-AUC (Average Precision):** **93.48%** | **Weighted PR-AUC:** **94.18%**
2. **Kualitas & Kalibrasi Probabilitas Softmax:**
   - Rata-rata keyakinan (*Top-1 Confidence*) pada prediksi benar adalah **80.15%** (median **85.53%**), sedangkan pada prediksi salah turun signifikan menjadi **53.75%**.
   - Rata-rata *Probability Margin* ($\Delta P = P_{\text{top1}} - P_{\text{top2}}$) pada prediksi benar mencapai **0.6880**, berbanding **0.2541** pada prediksi salah.
   - Rata-rata *Shannon Entropy* ($H$) pada prediksi benar adalah **0.8764 bits**, sedangkan pada prediksi salah meningkat menjadi **1.5191 bits** (mengindikasikan model secara alami menunjukkan keraguan ketika menghadapi motif yang sulit).
   - **Expected Calibration Error (ECE, 10 bins):** **0.1079 (10.79%)** dengan **Multi-class Brier Score:** `0.2113`.

---

## 2. Metrik Klasifikasi Standar & Classification Report per Kelas

| Kelas Motif | Support | TP | FP | FN | TN | Precision (%) | Recall (%) | Specificity (%) | F1-Score (%) | ROC-AUC (%) | PR-AUC / AP (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dekoratif** | 38 | 32 | 5 | 6 | 59 | 86.49% | 84.21% | 92.19% | **85.33%** | 97.12% | 95.62% |
| **fauna** | 11 | 9 | 3 | 2 | 88 | 75.00% | 81.82% | 96.70% | **78.26%** | 96.30% | 88.52% |
| **flora** | 32 | 26 | 4 | 6 | 66 | 86.67% | 81.25% | 94.29% | **83.87%** | 96.07% | 92.15% |
| **geometris** | 21 | 20 | 3 | 1 | 78 | 86.96% | 95.24% | 96.30% | **90.91%** | 99.41% | 97.64% |
| **MACRO AVERAGE** | 102 | 87 | 15 | 15 | 291 | 83.78% | 85.63% | 94.87% | **84.59%** | 97.22% | 93.48% |
| **WEIGHTED AVERAGE** | 102 | 87 | 15 | 15 | 291 | 85.40% | 85.29% | 94.18% | **85.26%** | 97.17% | 94.18% |

---

## 3. Analisis Confusion Matrix & Kurva Diskriminasi (ROC-AUC & Precision-Recall)

### 3.1 Tabel Matriks Konfusi (Absolut & Persentase Baris)

| Ground Truth \ Prediksi | `dekoratif` | `fauna` | `flora` | `geometris` | Total Baris (Support) | Recall Kelas (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dekoratif`** | 32 (84.2%) | 1 (2.6%) | 2 (5.3%) | 3 (7.9%) | **38** | **84.21%** |
| **`fauna`** | 0 (0.0%) | 9 (81.8%) | 2 (18.2%) | 0 (0.0%) | **11** | **81.82%** |
| **`flora`** | 4 (12.5%) | 2 (6.2%) | 26 (81.2%) | 0 (0.0%) | **32** | **81.25%** |
| **`geometris`** | 1 (4.8%) | 0 (0.0%) | 0 (0.0%) | 20 (95.2%) | **21** | **95.24%** |

![Confusion Matrix Test](../outputs/evaluation/efficientnetv2_s/confusion_matrix_test.png)

### 3.2 Kurva Multi-class ROC-AUC & Precision-Recall

![Kurva ROC dan PR Test](../outputs/evaluation/efficientnetv2_s/roc_and_pr_curves_test.png)

---

## 4. Uji Probabilitas Klasifikasi (*Confidence, Margin, Shannon Entropy & Calibration*)

### 4.1 Perbandingan Distribusi Probabilitas: Prediksi Benar vs Salah

Untuk setiap citra uji, diekstrak vektor probabilitas Softmax $\mathbf{p} = [P(\text{dekoratif}), P(\text{fauna}), P(\text{flora}), P(\text{geometris})]$ serta dihitung metrik ketidakpastian:

$$\Delta P = P_{\text{top1}} - P_{\text{top2}}, \qquad H(\mathbf{p}) = -\sum_{i=1}^{4} p_i \log_2(p_i)$$

| Kelompok Sampel | Jumlah Citra ($n$) | Mean Top-1 Conf | Median Top-1 Conf | Mean Margin ($\Delta P$) | Median Margin ($\Delta P$) | Mean Entropy $H$ (bits) | Median Entropy $H$ (bits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prediksi Benar (Correct)** | 87 | `0.8015` (80.15%) | `0.8553` | `0.6880` | `0.7790` | `0.8764` | `0.8073` |
| **Prediksi Salah (Misclassified)** | 15 | `0.5375` (53.75%) | `0.5020` | `0.2541` | `0.2042` | `1.5191` | `1.5817` |
| **Seluruh Sampel Uji (All Test)** | 102 | `0.7627` (76.27%) | `0.8209` | `0.6242` | `0.7346` | `0.9709` | `0.9451` |

### 4.2 Profil Probabilitas & Ketidakpastian per Kelas Motif

| Kelas Ground Truth | Support | Akurasi Kelas (%) | Mean $P(y_{\text{true}})$ | Mean Top-1 Conf | Mean Margin ($\Delta P$) | Mean Shannon Entropy (bits) | % Sampel Conf $\ge 0.80$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dekoratif** | 38 | 84.21% | `0.7119` | `0.7500` | `0.6199` | `1.0854` | 50.00% |
| **fauna** | 11 | 81.82% | `0.7487` | `0.8416` | `0.7277` | `0.6997` | 81.82% |
| **flora** | 32 | 81.25% | `0.6781` | `0.7235` | `0.5532` | `1.0372` | 50.00% |
| **geometris** | 21 | 95.24% | `0.7973` | `0.8041` | `0.6861` | `0.8051` | 61.90% |

![Distribusi Confidence, Margin, dan Shannon Entropy](../outputs/evaluation/efficientnetv2_s/probability_confidence_margin_entropy.png)

### 4.3 Reliability Diagram & Kalibrasi Probabilitas (ECE)

- **Expected Calibration Error (ECE):** `0.1079` (**10.79%**)
- **Maximum Calibration Error (MCE):** `0.3405` (**34.05%**)
- **Multi-class Brier Score:** `0.2113`
- Penggunaan `label_smoothing = 0.1` pada `CrossEntropyLoss` terbukti menjaga probabilitas puncak tetap terkalibrasi (tidak *overconfident* di 100.0% secara semu) sehingga nilai kepercayaan model selaras dengan akurasi empirisnya.

![Reliability Diagram & Kalibrasi](../outputs/evaluation/efficientnetv2_s/reliability_diagram_calibration.png)

---

## 5. Analisis Kesalahan (*Error Analysis*) & Deteksi Motif Ambigu

Berikut adalah daftar seluruh **15 citra uji** yang mengalami kesalahan klasifikasi beserta rincian probabilitas *Top-1*, kandidat *Top-2*, *Margin* ($\Delta P$), dan *Shannon Entropy* ($H$):

| Nama File Citra Uji | Ground Truth | Prediksi (Top-1) | Top-1 Conf | Kandidat Ke-2 (Top-2) | Top-2 Prob | Margin ($\Delta P$) | Entropy $H$ (bits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fauna_99_jpg.rf.19a5626e47510f4f00d98c22d8bb0056.jpg` | **`fauna`** | `flora` | `86.40%` | `fauna` | `9.50%` | `0.7690` | `0.7314` |
| `flora_91_jpg.rf.35e560b2792b00c4b23709061b3e3251.jpg` | **`flora`** | `dekoratif` | `77.05%` | `geometris` | `9.75%` | `0.6730` | `1.1230` |
| `dekoratif_74_jpg.rf.5976e149aa59d9c793ee1261c4b97b7c.jpg` | **`dekoratif`** | `geometris` | `73.93%` | `fauna` | `13.15%` | `0.6078` | `1.1720` |
| `dekoratif_149_jpg.rf.a2778e3c73980f2d3942643bae0a4c74.jpg` | **`dekoratif`** | `flora` | `58.63%` | `dekoratif` | `28.24%` | `0.3039` | `1.4754` |
| `fauna_21_jpg.rf.d68023810e0ecef7c17e843b4a96b57a.jpg` | **`fauna`** | `flora` | `55.98%` | `fauna` | `30.70%` | `0.2528` | `1.5112` |
| `flora_85_jpg.rf.a97db7ae3d33818fbdbaf02560418420.jpg` | **`flora`** | `dekoratif` | `55.84%` | `flora` | `23.46%` | `0.3238` | `1.6044` |
| `flora_10_jpg.rf.523f2c7b0c0f66e0ecc3e6342a836cb9.jpg` | **`flora`** | `fauna` | `54.74%` | `flora` | `34.32%` | `0.2042` | `1.4476` |
| `dekoratif_64_jpg.rf.2e7c6aacae0d05941c8eb77bbc7e0dc2.jpg` | **`dekoratif`** | `fauna` | `50.20%` | `geometris` | `21.96%` | `0.2825` | `1.7158` |
| `geometris_96_jpg.rf.d05c1cd01b3883b860ab0b8a69f9a3fe.jpg` | **`geometris`** | `dekoratif` | `49.06%` | `geometris` | `34.78%` | `0.1428` | `1.5817` |
| `dekoratif_259_jpg.rf.ca88e5531b577bc976086d901a66a2fe.jpg` | **`dekoratif`** | `flora` | `46.53%` | `dekoratif` | `39.60%` | `0.0694` | `1.5747` |
| `dekoratif_91_jpg.rf.6e2923235a0c3cee0b97cfd80312a6df.jpg` | **`dekoratif`** | `geometris` | `45.72%` | `dekoratif` | `32.48%` | `0.1324` | `1.7334` |
| `flora_169_jpg.rf.981db3d007522c6d54fe7f26adde9ff9.jpg` | **`flora`** | `dekoratif` | `41.07%` | `flora` | `40.81%` | `0.0025` | `1.6823` |
| `flora_166_jpg.rf.c623ee4ccc57d53e4b736322b6d62c00.jpg` | **`flora`** | `dekoratif` | `38.23%` | `fauna` | `35.82%` | `0.0242` | `1.7849` |
| `dekoratif_58_jpg.rf.140c996206738b462df65dfd3b08e61d.jpg` | **`dekoratif`** | `geometris` | `38.06%` | `dekoratif` | `36.09%` | `0.0196` | `1.8205` |
| `flora_80_jpg.rf.710d88f4920233d21a005cdccdbb883c.jpg` | **`flora`** | `fauna` | `34.76%` | `flora` | `34.40%` | `0.0036` | `1.8275` |

> **Temuan Error Analysis:** Pada sebagian besar kasus kesalahan klasifikasi, kelas sebenarnya (*Ground Truth*) berada tepat pada posisi **kandidat ke-2 (*Top-2*)** dengan nilai *Shannon Entropy* $H > 0.85	ext{ bits}$ dan *Margin* $\Delta P$ yang sempit. Hal ini terjadi pada kain Endek yang memiliki ornamen peralihan (misalnya motif `dekoratif` yang memuat unsur sulur `flora` atau bingkai `geometris`).

---

## 6. Visualisasi Kolase Probabilitas Softmax (`outputs/visualisasi/tahap_klasifikasi/`)

### 6.1 Kolase *True Positives* dengan Keyakinan Tertinggi (*High-Confidence Predictions*)
![Kolase True Positives](../outputs/visualisasi/tahap_klasifikasi/collage_high_confidence_true_positives.png)

### 6.2 Kolase Prediksi Motif Ambigu / *Low-Confidence* (*Smallest Probability Margin $\Delta P$*)
![Kolase Low Confidence Ambiguous](../outputs/visualisasi/tahap_klasifikasi/collage_low_confidence_ambiguous.png)

### 6.3 Kolase *False Positives / Error Analysis*
![Kolase Error Analysis](../outputs/visualisasi/tahap_klasifikasi/collage_false_positives_error_analysis.png)
