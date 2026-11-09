# Laporan Tahap 4: Evaluasi Menyeluruh & Uji Probabilitas Klasifikasi (`EfficientNetV2-S`)

**Notebook Eksekusi:** `notebooks/04_evaluasi_dan_uji_probabilitas.ipynb`  
**Konfigurasi Terpusat:** `configs/efficientnetv2_s_config.yaml`  
**Model & Checkpoint:** `tf_efficientnetv2_s.in21k_ft_in1k` (`outputs/models/efficientnetv2_s/best_model.pth`, Epoch 18)  
**Dataset Evaluasi:** `outputs/dataset_classification/test/` (**97 Citra Uji Murni**, 0% Data Leakage)  
**Detail Probabilitas CSV:** `outputs/evaluation/efficientnetv2_s/test_probabilities_detail.csv`

---

## 1. Ringkasan Eksekutif Evaluasi Akhir

Evaluasi independen pada split `test` (**97 citra**) membuktikan bahwa transisi pipeline ke **Pure Single-Label Image Classification menggunakan EfficientNetV2-S** menghasilkan performa klasifikasi dan kalibrasi probabilitas yang sangat kuat:

1. **Performa Klasifikasi Multi-Kelas (`test` Split):**
   - **Overall Accuracy:** **78.35%** (76 prediksi benar dari 97 citra uji; hanya 21 kesalahan).
   - **Macro Precision:** **78.84%** | **Weighted Precision:** **78.97%**
   - **Macro Recall:** **78.29%** | **Weighted Recall:** **78.35%**
   - **Macro F1-Score:** **78.06%** | **Weighted F1-Score:** **78.09%**
   - **Macro ROC-AUC (One-vs-Rest):** **95.44%** | **Weighted ROC-AUC:** **95.45%**
   - **Macro PR-AUC (Average Precision):** **89.88%** | **Weighted PR-AUC:** **89.70%**
2. **Kualitas & Kalibrasi Probabilitas Softmax:**
   - Rata-rata keyakinan (*Top-1 Confidence*) pada prediksi benar adalah **83.87%** (median **90.29%**), sedangkan pada prediksi salah turun signifikan menjadi **57.81%**.
   - Rata-rata *Probability Margin* ($\Delta P = P_{\text{top1}} - P_{\text{top2}}$) pada prediksi benar mencapai **0.7387**, berbanding **0.3163** pada prediksi salah.
   - Rata-rata *Shannon Entropy* ($H$) pada prediksi benar adalah **0.7078 bits**, sedangkan pada prediksi salah meningkat menjadi **1.4101 bits** (mengindikasikan model secara alami menunjukkan keraguan ketika menghadapi motif yang sulit).
   - **Expected Calibration Error (ECE, 10 bins):** **0.0637 (6.37%)** dengan **Multi-class Brier Score:** `0.2765`.

---

## 2. Metrik Klasifikasi Standar & Classification Report per Kelas

| Kelas Motif | Support | TP | FP | FN | TN | Precision (%) | Recall (%) | Specificity (%) | F1-Score (%) | ROC-AUC (%) | PR-AUC / AP (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dekoratif** | 27 | 25 | 8 | 2 | 62 | 75.76% | 92.59% | 88.57% | **83.33%** | 97.25% | 94.40% |
| **fauna** | 23 | 17 | 6 | 6 | 68 | 73.91% | 73.91% | 91.89% | **73.91%** | 91.48% | 87.15% |
| **flora** | 27 | 18 | 3 | 9 | 67 | 85.71% | 66.67% | 95.71% | **75.00%** | 95.45% | 84.15% |
| **geometris** | 20 | 16 | 4 | 4 | 73 | 80.00% | 80.00% | 94.81% | **80.00%** | 97.60% | 93.80% |
| **MACRO AVERAGE** | 97 | 76 | 21 | 21 | 270 | 78.84% | 78.29% | 92.74% | **78.06%** | 95.44% | 89.88% |
| **WEIGHTED AVERAGE** | 97 | 76 | 21 | 21 | 270 | 78.97% | 78.35% | 92.63% | **78.09%** | 95.45% | 89.70% |

---

## 3. Analisis Confusion Matrix & Kurva Diskriminasi (ROC-AUC & Precision-Recall)

### 3.1 Tabel Matriks Konfusi (Absolut & Persentase Baris)

| Ground Truth \ Prediksi | `dekoratif` | `fauna` | `flora` | `geometris` | Total Baris (Support) | Recall Kelas (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dekoratif`** | 25 (92.6%) | 0 (0.0%) | 0 (0.0%) | 2 (7.4%) | **27** | **92.59%** |
| **`fauna`** | 1 (4.3%) | 17 (73.9%) | 3 (13.0%) | 2 (8.7%) | **23** | **73.91%** |
| **`flora`** | 3 (11.1%) | 6 (22.2%) | 18 (66.7%) | 0 (0.0%) | **27** | **66.67%** |
| **`geometris`** | 4 (20.0%) | 0 (0.0%) | 0 (0.0%) | 16 (80.0%) | **20** | **80.00%** |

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
| **Prediksi Benar (Correct)** | 76 | `0.8387` (83.87%) | `0.9029` | `0.7387` | `0.8476` | `0.7078` | `0.5879` |
| **Prediksi Salah (Misclassified)** | 21 | `0.5781` (57.81%) | `0.5815` | `0.3163` | `0.2973` | `1.4101` | `1.3898` |
| **Seluruh Sampel Uji (All Test)** | 97 | `0.7823` (78.23%) | `0.8656` | `0.6473` | `0.7985` | `0.8599` | `0.7562` |

### 4.2 Profil Probabilitas & Ketidakpastian per Kelas Motif

| Kelas Ground Truth | Support | Akurasi Kelas (%) | Mean $P(y_{\text{true}})$ | Mean Top-1 Conf | Mean Margin ($\Delta P$) | Mean Shannon Entropy (bits) | % Sampel Conf $\ge 0.80$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dekoratif** | 27 | 92.59% | `0.7842` | `0.8023` | `0.6936` | `0.8473` | 62.96% |
| **fauna** | 23 | 73.91% | `0.6896` | `0.8017` | `0.6655` | `0.7702` | 60.87% |
| **flora** | 27 | 66.67% | `0.5923` | `0.7030` | `0.5217` | `1.0672` | 37.04% |
| **geometris** | 20 | 80.00% | `0.7768` | `0.8400` | `0.7333` | `0.6999` | 70.00% |

![Distribusi Confidence, Margin, dan Shannon Entropy](../outputs/evaluation/efficientnetv2_s/probability_confidence_margin_entropy.png)

### 4.3 Reliability Diagram & Kalibrasi Probabilitas (ECE)

- **Expected Calibration Error (ECE):** `0.0637` (**6.37%**)
- **Maximum Calibration Error (MCE):** `0.3601` (**36.01%**)
- **Multi-class Brier Score:** `0.2765`
- Penggunaan `label_smoothing = 0.1` pada `CrossEntropyLoss` terbukti menjaga probabilitas puncak tetap terkalibrasi (tidak *overconfident* di 100.0% secara semu) sehingga nilai kepercayaan model selaras dengan akurasi empirisnya.

![Reliability Diagram & Kalibrasi](../outputs/evaluation/efficientnetv2_s/reliability_diagram_calibration.png)

---

## 5. Analisis Kesalahan (*Error Analysis*) & Deteksi Motif Ambigu

Berikut adalah daftar seluruh **21 citra uji** yang mengalami kesalahan klasifikasi beserta rincian probabilitas *Top-1*, kandidat *Top-2*, *Margin* ($\Delta P$), dan *Shannon Entropy* ($H$):

| Nama File Citra Uji | Ground Truth | Prediksi (Top-1) | Top-1 Conf | Kandidat Ke-2 (Top-2) | Top-2 Prob | Margin ($\Delta P$) | Entropy $H$ (bits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fauna_99_jpg.rf.19a5626e47510f4f00d98c22d8bb0056.jpg` | **`fauna`** | `flora` | `97.79%` | `geometris` | `0.90%` | `0.9688` | `0.1879` |
| `fauna_synth_45_jpg.rf.5979a830c514d071a4919e407b6115fe.jpg` | **`fauna`** | `flora` | `75.58%` | `geometris` | `18.64%` | `0.5695` | `1.0364` |
| `flora_169_jpg.rf.981db3d007522c6d54fe7f26adde9ff9.jpg` | **`flora`** | `dekoratif` | `73.25%` | `flora` | `20.75%` | `0.5250` | `1.0982` |
| `flora_91_jpg.rf.35e560b2792b00c4b23709061b3e3251.jpg` | **`flora`** | `dekoratif` | `70.53%` | `geometris` | `10.99%` | `0.5954` | `1.3368` |
| `flora_6_jpg.rf.88fe3d6624cfca41f994f3b859f69cb3.jpg` | **`flora`** | `fauna` | `68.55%` | `flora` | `17.21%` | `0.5135` | `1.3449` |
| `fauna_112_jpg.rf.4a4a77d1bc3bf5b7a1e8b87a7903ec08.jpg` | **`fauna`** | `flora` | `65.85%` | `fauna` | `23.76%` | `0.4209` | `1.2874` |
| `fauna_synth_24_jpg.rf.6df6350d31a4d29e9aed1052e33caaf4.jpg` | **`fauna`** | `geometris` | `65.48%` | `fauna` | `26.41%` | `0.3907` | `1.2688` |
| `geometris_77_jpg.rf.3a7161639ae5505fa29e833366750064.jpg` | **`geometris`** | `dekoratif` | `60.96%` | `fauna` | `23.43%` | `0.3753` | `1.4650` |
| `geometris_96_jpg.rf.d05c1cd01b3883b860ab0b8a69f9a3fe.jpg` | **`geometris`** | `dekoratif` | `59.52%` | `geometris` | `23.51%` | `0.3601` | `1.5338` |
| `flora_166_jpg.rf.c623ee4ccc57d53e4b736322b6d62c00.jpg` | **`flora`** | `fauna` | `58.83%` | `dekoratif` | `21.87%` | `0.3696` | `1.4938` |
| `geometris_62_jpg.rf.c0d5c3b1c6ba502e97b320359225b49f.jpg` | **`geometris`** | `dekoratif` | `58.15%` | `geometris` | `34.34%` | `0.2381` | `1.3212` |
| `geometris_68_jpg.rf.033f8a7ed4d85d0e4423f6225e8b24e5.jpg` | **`geometris`** | `dekoratif` | `55.43%` | `geometris` | `37.89%` | `0.1754` | `1.3090` |
| `flora_117_jpg.rf.7c18f319f73a7abe79f3cfbc6e9a95df.jpg` | **`flora`** | `fauna` | `50.87%` | `dekoratif` | `21.76%` | `0.2911` | `1.7240` |
| `fauna_synth_68_jpg.rf.71db9fa14479270747a7992765a8c62d.jpg` | **`fauna`** | `geometris` | `50.15%` | `fauna` | `41.75%` | `0.0839` | `1.3898` |
| `flora_89_jpg.rf.7456bd0008832dae1b65bfba1ca48285.jpg` | **`flora`** | `fauna` | `49.63%` | `flora` | `45.03%` | `0.0460` | `1.2936` |
| `flora_85_jpg.rf.a97db7ae3d33818fbdbaf02560418420.jpg` | **`flora`** | `fauna` | `48.30%` | `dekoratif` | `34.95%` | `0.1335` | `1.5319` |
| `dekoratif_178_jpg.rf.581b60e679afda92425abe8cba9d02d8.jpg` | **`dekoratif`** | `geometris` | `47.67%` | `fauna` | `17.95%` | `0.2973` | `1.8274` |
| `flora_68_jpg.rf.7d38feab71047db59829b2349354be16.jpg` | **`flora`** | `dekoratif` | `43.31%` | `flora` | `35.99%` | `0.0732` | `1.6911` |
| `flora_156_jpg.rf.3c037f2308db43606cb98fb5ea4573b1.jpg` | **`flora`** | `fauna` | `42.07%` | `flora` | `24.99%` | `0.1708` | `1.8383` |
| `dekoratif_259_jpg.rf.ca88e5531b577bc976086d901a66a2fe.jpg` | **`dekoratif`** | `geometris` | `39.47%` | `flora` | `35.44%` | `0.0403` | `1.7372` |
| `fauna_21_jpg.rf.d68023810e0ecef7c17e843b4a96b57a.jpg` | **`fauna`** | `dekoratif` | `32.55%` | `fauna` | `32.16%` | `0.0039` | `1.8950` |

> **Temuan Error Analysis:** Pada sebagian besar kasus kesalahan klasifikasi, kelas sebenarnya (*Ground Truth*) berada tepat pada posisi **kandidat ke-2 (*Top-2*)** dengan nilai *Shannon Entropy* $H > 0.85	ext{ bits}$ dan *Margin* $\Delta P$ yang sempit. Hal ini terjadi pada kain Endek yang memiliki ornamen peralihan (misalnya motif `dekoratif` yang memuat unsur sulur `flora` atau bingkai `geometris`).

---

## 6. Visualisasi Kolase Probabilitas Softmax (`outputs/visualisasi/tahap_klasifikasi/`)

### 6.1 Kolase *True Positives* dengan Keyakinan Tertinggi (*High-Confidence Predictions*)
![Kolase True Positives](../outputs/visualisasi/tahap_klasifikasi/collage_high_confidence_true_positives.png)

### 6.2 Kolase Prediksi Motif Ambigu / *Low-Confidence* (*Smallest Probability Margin $\Delta P$*)
![Kolase Low Confidence Ambiguous](../outputs/visualisasi/tahap_klasifikasi/collage_low_confidence_ambiguous.png)

### 6.3 Kolase *False Positives / Error Analysis*
![Kolase Error Analysis](../outputs/visualisasi/tahap_klasifikasi/collage_false_positives_error_analysis.png)
