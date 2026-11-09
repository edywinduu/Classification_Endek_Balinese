# Laporan Tahap 6: Evaluasi Menyeluruh & Uji Probabilitas Klasifikasi (`ResNet50`)

**Notebook Eksekusi:** `notebooks/06_evaluasi_resnet50.ipynb`  
**Konfigurasi Terpusat:** `configs/resnet50_config.yaml`  
**Model & Checkpoint:** `resnet50.a1_in1k` (`outputs/models/resnet50/best_model.pth`, Epoch 15)  
**Dataset Evaluasi:** `outputs/dataset_classification/test/` (**102 Citra Uji Murni**, 0% Data Leakage)  
**Detail Probabilitas CSV:** `outputs/evaluation/resnet50/test_probabilities_detail.csv`

---

## 1. Ringkasan Eksekutif Evaluasi Akhir

1. **Performa Klasifikasi Multi-Kelas pada Split `test` (102 Citra Uji Independen):**
   - **Overall Accuracy:** **79.38%** (77 prediksi benar dari 97 citra uji; 20 kesalahan).
   - **Macro Precision:** **79.48%** | **Weighted Precision:** **80.04%**
   - **Macro Recall:** **79.55%** | **Weighted Recall:** **79.38%**
   - **Macro F1-Score:** **78.91%** | **Weighted F1-Score:** **79.14%**
   - **Macro ROC-AUC (One-vs-Rest):** **95.62%** | **Macro PR-AUC (AP):** **88.23%**
2. **Performa pada Split `valid` (105 Citra — Disimpan Terpisah dari `test`):**
   - **Validation Accuracy (Best Epoch 15):** **76.29%** | **Validation Macro F1:** **75.98%**
3. **Kalibrasi Probabilitas & Efisiensi Inferensi:**
   - **Expected Calibration Error (ECE, 10 bins):** **0.0892 (8.92%)** | **Multi-class Brier Score:** `0.2848`
   - **Inference Latency:** `7.34 ms/citra` (`batch_size=1`) | `5.43 ms/citra` (`batch_size=16`)
   - **Ukuran Checkpoint & VRAM:** `269.56 MB` di disk | `897.08 MB` Peak GPU VRAM

---

## 2. Metrik Klasifikasi Standar & Classification Report per Kelas (`test` Split)

| Kelas Motif | Support | TP | FP | FN | TN | Precision (%) | Recall (%) | Specificity (%) | F1-Score (%) | ROC-AUC (%) | PR-AUC / AP (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dekoratif** | 27 | 24 | 6 | 3 | 64 | 80.00% | 88.89% | 91.43% | **84.21%** | 95.45% | 88.75% |
| **fauna** | 23 | 15 | 4 | 8 | 70 | 78.95% | 65.22% | 94.59% | **71.43%** | 94.59% | 80.08% |
| **flora** | 27 | 20 | 3 | 7 | 67 | 86.96% | 74.07% | 95.71% | **80.00%** | 94.60% | 89.67% |
| **geometris** | 20 | 18 | 7 | 2 | 70 | 72.00% | 90.00% | 90.91% | **80.00%** | 97.86% | 94.43% |
| **MACRO AVERAGE** | 97 | 77 | 20 | 20 | 271 | 79.48% | 79.55% | 93.16% | **78.91%** | 95.62% | 88.23% |
| **WEIGHTED AVERAGE** | 97 | 77 | 20 | 20 | 271 | 80.04% | 79.38% | 93.26% | **79.14%** | 95.51% | 88.12% |

---

## 3. Analisis Confusion Matrix & Kurva Diskriminasi (`test` Split)

| Ground Truth \ Prediksi | `dekoratif` | `fauna` | `flora` | `geometris` | Total Baris (Support) | Recall Kelas (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dekoratif`** | 24 (88.9%) | 1 (3.7%) | 1 (3.7%) | 1 (3.7%) | **27** | **88.89%** |
| **`fauna`** | 0 (0.0%) | 15 (65.2%) | 2 (8.7%) | 6 (26.1%) | **23** | **65.22%** |
| **`flora`** | 4 (14.8%) | 3 (11.1%) | 20 (74.1%) | 0 (0.0%) | **27** | **74.07%** |
| **`geometris`** | 2 (10.0%) | 0 (0.0%) | 0 (0.0%) | 18 (90.0%) | **20** | **90.00%** |

![Confusion Matrix Test ResNet50](../outputs/evaluation/resnet50/confusion_matrix_test.png)

![Kurva ROC dan PR Test ResNet50](../outputs/evaluation/resnet50/roc_and_pr_curves_test.png)

---

## 4. Uji Probabilitas Klasifikasi & Error Analysis (`test` Split)

![Distribusi Confidence, Margin, dan Shannon Entropy ResNet50](../outputs/evaluation/resnet50/probability_confidence_margin_entropy.png)

![Reliability Diagram Kalibrasi ResNet50](../outputs/evaluation/resnet50/reliability_diagram_calibration.png)

| Nama File Citra Uji | Ground Truth | Prediksi (Top-1) | Top-1 Conf | Kandidat Ke-2 (Top-2) | Top-2 Prob | Margin ($\Delta P$) | Entropy $H$ (bits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dekoratif_93_jpg.rf.888a0456910b6bb7b6b1a5a40ae863a0.jpg` | **`dekoratif`** | `fauna` | `93.84%` | `dekoratif` | `5.65%` | `0.8819` | `0.3646` |
| `flora_91_jpg.rf.35e560b2792b00c4b23709061b3e3251.jpg` | **`flora`** | `dekoratif` | `93.46%` | `flora` | `3.94%` | `0.8952` | `0.4379` |
| `flora_110_jpg.rf.73d060a96b16871662f18f55966f5a6a.jpg` | **`flora`** | `fauna` | `83.41%` | `flora` | `12.07%` | `0.7134` | `0.8327` |
| `geometris_68_jpg.rf.033f8a7ed4d85d0e4423f6225e8b24e5.jpg` | **`geometris`** | `dekoratif` | `80.68%` | `geometris` | `13.45%` | `0.6723` | `0.9379` |
| `flora_80_jpg.rf.710d88f4920233d21a005cdccdbb883c.jpg` | **`flora`** | `fauna` | `78.31%` | `flora` | `13.71%` | `0.6459` | `1.0290` |
| `fauna_99_jpg.rf.19a5626e47510f4f00d98c22d8bb0056.jpg` | **`fauna`** | `flora` | `72.04%` | `geometris` | `12.00%` | `0.6004` | `1.2893` |
| `geometris_62_jpg.rf.c0d5c3b1c6ba502e97b320359225b49f.jpg` | **`geometris`** | `dekoratif` | `62.92%` | `geometris` | `26.87%` | `0.3605` | `1.3489` |
| `fauna_synth_4_jpg.rf.fcd3a2277cd9db853038fcebc47ea2d6.jpg` | **`fauna`** | `geometris` | `56.89%` | `fauna` | `33.79%` | `0.2310` | `1.3624` |
| `fauna_synth_68_jpg.rf.71db9fa14479270747a7992765a8c62d.jpg` | **`fauna`** | `geometris` | `54.69%` | `fauna` | `36.27%` | `0.1842` | `1.3896` |
| `dekoratif_74_jpg.rf.5976e149aa59d9c793ee1261c4b97b7c.jpg` | **`dekoratif`** | `geometris` | `54.68%` | `dekoratif` | `39.05%` | `0.1562` | `1.3104` |
| `fauna_90_jpg.rf.6bd185b029928d477f4cd57503f1c224.jpg` | **`fauna`** | `flora` | `53.96%` | `fauna` | `30.38%` | `0.2358` | `1.5712` |
| `fauna_synth_24_jpg.rf.6df6350d31a4d29e9aed1052e33caaf4.jpg` | **`fauna`** | `geometris` | `53.53%` | `fauna` | `33.23%` | `0.2029` | `1.4718` |
| `fauna_synth_37_jpg.rf.262639651c94b2113a3b715985df27b3.jpg` | **`fauna`** | `geometris` | `51.58%` | `fauna` | `40.18%` | `0.1141` | `1.3759` |
| `fauna_synth_56_jpg.rf.8172663a881142ab7c89490689aa6bb7.jpg` | **`fauna`** | `geometris` | `50.56%` | `fauna` | `38.57%` | `0.1199` | `1.4324` |
| `flora_78_jpg.rf.4d9eabc7246d5e28b44da182e87ad04d.jpg` | **`flora`** | `dekoratif` | `45.94%` | `flora` | `32.89%` | `0.1305` | `1.7031` |
| `fauna_synth_50_jpg.rf.b9b9d751c01d0ee1caa7721ea854fd4e.jpg` | **`fauna`** | `geometris` | `43.63%` | `fauna` | `41.12%` | `0.0251` | `1.5516` |
| `flora_166_jpg.rf.c623ee4ccc57d53e4b736322b6d62c00.jpg` | **`flora`** | `fauna` | `41.02%` | `flora` | `25.72%` | `0.1531` | `1.8851` |
| `flora_85_jpg.rf.a97db7ae3d33818fbdbaf02560418420.jpg` | **`flora`** | `dekoratif` | `40.37%` | `fauna` | `34.39%` | `0.0598` | `1.7582` |
| `flora_89_jpg.rf.7456bd0008832dae1b65bfba1ca48285.jpg` | **`flora`** | `dekoratif` | `38.37%` | `flora` | `35.75%` | `0.0262` | `1.7761` |
| `dekoratif_92_jpg.rf.82d1a51d72f3e75cb3bb6447c141345d.jpg` | **`dekoratif`** | `flora` | `33.78%` | `fauna` | `33.22%` | `0.0055` | `1.8685` |
