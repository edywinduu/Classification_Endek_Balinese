# Laporan Tahap 6: Evaluasi Menyeluruh & Uji Probabilitas Klasifikasi (`ResNet50`)

**Notebook Eksekusi:** `notebooks/06_evaluasi_resnet50.ipynb`  
**Konfigurasi Terpusat:** `configs/resnet50_config.yaml`  
**Model & Checkpoint:** `resnet50.a1_in1k` (`outputs/models/resnet50/best_model.pth`, Epoch 22)  
**Dataset Evaluasi:** `outputs/dataset_classification/test/` (**102 Citra Uji Murni**, 0% Data Leakage)  
**Detail Probabilitas CSV:** `outputs/evaluation/resnet50/test_probabilities_detail.csv`

---

## 1. Ringkasan Eksekutif Evaluasi Akhir

1. **Performa Klasifikasi Multi-Kelas pada Split `test` (102 Citra Uji Independen):**
   - **Overall Accuracy:** **82.35%** (84 prediksi benar dari 102 citra uji; 18 kesalahan).
   - **Macro Precision:** **79.74%** | **Weighted Precision:** **82.98%**
   - **Macro Recall:** **80.97%** | **Weighted Recall:** **82.35%**
   - **Macro F1-Score:** **80.19%** | **Weighted F1-Score:** **82.55%**
   - **Macro ROC-AUC (One-vs-Rest):** **95.39%** | **Macro PR-AUC (AP):** **89.75%**
2. **Performa pada Split `valid` (105 Citra — Disimpan Terpisah dari `test`):**
   - **Validation Accuracy (Best Epoch 22):** **83.81%** | **Validation Macro F1:** **83.15%**
3. **Kalibrasi Probabilitas & Efisiensi Inferensi:**
   - **Expected Calibration Error (ECE, 10 bins):** **0.0639 (6.39%)** | **Multi-class Brier Score:** `0.2544`
   - **Inference Latency:** `10.08 ms/citra` (`batch_size=1`) | `6.52 ms/citra` (`batch_size=16`)
   - **Ukuran Checkpoint & VRAM:** `269.56 MB` di disk | `897.08 MB` Peak GPU VRAM

---

## 2. Metrik Klasifikasi Standar & Classification Report per Kelas (`test` Split)

| Kelas Motif | Support | TP | FP | FN | TN | Precision (%) | Recall (%) | Specificity (%) | F1-Score (%) | ROC-AUC (%) | PR-AUC / AP (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dekoratif** | 38 | 32 | 7 | 6 | 57 | 82.05% | 84.21% | 89.06% | **83.12%** | 94.94% | 89.43% |
| **fauna** | 11 | 8 | 5 | 3 | 86 | 61.54% | 72.73% | 94.51% | **66.67%** | 95.10% | 82.64% |
| **flora** | 32 | 26 | 3 | 6 | 67 | 89.66% | 81.25% | 95.71% | **85.25%** | 93.71% | 92.04% |
| **geometris** | 21 | 18 | 3 | 3 | 78 | 85.71% | 85.71% | 96.30% | **85.71%** | 97.82% | 94.87% |
| **MACRO AVERAGE** | 102 | 84 | 18 | 18 | 288 | 79.74% | 80.97% | 93.89% | **80.19%** | 95.39% | 89.75% |
| **WEIGHTED AVERAGE** | 102 | 84 | 18 | 18 | 288 | 82.98% | 82.35% | 93.22% | **82.55%** | 95.16% | 90.64% |

---

## 3. Analisis Confusion Matrix & Kurva Diskriminasi (`test` Split)

| Ground Truth \ Prediksi | `dekoratif` | `fauna` | `flora` | `geometris` | Total Baris (Support) | Recall Kelas (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dekoratif`** | 32 (84.2%) | 2 (5.3%) | 1 (2.6%) | 3 (7.9%) | **38** | **84.21%** |
| **`fauna`** | 1 (9.1%) | 8 (72.7%) | 2 (18.2%) | 0 (0.0%) | **11** | **72.73%** |
| **`flora`** | 3 (9.4%) | 3 (9.4%) | 26 (81.2%) | 0 (0.0%) | **32** | **81.25%** |
| **`geometris`** | 3 (14.3%) | 0 (0.0%) | 0 (0.0%) | 18 (85.7%) | **21** | **85.71%** |

![Confusion Matrix Test ResNet50](../outputs/evaluation/resnet50/confusion_matrix_test.png)

![Kurva ROC dan PR Test ResNet50](../outputs/evaluation/resnet50/roc_and_pr_curves_test.png)

---

## 4. Uji Probabilitas Klasifikasi & Error Analysis (`test` Split)

![Distribusi Confidence, Margin, dan Shannon Entropy ResNet50](../outputs/evaluation/resnet50/probability_confidence_margin_entropy.png)

![Reliability Diagram Kalibrasi ResNet50](../outputs/evaluation/resnet50/reliability_diagram_calibration.png)

| Nama File Citra Uji | Ground Truth | Prediksi (Top-1) | Top-1 Conf | Kandidat Ke-2 (Top-2) | Top-2 Prob | Margin ($\Delta P$) | Entropy $H$ (bits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flora_91_jpg.rf.35e560b2792b00c4b23709061b3e3251.jpg` | **`flora`** | `dekoratif` | `89.68%` | `geometris` | `4.54%` | `0.8513` | `0.6390` |
| `flora_85_jpg.rf.a97db7ae3d33818fbdbaf02560418420.jpg` | **`flora`** | `fauna` | `88.99%` | `dekoratif` | `7.43%` | `0.8156` | `0.6321` |
| `geometris_68_jpg.rf.033f8a7ed4d85d0e4423f6225e8b24e5.jpg` | **`geometris`** | `dekoratif` | `78.73%` | `fauna` | `7.86%` | `0.7088` | `1.0820` |
| `dekoratif_74_jpg.rf.5976e149aa59d9c793ee1261c4b97b7c.jpg` | **`dekoratif`** | `geometris` | `77.00%` | `fauna` | `10.84%` | `0.6616` | `1.0983` |
| `fauna_99_jpg.rf.19a5626e47510f4f00d98c22d8bb0056.jpg` | **`fauna`** | `flora` | `74.22%` | `geometris` | `13.65%` | `0.6058` | `1.1681` |
| `geometris_62_jpg.rf.c0d5c3b1c6ba502e97b320359225b49f.jpg` | **`geometris`** | `dekoratif` | `67.79%` | `geometris` | `25.53%` | `0.4227` | `1.1903` |
| `flora_166_jpg.rf.c623ee4ccc57d53e4b736322b6d62c00.jpg` | **`flora`** | `dekoratif` | `65.16%` | `fauna` | `25.69%` | `0.3947` | `1.3116` |
| `dekoratif_58_jpg.rf.140c996206738b462df65dfd3b08e61d.jpg` | **`dekoratif`** | `geometris` | `64.87%` | `dekoratif` | `21.00%` | `0.4388` | `1.4146` |
| `dekoratif_21_jpg.rf.7747ac99532a0d73636c88bd1b71c7b2.jpg` | **`dekoratif`** | `geometris` | `58.21%` | `dekoratif` | `30.78%` | `0.2743` | `1.4382` |
| `dekoratif_91_jpg.rf.6e2923235a0c3cee0b97cfd80312a6df.jpg` | **`dekoratif`** | `fauna` | `56.20%` | `geometris` | `23.10%` | `0.3310` | `1.5826` |
| `dekoratif_171_jpg.rf.82c99bce0e6210998269ac8d4e3ee92c.jpg` | **`dekoratif`** | `flora` | `51.74%` | `dekoratif` | `45.08%` | `0.0666` | `1.2000` |
| `flora_89_jpg.rf.7456bd0008832dae1b65bfba1ca48285.jpg` | **`flora`** | `dekoratif` | `50.13%` | `fauna` | `22.39%` | `0.2774` | `1.7085` |
| `geometris_16_jpg.rf.304590857b6d3d1a02a199c2c0a39e55.jpg` | **`geometris`** | `dekoratif` | `49.83%` | `geometris` | `32.69%` | `0.1714` | `1.6361` |
| `flora_138_jpg.rf.5a63f410155e16647f691a8a7b873a3a.jpg` | **`flora`** | `fauna` | `49.35%` | `flora` | `46.40%` | `0.0295` | `1.2394` |
| `fauna_90_jpg.rf.6bd185b029928d477f4cd57503f1c224.jpg` | **`fauna`** | `flora` | `49.20%` | `fauna` | `45.24%` | `0.0396` | `1.2819` |
| `dekoratif_93_jpg.rf.888a0456910b6bb7b6b1a5a40ae863a0.jpg` | **`dekoratif`** | `fauna` | `48.32%` | `dekoratif` | `42.49%` | `0.0583` | `1.4321` |
| `flora_110_jpg.rf.73d060a96b16871662f18f55966f5a6a.jpg` | **`flora`** | `fauna` | `44.81%` | `flora` | `38.09%` | `0.0672` | `1.5875` |
| `fauna_21_jpg.rf.d68023810e0ecef7c17e843b4a96b57a.jpg` | **`fauna`** | `dekoratif` | `37.34%` | `flora` | `36.97%` | `0.0038` | `1.6551` |
