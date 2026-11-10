# Laporan Tahap 3: Training Model Klasifikasi EfficientNetV2-S

**Notebook Eksekusi:** `notebooks/03_training_efficientnetv2_s.ipynb`  
**Konfigurasi Terpusat:** `configs/efficientnetv2_s_config.yaml`  
**Arsitektur Model (`timm`):** `tf_efficientnetv2_s.in21k_ft_in1k`  
**Bobot Terbaik:** `outputs/models/efficientnetv2_s/best_model.pth` (Epoch 18)  
**Bobot Terakhir:** `outputs/models/efficientnetv2_s/last_model.pth` (Epoch 25)  
**Log Historis:** `outputs/models/efficientnetv2_s/training_history.csv`

---

## 1. Ringkasan Eksekutif Hasil Training

Model klasifikasi murni **EfficientNetV2-S** (`tf_efficientnetv2_s.in21k_ft_in1k`) telah selesai dilatih selama **25 epoch** pada resolusi input **$384 \times 384$ piksel** menggunakan akselerasi GPU **NVIDIA GeForce RTX 5050 Laptop GPU** dengan Automatic Mixed Precision (`torch.cuda.amp`):

1. **Performa Puncak Validasi (Epoch 18 — `best_model.pth`):**
   - **Validation Accuracy:** **82.47%**
   - **Validation Macro F1-Score:** **82.88%**
   - **Validation Macro Precision:** **82.83%**
   - **Validation Macro Recall:** **82.97%**
   - **Validation Loss:** `0.7791` (Train Loss: `0.4959`, Train Acc: `96.08%`)
2. **Efisiensi Komputasi:**
   - Total parameter jaringan: **20,182,612** (20.18 Juta parameter).
   - Total waktu pelatihan 25 epoch: **628.2 detik (10.47 menit)** (~`25.13` detik/epoch).

---

## 2. Spesifikasi Konfigurasi Arsitektur & Hyperparameter

| Komponen | Nilai / Konfigurasi | Rasional Rekayasa Deep Learning |
| :--- | :--- | :--- |
| **Backbone (`timm`)** | `tf_efficientnetv2_s.in21k_ft_in1k` | Pretrained pada ImageNet-21k dan di-*fine-tune* pada ImageNet-1k; kaya akan representasi tekstur & pola spasial. |
| **Resolusi Input** | `384 × 384` | Resolusi evaluasi optimal bawaan arsitektur EfficientNetV2-S untuk menangkap detail benang tenun Endek. |
| **Loss Function** | `CrossEntropyLoss(label_smoothing=0.1, weight=class_weights)` | Mengatasi ketimpangan jumlah sampel antar kelas sekaligus mencegah *overconfidence* pada probabilitas Softmax. |
| **Optimizer** | `AdamW` (`weight_decay=0.01`) | Dekomposisi regularisasi $L_2$ yang stabil untuk arsitektur *Fused-MBConv* dan *MBConv*. |
| **Learning Rate** | Head: `0.0003`, Backbone: `0.0001` | *Discriminative learning rate* menjaga bobot fitur dasar tetap stabil sembari mengadaptasi *classifier head* 4 kelas. |
| **LR Scheduler** | `CosineAnnealingLR` + `Linear Warmup` (3 epoch) | Mencegah lonjakan gradien di awal pelatihan dan menurunkan LR secara mulus hingga `1e-06`. |
| **Mixed Precision** | `torch.cuda.amp` (`enabled=True`) | Menghemat penggunaan VRAM dan mempercepat operasi tensor FP16 pada Tensor Cores GPU. |

---

## 3. Performa Validasi per Kelas pada Checkpoint Terbaik (`Epoch 18`)

| Kelas Motif | Support (`valid`) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| **dekoratif** | 27 | 81.48% | 81.48% | **81.48%** |
| **fauna** | 23 | 86.36% | 82.61% | **84.44%** |
| **flora** | 27 | 77.78% | 77.78% | **77.78%** |
| **geometris** | 20 | 85.71% | 90.00% | **87.80%** |
| **MACRO AVERAGE** | **97** | **82.83%** | **82.97%** | **82.88%** |

---

## 4. Visualisasi Kurva Training (Loss, Accuracy, Macro F1 & Learning Rate)

![Kurva Training EfficientNetV2-S](../outputs/evaluation/efficientnetv2_s/training_curves.png)

---

## 5. Tabel Riwayat Metrik per Epoch (`training_history.csv`)

| Epoch | Head LR | Backbone LR | Train Loss | Val Loss | Train Acc (%) | Val Acc (%) | Val Macro F1 (%) | Waktu (s) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0.000100` | `0.000033` | 6.6458 | 4.2832 | 31.72% | 44.33% | **44.47%** | 33.8s | ★ |
| 2 | `0.000200` | `0.000067` | 4.3549 | 3.1745 | 55.35% | 55.67% | **55.58%** | 24.4s | ★ |
| 3 | `0.000300` | `0.000100` | 3.3382 | 2.6995 | 60.84% | 63.92% | **64.16%** | 23.5s | ★ |
| 4 | `0.000300` | `0.000100` | 2.3537 | 2.3667 | 67.36% | 62.89% | **63.13%** | 23.3s | - |
| 5 | `0.000298` | `0.000099` | 1.6889 | 1.7577 | 71.41% | 69.07% | **69.06%** | 24.6s | ★ |
| 6 | `0.000294` | `0.000098` | 1.2251 | 1.3986 | 72.85% | 69.07% | **68.77%** | 24.0s | - |
| 7 | `0.000286` | `0.000096` | 0.9810 | 0.9154 | 74.67% | 72.16% | **72.21%** | 24.0s | ★ |
| 8 | `0.000276` | `0.000092` | 0.8180 | 1.0086 | 80.68% | 71.13% | **71.25%** | 24.4s | - |
| 9 | `0.000263` | `0.000088` | 0.7680 | 0.9528 | 82.51% | 73.20% | **72.88%** | 27.8s | ★ |
| 10 | `0.000248` | `0.000083` | 0.6699 | 0.9710 | 86.55% | 67.01% | **66.98%** | 27.7s | - |
| 11 | `0.000231` | `0.000077` | 0.6359 | 0.9165 | 89.03% | 78.35% | **78.76%** | 24.6s | ★ |
| 12 | `0.000213` | `0.000071` | 0.6455 | 0.9058 | 88.64% | 78.35% | **78.17%** | 24.3s | - |
| 13 | `0.000193` | `0.000064` | 0.6093 | 0.9258 | 88.77% | 75.26% | **75.19%** | 23.7s | - |
| 14 | `0.000172` | `0.000057` | 0.5837 | 0.8944 | 91.91% | 77.32% | **77.12%** | 24.6s | - |
| 15 | `0.000150` | `0.000050` | 0.5521 | 0.8633 | 92.82% | 77.32% | **77.01%** | 24.4s | - |
| 16 | `0.000129` | `0.000043` | 0.5394 | 0.7837 | 94.65% | 79.38% | **79.33%** | 24.2s | ★ |
| 17 | `0.000108` | `0.000036` | 0.5265 | 0.7838 | 94.13% | 81.44% | **81.41%** | 24.1s | ★ |
| 18 | `0.000088` | `0.000029` | 0.4959 | 0.7791 | 96.08% | 82.47% | **82.88%** | 23.9s | **★ BEST** |
| 19 | `0.000070` | `0.000023` | 0.5093 | 0.7742 | 95.43% | 81.44% | **81.45%** | 23.7s | - |
| 20 | `0.000053` | `0.000018` | 0.4875 | 0.7841 | 95.56% | 81.44% | **81.14%** | 23.9s | - |
| 21 | `0.000038` | `0.000013` | 0.4889 | 0.7701 | 95.95% | 80.41% | **80.29%** | 24.6s | - |
| 22 | `0.000025` | `0.000008` | 0.4735 | 0.7908 | 97.26% | 80.41% | **80.29%** | 23.8s | - |
| 23 | `0.000015` | `0.000005` | 0.4793 | 0.7717 | 96.61% | 81.44% | **81.45%** | 24.3s | - |
| 24 | `0.000007` | `0.000002` | 0.4661 | 0.7786 | 96.87% | 79.38% | **79.14%** | 26.7s | - |
| 25 | `0.000003` | `0.000001` | 0.4634 | 0.7831 | 98.04% | 82.47% | **82.47%** | 25.6s | - |
