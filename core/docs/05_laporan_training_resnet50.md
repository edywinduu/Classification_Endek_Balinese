# Laporan Tahap 5: Training Model Klasifikasi Pembanding ResNet50

**Notebook Eksekusi:** `notebooks/05_training_resnet50.ipynb`  
**Konfigurasi Terpusat:** `configs/resnet50_config.yaml`  
**Arsitektur Model (`timm`):** `resnet50.a1_in1k`  
**Bobot Terbaik:** `outputs/models/resnet50/best_model.pth` (Epoch 15)  
**Bobot Terakhir:** `outputs/models/resnet50/last_model.pth` (Epoch 25)  
**Log Historis:** `outputs/models/resnet50/training_history.csv`

---

## 1. Ringkasan Eksekutif Hasil Training ResNet50

Model pembanding **ResNet50** (`resnet50.a1_in1k`) telah selesai dilatih selama **25 epoch** pada resolusi input **$384 	imes 384$ piksel** menggunakan akselerasi GPU **NVIDIA GeForce RTX 5050 Laptop GPU** dengan Automatic Mixed Precision (`torch.cuda.amp`):

1. **Performa Puncak Validasi (Epoch 15 — `best_model.pth`):**
   - **Validation Accuracy:** **76.29%**
   - **Validation Macro F1-Score:** **75.98%**
   - **Validation Macro Precision:** **76.27%**
   - **Validation Macro Recall:** **76.12%**
   - **Validation Loss:** `0.7564` (Train Loss: `0.6991`, Train Acc: `81.46%`)
2. **Efisiensi Komputasi & Kapasitas Model:**
   - Total parameter jaringan: **23,516,228** (23.52 Juta parameter).
   - Ukuran file checkpoint (`best_model.pth`): **269.56 MB**.
   - Total waktu pelatihan 25 epoch: **620.5 detik (10.34 menit)** (~`24.82` detik/epoch).

---

## 2. Spesifikasi Konfigurasi Arsitektur & Hyperparameter

| Komponen | Nilai / Konfigurasi | Rasional Rekayasa Deep Learning |
| :--- | :--- | :--- |
| **Backbone (`timm`)** | `resnet50.a1_in1k` | Pretrained pada ImageNet-1k (*ResNet Strikes Back A1 recipe*); arsitektur residual 50 lapis (*Bottleneck Residual Blocks*). |
| **Resolusi Input** | `384 × 384` | Disamakan secara ketat dengan EfficientNetV2-S untuk perbandingan yang adil (*fair baseline*). |
| **Loss Function** | `CrossEntropyLoss(label_smoothing=0.1, weight=class_weights)` | Mengatasi ketimpangan jumlah sampel antar kelas sekaligus mencegah *overconfidence* pada probabilitas Softmax. |
| **Optimizer** | `AdamW` (`weight_decay=0.01`) | Identik dengan EfficientNetV2-S. |
| **Learning Rate** | Head: `0.0003`, Backbone: `0.0001` | *Discriminative learning rate* yang setara dengan eksperimen EfficientNetV2-S. |
| **LR Scheduler** | `CosineAnnealingLR` + `Linear Warmup` (3 epoch) | Mencegah lonjakan gradien di awal pelatihan dan menurunkan LR secara mulus hingga `1e-06`. |
| **Mixed Precision** | `torch.cuda.amp` (`enabled=True`) | Menghemat penggunaan VRAM dan mempercepat operasi tensor FP16 pada GPU. |

---

## 3. Performa Validasi per Kelas pada Checkpoint Terbaik (`Epoch 15`)

| Kelas Motif | Support (`valid`) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| **dekoratif** | 27 | 84.00% | 77.78% | **80.77%** |
| **fauna** | 23 | 75.00% | 65.22% | **69.77%** |
| **flora** | 27 | 73.33% | 81.48% | **77.19%** |
| **geometris** | 20 | 72.73% | 80.00% | **76.19%** |
| **MACRO AVERAGE** | **97** | **76.27%** | **76.12%** | **75.98%** |

---

## 4. Visualisasi Kurva Training (Loss, Accuracy, Macro F1 & Learning Rate)

![Kurva Training ResNet50](../outputs/evaluation/resnet50/training_curves.png)

---

## 5. Tabel Riwayat Metrik per Epoch (`training_history.csv`)

| Epoch | Head LR | Backbone LR | Train Loss | Val Loss | Train Acc (%) | Val Acc (%) | Val Macro F1 (%) | Waktu (s) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0.000100` | `0.000033` | 1.3739 | 1.3630 | 32.38% | 40.21% | **37.46%** | 46.0s | ★ |
| 2 | `0.000200` | `0.000067` | 1.3337 | 1.3157 | 48.43% | 55.67% | **54.01%** | 24.3s | ★ |
| 3 | `0.000300` | `0.000100` | 1.2492 | 1.2073 | 56.01% | 58.76% | **58.00%** | 24.2s | ★ |
| 4 | `0.000300` | `0.000100` | 1.1315 | 1.0690 | 59.79% | 58.76% | **58.53%** | 23.1s | ★ |
| 5 | `0.000298` | `0.000099` | 1.0225 | 0.9720 | 64.88% | 63.92% | **63.80%** | 23.5s | ★ |
| 6 | `0.000294` | `0.000098` | 0.9239 | 0.9056 | 68.54% | 61.86% | **61.62%** | 23.5s | - |
| 7 | `0.000286` | `0.000096` | 0.8922 | 0.8408 | 69.06% | 68.04% | **67.65%** | 23.4s | ★ |
| 8 | `0.000276` | `0.000092` | 0.8330 | 0.8333 | 73.11% | 71.13% | **70.88%** | 23.4s | ★ |
| 9 | `0.000263` | `0.000088` | 0.7948 | 0.8285 | 75.46% | 71.13% | **70.82%** | 23.8s | - |
| 10 | `0.000248` | `0.000083` | 0.7807 | 0.8084 | 77.15% | 71.13% | **70.69%** | 23.9s | - |
| 11 | `0.000231` | `0.000077` | 0.7581 | 0.8078 | 77.55% | 73.20% | **72.54%** | 24.2s | ★ |
| 12 | `0.000213` | `0.000071` | 0.7204 | 0.8016 | 80.94% | 72.16% | **71.94%** | 23.3s | - |
| 13 | `0.000193` | `0.000064` | 0.7207 | 0.7893 | 80.29% | 74.23% | **74.12%** | 23.2s | ★ |
| 14 | `0.000172` | `0.000057` | 0.7171 | 0.7833 | 79.63% | 76.29% | **75.81%** | 23.1s | ★ |
| 15 | `0.000150` | `0.000050` | 0.6991 | 0.7564 | 81.46% | 76.29% | **75.98%** | 23.3s | **★ BEST** |
| 16 | `0.000129` | `0.000043` | 0.6952 | 0.7812 | 81.20% | 75.26% | **74.54%** | 23.3s | - |
| 17 | `0.000108` | `0.000036` | 0.6715 | 0.7752 | 81.85% | 73.20% | **72.39%** | 23.6s | - |
| 18 | `0.000088` | `0.000029` | 0.6711 | 0.7717 | 82.64% | 74.23% | **73.91%** | 23.7s | - |
| 19 | `0.000070` | `0.000023` | 0.6608 | 0.7788 | 85.38% | 75.26% | **74.90%** | 24.0s | - |
| 20 | `0.000053` | `0.000018` | 0.6638 | 0.7624 | 83.68% | 73.20% | **72.49%** | 23.2s | - |
| 21 | `0.000038` | `0.000013` | 0.6635 | 0.7697 | 84.07% | 74.23% | **73.66%** | 23.4s | - |
| 22 | `0.000025` | `0.000008` | 0.6857 | 0.7682 | 81.59% | 74.23% | **73.54%** | 23.2s | - |
| 23 | `0.000015` | `0.000005` | 0.6796 | 0.8042 | 83.03% | 73.20% | **72.79%** | 23.9s | - |
| 24 | `0.000007` | `0.000002` | 0.6441 | 0.7722 | 85.38% | 75.26% | **74.57%** | 24.1s | - |
| 25 | `0.000003` | `0.000001` | 0.6667 | 0.7828 | 82.90% | 75.26% | **74.66%** | 23.9s | - |
