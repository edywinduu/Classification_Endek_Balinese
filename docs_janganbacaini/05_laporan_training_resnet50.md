# Laporan Tahap 5: Training Model Klasifikasi Pembanding ResNet50

**Notebook Eksekusi:** `notebooks/05_training_resnet50.ipynb`  
**Konfigurasi Terpusat:** `configs/resnet50_config.yaml`  
**Arsitektur Model (`timm`):** `resnet50.a1_in1k`  
**Bobot Terbaik:** `outputs/models/resnet50/best_model.pth` (Epoch 22)  
**Bobot Terakhir:** `outputs/models/resnet50/last_model.pth` (Epoch 25)  
**Log Historis:** `outputs/models/resnet50/training_history.csv`

---

## 1. Ringkasan Eksekutif Hasil Training ResNet50

Model pembanding **ResNet50** (`resnet50.a1_in1k`) telah selesai dilatih selama **25 epoch** pada resolusi input **$384 	imes 384$ piksel** menggunakan akselerasi GPU **NVIDIA GeForce RTX 5050 Laptop GPU** dengan Automatic Mixed Precision (`torch.cuda.amp`):

1. **Performa Puncak Validasi (Epoch 22 — `best_model.pth`):**
   - **Validation Accuracy:** **83.81%**
   - **Validation Macro F1-Score:** **83.15%**
   - **Validation Macro Precision:** **81.02%**
   - **Validation Macro Recall:** **86.34%**
   - **Validation Loss:** `0.7824` (Train Loss: `0.4852`, Train Acc: `96.56%`)
2. **Efisiensi Komputasi & Kapasitas Model:**
   - Total parameter jaringan: **23,516,228** (23.52 Juta parameter).
   - Ukuran file checkpoint (`best_model.pth`): **269.56 MB**.
   - Total waktu pelatihan 25 epoch: **868.4 detik (14.47 menit)** (~`34.74` detik/epoch).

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

## 3. Performa Validasi per Kelas pada Checkpoint Terbaik (`Epoch 22`)

| Kelas Motif | Support (`valid`) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| **dekoratif** | 52 | 93.18% | 78.85% | **85.42%** |
| **fauna** | 17 | 84.21% | 94.12% | **88.89%** |
| **flora** | 21 | 78.26% | 85.71% | **81.82%** |
| **geometris** | 15 | 68.42% | 86.67% | **76.47%** |
| **MACRO AVERAGE** | **105** | **81.02%** | **86.34%** | **83.15%** |

---

## 4. Visualisasi Kurva Training (Loss, Accuracy, Macro F1 & Learning Rate)

![Kurva Training ResNet50](../outputs/evaluation/resnet50/training_curves.png)

---

## 5. Tabel Riwayat Metrik per Epoch (`training_history.csv`)

| Epoch | Head LR | Backbone LR | Train Loss | Val Loss | Train Acc (%) | Val Acc (%) | Val Macro F1 (%) | Waktu (s) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0.000100` | `0.000033` | 1.3749 | 1.3906 | 32.60% | 39.05% | **39.42%** | 52.0s | ★ |
| 2 | `0.000200` | `0.000067` | 1.2979 | 1.3185 | 47.40% | 51.43% | **52.62%** | 35.6s | ★ |
| 3 | `0.000300` | `0.000100` | 1.1466 | 1.1767 | 61.77% | 54.29% | **56.19%** | 36.1s | ★ |
| 4 | `0.000300` | `0.000100` | 0.9567 | 1.0179 | 68.85% | 68.57% | **69.13%** | 34.5s | ★ |
| 5 | `0.000298` | `0.000099` | 0.8398 | 0.9322 | 76.46% | 74.29% | **75.36%** | 34.0s | ★ |
| 6 | `0.000294` | `0.000098` | 0.7518 | 0.8364 | 81.15% | 76.19% | **75.15%** | 34.6s | - |
| 7 | `0.000286` | `0.000096` | 0.6759 | 0.8184 | 85.00% | 78.10% | **77.60%** | 34.1s | ★ |
| 8 | `0.000276` | `0.000092` | 0.6415 | 0.7770 | 87.50% | 83.81% | **83.14%** | 33.0s | ★ |
| 9 | `0.000263` | `0.000088` | 0.6083 | 0.7843 | 89.58% | 79.05% | **78.30%** | 32.8s | - |
| 10 | `0.000248` | `0.000083` | 0.5670 | 0.7850 | 91.46% | 80.95% | **79.97%** | 33.2s | - |
| 11 | `0.000231` | `0.000077` | 0.5429 | 0.7864 | 93.65% | 80.95% | **80.32%** | 32.4s | - |
| 12 | `0.000213` | `0.000071` | 0.5242 | 0.7660 | 94.06% | 79.05% | **78.30%** | 31.6s | - |
| 13 | `0.000193` | `0.000064` | 0.5174 | 0.7921 | 94.90% | 79.05% | **77.91%** | 32.6s | - |
| 14 | `0.000172` | `0.000057` | 0.5135 | 0.7976 | 95.31% | 82.86% | **81.54%** | 33.0s | - |
| 15 | `0.000150` | `0.000050` | 0.5071 | 0.8017 | 95.31% | 80.00% | **78.01%** | 32.7s | - |
| 16 | `0.000129` | `0.000043` | 0.5026 | 0.8124 | 95.62% | 80.95% | **80.42%** | 32.5s | - |
| 17 | `0.000108` | `0.000036` | 0.5085 | 0.8145 | 94.69% | 81.90% | **80.48%** | 32.9s | - |
| 18 | `0.000088` | `0.000029` | 0.4986 | 0.8128 | 96.56% | 82.86% | **82.64%** | 33.3s | - |
| 19 | `0.000070` | `0.000023` | 0.4827 | 0.8014 | 96.46% | 80.95% | **79.53%** | 33.3s | - |
| 20 | `0.000053` | `0.000018` | 0.4738 | 0.7879 | 97.19% | 82.86% | **81.90%** | 34.1s | - |
| 21 | `0.000038` | `0.000013` | 0.4826 | 0.8220 | 96.35% | 80.00% | **78.96%** | 34.7s | - |
| 22 | `0.000025` | `0.000008` | 0.4852 | 0.7824 | 96.56% | 83.81% | **83.15%** | 34.7s | **★ BEST** |
| 23 | `0.000015` | `0.000005` | 0.4813 | 0.8142 | 96.88% | 81.90% | **81.07%** | 34.7s | - |
| 24 | `0.000007` | `0.000002` | 0.4879 | 0.7850 | 95.73% | 82.86% | **81.54%** | 35.3s | - |
| 25 | `0.000003` | `0.000001` | 0.4683 | 0.7855 | 97.50% | 81.90% | **81.02%** | 35.2s | - |
