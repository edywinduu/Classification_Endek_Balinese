# Laporan Tahap 3: Training Model Klasifikasi EfficientNetV2-S

**Notebook Eksekusi:** `notebooks/03_training_efficientnetv2_s.ipynb`  
**Konfigurasi Terpusat:** `configs/efficientnetv2_s_config.yaml`  
**Arsitektur Model (`timm`):** `tf_efficientnetv2_s.in21k_ft_in1k`  
**Bobot Terbaik:** `outputs/models/efficientnetv2_s/best_model.pth` (Epoch 20)  
**Bobot Terakhir:** `outputs/models/efficientnetv2_s/last_model.pth` (Epoch 25)  
**Log Historis:** `outputs/models/efficientnetv2_s/training_history.csv`

---

## 1. Ringkasan Eksekutif Hasil Training

Model klasifikasi murni **EfficientNetV2-S** (`tf_efficientnetv2_s.in21k_ft_in1k`) telah selesai dilatih selama **25 epoch** pada resolusi input **$384 \times 384$ piksel** menggunakan akselerasi GPU **NVIDIA GeForce RTX 5050 Laptop GPU** dengan Automatic Mixed Precision (`torch.cuda.amp`):

1. **Performa Puncak Validasi (Epoch 20 — `best_model.pth`):**
   - **Validation Accuracy:** **85.71%**
   - **Validation Macro F1-Score:** **85.84%**
   - **Validation Macro Precision:** **85.11%**
   - **Validation Macro Recall:** **87.73%**
   - **Validation Loss:** `0.7531` (Train Loss: `0.4225`, Train Acc: `99.79%`)
2. **Efisiensi Komputasi:**
   - Total parameter jaringan: **20,182,612** (20.18 Juta parameter).
   - Total waktu pelatihan 25 epoch: **807.9 detik (13.47 menit)** (~`32.32` detik/epoch).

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

## 3. Performa Validasi per Kelas pada Checkpoint Terbaik (`Epoch 20`)

| Kelas Motif | Support (`valid`) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| **dekoratif** | 52 | 91.30% | 80.77% | **85.71%** |
| **fauna** | 17 | 100.00% | 88.24% | **93.75%** |
| **flora** | 21 | 76.92% | 95.24% | **85.11%** |
| **geometris** | 15 | 72.22% | 86.67% | **78.79%** |
| **MACRO AVERAGE** | **105** | **85.11%** | **87.73%** | **85.84%** |

---

## 4. Visualisasi Kurva Training (Loss, Accuracy, Macro F1 & Learning Rate)

![Kurva Training EfficientNetV2-S](../outputs/evaluation/efficientnetv2_s/training_curves.png)

---

## 5. Tabel Riwayat Metrik per Epoch (`training_history.csv`)

| Epoch | Head LR | Backbone LR | Train Loss | Val Loss | Train Acc (%) | Val Acc (%) | Val Macro F1 (%) | Waktu (s) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0.000100` | `0.000033` | 6.6542 | 4.0382 | 35.10% | 50.48% | **49.83%** | 63.6s | ★ |
| 2 | `0.000200` | `0.000067` | 3.6071 | 3.2748 | 61.77% | 62.86% | **59.68%** | 30.5s | ★ |
| 3 | `0.000300` | `0.000100` | 2.5717 | 2.7495 | 71.56% | 62.86% | **60.02%** | 31.7s | ★ |
| 4 | `0.000300` | `0.000100` | 1.8889 | 2.2858 | 77.81% | 66.67% | **65.36%** | 32.9s | ★ |
| 5 | `0.000298` | `0.000099` | 1.3174 | 1.6190 | 79.69% | 65.71% | **64.18%** | 29.9s | - |
| 6 | `0.000294` | `0.000098` | 0.9783 | 1.3838 | 82.29% | 68.57% | **68.56%** | 29.9s | ★ |
| 7 | `0.000286` | `0.000096` | 0.6948 | 1.0814 | 88.96% | 78.10% | **77.07%** | 30.9s | ★ |
| 8 | `0.000276` | `0.000092` | 0.6202 | 0.8922 | 90.10% | 81.90% | **82.26%** | 30.5s | ★ |
| 9 | `0.000263` | `0.000088` | 0.5522 | 0.8698 | 94.90% | 79.05% | **77.63%** | 30.8s | - |
| 10 | `0.000248` | `0.000083` | 0.5205 | 0.8512 | 95.10% | 81.90% | **81.21%** | 30.6s | - |
| 11 | `0.000231` | `0.000077` | 0.5065 | 0.8332 | 96.98% | 81.90% | **82.00%** | 30.0s | - |
| 12 | `0.000213` | `0.000071` | 0.4831 | 0.8083 | 97.08% | 80.00% | **79.10%** | 29.4s | - |
| 13 | `0.000193` | `0.000064` | 0.4737 | 0.8849 | 97.71% | 81.90% | **80.63%** | 29.3s | - |
| 14 | `0.000172` | `0.000057` | 0.4606 | 0.7902 | 98.96% | 83.81% | **83.78%** | 30.1s | ★ |
| 15 | `0.000150` | `0.000050` | 0.4612 | 0.7777 | 98.54% | 80.95% | **79.58%** | 32.8s | - |
| 16 | `0.000129` | `0.000043` | 0.4456 | 0.7621 | 99.06% | 83.81% | **83.46%** | 30.5s | - |
| 17 | `0.000108` | `0.000036` | 0.4415 | 0.7865 | 99.27% | 81.90% | **81.20%** | 30.4s | - |
| 18 | `0.000088` | `0.000029` | 0.4308 | 0.7727 | 99.69% | 82.86% | **82.16%** | 30.2s | - |
| 19 | `0.000070` | `0.000023` | 0.4297 | 0.7819 | 99.69% | 80.00% | **78.63%** | 30.1s | - |
| 20 | `0.000053` | `0.000018` | 0.4225 | 0.7531 | 99.79% | 85.71% | **85.84%** | 31.0s | **★ BEST** |
| 21 | `0.000038` | `0.000013` | 0.4229 | 0.7681 | 100.00% | 82.86% | **82.05%** | 31.0s | - |
| 22 | `0.000025` | `0.000008` | 0.4220 | 0.7557 | 99.69% | 81.90% | **80.85%** | 29.4s | - |
| 23 | `0.000015` | `0.000005` | 0.4227 | 0.7493 | 99.58% | 83.81% | **83.50%** | 31.4s | - |
| 24 | `0.000007` | `0.000002` | 0.4227 | 0.7424 | 99.58% | 82.86% | **82.62%** | 31.1s | - |
| 25 | `0.000003` | `0.000001` | 0.4159 | 0.7444 | 99.90% | 82.86% | **81.77%** | 30.0s | - |
