# Klasifikasi Citra Motif Kain Tenun Endek Bali: EfficientNetV2-S vs ResNet50

Proyek ini mengimplementasikan pipeline **Pure Single-Label Image Classification** yang reproducible untuk mengklasifikasikan 4 kelas motif kain tenun tradisional **Endek Bali** (`dekoratif`, `fauna`, `flora`, `geometris`) menggunakan **PyTorch** dan **`timm`**, lengkap dengan desain eksperimen perbandingan yang adil (*fair benchmark*) antara arsitektur **EfficientNetV2-S** dan **ResNet50**.

---

## 1. Tujuan & Arsitektur yang Dibandingkan

| Aspek | Model Utama (Existing Baseline) | Model Pembanding (Comparison Model) |
| :--- | :--- | :--- |
| **Nama Arsitektur** | **EfficientNetV2-S** | **ResNet50** |
| **Identifier (`timm`)** | `tf_efficientnetv2_s.in21k_ft_in1k` | `resnet50.a1_in1k` (fallback: `resnet50` / `torchvision`) |
| **Sumber Pretrained Weights** | ImageNet-21k pretrained, fine-tuned on ImageNet-1k | ImageNet-1k pretrained (*ResNet Strikes Back A1 recipe*, `timm/resnet50.a1_in1k`) |
| **Classification Head** | `classifier`: `Linear(in_features=1280, out_features=4)` | `fc`: `Linear(in_features=2048, out_features=4)` |
| **Jumlah Parameter** | `20,182,612` (`20.18 M`) | `23,516,228` (`23.52 M`) |
| **Dimensi Output** | Raw Logits `[batch_size, 4]` | Raw Logits `[batch_size, 4]` |
| **File Konfigurasi** | `configs/efficientnetv2_s_config.yaml` | `configs/resnet50_config.yaml` |
| **Notebook Training** | `notebooks/03_training_efficientnetv2_s.ipynb` | `notebooks/05_training_resnet50.ipynb` |
| **Notebook Evaluasi** | `notebooks/04_evaluasi_dan_uji_probabilitas.ipynb` | `notebooks/06_evaluasi_resnet50.ipynb` |
| **Notebook Perbandingan** | `notebooks/07_perbandingan_efficientnetv2s_vs_resnet50.ipynb` | `notebooks/07_perbandingan_efficientnetv2s_vs_resnet50.ipynb` |

---

## 2. Struktur Direktori Proyek

```text
Classification_Endek_Project/
├── Endek Dataset Anoted-Single.v1-v1-single-anotation.voc/   # Dataset mentah Pascal VOC (READ-ONLY)
├── configs/
│   ├── efficientnetv2_s_config.yaml                          # Konfigurasi EfficientNetV2-S (dipertahankan utuh)
│   └── resnet50_config.yaml                                  # Konfigurasi ResNet50 (setara & adil)
├── notebooks/
│   ├── 01_audit_dataset_voc.ipynb                            # Tahap 1: Audit VOC & bukti 0% data leakage
│   ├── 02_persiapan_dataset_klasifikasi.ipynb                # Tahap 2: Konversi ke struktur ImageFolder
│   ├── 03_training_efficientnetv2_s.ipynb                    # Tahap 3: Training EfficientNetV2-S
│   ├── 04_evaluasi_dan_uji_probabilitas.ipynb                # Tahap 4: Evaluasi & uji probabilitas EfficientNetV2-S
│   ├── 05_training_resnet50.ipynb                            # Tahap 5: Training ResNet50 + Uji Integrasi Model
│   ├── 06_evaluasi_resnet50.ipynb                            # Tahap 6: Evaluasi & uji probabilitas ResNet50
│   └── 07_perbandingan_efficientnetv2s_vs_resnet50.ipynb     # Tahap 7: Perbandingan tabel, metrik & grafik kedua model
├── outputs/
│   ├── audit/                                                # Hasil audit dataset Tahap 1
│   ├── dataset_classification/                               # Dataset ImageFolder (train=960, valid=105, test=102)
│   ├── models/
│   │   ├── efficientnetv2_s/                                 # best_model.pth, last_model.pth, training_history.csv
│   │   └── resnet50/                                         # best_model.pth, last_model.pth, training_history.csv
│   ├── evaluation/
│   │   ├── efficientnetv2_s/                                 # Confusion matrix, ROC/PR, kalibrasi, CSV probabilitas
│   │   └── resnet50/                                         # Confusion matrix, ROC/PR, kalibrasi, CSV probabilitas
│   ├── comparison/                                           # Tabel & grafik perbandingan kedua model
│   └── visualisasi/
│       ├── tahap_klasifikasi/                                # Kolase probabilitas EfficientNetV2-S
│       └── resnet50/                                         # Kolase probabilitas ResNet50
├── results/                                                  # Hasil eksperimen terstruktur untuk analisis cepat
│   ├── efficientnetv2s/
│   ├── resnet50/
│   └── comparison/
├── docs/                                                     # Laporan Markdown otomatis tiap tahapan (01 s/d 07)
├── progress/
│   └── STATUS.md                                             # Pelacakan status eksekusi tahapan
├── ROADMAP.md                                                # Peta jalan arsitektur proyek
└── README.md                                                 # Dokumentasi utama proyek
```

---

## 3. Desain Eksperimen Perbandingan Adil (*Fair Experiment Design*)

Untuk menjamin perbandingan yang adil, reproducible, dan bebas bias antara **EfficientNetV2-S** dan **ResNet50**, kedua model dikontrol dengan spesifikasi identik:

1. **Dataset & Pembagian Split Identik (0% Data Leakage):**
   - `train`: **960 citra** (`dekoratif`: 370, `fauna`: 174, `flora`: 238, `geometris`: 178)
   - `valid`: **105 citra** (`dekoratif`: 52, `fauna`: 17, `flora`: 21, `geometris`: 15)
   - `test`: **102 citra** (`dekoratif`: 38, `fauna`: 11, `flora`: 32, `geometris`: 21)
   - Pemetaan label deterministik: `{'dekoratif': 0, 'fauna': 1, 'flora': 2, 'geometris': 3}`.
2. **Preprocessing, Resolusi Input (`384×384`), & Augmentasi Setara:**
   - `train`: `RandomResizedCrop(384, scale=(0.80, 1.0))` $\rightarrow$ `RandomHorizontalFlip(p=0.5)` $\rightarrow$ `ColorJitter(0.15, 0.15, 0.15, 0.05)` $\rightarrow$ `ToTensor()` $\rightarrow$ `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`.
   - `valid` & `test`: `Resize(416)` $\rightarrow$ `CenterCrop(384)` $\rightarrow$ `ToTensor()` $\rightarrow$ `Normalize(ImageNet)`.
   - *Catatan Perbedaan Pretraining Default:* Pretrained `resnet50.a1_in1k` dilatih pada resolusi dasar `224×224` (evaluasi `288×288`), namun memiliki lapisan `AdaptiveAvgPool2d((1, 1))` sebelum `fc` dan menggunakan normalisasi ImageNet yang sama persis. Dengan menggunakan resolusi `384×384` pada kedua model, jumlah piksel detail tenun Endek yang dilihat kedua jaringan adalah **100% setara**.
3. **Hyperparameter, Optimizer, Loss & Pemilihan Checkpoint Setara:**
   - `seed: 42`, `batch_size: 16`, `epochs: 25`
   - Loss Function: `nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)` dengan Balanced Class Weights `[0.6486, 1.3793, 1.0084, 1.3483]`.
   - Optimizer: `AdamW` (`weight_decay=0.01`, `backbone_lr=1e-4`, `head_lr=3e-4`).
   - Scheduler: `CosineAnnealingLR` + `Linear Warmup` (`3 epoch`, `min_lr=1e-6`).
   - Mixed Precision: `torch.cuda.amp` (`enabled=True`) + Gradient Clipping (`max_norm=1.0`).
   - Pemilihan Checkpoint Terbaik (`best_model.pth`): Hanya berdasarkan `val_f1_macro` pada split `valid`. Split `test` tidak pernah digunakan untuk pemilihan model atau hyperparameter tuning.

---

## 4. Cara Menjalankan Training, Evaluasi, dan Perbandingan

Seluruh pipeline diintegrasikan menggunakan **Jupyter Notebooks (`.ipynb`)** di dalam folder `notebooks/` dengan kernel Python GPU (`D:\Project\PCD\DEEPLONTAR\.venv-gpu\Scripts\python.exe`):

1. **Training & Evaluasi EfficientNetV2-S (Sudah Selesai & Tersimpan):**
   - Buka dan jalankan `notebooks/03_training_efficientnetv2_s.ipynb`
   - Buka dan jalankan `notebooks/04_evaluasi_dan_uji_probabilitas.ipynb`
2. **Training Model Pembanding ResNet50:**
   - Buka dan jalankan seluruh sel pada `notebooks/05_training_resnet50.ipynb` (Sel 1–3 untuk inisialisasi & uji integrasi sudah tervalidasi; jalankan Sel 4–6 untuk mengeksekusi 25 epoch training dan menyimpan `outputs/models/resnet50/best_model.pth`).
3. **Evaluasi Model Pembanding ResNet50 pada Split `test`:**
   - Setelah training ResNet50 selesai, jalankan `notebooks/06_evaluasi_resnet50.ipynb` untuk menghasilkan metrik test, confusion matrix, kurva ROC/PR, kalibrasi ECE, kolase probabilitas, dan laporan `docs/06_laporan_evaluasi_resnet50.md`.
4. **Menghasilkan Tabel, Grafik, dan Laporan Perbandingan (`EfficientNetV2-S` vs `ResNet50`):**
   - Jalankan `notebooks/07_perbandingan_efficientnetv2s_vs_resnet50.ipynb` untuk menghasilkan tabel perbandingan menyeluruh, perbandingan per kelas, grafik overlay kurva training, grafik latensi/efisiensi, serta laporan `docs/07_laporan_perbandingan_efficientnetv2s_vs_resnet50.md`.

---

## 5. Cara Membaca Metrik & Grafik Evaluasi

- **`Validation Metrics` vs `Test Metrics`:** Metrik validasi (`valid`, 105 citra) mencerminkan performa puncak saat pemilihan checkpoint terbaik, sedangkan metrik uji (`test`, 102 citra) adalah tolok ukur generalisasi akhir yang independen.
- **`Macro F1-Score` vs `Weighted F1-Score`:** Karena distribusi kelas tidak seimbang (`dekoratif` 37.25% vs `fauna` 10.78% pada split `test`), **Macro F1-Score** memberikan bobot setara (25%) untuk setiap kelas motif sehingga menjadi metrik utama penentu model terbaik, sedangkan **Weighted F1-Score** memberi bobot proporsional terhadap jumlah sampel tiap kelas.
- **`Expected Calibration Error (ECE)` & `Shannon Entropy (H)`:** Mengukur seberapa jujur probabilitas Softmax model. ECE yang lebih rendah menunjukkan nilai keyakinan (`Confidence`) selaras dengan akurasi aktualnya.

---

## 6. Keterbatasan Eksperimen & Perbedaan Arsitektur

1. **Perbedaan Induktif Arsitektur:** `EfficientNetV2-S` memanfaatkan *Fused-MBConv* dan *Squeeze-and-Excitation (SE)* dengan pretraining ImageNet-21k $\rightarrow$ ImageNet-1k, sedangkan `ResNet50` mengandalkan *Bottleneck Residual Blocks* standar tanpa modul *channel attention* SE dan menggunakan pretraining ImageNet-1k.
2. **Ukuran Split Uji & Eksperimen Satu Seed:** Split `test` terdiri dari 102 citra (kelas `fauna` memiliki 11 citra uji), dan eksperimen dijalankan pada baseline satu seed terkontrol (`seed: 42`). Untuk analisis varian statistik lebih lanjut, eksperimen dapat diulang pada beberapa seed (mis. `seed: 42, 100, 2026`).
#   C l a s s i f i c a t i o n _ E n d e k _ B a l i n e s e  
 