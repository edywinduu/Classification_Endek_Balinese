# ROADMAP: Transisi Pipeline ke Pure Single-Label Image Classification (EfficientNetV2-S)

## 1. Latar Belakang & Rasional Arsitektur
Proyek ini melakukan transisi fundamental dari paradigma **Object Detection (YOLO)** menjadi **Pure Single-Label Image Classification menggunakan arsitektur EfficientNetV2-S**.

**Alasan Transisi Ilmiah:**
1. **Karakteristik Anotasi Dataset:** Dataset sumber (`Endek Dataset Anoted-Single.v1-v1-single-anotation.voc`) diekspor dalam format Pascal VOC (`.xml`), namun secara empiris merepresentasikan **entitas motif tunggal per citra (*Single-Label / Single-Entity Representation*)** dengan 4 kelas motif kain tenun Endek Bali:
   - `dekoratif`
   - `fauna`
   - `flora`
   - `geometris`
2. **Optimalitas Representasi Fitur Tekstur & Pola Tenun:** Berbeda dengan detektor objek yang mengalokasikan kapasitas jaringan untuk regresi koordinat *bounding box* ($\mathcal{L}_{\text{box}} + \mathcal{L}_{\text{dfl}}$), jaringan klasifikasi murni (**EfficientNetV2-S** dengan resolusi input $384 \times 384$) memfokuskan 100% kapasitas *Fused-MBConv* dan *MBConv* untuk mempelajari struktur tekstur, ornamen tenun, dan pola geometris/organik secara menyeluruh.

---

## 2. Aturan Arsitektur Pipeline (Strict Architectural Rules)
1. **Pure Notebooks Execution (`.ipynb` Only):**
   - Seluruh tahapan pipeline dieksekusi di dalam Jupyter Notebook modular di folder `notebooks/`.
   - Setiap notebook dieksekusi penuh (`jupyter nbconvert --to notebook --execute --inplace`) sehingga seluruh log teks, tabel DataFrame, dan visualisasi grafik tersimpan permanen di dalam `.ipynb`.
2. **Automated Markdown Documentation (`docs/`):**
   - Sel terakhir pada setiap notebook secara otomatis mengekstrak metrik aktual dan menyusun laporan Markdown (`.md`) di dalam folder `docs/` lengkap dengan tautan relatif ke artefak visual di `outputs/`.
3. **Centralized Configuration & Reproducibility (`configs/` & `progress/`):**
   - Seluruh path direktori, random seed (`seed: 42`), daftar kelas, opsi ekstraksi dataset (`whole_image` vs `bbox_crop`), dan hyperparameter disimpan terpusat di `configs/efficientnetv2_s_config.yaml`.
   - Status perkembangan setiap tahapan dicatat secara sistematis di dalam folder `progress/`.

---

## 3. Struktur Direktori Proyek

```text
Classification_Endek_Project/
├── Endek Dataset Anoted-Single.v1-v1-single-anotation.voc/   # Dataset mentah Pascal VOC (READ-ONLY)
│   ├── train/
│   ├── valid/
│   └── test/
├── configs/
│   └── efficientnetv2_s_config.yaml                          # Konfigurasi terpusat & hyperparameter
├── notebooks/
│   ├── 01_audit_dataset_voc.ipynb                            # Tahap 1: Audit VOC & pembuktian klasifikasi
│   ├── 02_persiapan_dataset_klasifikasi.ipynb                # Tahap 2: Konversi ke struktur ImageFolder
│   ├── 03_training_efficientnetv2_s.ipynb                    # Tahap 3: Training EfficientNetV2-S (timm + AMP)
│   └── 04_evaluasi_dan_uji_probabilitas.ipynb                # Tahap 4: Evaluasi & uji probabilitas Softmax
├── outputs/
│   ├── audit/                                                # Grafik & tabel hasil audit dataset
│   ├── dataset_classification/                               # Dataset ImageFolder (train/valid/test -> 4 kelas)
│   ├── models/efficientnetv2_s/                              # best_model.pth, last_model.pth, training_history.csv
│   ├── evaluation/efficientnetv2_s/                          # Confusion matrix, ROC/PR curves, CSV probabilitas
│   └── visualisasi/tahap_klasifikasi/                        # Sample grid & kolase bar-chart probabilitas
├── docs/
│   ├── ROADMAP_KLASIFIKASI.md                                # Dokumentasi arsitektur & tahapan
│   ├── 01_laporan_audit_dataset.md                           # Laporan otomatis Tahap 1
│   ├── 02_laporan_persiapan_dataset.md                       # Laporan otomatis Tahap 2
│   ├── 03_laporan_training_efficientnetv2_s.md               # Laporan otomatis Tahap 3
│   └── 04_laporan_evaluasi_dan_uji_probabilitas.md           # Laporan otomatis Tahap 4
├── progress/
│   └── STATUS.md                                             # Pelacakan status eksekusi tahapan
└── ROADMAP.md                                                # Dokumen peta jalan utama proyek
```

---

## 4. Rencana Eksekusi Bertahap (Step-by-Step Execution Plan)

| Tahap | Nama Tahapan | Notebook / Artefak Utama | Output & Dokumentasi | Status |
| :---: | :--- | :--- | :--- | :---: |
| **Tahap 0** | **Inisialisasi Roadmap & Konfigurasi** | `ROADMAP.md`, `configs/efficientnetv2_s_config.yaml` | `docs/ROADMAP_KLASIFIKASI.md`, `progress/STATUS.md` | `COMPLETED` |
| **Tahap 1** | **Audit Dataset & Pembuktian Klasifikasi** | `notebooks/01_audit_dataset_voc.ipynb` | Grafik di `outputs/audit/`, Laporan `docs/01_laporan_audit_dataset.md` | `COMPLETED` |
| **Tahap 2** | **Konversi & Persiapan Dataset Klasifikasi** | `notebooks/02_persiapan_dataset_klasifikasi.ipynb` | Dataset di `outputs/dataset_classification/`, Grid di `outputs/visualisasi/tahap_klasifikasi/`, Laporan `docs/02_laporan_persiapan_dataset.md` | `COMPLETED` |
| **Tahap 3** | **Training Model EfficientNetV2-S** | `notebooks/03_training_efficientnetv2_s.ipynb` | Bobot di `outputs/models/efficientnetv2_s/`, Kurva di `outputs/evaluation/efficientnetv2_s/`, Laporan `docs/03_laporan_training_efficientnetv2_s.md` | `COMPLETED` |
| **Tahap 4** | **Evaluasi Menyeluruh & Uji Probabilitas** | `notebooks/04_evaluasi_dan_uji_probabilitas.ipynb` | Metrik, Kalibrasi ECE, Entropy, Kolase Probabilitas, Laporan `docs/04_laporan_evaluasi_dan_uji_probabilitas.md` | `COMPLETED` |
| **Tahap 5** | **Training Model Pembanding ResNet50** | `notebooks/05_training_resnet50.ipynb`, `configs/resnet50_config.yaml` | Bobot di `outputs/models/resnet50/`, Kurva di `outputs/evaluation/resnet50/`, Laporan `docs/05_laporan_training_resnet50.md` | `READY TO TRAIN` |
| **Tahap 6** | **Evaluasi & Uji Probabilitas ResNet50** | `notebooks/06_evaluasi_resnet50.ipynb` | Metrik di `outputs/evaluation/resnet50/` & `results/resnet50/`, Kolase di `outputs/visualisasi/resnet50/`, Laporan `docs/06_laporan_evaluasi_resnet50.md` | `READY` |
| **Tahap 7** | **Perbandingan Adil EfficientNetV2-S vs ResNet50** | `notebooks/07_perbandingan_efficientnetv2s_vs_resnet50.ipynb` | Tabel & Grafik di `outputs/comparison/` & `results/comparison/`, Laporan `docs/07_laporan_perbandingan_efficientnetv2s_vs_resnet50.md` | `READY` |

---

## 5. Rincian Teknis Tiap Tahapan

### Tahap 0: Pembuatan ROADMAP.md & Config (`configs/efficientnetv2_s_config.yaml`)
- Menyusun peta jalan arsitektur di `ROADMAP.md` dan `docs/ROADMAP_KLASIFIKASI.md`.
- Membuat konfigurasi terpusat `configs/efficientnetv2_s_config.yaml` yang mendefinisikan:
  - Direktori sumber dan seluruh direktori target output.
  - Daftar 4 kelas (`dekoratif`, `fauna`, `flora`, `geometris`) dan `seed: 42`.
  - Resolusi input `384x384` (resolusi optimal arsitektur EfficientNetV2-S).
  - Hyperparameter training (`batch_size`, `epochs`, `lr`, `weight_decay`, `label_smoothing`, `warmup_epochs`).
  - Mode ekstraksi citra (`extraction_mode`: `whole_image` vs `bbox_crop`).

### Tahap 1: Audit Dataset & Pembuktian Klasifikasi (`notebooks/01_audit_dataset_voc.ipynb`)
- Menghitung jumlah pasangan `.jpg` dan `.xml` di `train`, `valid`, dan `test`, serta memverifikasi tidak adanya file yatim (*orphan*) atau citra rusak (*corrupt*).
- Memverifikasi konsistensi antara prefix nama file (`dekoratif_`, `fauna_`, `flora_`, `geometris_`) dan tag `<name>` pada XML.
- Membuktikan secara statistik bahwa jumlah objek per gambar adalah tunggal (*single-annotation*).
- Menghitung distribusi **Area Ratio** ($\text{Area Ratio} = \frac{w_{\text{box}} \times h_{\text{box}}}{W_{\text{img}} \times H_{\text{img}}}$) sebagai dasar ilmiah pemilihan mode `whole_image` vs `bbox_crop`.
- Mengaudit duplikasi augmentasi Roboflow (`.rf.` hash pada parent stem di `train`) dan memastikan **0% data leakage** antar split (`train`, `valid`, `test`).

### Tahap 2: Konversi & Persiapan Dataset Klasifikasi (`notebooks/02_persiapan_dataset_klasifikasi.ipynb`)
- Membangun struktur direktori standar PyTorch `ImageFolder` di `outputs/dataset_classification/{train,valid,test}/{dekoratif,fauna,flora,geometris}/`.
- Mengimplementasikan dukungan penuh untuk kedua mode ekstraksi (`whole_image` dan `bbox_crop`) sesuai konfigurasi dan temuan audit Tahap 1.
- Menyimpan visualisasi sampel grid per kelas (sebelum dan sesudah transformasi augmentasi PyTorch) ke `outputs/visualisasi/tahap_klasifikasi/sample_grid_dataset.png`.

### Tahap 3: Training Model EfficientNetV2-S (`notebooks/03_training_efficientnetv2_s.ipynb`)
- Menggunakan backbone `tf_efficientnetv2_s.in21k_ft_in1k` dari library `timm` (`num_classes=4`).
- Menerapkan augmentasi pelatihan (`RandomResizedCrop` $384 \times 384$, `RandomHorizontalFlip`, `ColorJitter`, normalisasi ImageNet) dan transformasi deterministik pada `valid`/`test` (`Resize` + `CenterCrop` $384 \times 384$).
- Melatih model dengan `CrossEntropyLoss(label_smoothing=0.1)` + *class weights*, optimizer `AdamW`, scheduler `CosineAnnealingLR` dengan *linear warmup*, serta `torch.cuda.amp` (Mixed Precision).
- Menyimpan `best_model.pth`, `last_model.pth`, `training_history.csv`, dan plot kurva pelatihan.

### Tahap 4: Evaluasi Menyeluruh & Uji Probabilitas Klasifikasi (`notebooks/04_evaluasi_dan_uji_probabilitas.ipynb`)
- Menghitung metrik standar pada split `test`: Accuracy, Macro/Weighted Precision, Recall, F1-Score, Confusion Matrix (absolut & `%`), serta kurva Multi-class ROC-AUC dan Precision-Recall.
- Mengekstrak vektor probabilitas Softmax 4 kelas untuk seluruh citra uji ke `test_probabilities_detail.csv`.
- Menganalisis *Top-1 Confidence Score* (*Correct* vs *Misclassified*), *Probability Margin* ($\Delta P = P_{\text{top1}} - P_{\text{top2}}$), *Shannon Entropy* ($H = -\sum p_i \log_2 p_i$), serta *Reliability Diagram* & *Expected Calibration Error (ECE)*.
- Menghasilkan kolase visual prediksi (*High-Confidence True Positives*, *Low-Confidence / Ambiguous*, dan *False Positives / Error Analysis*) berdampingan dengan grafik batang horizontal probabilitas Softmax.
