# ROADMAP: Transisi Pipeline ke Pure Single-Label Image Classification & Fase Optimasi Generalisasi (EfficientNetV2-S & ResNet50)

## 1. Latar Belakang & Rasional Arsitektur
Proyek ini melakukan transisi fundamental dari paradigma **Object Detection (YOLO)** menjadi **Pure Single-Label Image Classification menggunakan arsitektur EfficientNetV2-S** (serta pembanding **ResNet50**), kemudian dilanjutkan ke **Fase Optimasi & Generalisasi (Tahap 8 s/d Tahap 11)**.

**Alasan Transisi Ilmiah (Tahap 0 – Tahap 7):**
1. **Karakteristik Anotasi Dataset:** Dataset sumber (`Endek Dataset Anoted-Single.v1-v1-single-anotation.voc`) diekspor dalam format Pascal VOC (`.xml`), namun secara empiris merepresentasikan **entitas motif tunggal per citra (*Single-Label / Single-Entity Representation*)** dengan 4 kelas motif kain tenun Endek Bali:
   - `dekoratif`
   - `fauna`
   - `flora`
   - `geometris`
2. **Optimalitas Representasi Fitur Tekstur & Pola Tenun:** Berbeda dengan detektor objek yang mengalokasikan kapasitas jaringan untuk regresi koordinat *bounding box* ($\mathcal{L}_{\text{box}} + \mathcal{L}_{\text{dfl}}$), jaringan klasifikasi murni (**EfficientNetV2-S** dan **ResNet50** dengan resolusi input $384 \times 384$) memfokuskan 100% kapasitas ekstraksi fitur konvolusional untuk mempelajari struktur tekstur, ornamen tenun, dan pola geometris/organik secara menyeluruh.

**Rasional Pengembangan Fase Optimasi & Generalisasi (Tahap 8 – Tahap 11):**
1. **Mitigasi 15 Kesalahan Klasifikasi pada Test Set (`EfficientNetV2-S`):** Evaluasi Tahap 4 dan Tahap 7 menunjukkan `EfficientNetV2-S` mencapai akurasi uji **85.29%** (87 benar, **15 salah dari 102 citra uji**) dengan Macro F1 **84.59%**, mengungguli `ResNet50` (**82.35%** akurasi, 18 salah). Analisis probabilitas membuktikan mayoritas dari 15 kesalahan tersebut terjadi pada motif hibrida/peralihan di mana kelas *ground-truth* berada tepat di kandidat *Top-2* dengan *margin* $\Delta P$ sempit dan *Shannon Entropy* tinggi ($H > 0.85\text{ bits}$), ditambah ketimpangan sampel kelas minoritas (`fauna` hanya 11 sampel uji) serta perbedaan profil kalibrasi (ECE `ResNet50` **6.39%** vs `EfficientNetV2-S` **10.79%**).
2. **Ketahanan terhadap *Out-of-Distribution (OOD)* / Citra Eksternal:** Pengujian menggunakan foto kain Endek dari luar dataset memperlihatkan penurunan akurasi akibat *domain shift* (perbedaan pencahayaan kamera, lipatan kain, variasi jarak potret/skala motif, dan latar belakang non-studio). Diperlukan kombinasi optimasi inferensi (*Multi-Crop TTA*, *Soft-Voting Ensemble*, *Temperature Scaling*, *Ambiguity Threshold*), audit & *rebalancing* dataset, serta *retraining* **EfficientNetV2-S v2** dengan augmentasi tahan *domain-shift* (*Scale-Safe Crop*, *Mixup/CutMix*, *Weighted Sampler*).

---

## 2. Aturan Arsitektur Pipeline (Strict Architectural Rules)
1. **Pure Notebooks Execution (`.ipynb` Only):**
   - Seluruh tahapan pipeline dieksekusi di dalam Jupyter Notebook modular di folder `notebooks/`.
   - Setiap notebook dieksekusi penuh (`jupyter nbconvert --to notebook --execute --inplace`) sehingga seluruh log teks, tabel DataFrame, dan visualisasi grafik tersimpan permanen di dalam `.ipynb`.
2. **Automated Markdown Documentation (`docs/`):**
   - Sel terakhir pada setiap notebook secara otomatis mengekstrak metrik aktual dan menyusun laporan Markdown (`.md`) di dalam folder `docs/` lengkap dengan tautan relatif ke artefak visual di `outputs/`.
3. **Centralized Configuration & Reproducibility (`configs/` & `progress/`):**
   - Seluruh path direktori, random seed (`seed: 42`), daftar kelas, opsi ekstraksi dataset (`whole_image` vs `bbox_crop`), dan hyperparameter disimpan terpusat di `configs/efficientnetv2_s_config.yaml`, `configs/resnet50_config.yaml`, dan `configs/efficientnetv2_s_v2_config.yaml`.
   - Status perkembangan setiap tahapan dicatat secara sistematis di dalam folder `progress/` (`progress/STATUS.md`).

---

## 3. Struktur Direktori Proyek

```text
Classification_Endek_Project/
├── Endek Dataset Anoted-Single.v1-v1-single-anotation.voc/   # Dataset mentah Pascal VOC (READ-ONLY)
│   ├── train/
│   ├── valid/
│   └── test/
├── configs/
│   ├── efficientnetv2_s_config.yaml                          # Konfigurasi terpusat EfficientNetV2-S v1 (seed: 42)
│   ├── resnet50_config.yaml                                  # Konfigurasi terpusat ResNet50 (seed: 42)
│   └── efficientnetv2_s_v2_config.yaml                       # Konfigurasi terpusat EfficientNetV2-S v2 (seed: 42)
├── notebooks/
│   ├── 01_audit_dataset_voc.ipynb                            # Tahap 1: Audit VOC & pembuktian klasifikasi
│   ├── 02_persiapan_dataset_klasifikasi.ipynb                # Tahap 2: Konversi ke struktur ImageFolder
│   ├── 03_training_efficientnetv2_s.ipynb                    # Tahap 3: Training EfficientNetV2-S v1 (timm + AMP)
│   ├── 04_evaluasi_dan_uji_probabilitas.ipynb                # Tahap 4: Evaluasi & uji probabilitas Softmax EfficientNetV2-S
│   ├── 05_training_resnet50.ipynb                            # Tahap 5: Training model pembanding ResNet50
│   ├── 06_evaluasi_resnet50.ipynb                            # Tahap 6: Evaluasi & uji probabilitas ResNet50
│   ├── 07_perbandingan_efficientnetv2s_vs_resnet50.ipynb     # Tahap 7: Perbandingan adil EfficientNetV2-S vs ResNet50
│   ├── 08_optimasi_inferensi_tta_ensemble.ipynb              # Tahap 8: Multi-Crop TTA, Ensemble, Temp Scaling & Threshold
│   ├── 09_audit_error_dan_rebalancing_dataset.ipynb          # Tahap 9: Audit error, relabeling ambigu & class rebalancing
│   ├── 10_training_efficientnetv2_s_v2.ipynb                 # Tahap 10: Retraining EfficientNetV2-S v2 (Domain-Shift robust)
│   └── 11_evaluasi_akhir_dan_uji_eksternal.ipynb             # Tahap 11: Evaluasi komparatif (v1 vs v2 vs Ensemble+TTA) & OOD
├── outputs/
│   ├── audit/                                                # Grafik & tabel hasil audit dataset & audit error
│   ├── dataset_classification/                               # Dataset ImageFolder (train/valid/test -> 4 kelas)
│   ├── models/
│   │   ├── efficientnetv2_s/                                 # Checkpoint & history EfficientNetV2-S v1
│   │   ├── resnet50/                                         # Checkpoint & history ResNet50
│   │   └── efficientnetv2_s_v2/                              # Checkpoint & history EfficientNetV2-S v2
│   ├── evaluation/
│   │   ├── efficientnetv2_s/                                 # Evaluasi & CSV probabilitas EfficientNetV2-S v1
│   │   ├── resnet50/                                         # Evaluasi & CSV probabilitas ResNet50
│   │   ├── tta_ensemble/                                     # Evaluasi Multi-Crop TTA, Ensemble & Temperature Scaling
│   │   ├── efficientnetv2_s_v2/                              # Evaluasi & CSV probabilitas EfficientNetV2-S v2
│   │   └── final_external_ood/                               # Evaluasi komparatif akhir & uji generalisasi citra eksternal
│   ├── comparison/                                           # Tabel & grafik perbandingan arsitektur & versi model
│   └── visualisasi/                                          # Sample grid, kolase probabilitas, & visualisasi OOD
├── docs/
│   ├── ROADMAP_KLASIFIKASI.md                                # Dokumentasi arsitektur & tahapan
│   ├── 01_laporan_audit_dataset.md                           # Laporan otomatis Tahap 1
│   ├── 02_laporan_persiapan_dataset.md                       # Laporan otomatis Tahap 2
│   ├── 03_laporan_training_efficientnetv2_s.md               # Laporan otomatis Tahap 3
│   ├── 04_laporan_evaluasi_dan_uji_probabilitas.md           # Laporan otomatis Tahap 4
│   ├── 05_laporan_training_resnet50.md                       # Laporan otomatis Tahap 5
│   ├── 06_laporan_evaluasi_resnet50.md                       # Laporan otomatis Tahap 6
│   ├── 07_laporan_perbandingan_efficientnetv2s_vs_resnet50.md # Laporan otomatis Tahap 7
│   ├── 08_laporan_optimasi_inferensi_tta_ensemble.md         # Laporan otomatis Tahap 8
│   ├── 09_laporan_audit_error_dan_rebalancing.md             # Laporan otomatis Tahap 9
│   ├── 10_laporan_training_efficientnetv2_s_v2.md            # Laporan otomatis Tahap 10
│   └── 11_laporan_evaluasi_akhir_dan_uji_eksternal.md        # Laporan otomatis Tahap 11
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
| **Tahap 5** | **Training Model Pembanding ResNet50** | `notebooks/05_training_resnet50.ipynb`, `configs/resnet50_config.yaml` | Bobot di `outputs/models/resnet50/`, Kurva di `outputs/evaluation/resnet50/`, Laporan `docs/05_laporan_training_resnet50.md` | `COMPLETED` |
| **Tahap 6** | **Evaluasi & Uji Probabilitas ResNet50** | `notebooks/06_evaluasi_resnet50.ipynb` | Metrik di `outputs/evaluation/resnet50/` & `results/resnet50/`, Kolase di `outputs/visualisasi/resnet50/`, Laporan `docs/06_laporan_evaluasi_resnet50.md` | `COMPLETED` |
| **Tahap 7** | **Perbandingan Adil EfficientNetV2-S vs ResNet50** | `notebooks/07_perbandingan_efficientnetv2s_vs_resnet50.ipynb` | Tabel & Grafik di `outputs/comparison/` & `results/comparison/`, Laporan `docs/07_laporan_perbandingan_efficientnetv2s_vs_resnet50.md` | `COMPLETED` |
| **Tahap 8** | **Optimasi Inferensi Tanpa Retraining (Multi-Crop TTA, Soft-Voting Ensemble EfficientNetV2-S + ResNet50, Temperature Scaling, & Ambiguity Threshold)** | `notebooks/08_optimasi_inferensi_tta_ensemble.ipynb` | Evaluasi TTA & Ensemble di `outputs/evaluation/tta_ensemble/`, Laporan `docs/08_laporan_optimasi_inferensi_tta_ensemble.md` | `COMPLETED` |
| **Tahap 9** | **Audit Kesalahan Klasifikasi, Relabeling Sampel Ambigu, & Penanganan Class Imbalance** | `notebooks/09_audit_error_dan_rebalancing_dataset.ipynb` | Artefak audit error & skema rebalancing di `outputs/audit/`, Laporan `docs/09_laporan_audit_error_dan_rebalancing.md` | `READY` |
| **Tahap 10** | **Retraining Model EfficientNetV2-S v2 (Domain-Shift Augmentation, Scale-Safe Crop, Mixup/CutMix, & Weighted Sampler)** | `configs/efficientnetv2_s_v2_config.yaml`, `notebooks/10_training_efficientnetv2_s_v2.ipynb` | Bobot di `outputs/models/efficientnetv2_s_v2/`, Kurva di `outputs/evaluation/efficientnetv2_s_v2/`, Laporan `docs/10_laporan_training_efficientnetv2_s_v2.md` | `PLANNED` |
| **Tahap 11** | **Evaluasi Komparatif (v1 vs v2 vs Ensemble+TTA) & Uji Generalisasi Citra Eksternal** | `notebooks/11_evaluasi_akhir_dan_uji_eksternal.ipynb` | Metrik komparatif & OOD di `outputs/evaluation/final_external_ood/` & `outputs/comparison/`, Laporan `docs/11_laporan_evaluasi_akhir_dan_uji_eksternal.md` | `PLANNED` |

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
- Menyimpan `best_model.pth` (Epoch 20, Val Acc **85.71%**, Val Macro F1 **85.84%**), `last_model.pth`, `training_history.csv`, dan plot kurva pelatihan.

### Tahap 4: Evaluasi Menyeluruh & Uji Probabilitas Klasifikasi (`notebooks/04_evaluasi_dan_uji_probabilitas.ipynb`)
- Menghitung metrik standar pada split `test` (`n=102`): Accuracy (**85.29%**; 87 benar, 15 salah), Macro/Weighted Precision, Recall, F1-Score (**84.59%** Macro F1), Confusion Matrix (absolut & `%`), serta kurva Multi-class ROC-AUC (**97.22%**) dan Precision-Recall (**93.48%**).
- Mengekstrak vektor probabilitas Softmax 4 kelas untuk seluruh citra uji ke `test_probabilities_detail.csv`.
- Menganalisis *Top-1 Confidence Score* (*Correct* vs *Misclassified*), *Probability Margin* ($\Delta P = P_{\text{top1}} - P_{\text{top2}}$), *Shannon Entropy* ($H = -\sum p_i \log_2 p_i$), serta *Reliability Diagram* & *Expected Calibration Error (ECE = 10.79%)*.
- Menghasilkan kolase visual prediksi (*High-Confidence True Positives*, *Low-Confidence / Ambiguous*, dan *False Positives / Error Analysis*) berdampingan dengan grafik batang horizontal probabilitas Softmax.

### Tahap 5: Training Model Pembanding ResNet50 (`notebooks/05_training_resnet50.ipynb` & `configs/resnet50_config.yaml`)
- Melatih arsitektur residual klasik `resnet50.a1_in1k` dengan konfigurasi *fair baseline* yang disamakan secara ketat terhadap `EfficientNetV2-S` (`seed: 42`, resolusi $384 \times 384$, 25 epoch, `AdamW`, *discriminative learning rate*, `CosineAnnealingLR` + *warmup* 3 epoch, `label_smoothing=0.1`, *class weights*, dan AMP).
- Menyimpan checkpoint terbaik `outputs/models/resnet50/best_model.pth` (Epoch 22, Val Acc **83.81%**, Val Macro F1 **83.15%**), `last_model.pth`, `training_history.csv`, serta laporan `docs/05_laporan_training_resnet50.md`.

### Tahap 6: Evaluasi & Uji Probabilitas ResNet50 (`notebooks/06_evaluasi_resnet50.ipynb`)
- Mengevaluasi `ResNet50` pada split `test` (`n=102`): Accuracy **82.35%** (84 benar, 18 salah), Macro F1-Score **80.19%**, Macro ROC-AUC **95.39%**, Macro PR-AUC **89.75%**, dan ECE **6.39%**.
- Menyimpan analisis probabilitas Softmax, *Reliability Diagram*, dan kolase visualisasi kesalahan ke `outputs/evaluation/resnet50/`, `outputs/visualisasi/resnet50/`, serta laporan `docs/06_laporan_evaluasi_resnet50.md`.

### Tahap 7: Perbandingan Adil EfficientNetV2-S vs ResNet50 (`notebooks/07_perbandingan_efficientnetv2s_vs_resnet50.ipynb`)
- Membandingkan kedua arsitektur secara menyeluruh dari aspek kapasitas parameter (`20.18M` vs `23.52M`), performa `valid` & `test` per kelas, kalibrasi probabilitas (ECE & Brier Score), waktu training, latensi inferensi (`batch=1` & `batch=16`), serta konsumsi puncak GPU VRAM.
- Membuktikan keunggulan `EfficientNetV2-S` pada ketepatan klasifikasi (+2.94% Test Accuracy, +4.40% Test Macro F1) dan efisiensi memori, serta mencatat komplementaritas `ResNet50` pada kelas `flora` (F1 85.25% vs 83.87%) dan kalibrasi ECE (6.39% vs 10.79%) di `docs/07_laporan_perbandingan_efficientnetv2s_vs_resnet50.md`.

### Tahap 8: Optimasi Inferensi Tanpa Retraining (Multi-Crop TTA, Soft-Voting Ensemble EfficientNetV2-S + ResNet50, Temperature Scaling, & Ambiguity Threshold) (`notebooks/08_optimasi_inferensi_tta_ensemble.ipynb`)
- **Multi-Crop / Multi-Scale Test-Time Augmentation (TTA):** Menguji inferensi multi-pandang (kombinasi *five-crop / multi-scale crop* dan *horizontal/vertical flip*) untuk mereduksi varians prediksi akibat pergeseran spasial dan skala potongan motif kain Endek tanpa melatih ulang bobot model.
- **Soft-Voting & Weighted Ensemble (`EfficientNetV2-S` + `ResNet50`):** Menggabungkan distribusi logit/probabilitas dari kedua arsitektur yang memiliki bias induktif berbeda (*Fused-MBConv/SE* vs *Bottleneck Residual*) dengan optimasi bobot $\alpha \in [0, 1]$ pada split `valid` dan evaluasi buta pada split `test`.
- **Post-hoc Temperature Scaling ($T$):** Mengoptimalkan parameter suhu tunggal $T > 0$ pada *logit* validasi ($\hat{\mathbf{p}} = \text{Softmax}(\mathbf{z} / T)$) guna menurunkan *Expected Calibration Error (ECE)* dan *Brier Score* tanpa mengubah urutan *ranking* kelas.
- **Ambiguity Rejection / Top-2 Thresholding:** Merumuskan aturan keputusan berbasis ambang batas *Confidence* ($P_{\text{top1}} < \tau_p$), *Margin* ($\Delta P < \tau_{\Delta}$), dan *Shannon Entropy* ($H > \tau_H$) untuk mendeteksi citra motif hibrida/ambigu (sebagaimana 15 sampel salah pada Tahap 4 di mana *ground-truth* berada di kandidat *Top-2*) serta menyajikan prediksi komposit *Top-1 / Top-2*.
- **Dokumentasi Otomatis:** Menyimpan artefak evaluasi ke `outputs/evaluation/tta_ensemble/` dan laporan lengkap ke `docs/08_laporan_optimasi_inferensi_tta_ensemble.md`.

### Tahap 9: Audit Kesalahan Klasifikasi, Relabeling Sampel Ambigu, & Penanganan Class Imbalance (`notebooks/09_audit_error_dan_rebalancing_dataset.ipynb`)
- **Forensik Kesalahan Klasifikasi (*Hard-Sample & Cross-Model Error Audit*):** Menginspeksi secara visual dan statistik seluruh citra yang salah diklasifikasikan oleh `EfficientNetV2-S` (15 sampel), `ResNet50` (18 sampel), maupun irisan kesalahan kedua model (*joint hard errors*) untuk membedakan antara:
  1. *True Model Blindspot* (kegagalan ekstraksi fitur tekstur/struktur motif),
  2. *Hybrid / Multi-Motif Ambiguity* (kain Endek yang secara faktual memuat gabungan ornamen `flora` + `dekoratif` atau `geometris` + `dekoratif`), dan
  3. *Annotation Noise / Mislabelled Ground-Truth* dari dataset sumber.
- **Koreksi / Relabeling Terukur & Pemetaan Sampel Ambigu:** Menyusun daftar audit terdokumentasi untuk sampel anomali/salah label serta mendefinisikan protokol penanganan sampel ambigu (dengan tetap menjaga integritas *0% data leakage* antar split `train`, `valid`, dan `test`).
- **Analisis & Penanganan *Class Imbalance*:** Mengaudit ketimpangan distribusi kelas lintas split (khususnya kelas minoritas `fauna` dan `geometris` terhadap kelas mayoritas `dekoratif`) dan merancang skema penyeimbangan distribusi pelatihan (*WeightedRandomSampler*, *effective number of samples / class-balanced loss weights*, serta *targeted oversampling*).
- **Dokumentasi Otomatis:** Menyimpan katalog visual *error audit* dan metadata *rebalancing* ke `outputs/audit/` serta menghasilkan laporan `docs/09_laporan_audit_error_dan_rebalancing.md`.

### Tahap 10: Retraining Model EfficientNetV2-S v2 (Domain-Shift Augmentation, Scale-Safe Crop, Mixup/CutMix, & Weighted Sampler) (`configs/efficientnetv2_s_v2_config.yaml` & `notebooks/10_training_efficientnetv2_s_v2.ipynb`)
- **Konfigurasi Terpusat v2 (`configs/efficientnetv2_s_v2_config.yaml`):** Mendefinisikan seluruh hyperparameter generasi ke-2 dengan tetap menjaga `seed: 42` demi reprodusibilitas eksperimen.
- **Scale-Safe Crop & Multi-Scale Training:** Mengatur rentang skala potong (`RandomResizedCrop` dengan batas skala yang aman terhadap keutuhan periodisitas pola tenun) agar struktur makro motif (`geometris` / `dekoratif`) tidak terpotong menjadi fragmen mikro yang menyerupai kelopak `flora` atau ornamen `fauna`, sekaligus melatih ketahanan terhadap variasi jarak pengambilan foto (*close-up* vs *medium shot*).
- **Domain-Shift & Photometric/Geometric Augmentation:** Menambahkan simulasi kondisi dunia nyata (*out-of-distribution*): variasi pencahayaan dan kontras bayangan lipatan kain, rotasi/perspektif ringan (`RandomAffine` / `RandomPerspective`), simulasi ketajaman/blur kamera ponsel, serta `RandomVerticalFlip` + `RandomHorizontalFlip` yang valid secara simetri tenun.
- **Regularisasi Struktural Mixup & CutMix:** Mengimplementasikan *Mixup* dan *CutMix* terukur selama pelatihan agar batas keputusan (*decision boundary*) antar motif peralihan (`dekoratif`–`flora`–`geometris`) menjadi lebih halus dan model tidak mudah *overconfident* pada latar atau warna benang tertentu.
- **Penyeimbangan Batch dengan `WeightedRandomSampler`:** Memadukan pengambilan sampel proporsional per batch dengan *regularized loss* sehingga representasi fitur kelas minoritas (`fauna`, `geometris`) dipelajari secara seimbang di setiap epoch.
- **Dokumentasi Otomatis:** Menyimpan bobot `outputs/models/efficientnetv2_s_v2/best_model.pth`, riwayat pelatihan, kurva konvergensi, dan menghasilkan laporan `docs/10_laporan_training_efficientnetv2_s_v2.md`.

### Tahap 11: Evaluasi Komparatif (v1 vs v2 vs Ensemble+TTA) & Uji Generalisasi Citra Eksternal (`notebooks/11_evaluasi_akhir_dan_uji_eksternal.ipynb`)
- **Evaluasi Komparatif Menyeluruh pada Test Set (`n=102`):** Membandingkan secara *head-to-head* metrik Accuracy, Macro/Weighted Precision, Recall, F1-Score, ROC-AUC, PR-AUC, ECE, Brier Score, dan jumlah kesalahan klasifikasi antara:
  1. `EfficientNetV2-S v1` (Baseline Tahap 3–4),
  2. `ResNet50` (Pembanding Tahap 5–6),
  3. `Ensemble + Multi-Crop TTA + Temperature Scaling` (Optimasi Inferensi Tahap 8), dan
  4. `EfficientNetV2-S v2` ( dengan dan tanpa TTA / Ensemble — Tahap 10).
- **Uji Generalisasi pada Citra Kain Endek Eksternal (*Out-of-Distribution / In-the-Wild Test*):** Menguji seluruh varian model pada kumpulan citra kain Endek eksternal di luar dataset sumber untuk mengukur ketahanan nyata terhadap *domain shift* (perbedaan perangkat kamera, pencahayaan ruangan/luar ruang, kemiringan orientasi kain, dan skala jarak).
- **Analisis Probabilitas, Grad-CAM / Atensi Spasial & Kesimpulan Akhir:** Memvisualisasikan perubahan distribusi keyakinan Softmax, perbaikan pada 15 sampel uji yang sebelumnya salah, serta menyusun rekomendasi arsitektur siap pakai (*deployment-ready pipeline*).
- **Dokumentasi Otomatis:** Menyimpan seluruh tabel komparasi dan kolase uji eksternal ke `outputs/evaluation/final_external_ood/` & `outputs/comparison/`, serta menuliskan laporan paripurna ke `docs/11_laporan_evaluasi_akhir_dan_uji_eksternal.md`.
