# STATUS PROGRES EKSEKUSI PIPELINE KLASIFIKASI ENDEK BALI

**Terakhir Diperbarui:** 2 November 2026  
**Paradigma Pipeline:** Pure Single-Label Image Classification (`EfficientNetV2-S` & `ResNet50`) $\rightarrow$ **Fase Optimasi & Generalisasi (Tahap 8 – Tahap 11)**  
**Aturan Arsitektur:** Pure Notebooks Execution (`.ipynb`), Automated Markdown Documentation (`docs/`), Centralized Configuration (`configs/`, `seed: 42`)

---

## 1. Tabel Pelacakan Status Tahapan (Tahap 0 – Tahap 11)

| Tahap | Nama Tahapan | Notebook / Konfigurasi Utama | Laporan & Output Utama | Status |
| :---: | :--- | :--- | :--- | :---: |
| **Tahap 0** | **Inisialisasi Roadmap & Konfigurasi** | `ROADMAP.md`, `configs/efficientnetv2_s_config.yaml` | `docs/ROADMAP_KLASIFIKASI.md`, `progress/STATUS.md` | `COMPLETED` |
| **Tahap 1** | **Audit Dataset & Pembuktian Klasifikasi** | `notebooks/01_audit_dataset_voc.ipynb` | `outputs/audit/`, `docs/01_laporan_audit_dataset.md` | `COMPLETED` |
| **Tahap 2** | **Konversi & Persiapan Dataset Klasifikasi** | `notebooks/02_persiapan_dataset_klasifikasi.ipynb` | `outputs/dataset_classification/`, `docs/02_laporan_persiapan_dataset.md` | `COMPLETED` |
| **Tahap 3** | **Training Model EfficientNetV2-S** | `notebooks/03_training_efficientnetv2_s.ipynb` | `outputs/models/efficientnetv2_s/`, `docs/03_laporan_training_efficientnetv2_s.md` | `COMPLETED` |
| **Tahap 4** | **Evaluasi Menyeluruh & Uji Probabilitas** | `notebooks/04_evaluasi_dan_uji_probabilitas.ipynb` | `outputs/evaluation/efficientnetv2_s/`, `docs/04_laporan_evaluasi_dan_uji_probabilitas.md` | `COMPLETED` |
| **Tahap 5** | **Training Model Pembanding ResNet50** | `notebooks/05_training_resnet50.ipynb`, `configs/resnet50_config.yaml` | `outputs/models/resnet50/`, `docs/05_laporan_training_resnet50.md` | `COMPLETED` |
| **Tahap 6** | **Evaluasi & Uji Probabilitas ResNet50** | `notebooks/06_evaluasi_resnet50.ipynb` | `outputs/evaluation/resnet50/`, `docs/06_laporan_evaluasi_resnet50.md` | `COMPLETED` |
| **Tahap 7** | **Perbandingan Adil EfficientNetV2-S vs ResNet50** | `notebooks/07_perbandingan_efficientnetv2s_vs_resnet50.ipynb` | `outputs/comparison/`, `docs/07_laporan_perbandingan_efficientnetv2s_vs_resnet50.md` | `COMPLETED` |
| **Tahap 8** | **Optimasi Inferensi Tanpa Retraining (Multi-Crop TTA, Soft-Voting Ensemble EfficientNetV2-S + ResNet50, Temperature Scaling, & Ambiguity Threshold)** | `notebooks/08_optimasi_inferensi_tta_ensemble.ipynb` | `outputs/evaluation/tta_ensemble/`, `docs/08_laporan_optimasi_inferensi_tta_ensemble.md` | `COMPLETED` |
| **Tahap 9** | **Audit Kesalahan Klasifikasi, Relabeling Sampel Ambigu, & Penanganan Class Imbalance** | `notebooks/09_audit_error_dan_rebalancing_dataset.ipynb` | `outputs/audit/`, `docs/09_laporan_audit_error_dan_rebalancing.md` | `PLANNED` |
| **Tahap 10** | **Retraining Model EfficientNetV2-S v2 (Domain-Shift Augmentation, Scale-Safe Crop, Mixup/CutMix, & Weighted Sampler)** | `configs/efficientnetv2_s_v2_config.yaml`, `notebooks/10_training_efficientnetv2_s_v2.ipynb` | `outputs/models/efficientnetv2_s_v2/`, `docs/10_laporan_training_efficientnetv2_s_v2.md` | `PLANNED` |
| **Tahap 11** | **Evaluasi Komparatif (v1 vs v2 vs Ensemble+TTA) & Uji Generalisasi Citra Eksternal** | `notebooks/11_evaluasi_akhir_dan_uji_eksternal.ipynb` | `outputs/evaluation/final_external_ood/`, `docs/11_laporan_evaluasi_akhir_dan_uji_eksternal.md` | `PLANNED` |

---

## 2. Ringkasan Capaian Tahap 0 – Tahap 7 (`COMPLETED`)

1. **Tahap 0 – Inisialisasi Roadmap & Konfigurasi (`COMPLETED`):**
   - Peta jalan utama (`ROADMAP.md`, `docs/ROADMAP_KLASIFIKASI.md`) dan konfigurasi terpusat (`configs/efficientnetv2_s_config.yaml` dengan `seed: 42`) berhasil disusun.
2. **Tahap 1 – Audit Dataset & Pembuktian Klasifikasi (`COMPLETED`):**
   - Terverifikasi **1.167 pasangan `.jpg` & `.xml`** (`train`: 960, `valid`: 105, `test`: 102) bebas *orphan* dan *corrupt*, resolusi seragam $640 \times 640$, 100% *pure single-label*, rata-rata $\text{Area Ratio} = 99.66\%$, dan **0.00% data leakage** antar split.
3. **Tahap 2 – Konversi & Persiapan Dataset Klasifikasi (`COMPLETED`):**
   - Dataset berhasil dikonversi ke struktur `torchvision.datasets.ImageFolder` (`outputs/dataset_classification/`) dengan mode aktif `whole_image` dan koreksi otoritatif 4 file berdasarkan tag `<name>` XML.
4. **Tahap 3 – Training Model EfficientNetV2-S (`COMPLETED`):**
   - Backbone `tf_efficientnetv2_s.in21k_ft_in1k` dilatih 25 epoch ($384 \times 384$, AMP). Checkpoint terbaik pada **Epoch 20** mencapai **Validation Accuracy 85.71%** dan **Validation Macro F1 85.84%** (`20.18M` parameter, durasi `807.9s`).
5. **Tahap 4 – Evaluasi Menyeluruh & Uji Probabilitas EfficientNetV2-S (`COMPLETED`):**
   - Pada split `test` (`n=102`), model mencapai **Test Accuracy 85.29%** (87 benar, **15 salah**), **Macro F1 84.59%**, **Weighted F1 85.26%**, **Macro ROC-AUC 97.22%**, **Macro PR-AUC 93.48%**, **ECE 10.79%**, dan **Brier Score 0.2113**.
6. **Tahap 5 – Training Model Pembanding ResNet50 (`COMPLETED`):**
   - Backbone `resnet50.a1_in1k` dilatih dengan hyperparameter setara ($384 \times 384$, 25 epoch, `seed: 42`). Checkpoint terbaik pada **Epoch 22** mencapai **Validation Accuracy 83.81%** dan **Validation Macro F1 83.15%** (`23.52M` parameter, durasi `868.4s`).
7. **Tahap 6 – Evaluasi & Uji Probabilitas ResNet50 (`COMPLETED`):**
   - Pada split `test` (`n=102`), `ResNet50` menghasilkan **Test Accuracy 82.35%** (84 benar, **18 salah**), **Macro F1 80.19%**, **Macro ROC-AUC 95.39%**, **Macro PR-AUC 89.75%**, serta kalibrasi **ECE 6.39%** dan **Brier Score 0.2544**.
8. **Tahap 7 – Perbandingan Adil EfficientNetV2-S vs ResNet50 (`COMPLETED`):**
   - `EfficientNetV2-S` unggul secara konsisten pada akurasi uji (`+2.94%`), Macro F1 (`+4.40%`), parameter lebih ringan (`-3.34M`), dan VRAM lebih hemat (`-166.41 MB`), sementara `ResNet50` memiliki keunggulan spesifik pada F1 kelas `flora` (`85.25%` vs `83.87%`) dan nilai ECE (`6.39%` vs `10.79%`).

---

## 3. Fokus Fase Optimasi & Generalisasi (Tahap 8 – Tahap 11)

Fase ini dirancang untuk menjawab dua tantangan utama pasca-Tahap 7, yaitu **15 kesalahan klasifikasi dari 102 citra uji** pada `EfficientNetV2-S` serta **penurunan akurasi pada pengujian citra kain Endek eksternal (*out-of-distribution*)**:

- **Tahap 8 (`COMPLETED`):** Optimasi Inferensi mencapai Test Accuracy **88.24%** (Macro F1 **86.79%**, ECE **9.13%**, menangkap **12/15** error awal dengan Ambiguity Filter) — Optimasi Inferensi Tanpa Retraining (Multi-Crop TTA, Soft-Voting Ensemble EfficientNetV2-S + ResNet50, Temperature Scaling, & Ambiguity Threshold) $\rightarrow$ `notebooks/08_optimasi_inferensi_tta_ensemble.ipynb` $\rightarrow$ Laporan: `docs/08_laporan_optimasi_inferensi_tta_ensemble.md`.
- **Tahap 9 (`PLANNED`):** Audit Kesalahan Klasifikasi, Relabeling Sampel Ambigu, & Penanganan Class Imbalance $\rightarrow$ `notebooks/09_audit_error_dan_rebalancing_dataset.ipynb` $\rightarrow$ Laporan: `docs/09_laporan_audit_error_dan_rebalancing.md`.
- **Tahap 10 (`PLANNED`):** Retraining Model EfficientNetV2-S v2 (Domain-Shift Augmentation, Scale-Safe Crop, Mixup/CutMix, & Weighted Sampler) $\rightarrow$ `configs/efficientnetv2_s_v2_config.yaml` & `notebooks/10_training_efficientnetv2_s_v2.ipynb` $\rightarrow$ Laporan: `docs/10_laporan_training_efficientnetv2_s_v2.md`.
- **Tahap 11 (`PLANNED`):** Evaluasi Komparatif (v1 vs v2 vs Ensemble+TTA) & Uji Generalisasi Citra Eksternal $\rightarrow$ `notebooks/11_evaluasi_akhir_dan_uji_eksternal.ipynb` $\rightarrow$ Laporan: `docs/11_laporan_evaluasi_akhir_dan_uji_eksternal.md`.
