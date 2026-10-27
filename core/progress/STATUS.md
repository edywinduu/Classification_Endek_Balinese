# STATUS PELACAKAN PIPELINE KLASIFIKASI ENDEK (EfficientNetV2-S & ResNet50)

**Terakhir Diperbarui:** 2026-10-26  
**Arsitektur Utama:** `tf_efficientnetv2_s.in21k_ft_in1k` (`timm`)  
**Arsitektur Pembanding:** `resnet50.a1_in1k` (`timm`)  
**Resolusi Input:** `384x384`  
**Random Seed:** `42`

---

## Ringkasan Status Tahapan

| Tahap | Deskripsi Tahapan | File Utama | Status | Catatan / Hasil |
| :---: | :--- | :--- | :---: | :--- |
| **Tahap 0** | Pembuatan `ROADMAP.md` & Konfigurasi Terpusat | `ROADMAP.md`, `docs/ROADMAP_KLASIFIKASI.md`, `configs/efficientnetv2_s_config.yaml`, `configs/resnet50_config.yaml` | `COMPLETED` | Struktur direktori, roadmap, dan konfigurasi YAML untuk kedua model selesai dibuat dan tervalidasi. |
| **Tahap 1** | Audit Dataset & Pembuktian Klasifikasi | `notebooks/01_audit_dataset_voc.ipynb`, `docs/01_laporan_audit_dataset.md` | `COMPLETED` | 1.167 pasangan `.jpg`/`.xml` valid (0 orphan, 0 corrupt), 100% single-label, mean Area Ratio 99.66%, 0% data leakage. |
| **Tahap 2** | Konversi & Persiapan Dataset Klasifikasi | `notebooks/02_persiapan_dataset_klasifikasi.ipynb`, `docs/02_laporan_persiapan_dataset.md` | `COMPLETED` | 1.167 citra tersusun di `outputs/dataset_classification/` (mode `whole_image`), pipeline `384x384` & sample grid tervalidasi. |
| **Tahap 3** | Training Model EfficientNetV2-S | `notebooks/03_training_efficientnetv2_s.ipynb`, `docs/03_laporan_training_efficientnetv2_s.md` | `COMPLETED` | `tf_efficientnetv2_s.in21k_ft_in1k` dilatih 25 epoch; Best Epoch 20 mencapai Val Acc **85.71%** & Val Macro F1 **85.84%**. |
| **Tahap 4** | Evaluasi Menyeluruh & Uji Probabilitas (`EfficientNetV2-S`) | `notebooks/04_evaluasi_dan_uji_probabilitas.ipynb`, `docs/04_laporan_evaluasi_dan_uji_probabilitas.md` | `COMPLETED` | Test Acc **85.29%**, Macro F1 **84.59%**, Macro ROC-AUC **97.22%**, ECE **10.79%**, seluruh kolase & CSV probabilitas selesai. |
| **Tahap 5** | Integrasi & Training Model Pembanding `ResNet50` | `notebooks/05_training_resnet50.ipynb`, `configs/resnet50_config.yaml` | `READY TO TRAIN` | Inisialisasi DataLoader, verifikasi 0% leakage, uji forward pass `[4, 4]`, & model `resnet50.a1_in1k` (23.52M param) siap dilatih di Sel 4. |
| **Tahap 6** | Evaluasi Menyeluruh & Uji Probabilitas (`ResNet50`) | `notebooks/06_evaluasi_resnet50.ipynb`, `docs/06_laporan_evaluasi_resnet50.md` | `READY` | Notebook evaluasi ResNet50 siap dijalankan setelah training Tahap 5 selesai. |
| **Tahap 7** | Perbandingan Adil `EfficientNetV2-S` vs `ResNet50` | `notebooks/07_perbandingan_efficientnetv2s_vs_resnet50.ipynb`, `docs/07_laporan_perbandingan_efficientnetv2s_vs_resnet50.md` | `READY` | Notebook perbandingan metrik, kurva, confusion matrix, dan latensi siap dijalankan setelah Tahap 5 & 6 selesai. |
