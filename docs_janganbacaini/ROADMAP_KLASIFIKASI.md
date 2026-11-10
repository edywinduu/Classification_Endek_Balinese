# ROADMAP KLASIFIKASI: Transisi Pipeline ke Pure Single-Label Image Classification & Fase Optimasi Generalisasi (EfficientNetV2-S & ResNet50)

## 1. Tujuan & Rasional Transisi
Dokumen ini merinci arsitektur dan rencana eksekusi transisi pipeline proyek Pengolahan Citra Digital (PCD) dari paradigma **Object Detection (YOLO)** menjadi **Pure Single-Label Image Classification menggunakan EfficientNetV2-S** (beserta model pembanding **ResNet50**), serta kelanjutan pengembangan menuju **Fase Optimasi & Generalisasi (Tahap 8 s/d Tahap 11)**.

### Mengapa Beralih dari Object Detection ke Pure Image Classification?
1. **Bukti Empiris Struktur Dataset (`Endek Dataset Anoted-Single.v1-v1-single-anotation.voc`):**
   - Walaupun dataset awal memiliki anotasi berformat Pascal VOC (`.xml`), setiap citra pada dasarnya merepresentasikan **satu entitas motif kain tenun Endek tunggal** dalam 4 kelas: `dekoratif`, `fauna`, `flora`, dan `geometris`.
   - Rasio luas *bounding box* terhadap kanvas citra utuh ($\text{Area Ratio} = \frac{w_{\text{box}} \times h_{\text{box}}}{W_{\text{img}} \times H_{\text{img}}}$) mendekati $1.0$ (rata-rata $99.66\%$, mencakup hampir seluruh bidang gambar).
2. **Keunggulan Arsitektur Klasifikasi Murni (`EfficientNetV2-S` & `ResNet50`):**
   - Tidak membuang kapasitas gradien pada *bounding box regression* ($\text{CIoU} / \text{DFL}$).
   - Resolusi input $384 \times 384$ piksel yang dipadukan dengan blok *Fused-MBConv* (tahap awal) dan *MBConv* + *Squeeze-and-Excitation* (tahap dalam) sangat efektif menangkap detail benang pakan/lungsin serta pola geometris dan organik khas kain Endek Bali.
   - Menghasilkan distribusi probabilitas Softmax $\mathbf{p} = [P(\text{dekoratif}), P(\text{fauna}), P(\text{flora}), P(\text{geometris})]$ yang terkalibrasi dan dapat diuji tingkat keyakinan (*confidence*), *margin*, maupun entropinya (*Shannon Entropy*).

### Mengapa Diperlukan Fase Optimasi & Generalisasi (Tahap 8 – Tahap 11)?
1. **Resolusi 15 Kesalahan Klasifikasi pada Split `test` (`EfficientNetV2-S`):**
   - Pada evaluasi Tahap 4 dan komparasi Tahap 7, `EfficientNetV2-S` meraih **85.29% Test Accuracy** (87 benar, **15 salah dari 102 citra uji**) dan **84.59% Macro F1**, mengungguli `ResNet50` (**82.35% Test Accuracy**, 18 salah).
   - Analisis mendalam terhadap ke-15 kesalahan tersebut menunjukkan bahwa sebagian besar kesalahan terjadi pada kain dengan motif peralihan/hibrida (di mana label *ground-truth* berada di posisi *Top-2* dengan *margin* $\Delta P$ tipis dan *Shannon Entropy* tinggi), ditambah efek *class imbalance* (`fauna` hanya 11 citra uji) serta potensi komplementaritas antara `EfficientNetV2-S` dan `ResNet50` (yang lebih unggul pada kelas `flora` dan kalibrasi ECE **6.39%**).
2. **Penanganan Penurunan Akurasi pada Citra Eksternal (*Out-of-Distribution / Domain Shift*):**
   - Saat diuji menggunakan foto kain Endek dari luar dataset (*in-the-wild*), model mengalami penurunan akurasi karena perbedaan distribusi pencahayaan, skala jarak pemotretan, lipatan permukaan kain, dan variasi latar.
   - Oleh sebab itu, dirancang strategi dua lapis: **(a) Optimasi Inferensi Tanpa Retraining (Tahap 8)** melalui *Multi-Crop TTA*, *Soft-Voting Ensemble*, *Temperature Scaling*, dan *Ambiguity Threshold*; serta **(b) Perbaikan Berbasis Data & Retraining v2 (Tahap 9 – Tahap 11)** melalui audit error, *relabeling* sampel ambigu, penanganan *class imbalance*, pelatihan **EfficientNetV2-S v2** (*Domain-Shift Augmentation*, *Scale-Safe Crop*, *Mixup/CutMix*, *Weighted Sampler*), dan uji generalisasi citra eksternal.

---

## 2. Tata Kelola Arsitektur (Strict Architectural Rules)
1. **Pure Notebooks Execution (`.ipynb` Only):**
   - Seluruh tahapan (Tahap 1 s/d Tahap 11) diimplementasikan di dalam `notebooks/*.ipynb`.
   - Tidak menggunakan script `.py` terpisah untuk pipeline utama.
   - Setiap notebook dieksekusi penuh (`jupyter nbconvert --to notebook --execute --inplace`) sehingga seluruh output sel (log, tabel, dan grafik) tersimpan permanen di dalam file `.ipynb`.
2. **Automated Markdown Documentation (`docs/`):**
   - Sel penutup di setiap notebook secara otomatis menulis laporan Markdown (`.md`) ke folder `docs/` menggunakan metrik aktual dari variabel eksekusi notebook, lengkap dengan tautan relatif ke plot di `outputs/`.
3. **Centralized Configuration & Progress Tracking (`configs/` & `progress/`):**
   - Konfigurasi terpusat disimpan di `configs/efficientnetv2_s_config.yaml`, `configs/resnet50_config.yaml`, dan `configs/efficientnetv2_s_v2_config.yaml` dengan reproduktibilitas ketat (`seed: 42`).
   - Log perkembangan setiap tahap diperbarui di `progress/STATUS.md`.

---

## 3. Pemetaan Struktur Direktori & Artefak

| Direktori / File | Fungsi Utama |
| :--- | :--- |
| `Endek Dataset Anoted-Single.v1-v1-single-anotation.voc/` | Sumber dataset mentah (`train/`, `valid/`, `test/` berisi `.jpg` & `.xml`) — **READ-ONLY** |
| `configs/efficientnetv2_s_config.yaml` | Pusat konfigurasi path, daftar kelas, opsi ekstraksi (`whole_image` / `bbox_crop`), dan hyperparameter EfficientNetV2-S v1 (`seed: 42`) |
| `configs/resnet50_config.yaml` | Pusat konfigurasi dan hyperparameter model pembanding ResNet50 (`seed: 42`) |
| `configs/efficientnetv2_s_v2_config.yaml` | Pusat konfigurasi dan hyperparameter retraining EfficientNetV2-S v2 (`seed: 42`) |
| `notebooks/01_audit_dataset_voc.ipynb` | Notebook Tahap 1: Audit pasangan file, konsistensi kelas, jumlah objek, Area Ratio, dan data leakage |
| `notebooks/02_persiapan_dataset_klasifikasi.ipynb` | Notebook Tahap 2: Konversi ke `ImageFolder` (`whole_image` / `bbox_crop`) & visualisasi grid augmentasi |
| `notebooks/03_training_efficientnetv2_s.ipynb` | Notebook Tahap 3: Training `tf_efficientnetv2_s.in21k_ft_in1k` v1 dengan AMP, Cosine Warmup, & Class Weights |
| `notebooks/04_evaluasi_dan_uji_probabilitas.ipynb` | Notebook Tahap 4: Evaluasi metrik test set, analisis distribusi probabilitas Softmax, ECE, Entropy, & kolase |
| `notebooks/05_training_resnet50.ipynb` | Notebook Tahap 5: Training model pembanding `resnet50.a1_in1k` pada kondisi baseline yang setara |
| `notebooks/06_evaluasi_resnet50.ipynb` | Notebook Tahap 6: Evaluasi menyeluruh & uji probabilitas Softmax pada model ResNet50 |
| `notebooks/07_perbandingan_efficientnetv2s_vs_resnet50.ipynb` | Notebook Tahap 7: Eksperimen perbandingan adil `EfficientNetV2-S` vs `ResNet50` |
| `notebooks/08_optimasi_inferensi_tta_ensemble.ipynb` | Notebook Tahap 8: Optimasi inferensi tanpa retraining (Multi-Crop TTA, Soft-Voting Ensemble, Temperature Scaling, & Ambiguity Threshold) |
| `notebooks/09_audit_error_dan_rebalancing_dataset.ipynb` | Notebook Tahap 9: Audit kesalahan klasifikasi, relabeling sampel ambigu, & penanganan class imbalance |
| `notebooks/10_training_efficientnetv2_s_v2.ipynb` | Notebook Tahap 10: Retraining EfficientNetV2-S v2 (Domain-Shift Augmentation, Scale-Safe Crop, Mixup/CutMix, & Weighted Sampler) |
| `notebooks/11_evaluasi_akhir_dan_uji_eksternal.ipynb` | Notebook Tahap 11: Evaluasi komparatif (v1 vs v2 vs Ensemble+TTA) & uji generalisasi citra eksternal |
| `outputs/audit/` | Grafik distribusi kelas, resolusi, Area Ratio, tabel CSV audit awal, serta artefak audit error & rebalancing Tahap 9 |
| `outputs/dataset_classification/` | Dataset klasifikasi standar (`train/`, `valid/`, `test/` $\rightarrow$ 4 sub-folder kelas) |
| `outputs/models/{efficientnetv2_s,resnet50,efficientnetv2_s_v2}/` | Bobot `best_model.pth`, `last_model.pth`, dan `training_history.csv` untuk masing-masing model |
| `outputs/evaluation/` | Kurva training, Confusion Matrix, ROC/PR, CSV probabilitas, kalibrasi ECE, hasil TTA/Ensemble, dan evaluasi citra eksternal |
| `outputs/comparison/` | Tabel dan grafik perbandingan komprehensif antar arsitektur dan antar versi (v1 vs v2 vs Ensemble+TTA) |
| `outputs/visualisasi/` | Sample grid dataset, kolase gambar uji dengan horizontal bar chart probabilitas, dan visualisasi citra eksternal |
| `docs/` | Laporan Markdown otomatis untuk setiap tahapan (`01` s/d `11`) |
| `progress/STATUS.md` | Pencatatan status penyelesaian seluruh tahapan proyek (`Tahap 0` s/d `Tahap 11`) |

---

## 4. Tabel Rencana Eksekusi Bertahap (Tahap 0 – Tahap 11)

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

## 5. Rincian Teknis Fase Optimasi & Generalisasi (Tahap 8 – Tahap 11)

### Tahap 8: Optimasi Inferensi Tanpa Retraining (`notebooks/08_optimasi_inferensi_tta_ensemble.ipynb`)
- **Multi-Crop Test-Time Augmentation (TTA):** Mengagregasi prediksi dari beberapa potongan spasial (*central crop*, *corner crops*, *multi-scale*) dan cerminan horizontal/vertikal pada saat inferensi untuk menstabilkan prediksi terhadap pergeseran posisi motif tenun.
- **Soft-Voting Ensemble (`EfficientNetV2-S` + `ResNet50`):** Mengombinasikan probabilitas terkalibrasi dari `EfficientNetV2-S` (unggul pada `dekoratif`, `fauna`, `geometris`) dan `ResNet50` (unggul pada `flora` dan ECE rendah) dengan bobot optimal yang dicari pada split `valid`.
- **Temperature Scaling ($T$):** Menyelaraskan tingkat keyakinan (*confidence*) model menggunakan faktor skala suhu $T$ pada logit sebelum Softmax guna menekan *Expected Calibration Error (ECE)*.
- **Ambiguity Threshold & Top-2 Decision Rule:** Mengidentifikasi sampel bermargin sempit ($\Delta P = P_{\text{top1}} - P_{\text{top2}} < \tau_{\Delta}$) atau berentropi tinggi ($H > \tau_H$) sebagai motif peralihan/ambigu sehingga sistem dapat menyertakan kandidat *Top-2* secara informatif.
- **Laporan Otomatis:** `docs/08_laporan_optimasi_inferensi_tta_ensemble.md`.

### Tahap 9: Audit Kesalahan Klasifikasi, Relabeling Sampel Ambigu, & Penanganan Class Imbalance (`notebooks/09_audit_error_dan_rebalancing_dataset.ipynb`)
- **Audit Forensik 15 Kesalahan `EfficientNetV2-S` & 18 Kesalahan `ResNet50`:** Mengelompokkan sampel gagal ke dalam kategori *visual ambiguity* (motif campuran), *scale/crop sensitivity*, atau *label noise* pada anotasi asal.
- **Relabeling & Penandaan Sampel Ambigu:** Memverifikasi konsistensi label antar citra yang berasal dari kain/motif serupa dan mendokumentasikan revisi label atau *soft-target* tanpa melanggar batas pemisahan split (*0% leakage*).
- **Strategi Penanganan *Class Imbalance*:** Merumuskan bobot sampel dan skema *oversampling* terarah untuk mengatasi minimnya proporsi kelas `fauna` (17.31% total dataset; 10.78% pada `test`) dan `geometris` (18.34% total dataset).
- **Laporan Otomatis:** `docs/09_laporan_audit_error_dan_rebalancing.md`.

### Tahap 10: Retraining Model EfficientNetV2-S v2 (`configs/efficientnetv2_s_v2_config.yaml` & `notebooks/10_training_efficientnetv2_s_v2.ipynb`)
- **Konfigurasi Reprodusibel (`seed: 42`):** Menyimpan parameter pelatihan generasi ke-2 di `configs/efficientnetv2_s_v2_config.yaml`.
- **Domain-Shift Augmentation & Scale-Safe Crop:** Menerapkan batas skala *crop* yang menjaga struktur periodik motif tenun tetap utuh, dikombinasikan dengan augmentasi fotometrik/geometrik (pencahayaan tidak merata, perubahan kontras/saturasi, rotasi/afinitas ringan, *blur* kamera) untuk meniru foto dunia nyata (*out-of-distribution*).
- **Mixup / CutMix & Weighted Sampler:** Mengaktifkan regularisasi komposisi antarcitra (*Mixup/CutMix*) guna memperkuat batas keputusan pada motif hibrida serta `WeightedRandomSampler` untuk memastikan keseimbangan kelas di setiap *mini-batch*.
- **Laporan Otomatis:** `docs/10_laporan_training_efficientnetv2_s_v2.md`.

### Tahap 11: Evaluasi Komparatif (v1 vs v2 vs Ensemble+TTA) & Uji Generalisasi Citra Eksternal (`notebooks/11_evaluasi_akhir_dan_uji_eksternal.ipynb`)
- **Komparasi Multi-Generasi pada Split `test` (`n=102`):** Mengevaluasi peningkatan akurasi, Macro F1, ROC-AUC, PR-AUC, ECE, dan pengurangan jumlah kesalahan dari 15 sampel pada `EfficientNetV2-S v1` dibandingkan `Ensemble+TTA` dan `EfficientNetV2-S v2`.
- **Uji Generalisasi Citra Eksternal (*Out-of-Distribution*):** Menguji ketahanan model pada citra kain Endek eksternal di luar dataset Roboflow beserta analisis distribusi *confidence*, *margin*, dan *Shannon Entropy*.
- **Laporan Otomatis:** `docs/11_laporan_evaluasi_akhir_dan_uji_eksternal.md`.

---

## 6. Alur Tahapan Eksekusi

```mermaid
flowchart TD
    T0["TAHAP 0: ROADMAP & Config\n(configs/efficientnetv2_s_config.yaml)"] --> T1["TAHAP 1: Audit Dataset VOC\n(notebooks/01_audit_dataset_voc.ipynb)"]
    T1 --> |"Bukti Single-Annotation,\nArea Ratio & 0% Leakage"| T2["TAHAP 2: Persiapan Dataset ImageFolder\n(notebooks/02_persiapan_dataset_klasifikasi.ipynb)"]
    T2 --> |"Dataset Klasifikasi 4 Kelas\n& Sample Grid 384x384"| T3["TAHAP 3: Training EfficientNetV2-S v1\n(notebooks/03_training_efficientnetv2_s.ipynb)"]
    T2 --> |"Baseline Setara 384x384"| T5["TAHAP 5: Training ResNet50\n(notebooks/05_training_resnet50.ipynb)"]
    T3 --> |"best_model.pth (Val Acc 85.71%)"| T4["TAHAP 4: Evaluasi EfficientNetV2-S v1\n(notebooks/04_evaluasi_dan_uji_probabilitas.ipynb)"]
    T5 --> |"best_model.pth (Val Acc 83.81%)"| T6["TAHAP 6: Evaluasi ResNet50\n(notebooks/06_evaluasi_resnet50.ipynb)"]
    T4 --> |"Test Acc 85.29% (15 Error)"| T7["TAHAP 7: Perbandingan EfficientNetV2-S vs ResNet50\n(notebooks/07_perbandingan_efficientnetv2s_vs_resnet50.ipynb)"]
    T6 --> |"Test Acc 82.35% (18 Error)"| T7
    T7 --> |"Fase Optimasi & Generalisasi"| T8["TAHAP 8: Optimasi Inferensi Tanpa Retraining\n(Multi-Crop TTA, Ensemble, Temp Scaling & Threshold)\n(notebooks/08_optimasi_inferensi_tta_ensemble.ipynb)"]
    T8 --> T9["TAHAP 9: Audit Error, Relabeling Ambigu & Rebalancing\n(notebooks/09_audit_error_dan_rebalancing_dataset.ipynb)"]
    T9 --> |"Dataset Terkurasi & Config v2"| T10["TAHAP 10: Retraining EfficientNetV2-S v2\n(Domain-Shift Aug, Scale-Safe Crop, Mixup/CutMix, Weighted Sampler)\n(notebooks/10_training_efficientnetv2_s_v2.ipynb)"]
    T8 --> T11["TAHAP 11: Evaluasi Komparatif (v1 vs v2 vs Ensemble+TTA)\n& Uji Generalisasi Citra Eksternal\n(notebooks/11_evaluasi_akhir_dan_uji_eksternal.ipynb)"]
    T10 --> T11
```
