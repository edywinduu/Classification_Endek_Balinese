# ROADMAP KLASIFIKASI: Transisi Pipeline ke Pure Single-Label Image Classification (EfficientNetV2-S)

## 1. Tujuan & Rasional Transisi
Dokumen ini merinci arsitektur dan rencana eksekusi transisi pipeline proyek Pengolahan Citra Digital (PCD) dari paradigma **Object Detection (YOLO)** menjadi **Pure Single-Label Image Classification menggunakan EfficientNetV2-S**.

### Mengapa Beralih dari Object Detection ke Pure Image Classification?
1. **Bukti Empiris Struktur Dataset (`Endek Dataset Anoted-Single.v1-v1-single-anotation.voc`):**
   - Walaupun dataset awal memiliki anotasi berformat Pascal VOC (`.xml`), setiap citra pada dasarnya merepresentasikan **satu entitas motif kain tenun Endek tunggal** dalam 4 kelas: `dekoratif`, `fauna`, `flora`, dan `geometris`.
   - Rasio luas *bounding box* terhadap kanvas citra utuh ($\text{Area Ratio} = \frac{w_{\text{box}} \times h_{\text{box}}}{W_{\text{img}} \times H_{\text{img}}}$) mendekati $1.0$ (mencakup hampir seluruh bidang gambar).
2. **Keunggulan Arsitektur Klasifikasi Murni (`EfficientNetV2-S`):**
   - Tidak membuang kapasitas gradien pada *bounding box regression* ($\text{CIoU} / \text{DFL}$).
   - Resolusi input $384 \times 384$ piksel yang dipadukan dengan blok *Fused-MBConv* (tahap awal) dan *MBConv* + *Squeeze-and-Excitation* (tahap dalam) sangat efektif menangkap detail benang pakan/lungsin serta pola geometris dan organik khas kain Endek Bali.
   - Menghasilkan distribusi probabilitas Softmax $\mathbf{p} = [P(\text{dekoratif}), P(\text{fauna}), P(\text{flora}), P(\text{geometris})]$ yang terkalibrasi dan dapat diuji tingkat keyakinan (*confidence*), *margin*, maupun entropinya (*Shannon Entropy*).

---

## 2. Tata Kelola Arsitektur (Strict Architectural Rules)
1. **Pure Notebooks Execution (`.ipynb` Only):**
   - Seluruh tahapan (Audit, Persiapan Dataset, Training, Evaluasi & Uji Probabilitas) diimplementasikan di dalam `notebooks/*.ipynb`.
   - Tidak menggunakan script `.py` terpisah untuk pipeline utama.
   - Setiap notebook dieksekusi penuh (`jupyter nbconvert --to notebook --execute --inplace`) sehingga seluruh output sel (log, tabel, dan grafik) tersimpan permanen di dalam file `.ipynb`.
2. **Automated Markdown Documentation (`docs/`):**
   - Sel penutup di setiap notebook secara otomatis menulis laporan Markdown (`.md`) ke folder `docs/` menggunakan metrik aktual dari variabel eksekusi notebook, lengkap dengan tautan relatif ke plot di `outputs/`.
3. **Centralized Configuration & Progress Tracking (`configs/` & `progress/`):**
   - Konfigurasi terpusat disimpan di `configs/efficientnetv2_s_config.yaml` (`seed: 42`).
   - Log perkembangan setiap tahap diperbarui di `progress/STATUS.md`.

---

## 3. Pemetaan Struktur Direktori & Artefak

| Direktori / File | Fungsi Utama |
| :--- | :--- |
| `Endek Dataset Anoted-Single.v1-v1-single-anotation.voc/` | Sumber dataset mentah (`train/`, `valid/`, `test/` berisi `.jpg` & `.xml`) — **READ-ONLY** |
| `configs/efficientnetv2_s_config.yaml` | Pusat konfigurasi path, daftar kelas, opsi ekstraksi (`whole_image` / `bbox_crop`), dan hyperparameter |
| `notebooks/01_audit_dataset_voc.ipynb` | Notebook Tahap 1: Audit pasangan file, konsistensi kelas, jumlah objek, Area Ratio, dan data leakage |
| `notebooks/02_persiapan_dataset_klasifikasi.ipynb` | Notebook Tahap 2: Konversi ke `ImageFolder` (`whole_image` / `bbox_crop`) & visualisasi grid augmentasi |
| `notebooks/03_training_efficientnetv2_s.ipynb` | Notebook Tahap 3: Training `tf_efficientnetv2_s.in21k_ft_in1k` dengan AMP, Cosine Warmup, & Class Weights |
| `notebooks/04_evaluasi_dan_uji_probabilitas.ipynb` | Notebook Tahap 4: Evaluasi metrik test set, analisis distribusi probabilitas Softmax, ECE, Entropy, & kolase |
| `outputs/audit/` | Grafik distribusi kelas, resolusi, Area Ratio, serta tabel CSV hasil audit |
| `outputs/dataset_classification/` | Dataset klasifikasi standar (`train/`, `valid/`, `test/` $\rightarrow$ 4 sub-folder kelas) |
| `outputs/models/efficientnetv2_s/` | `best_model.pth`, `last_model.pth`, dan `training_history.csv` |
| `outputs/evaluation/efficientnetv2_s/` | `training_curves.png`, Confusion Matrix, kurva ROC-AUC & PR, `test_probabilities_detail.csv`, kalibrasi ECE |
| `outputs/visualisasi/tahap_klasifikasi/` | `sample_grid_dataset.png` & kolase gambar uji dengan horizontal bar chart probabilitas |
| `docs/` | Laporan Markdown otomatis untuk setiap tahapan (`01` s/d `04`) |
| `progress/` | Pencatatan status penyelesaian tahapan (`STATUS.md`) |

---

## 4. Alur Tahapan Eksekusi

```mermaid
flowchart TD
    T0["TAHAP 0: ROADMAP & Config\n(configs/efficientnetv2_s_config.yaml)"] --> T1["TAHAP 1: Audit Dataset VOC\n(notebooks/01_audit_dataset_voc.ipynb)"]
    T1 --> |"Bukti Single-Annotation,\nArea Ratio & 0% Leakage"| T2["TAHAP 2: Persiapan Dataset ImageFolder\n(notebooks/02_persiapan_dataset_klasifikasi.ipynb)"]
    T2 --> |"Dataset Klasifikasi 4 Kelas\n& Sample Grid 384x384"| T3["TAHAP 3: Training EfficientNetV2-S\n(notebooks/03_training_efficientnetv2_s.ipynb)"]
    T3 --> |"best_model.pth & Kurva Training"| T4["TAHAP 4: Evaluasi & Uji Probabilitas\n(notebooks/04_evaluasi_dan_uji_probabilitas.ipynb)"]
```
