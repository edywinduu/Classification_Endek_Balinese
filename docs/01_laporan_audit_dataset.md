# Laporan Tahap 1: Audit Dataset Pascal VOC & Pembuktian Klasifikasi

**Notebook Eksekusi:** `notebooks/01_audit_dataset_voc.ipynb`  
**Konfigurasi:** `configs/efficientnetv2_s_config.yaml`  
**Sumber Dataset:** `Endek Dataset Anoted-Single.v1-v1-single-anotation.voc`

---

## 1. Ringkasan Eksekutif & Pembuktian Transisi Paradigma

Berdasarkan audit menyeluruh terhadap seluruh file gambar (`.jpg`) dan anotasi (`.xml`) pada split `train`, `valid`, dan `test`, diperoleh bukti ilmiah yang mengonfirmasi bahwa dataset ini adalah **Pure Single-Label Image Classification Dataset**:

1. **Integritas Pasangan File 100% Bersih:** Dari total **1167 file `.jpg`** dan **1167 file `.xml`**, seluruhnya berpasangan sempurna (**0 file yatim / *orphan*** dan **0 file rusak / *corrupt***). Seluruh citra memiliki resolusi seragam **640×640 piksel (RGB)**.
2. **Konsistensi Prefix Nama File vs Tag `<name>` XML Mencapai 99.66%:** Sebanyak **1163/1167 citra** memiliki kesesuaian antara prefix nama file (`dekoratif_`, `fauna_`, `flora_`, `geometris_`) dengan tag `<name>` di dalam `.xml` (hanya 4 file yang mengalami koreksi label anotasi di XML, sehingga tag `<name>` XML wajib dijadikan sumber label otoritatif pada Tahap 2).
3. **Pembuktian Statistik *Single-Annotation*:** Sebanyak **1166 dari 1167 citra (99.91%)** hanya memiliki tepat **1 objek (`<object>`)** per gambar. Terdapat tepat **1 citra** (`fauna_73_jpg.rf.7e0c74a92d883b1c35b6dad98d7c0263.jpg` pada split `test`) yang memiliki 2 tag `<object>`, namun kedua objek tersebut memiliki label kelas yang **sama persis** (`fauna,fauna`). Dengan demikian, **100.00% (1167/1167) citra di dalam dataset memiliki label kelas tunggal (*Pure Single-Label*)**.
4. **Rasio Luas Bounding Box ($	ext{Area Ratio}$) Mendekati Gambar Utuh:** Rata-rata $	ext{Area Ratio} = rac{w_{	ext{box}} 	imes h_{	ext{box}}}{W_{	ext{img}} 	imes H_{	ext{img}}}$ mencapai **0.9966 (99.66% dari luas gambar)** dengan median **0.9969 (99.69%)** dan nilai minimum **0.9376 (93.76%)**. Sebanyak **100.00%** citra memiliki bounding box yang mencakup $\ge 90\%$ bidang kanvas utuh, dan **99.91%** mencakup $\ge 95\%$ bidang kanvas.
5. **Bebas Kebocoran Data (*0.00% Data Leakage*):** Meskipun split `train` memiliki augmentasi bawaan Roboflow sebesar **2.00x** (960 file dari 480 ID citra asli unik), irisan ID citra asli (*parent stem*) maupun hash biner MD5 antara `train`, `valid` (105 ID unik), dan `test` (102 ID unik) adalah **0 (0.00% data leakage)**.

---

## 2. Tabel Integritas Pasangan File (`.jpg` & `.xml`)

| Split | Total `.jpg` | Total `.xml` | Pasangan Valid | Orphan `.jpg` | Orphan `.xml` | Corrupt `.jpg` | Corrupt `.xml` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **train** | 960 | 960 | 960 | 0 | 0 | 0 | 0 |
| **valid** | 105 | 105 | 105 | 0 | 0 | 0 | 0 |
| **test** | 102 | 102 | 102 | 0 | 0 | 0 | 0 |
| **TOTAL** | 1167 | 1167 | 1167 | 0 | 0 | 0 | 0 |

---

## 3. Distribusi Kelas Motif per Split

| Kelas Motif | Train | Train (%) | Valid | Valid (%) | Test | Test (%) | Total Citra | Proporsi Total (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dekoratif** | 370 | 38.54% | 52 | 49.52% | 38 | 37.25% | 460 | 39.42% |
| **fauna** | 174 | 18.12% | 17 | 16.19% | 11 | 10.78% | 202 | 17.31% |
| **flora** | 238 | 24.79% | 21 | 20.00% | 32 | 31.37% | 291 | 24.94% |
| **geometris** | 178 | 18.54% | 15 | 14.29% | 21 | 20.59% | 214 | 18.34% |
| **TOTAL** | 960 | 100.00% | 105 | 100.00% | 102 | 100.00% | 1167 | 100.00% |

### 3.1 Temuan Audit Konsistensi Prefix vs Tag `<name>` XML
Dari **1167** citra, **1163 citra (99.66%)** memiliki prefix nama file yang identik dengan tag `<name>` di XML. Terdapat **4 file (0.34%)** yang dikoreksi labelnya saat anotasi di Roboflow sehingga tag `<name>` di dalam `.xml` menjadi acuan otoritatif (*ground truth*) pada Tahap 2:

| Split | Nama File | Prefix Nama File | Tag `<name>` XML (Ground Truth) |
| :--- | :--- | :---: | :---: |
| `train` | `fauna_105_jpg.rf.48fb73ae722b56f9499d276ad3242e49.jpg` | `fauna` | **`flora`** |
| `train` | `fauna_105_jpg.rf.f8a8dba008a9e87ba59def8ebb43ea5b.jpg` | `fauna` | **`flora`** |
| `train` | `fauna_118_jpg.rf.6bef7c6a409bafb82f7beac17b5f3a88.jpg` | `fauna` | **`flora`** |
| `train` | `fauna_118_jpg.rf.d38ad492a80caec538133f98b92d2a57.jpg` | `fauna` | **`flora`** |

> **Catatan Ketidakseimbangan Kelas (*Class Imbalance*):** Kelas `dekoratif` memiliki jumlah sampel terbesar (460 citra / 39.42%), sedangkan `fauna` memiliki sampel paling sedikit (202 citra / 17.31%). Oleh sebab itu, penggunaan **Class Weights** yang dikombinasikan dengan **Label Smoothing ($\epsilon = 0.1$)** pada `CrossEntropyLoss` di Tahap 3 sangat direkomendasikan.

![Distribusi Kelas Motif](../outputs/audit/class_distribution.png)

---

## 4. Pembuktian *Single-Annotation* & Analisis Rasio Luas Bounding Box ($	ext{Area Ratio}$)

### 4.1 Statistik Jumlah Objek & Resolusi
- **1 Objek per Gambar:** 1166 citra (99.91%)
- **2 Objek per Gambar (Kelas Identik `fauna`):** 1 citra (0.09%)
- **1 Kelas Unik per Gambar:** 1167 citra (**100.00%**)

![Pembuktian Single Annotation & Resolusi](../outputs/audit/resolution_and_object_count.png)

### 4.2 Statistik $	ext{Area Ratio}$ per Kelas Motif

| Kelas Motif | Jumlah Citra | Mean Area Ratio | Std | Min | Q1 (25%) | Median (50%) | Q3 (75%) | Max | % Area Ratio >= 0.90 | % Area Ratio >= 0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dekoratif** | 460 | 0.9968 | 0.0014 | 0.9688 | 0.9969 | 0.9969 | 0.9969 | 0.9969 | 100.00% | 100.00% |
| **fauna** | 202 | 0.9964 | 0.0030 | 0.9704 | 0.9969 | 0.9969 | 0.9969 | 0.9969 | 100.00% | 100.00% |
| **flora** | 291 | 0.9967 | 0.0012 | 0.9782 | 0.9969 | 0.9969 | 0.9969 | 0.9969 | 100.00% | 100.00% |
| **geometris** | 214 | 0.9964 | 0.0050 | 0.9376 | 0.9969 | 0.9969 | 0.9969 | 0.9969 | 100.00% | 99.53% |

- **Mean Area Ratio Keseluruhan:** `0.9966` (99.66%)
- **Median Area Ratio Keseluruhan:** `0.9969` (99.69%)
- **Proporsi Citra dengan $	ext{Area Ratio} \ge 0.80$:** `100.00%`
- **Proporsi Citra dengan $	ext{Area Ratio} \ge 0.90$:** `100.00%`
- **Proporsi Citra dengan $	ext{Area Ratio} \ge 0.95$:** `99.91%`

### 4.3 Rekomendasi Teknis Mode Ekstraksi Tahap 2 (`whole_image` vs `bbox_crop`)
Karena mayoritas mutlak anotasi bounding box mencakup **99.69% (median)** dan **99.66% (mean)** dari luas gambar utuh (hanya menyisakan margin 1–2 piksel di tepi gambar akibat anotasi manual di Roboflow), penyalinan citra utuh (**`whole_image`**) mempertahankan konteks spasial tenun secara penuh tanpa kehilangan piksel tepi, sekaligus menghindari distorsi rasio aspek tambahan. Namun pada **Tahap 2**, kedua mode (`whole_image` dan `bbox_crop`) tetap disediakan secara modular sesuai opsi di `configs/efficientnetv2_s_config.yaml`.

![Distribusi Area Ratio Bounding Box](../outputs/audit/bbox_area_ratio_distribution.png)

---

## 5. Audit Duplikasi Augmentasi Roboflow (`.rf.`) & Pencegahan *Data Leakage*

| Split | Total File Citra | Unique Parent Stems (ID Asli) | Unique MD5 Binary | Rata-rata Varian / ID | Min Varian | Max Varian | ID dengan >1 Varian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **train** | 960 | 480 | 960 | 2.00x | 2 | 2 | 480 |
| **valid** | 105 | 105 | 105 | 1.00x | 1 | 1 | 0 |
| **test** | 102 | 102 | 102 | 1.00x | 1 | 1 | 0 |

- **Irisan Parent Stem `train` $\cap$ `valid`:** `0` (0.00%)
- **Irisan Parent Stem `train` $\cap$ `test`:** `0` (0.00%)
- **Irisan Parent Stem `valid` $\cap$ `test`:** `0` (0.00%)
- **Irisan Hash Biner MD5 Lintas Split:** `0` (0.00%)

![Audit Augmentasi Roboflow & Data Leakage](../outputs/audit/roboflow_stem_and_leakage_audit.png)
