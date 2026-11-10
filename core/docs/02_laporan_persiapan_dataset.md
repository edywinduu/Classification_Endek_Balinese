# Laporan Tahap 2: Konversi & Persiapan Dataset Klasifikasi (`ImageFolder`)

**Notebook Eksekusi:** `notebooks/02_persiapan_dataset_klasifikasi.ipynb`  
**Konfigurasi:** `configs/efficientnetv2_s_config.yaml`  
**Direktori Output Dataset:** `outputs/dataset_classification`  
**Mode Ekstraksi Aktif:** `whole_image` (Mendukung penuh `['whole_image', 'bbox_crop']`)

---

## 1. Ringkasan Eksekutif Persiapan Dataset

Berdasarkan temuan audit pada **Tahap 1**, dataset mentah berformat Pascal VOC (`dataset`) telah berhasil dikonversi ke dalam struktur direktori standar PyTorch **`torchvision.datasets.ImageFolder`** untuk pelatihan model **EfficientNetV2-S**:

1. **Struktur Direktori Standar `ImageFolder`:**
   - Seluruh **960 citra** telah ditempatkan ke dalam `outputs/dataset_classification/{train,valid,test}/{dekoratif,fauna,flora,geometris}/` tanpa satupun file hilang atau gagal diproses.
   - Pemetaan indeks kelas terverifikasi deterministik: `{'dekoratif': 0, 'fauna': 1, 'flora': 2, 'geometris': 3}`.
2. **Penanganan Label Otoritatif dari Tag `<name>` XML:**
   - Sebanyak **0 file** pada split `train` yang memiliki prefix nama file lama (`fauna_105_jpg...` dan `fauna_118_jpg...`) telah ditempatkan secara akurat ke dalam sub-folder **`flora`** sesuai tag `<name>` ground-truth di dalam `.xml`.
3. **Dukungan Dua Mode Ekstraksi (`whole_image` vs `bbox_crop`):**
   - Karena pada Tahap 1 terbukti bahwa rata-rata $\text{Area Ratio}$ bounding box adalah **99,66%** (median **99,69%**), mode **`whole_image`** digunakan sebagai mode aktif untuk mempertahankan keutuhan tekstur tenun 640×640 piksel tanpa kompresi ulang JPEG.
   - Fungsi **`bbox_crop`** juga telah diimplementasikan secara modular dan dapat diaktifkan kapan saja dengan mengubah parameter `dataset.extraction_mode: "bbox_crop"` di `configs/efficientnetv2_s_config.yaml`.

---

## 2. Perbandingan Teknis Mode Ekstraksi (`whole_image` vs `bbox_crop`)

| Mode Ekstraksi | Deskripsi Teknis | Resolusi Rata-rata ($W \times H$) | Resolusi Min | Resolusi Max | Rata-rata Piksel Tepi Terpangkas |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`whole_image (Aktif)`** | Menyalin file .jpg utuh ke sub-folder kelas tanpa pemotongan koordinat .xml | `706.7 × 706.7 px` | `512 × 512 px` | `1024 × 1024 px` | 0.00 px (Utuh 100%) |
| **`bbox_crop (Tersedia)`** | Memotong area motif sesuai <bndbox> di .xml sebelum disimpan ke sub-folder kelas | `705.7 × 705.7 px` | `511 × 511 px` | `1023 × 1023 px` | 1.00 px (W) / 1.00 px (H) |

---

## 3. Statistik Akhir Dataset Klasifikasi (`ImageFolder`) & Bobot Kelas

Untuk mengatasi ketimpangan jumlah sampel antar kelas pada split `train` (di mana kelas `dekoratif` memiliki 370 citra sedangkan `fauna` memiliki 174 citra), dihitung **Balanced Class Weights** menggunakan rumus:

$$w_c = \frac{N_{\text{train}}}{K \cdot N_{c, \text{train}}}$$

di mana $N_{\text{train}} = 766$ dan $K = 4$.

| Indeks | Kelas Motif | Train | Train (%) | Valid | Valid (%) | Test | Test (%) | Total Citra | Proporsi Total (%) | Class Weight (`train`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | **dekoratif** | 212 | 27.68% | 27 | 27.84% | 27 | 27.84% | 266 | 27.71% | `0.9033` |
| `1` | **fauna** | 181 | 23.63% | 23 | 23.71% | 23 | 23.71% | 227 | 23.65% | `1.0580` |
| `2` | **flora** | 212 | 27.68% | 27 | 27.84% | 27 | 27.84% | 266 | 27.71% | `0.9033` |
| `3` | **geometris** | 161 | 21.02% | 20 | 20.62% | 20 | 20.62% | 201 | 20.94% | `1.1894` |
| `-` | **TOTAL** | 766 | 100.00% | 97 | 100.00% | 97 | 100.00% | 960 | 100.00% | `1.0135` |

![Distribusi Dataset & Bobot Kelas](../outputs/visualisasi/tahap_klasifikasi/class_weights_distribution.png)

---

## 4. Spesifikasi Pipeline Transformasi & Augmentasi PyTorch (`384x384`)

Sesuai resolusi optimal arsitektur **EfficientNetV2-S** ($384 \times 384$ piksel), pipeline transformasi `torchvision.transforms` yang diterapkan adalah:

| Split | Urutan Transformasi PyTorch | Tujuan Rekayasa Fitur |
| :--- | :--- | :--- |
| **`train`** | 1. `RandomResizedCrop(384, scale=(0.8, 1.0))`<br>2. `RandomHorizontalFlip(p=0.5)`<br>3. `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05)`<br>4. `ToTensor()`<br>5. `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` | Mengajarkan invariansi skala motif tenun, simetri horizontal kain, dan ketahanan terhadap variasi pencahayaan kamera tanpa merusak struktur warna asli Endek. |
| **`valid` & `test`** | 1. `Resize(416)`<br>2. `CenterCrop(384)`<br>3. `ToTensor()`<br>4. `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` | Evaluasi deterministik bebas stokastisitas pada resolusi target $384 \times 384$. |

### Verifikasi Dimensi Tensor DataLoader
- **Ukuran Batch (`batch_size`):** `16`
- **Dimensi Tensor Input:** `(16, 3, 384, 384)` (`float32`)
- **Jumlah Batch per Epoch:** `train` = `48` batch, `valid` = `7` batch, `test` = `7` batch.

---

## 5. Visualisasi Sampel Grid Dataset (Sebelum vs Sesudah Augmentasi)

Visualisasi di bawah ini menampilkan sampel representatif dari keempat kelas motif (`dekoratif`, `fauna`, `flora`, `geometris`) sebelum transformasi (`whole_image` dengan overlay `<bndbox>` serta hasil `bbox_crop`) berdampingan dengan hasil transformasi deterministik evaluasi (`CenterCrop 384x384`) dan 3 variasi stokastik augmentasi pelatihan PyTorch (`384x384`):

![Sample Grid Dataset Klasifikasi](../outputs/visualisasi/tahap_klasifikasi/sample_grid_dataset.png)
