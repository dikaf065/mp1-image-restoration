# Mini Project 1 — Image Restoration

## Nama & NRP

| Nama | NRP |
|------|-----|
| *Andika Fathurrahman Achiral* | *5024221065* |

***

## Deskripsi Masalah

Citra **Lena** yang diberikan mengalami empat jenis kerusakan sekaligus:

| Kerusakan | Karakteristik |
|-----------|---------------|
| **Low contrast** | Rentang intensitas piksel sangat sempit (histogram menumpuk di tengah) |
| **Gaussian noise** | Noise acak berdistribusi normal di semua piksel |
| **Salt-and-pepper noise** | Piksel hitam (0) dan putih (255) muncul secara acak |
| **Blur** | Detail tajam hilang, tepi menjadi kabur |

***

## Pipeline Restorasi

```
Input (Noisy)
     │
     ▼
Step 1 ─ Median Filter (7×7 + 5×5, 2 iterasi)     → Hapus salt-and-pepper noise
     │
     ▼
Step 2 ─ Gaussian Filter (size=5, σ=1.5)           → Haluskan sisa Gaussian noise
     │
     ▼
Step 3 ─ Histogram Stretching (percentil 2–98)     → Perbaiki low contrast
     │
     ▼
Step 4 ─ Unsharp Masking (amount=2.0)              → Pulihkan detail yang kabur
     │
     ▼
Output (Restored)
```

### Penjelasan Tiap Teknik

#### Step 1 — Median Filter (2 Iterasi)
- **Tujuan:** Menghilangkan *salt-and-pepper noise* (piksel outlier bernilai 0 atau 255).
- **Mengapa Median?** Median adalah estimator *robust* — nilai ekstrem tidak memengaruhi hasilnya, berbeda dengan mean filter yang merata-ratakan outlier ke tetangga.
- **Implementasi:** `sliding_window_view` (NumPy) untuk membentuk jendela sliding tanpa loop Python. Median dihitung dengan `np.median(windows, axis=(2,3))`.
- **2 Iterasi:** Iterasi pertama kernel 7×7 untuk S&P noise berat, iterasi kedua kernel 5×5 untuk membersihkan sisa. Dua iterasi lebih efektif dari satu iterasi kernel besar karena lebih menjaga tepi.

#### Step 2 — Gaussian Filter
- **Tujuan:** Menekan sisa Gaussian noise setelah median filter.
- **Mengapa setelah Median?** S&P harus dihilangkan dulu — kalau Gaussian filter duluan, nilai outlier akan "menyebar" ke piksel tetangga.
- **Implementasi:** Kernel Gaussian 2D dibuat manual dengan `np.exp(-(X²+Y²)/(2σ²))`, dinormalisasi, lalu dikonvolusikan via `np.tensordot`.
- **Parameter:** size=5, σ=1.5.

#### Step 3 — Histogram Stretching (Percentile-based)
- **Tujuan:** Meregangkan distribusi intensitas dari rentang sempit ke 0–255 penuh.
- **Mengapa Stretching, bukan Equalization?** Histogram Equalization penuh terlalu agresif untuk citra yang sudah rusak berat — hasil akhirnya dapat mendistorsi tone warna secara berlebihan. Histogram Stretching berbasis persentil lebih *gentle* sehingga warna tetap natural.
- **Implementasi:**
  ```
  lo  = percentile(channel, 2)
  hi  = percentile(channel, 98)
  out = (in - lo) / (hi - lo) * 255
  ```
  Rentang 2%–98% memotong outlier ekstrem sebelum peregangan dilakukan.
- **Diterapkan per channel BGR** secara independen.

#### Step 4 — Unsharp Masking
- **Tujuan:** Memulihkan detail dan ketajaman tepi yang hilang akibat blur.
- **Formula:**
  ```
  mask      = original - gaussian_blur(original, σ=2.0)
  sharpened = original + 2.0 × mask
  ```
- **Intuisi:** `mask` berisi frekuensi tinggi (tepi, detail). Menambahkannya kembali ke citra memperkuat kontras lokal.
- **Dilakukan terakhir** agar noise yang sudah dihilangkan di Step 1–2 tidak ikut diperkuat.

***

## Perbandingan Visual

Setelah menjalankan program, hasil perbandingan tersimpan di:

output

***

## Analisis Singkat

### Yang Berhasil
- **Median Filter (Step 1)** sangat efektif — piksel S&P tereliminasi hampir sempurna hanya dalam 2 iterasi.
- **Gaussian Filter (Step 2)** menurunkan varians noise secara terukur tanpa menghancurkan tepi.
- **Histogram Stretching (Step 3)** berhasil meregangkan rentang kontras dengan mempertahankan tone warna yang natural — lebih baik dari HE penuh untuk kasus ini.
- **Unsharp Masking (Step 4)** memulihkan ketajaman tepi wajah dan tekstur rambut yang sebelumnya kabur.

### Yang Bisa Ditingkatkan
- **CLAHE** (Contrast Limited Adaptive HE) bisa memberikan hasil kontras yang lebih merata secara lokal dibanding stretching global.
- **Bilateral Filter** bisa menggantikan Gaussian Filter agar tepi lebih terjaga saat menghaluskan noise.
- Parameter `amount` pada Unsharp Masking bisa diturunkan (1.5–1.8) jika hasil terlalu tajam atau muncul artefak halo di sekitar tepi.

***

## Cara Menjalankan

### Persyaratan

```bash
pip install numpy opencv-python matplotlib
```

### Struktur Direktori

```
mp1-image-restoration/
├── README.md
├── restoration.py
├── input/
│   └── lena_noisy.png          ← taruh citra input di sini
└── output/
    ├── lena_restored.png       ← hasil (otomatis dibuat)
    └── comparison_pipeline.png ← plot perbandingan (otomatis dibuat)
```

### Jalankan

```bash
cd mp1-image-restoration
python restoration.py
```

Output akan muncul di folder `output/`.

***

## Referensi Teknik

| Teknik | Materi Kuliah |
|--------|---------------|
| Spatial Filtering (Median, Gaussian) | Pertemuan 4–5 — Spatial Filtering |
| Histogram & Intensity Transformation | Pertemuan 3 — Histogram Engineering |
| Sharpening / Unsharp Masking | Pertemuan 6 — Image Sharpening |
| Kernel & Convolution | Pertemuan 7 — Frequency Domain Filtering |