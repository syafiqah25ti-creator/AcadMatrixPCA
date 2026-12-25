# AcadMatrix PCA — Analisis Performa Akademik Mahasiswa Berbasis Aljabar Matriks

Proyek Akhir Mata Kuliah **Aljabar Matriks (2 SKS)**, Program Studi Teknologi Informasi, Politeknik Caltex Riau.
Alternatif Proyek: **Proyek 3 — Analisis Performa Akademik Mahasiswa (Sedang–Tinggi)**

Aplikasi web interaktif untuk menganalisis matriks nilai mahasiswa (15 × 4, ID anonim) dengan operasi matriks, SPL pembobotan dan OBE Gauss-Jordan, ruang vektor R⁴, matriks kovarians, **algoritma eigen Jacobi 4×4 manual**, serta reduksi dimensi **PCA (R⁴ → R²)** dengan visualisasi proyeksi 3D ke 2D.

## Pengembang (Individu)

| Nama | NIM | Kontribusi |
|---|---|---|
| Syafiqah Zahra | 2555301192 | 100% (perancangan, 6 algoritma inti manual, antarmuka, pengujian, laporan, video) |

## Struktur Folder

```
AcadMatrixPCA/
├── web/                      # Web Studio (buka index.html di browser)
│   ├── index.html            # Antarmuka workstation 3 panel + Inspektor + Mode Presentasi
│   ├── styles.css            # Tema gelap/terang
│   ├── math_engine.js        # 6 algoritma inti manual (selaras dengan acad_core.py)
│   └── app.js                # 8 tampilan interaktif, ekspor PNG, unggah CSV
├── acad_core.py              # Core engine Python: 6 algoritma inti manual tanpa numpy.linalg
├── app.py                    # Antarmuka alternatif Streamlit + validasi silang NumPy
├── data/
│   ├── nilai_mahasiswa.csv   # Dataset sintetis anonim (15 mahasiswa x 4 komponen)
│   └── kasus_uji.csv         # 10 kasus uji normal dan batas beserta nilai hitung manual
├── tests/
│   ├── test_core.py          # 8 kelompok uji otomatis
│   └── compare_numpy.py      # Pembanding selisih program manual vs NumPy
└── requirements.txt
```

## Cara Menjalankan

### Opsi A — Web Studio (tanpa instalasi)
Buka `web/index.html` di Chrome atau Edge. Bisa juga dipublikasikan lewat GitHub Pages.

### Opsi B — Pengujian Python dan Streamlit
Membutuhkan Python 3.9+:

```cmd
python -m pip install -r requirements.txt
python tests\test_core.py
python tests\compare_numpy.py
python -m streamlit run app.py
```

## 6 Algoritma Inti Manual (`acad_core.py`)

| No | Fungsi | Metode |
|---|---|---|
| 1 | `matmul` | Perkalian matriks C_ij = Σ_k A_ik · B_kj |
| 2 | `det` | Determinan ekspansi kofaktor (2×2, 3×3, 4×4) |
| 3 | `gauss_jordan` | OBE Gauss-Jordan dengan partial pivoting hingga RREF |
| 4 | `solve_linear_system` | SPL A·w = b, jenis solusi, uji w_i ≥ 0 dan Σw_i = 1 |
| 5 | `covariance_matrix` | Mean-centering X_c dan S = (1/(n−1)) X_cᵀ X_c |
| 6 | `jacobi_eigen_symmetric` | Rotasi Jacobi untuk seluruh eigen matriks simetris + cek S·v ≈ λ·v |

NumPy hanya digunakan sebagai **pembanding validasi** (`tests/compare_numpy.py` dan `app.py`), bukan di dalam core engine.

## Delapan Tampilan Web Studio

1. **PCA Projection Studio** — ruang 3D, morph ke 2D, simulasi live, tetangga terdekat.
2. **Dashboard** — ringkasan, ranking, dan spotlight mahasiswa.
3. **Panduan Cepat** — alur kerja dan ringkasan algoritma.
4. **Grade Matrix Explorer** — matriks X yang dapat diedit dan transpose Xᵀ.
5. **Vector Profile** — radar R⁴, kombinasi linier, cosine similarity, proyeksi ortogonal.
6. **SPL dan OBE** — empat skenario SPL dan stepper OBE Gauss-Jordan.
7. **Covariance dan Jacobi Eigen** — heatmap kovarians, scree plot, konvergensi Jacobi.
8. **Validation Lab** — 10 kasus uji dan peta 7 pokok bahasan.

## Hasil Validasi

- `tests/test_core.py`: 8/8 kelompok uji lulus.
- `tests/compare_numpy.py`: selisih maksimum terhadap NumPy 1,1 × 10⁻¹³ (toleransi 10⁻⁶).
- PCA: PC1 + PC2 menangkap 99,49% total variansi.

## Privasi Data

Dataset `nilai_mahasiswa.csv` adalah data **sintetis anonim** (`MHS-01` s.d. `MHS-15`) sesuai ketentuan modul; tidak memuat nama atau NIM asli.

## Tautan

- Repositori GitHub: https://github.com/syafiqah25ti-creator/AcadMatrixPCA
- Aplikasi (GitHub Pages): https://syafiqah25ti-creator.github.io/AcadMatrixPCA/web/
- Video YouTube Shorts: [isi setelah upload]
