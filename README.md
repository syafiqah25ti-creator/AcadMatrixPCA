# AcadMatrix PCA — Analisis Performa Akademik Mahasiswa Berbasis Aljabar Matriks

Proyek Akhir Mata Kuliah **Aljabar Matriks (2 SKS)**, Program Studi Teknologi Informasi, Politeknik Caltex Riau.  
Alternatif Proyek: **Proyek 3 — Analisis Performa Akademik Mahasiswa (Sedang–Tinggi)**

- **Pengembang (Individu 100%):** Syafiqah Zahra (NIM. 2555301192)
- **Dosen Pengampu:** Mona Elviyenti, S.Si., M.Si.
- **Aplikasi Web (Live):** https://syafiqah25ti-creator.github.io/AcadMatrixPCA/AcadMatrixPCA/web/
- **Video Demo (YouTube Shorts):** [tempel link YouTube Shorts di sini]

## 6 Algoritma Inti Manual (`AcadMatrixPCA/acad_core.py` & `web/math_engine.js`)
Seluruh algoritma inti ditulis dari nol tanpa `numpy.linalg`:
1. `matmul` — perkalian matriks & rata-rata vektor satuan
2. `det` — determinan ekspansi kofaktor ($2\times2, 3\times3, 4\times4$)
3. `gauss_jordan` — OBE dengan *partial pivoting* hingga RREF
4. `solve_linear_system` — SPL pembobotan $A\mathbf{w} = \mathbf{b}$ + uji $w_i \ge 0$ & $\sum w_i = 1$
5. `covariance_matrix` — *mean-centering* $X_c$ dan kovarians $S = \frac{1}{n-1}X_c^T X_c$
6. `jacobi_eigen_symmetric` — Rotasi Jacobi manual untuk eigen kovarians $4\times4$ + cek $S\mathbf{v} \approx \lambda\mathbf{v}$

## Cara Menjalankan
- **Web Studio (tanpa instalasi):** buka langsung link GitHub Pages di atas atau `AcadMatrixPCA/web/index.html`.
- **Uji Otomatis & Validasi NumPy (Python 3.9+):**
  ```cmd
  cd AcadMatrixPCA
  python tests\test_core.py
  python tests\compare_numpy.py
  ```

## Hasil Validasi
- `tests/test_core.py`: **8/8 kelompok uji LULUS** (termasuk 10/10 kasus uji `data/kasus_uji.csv`).
- `tests/compare_numpy.py`: galat internal Jacobi **$1{,}7 \times 10^{-13}$**, selisih maksimum terhadap NumPy **$1{,}1 \times 10^{-13}$** (toleransi $10^{-6}$).
- Reduksi dimensi PCA ($\mathbb{R}^4 \to \mathbb{R}^2$): **PC1 (90,39%) + PC2 (9,10%) = 99,49%** total variansi terjaga.
