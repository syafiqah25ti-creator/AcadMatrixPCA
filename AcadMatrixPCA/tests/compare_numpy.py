"""
Pembanding NumPy untuk AcadMatrix PCA (validasi silang, BUKAN bagian core engine).
Jalankan:  python tests\\compare_numpy.py
Membandingkan hasil algoritma manual (acad_core.py) dengan NumPy dan mencetak
selisih maksimum + proporsi variansi PCA, untuk mengisi Tabel 4.1 laporan.
"""
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import acad_core as ac  # noqa: E402

try:
    import numpy as np
except ImportError:
    print("NumPy belum terpasang. Jalankan:  pip install numpy")
    sys.exit(1)

TOL = 1e-6

# --- Data 15 mahasiswa ---
data_path = Path(__file__).resolve().parent.parent / "data" / "nilai_mahasiswa.csv"
with data_path.open("r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
X = [[float(r[c]) for c in ("Tugas", "Kuis", "UTS", "UAS")] for r in rows]
Xn = np.array(X)

results = []

# 1. Kovarians
S, Xc, means = ac.covariance_matrix(X)
d_cov = float(np.max(np.abs(np.array(S) - np.cov(Xn, rowvar=False))))
results.append(("Matriks kovarians S vs np.cov", d_cov))

# 2. Determinan SPL 4x4 valid
preset = ac.SPL_PRESETS["Normal (Bobot Valid: 0.20, 0.15, 0.30, 0.35)"]
A, b = preset["A"], preset["b"]
d_det = abs(ac.det(A) - float(np.linalg.det(np.array(A))))
# determinan besar (-8e6): bandingkan relatif
d_det_rel = d_det / abs(ac.det(A))
results.append(("Determinan A 4x4 vs np.linalg.det (relatif)", d_det_rel))

# 3. SPL
w_manual = ac.solve_linear_system(A, b)["solution"]
w_np = np.linalg.solve(np.array(A), np.array(b))
d_w = float(np.max(np.abs(np.array(w_manual) - w_np)))
results.append(("Solusi SPL w vs np.linalg.solve", d_w))

# 4. Eigenvalue & eigenvector
eg = ac.jacobi_eigen_symmetric(S)
vals_np, vecs_np = np.linalg.eigh(np.array(S))
vals_np = vals_np[::-1]
d_val = float(np.max(np.abs(np.array(eg["eigenvalues"]) - vals_np)))
results.append(("Nilai eigen vs np.linalg.eigh", d_val))

# eigenvector dibandingkan sampai tanda (+/-)
d_vec = 0.0
for k in range(4):
    v_m = np.array(eg["eigenvectors"][k])
    v_n = vecs_np[:, ::-1][:, k]
    d_vec = max(d_vec, float(min(np.max(np.abs(v_m - v_n)), np.max(np.abs(v_m + v_n)))))
results.append(("Vektor eigen vs np.linalg.eigh (abaikan tanda)", d_vec))

# 5. Galat internal Jacobi S.v - lambda.v
d_jac = max(p["error"] for p in eg["pairs"])

print("=== Selisih Program Manual vs NumPy (toleransi 1e-6) ===")
all_ok = True
for name, diff in results:
    ok = diff < TOL
    all_ok &= ok
    print(f"{'LULUS' if ok else 'GAGAL':5s}  {name:50s} selisih maks = {diff:.3e}")
print(f"\nGalat internal Jacobi max|S.v - lambda.v| = {d_jac:.3e}")
selisih_maks = max(diff for _, diff in results)
print(f"Selisih maksimum seluruh pembanding NumPy  = {selisih_maks:.3e}")

print("\n=== Data PCA (untuk Bab 4.4) ===")
for k, p in enumerate(eg["pairs"], start=1):
    print(f"PC{k}: lambda = {p['lambda']:.4f}  proporsi variansi = {p['explained_ratio'] * 100:.2f}%")
r12 = (eg["pairs"][0]["explained_ratio"] + eg["pairs"][1]["explained_ratio"]) * 100
print(f"PC1 + PC2 = {r12:.2f}% dari total variansi")
print("\nSEMUA PEMBANDING NUMPY LULUS" if all_ok else "\nADA PEMBANDING YANG GAGAL")
