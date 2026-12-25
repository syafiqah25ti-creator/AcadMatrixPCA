"""
Uji otomatis seluruh 6 algoritma inti manual di acad_core.py.
Jalankan:  python tests\test_core.py
Semua nilai harapan berasal dari HITUNG MANUAL (lihat Minggu1_Lembar_Validasi_Manual.md).
"""
import csv
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import acad_core as ac  # noqa: E402


def close(a, b, tol=1e-5):
    return abs(a - b) < tol


def test_dasar_matriks_dan_rata_rata():
    X = [[80.0, 90.0, 70.0, 100.0], [60.0, 70.0, 80.0, 90.0]]
    assert ac.shape(X) == (2, 4)
    assert ac.mean_per_student(X) == [85.0, 75.0]
    assert ac.mean_per_component(X) == [70.0, 80.0, 75.0, 95.0]
    assert ac.transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
    assert ac.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19.0, 22.0], [43.0, 50.0]]
    # Transformasi pembobotan R^4 -> R^1
    y = ac.compute_final_scores(X, [0.20, 0.15, 0.30, 0.35])
    # 80*.2+90*.15+70*.3+100*.35 = 16+13.5+21+35 = 85.5
    assert close(y[0], 85.5) and close(y[1], 78.0)


def test_determinan_2x2_3x3_4x4():
    assert close(ac.det([[10, 4], [4, 10]]), 84.0)
    assert close(ac.det([[1, 2, 3], [0, 1, 4], [5, 6, 0]]), 1.0)
    A_valid = ac.SPL_PRESETS["Normal (Bobot Valid: 0.20, 0.15, 0.30, 0.35)"]["A"]
    assert close(ac.det(A_valid), -8000000.0, tol=1e-3)
    A_sing = ac.SPL_PRESETS["Kasus Batas Singular — Tak Hingga Solusi (det = 0)"]["A"]
    assert close(ac.det(A_sing), 0.0)


def test_spl_obe_dan_validasi_bobot():
    # 1) Normal & valid
    p1 = ac.SPL_PRESETS["Normal (Bobot Valid: 0.20, 0.15, 0.30, 0.35)"]
    s1 = ac.solve_linear_system(p1["A"], p1["b"])
    assert s1["type"] == "unique" and s1["valid_weights"] is True
    for got, exp in zip(s1["solution"], [0.20, 0.15, 0.30, 0.35]):
        assert close(got, exp)

    # 2) Solusi tunggal tapi bobot negatif (tidak valid)
    p2 = ac.SPL_PRESETS["Normal — Solusi Tunggal tapi Bobot TIDAK Valid (ada w_i < 0)"]
    s2 = ac.solve_linear_system(p2["A"], p2["b"])
    assert s2["type"] == "unique" and s2["non_negative"] is False and s2["valid_weights"] is False
    assert close(s2["solution"][3], -0.20)

    # 3) Kasus batas: tak hingga solusi
    p3 = ac.SPL_PRESETS["Kasus Batas Singular — Tak Hingga Solusi (det = 0)"]
    s3 = ac.solve_linear_system(p3["A"], p3["b"])
    assert s3["type"] == "infinite" and s3["rank_A"] == 3 and s3["rank_aug"] == 3

    # 4) Kasus batas: tidak ada solusi (inkonsisten)
    p4 = ac.SPL_PRESETS["Kasus Batas Singular — Tidak Ada Solusi / Inkonsisten (det = 0)"]
    s4 = ac.solve_linear_system(p4["A"], p4["b"])
    assert s4["type"] == "none" and s4["rank_A"] == 3 and s4["rank_aug"] == 4


def test_ruang_vektor_r4():
    u = [90.0, 72.0, 68.0, 70.0]
    r = [100.0, 100.0, 100.0, 100.0]
    pr = ac.orthogonal_projection(u, r)
    assert close(pr["alpha"], 0.75)
    assert pr["proj"] == [75.0, 75.0, 75.0, 75.0]
    assert pr["residual"] == [15.0, -3.0, -7.0, -5.0]
    assert close(pr["ortho_dot"], 0.0)
    assert close(ac.cosine_similarity([1, 2, 3, 4], [2, 4, 6, 8]), 1.0)
    assert close(ac.cosine_similarity([1, 0, 0, 0], [0, 1, 0, 0]), 0.0)


def test_kovarians_dan_jacobi_manual():
    # Data manual 3 mahasiswa × 2 komponen -> kolinear sempurna (det S = 0)
    X_small = [[60.0, 70.0], [80.0, 80.0], [100.0, 90.0]]
    S, Xc, means = ac.covariance_matrix(X_small)
    assert means == [80.0, 80.0]
    assert S == [[400.0, 200.0], [200.0, 100.0]]
    assert close(ac.det(S), 0.0)
    eg = ac.jacobi_eigen_symmetric(S)
    assert close(eg["eigenvalues"][0], 500.0) and close(eg["eigenvalues"][1], 0.0)
    assert all(p["ok"] for p in eg["pairs"])


def test_pca_dataset_15_mahasiswa():
    data_path = Path(__file__).resolve().parent.parent / "data" / "nilai_mahasiswa.csv"
    with data_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 15
    X = [[float(r[c]) for c in ("Tugas", "Kuis", "UTS", "UAS")] for r in rows]
    res = ac.pca_project(X, n_components=2)
    assert ac.shape(res["S"]) == (4, 4)
    assert ac.shape(res["Z"]) == (15, 2)
    eg = res["eigen"]
    # Semua 4 pasangan eigen harus memenuhi S·v ≈ λ·v
    assert all(p["ok"] for p in eg["pairs"])
    # Eigenvalue terurut menurun & proporsi variansi berjumlah 1
    evals = eg["eigenvalues"]
    assert evals[0] >= evals[1] >= evals[2] >= evals[3] >= -1e-9
    assert close(sum(p["explained_ratio"] for p in eg["pairs"]), 1.0)
    # Matriks eigenvector ortonormal: V^T · V = I_4
    V = ac.transpose(eg["eigenvectors"])
    VtV = ac.clean_matrix(ac.matmul(ac.transpose(V), V))
    for i in range(4):
        for j in range(4):
            assert close(VtV[i][j], 1.0 if i == j else 0.0)


def test_dataset_kasus_uji_csv():
    csv_path = Path(__file__).resolve().parent.parent / "data" / "kasus_uji.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    for rw in rows:
        M = [[float(rw["s11"]), float(rw["s12"])], [float(rw["s21"]), float(rw["s22"])]]
        assert close(ac.det(M), float(rw["det_manual"])), f"det gagal di {rw['id']}"
        assert ac.rank(M) == int(rw["rank_manual"]), f"rank gagal di {rw['id']}"
        eg = ac.jacobi_eigen_symmetric(M)["eigenvalues"]
        assert close(eg[0], float(rw["lam1_manual"]), tol=1e-4), f"lam1 gagal di {rw['id']}"
        assert close(eg[1], float(rw["lam2_manual"]), tol=1e-4), f"lam2 gagal di {rw['id']}"


def test_validasi_error():
    for fn, args in [
        (ac.add, ([[1, 2]], [[1], [2]])),
        (ac.matmul, ([[1, 2]], [[1, 2]])),
        (ac.det, ([[1, 2, 3], [4, 5, 6]],)),
        (ac.orthogonal_projection, ([1, 2, 3, 4], [0, 0, 0, 0])),
    ]:
        raised = False
        try:
            fn(*args)
        except ValueError:
            raised = True
        assert raised, f"{fn.__name__} seharusnya melempar ValueError"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nSemua {len(tests)} kelompok uji LULUS ✔")
