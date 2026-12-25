"""
acad_core.py — CORE ENGINE AcadMatrix PCA (Proyek 3: Analisis Performa Akademik)
===============================================================================
Seluruh algoritma inti di file ini ditulis MANUAL dari nol memakai list Python
biasa (TANPA numpy / numpy.linalg). NumPy hanya dipakai di app.py (tab Validasi)
sebagai PEMBANDING.

6 Algoritma Inti Manual (syarat minimal modul hanya 2):
  1. matmul()                  -> perkalian matriks   (C_ij = Σ_k A_ik · B_kj)
  2. det()                     -> determinan (ekspansi kofaktor 2×2, 3×3, 4×4)
  3. gauss_jordan()            -> OBE bertahap dengan partial pivoting hingga RREF
  4. solve_linear_system()     -> SPL A·w = b + jenis solusi + uji kendala bobot
  5. covariance_matrix()       -> mean-centering X_c & S = (1/(n-1)) X_c^T X_c
  6. jacobi_eigen_symmetric()  -> seluruh eigenvalue & eigenvector matriks simetris
                                  n×n (termasuk kovarians 4×4) + verifikasi S·v ≈ λ·v
"""

import math

EPS = 1e-9  # toleransi numerik floating point


# =============================================================================
# 0. UTILITAS FORMAT
# =============================================================================
def clean(x, eps=EPS):
    """Membersihkan noise floating point kecil."""
    if abs(x) < eps:
        return 0.0
    r = round(x)
    if abs(x - r) < eps:
        return float(r)
    return float(x)


def clean_matrix(M):
    return [[clean(x) for x in row] for row in M]


def fmt(x, dec=4):
    """Format bilangan agar rapi tanpa nol berlebih."""
    x = clean(float(x))
    if x.is_integer():
        return str(int(x))
    return f"{x:.{dec}f}".rstrip("0").rstrip(".")


def copy_matrix(M):
    return [[float(x) for x in row] for row in M]


# =============================================================================
# 1. DASAR-DASAR MATRIKS
# =============================================================================
def shape(M):
    return (len(M), len(M[0]) if M else 0)


def get_element(M, i, j):
    return M[i][j]


def identity(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def ones_col(n):
    """Vektor kolom satuan 1_n (ordo n×1)."""
    return [[1.0] for _ in range(n)]


def ones_row(n):
    """Vektor baris satuan 1_n^T (ordo 1×n)."""
    return [[1.0 for _ in range(n)]]


def transpose(M):
    """(M^T)_ij = M_ji."""
    r, c = shape(M)
    return [[M[i][j] for i in range(r)] for j in range(c)]


def add(A, B):
    if shape(A) != shape(B):
        raise ValueError(f"Ordo tidak sama: {shape(A)} vs {shape(B)}")
    r, c = shape(A)
    return [[A[i][j] + B[i][j] for j in range(c)] for i in range(r)]


def sub(A, B):
    if shape(A) != shape(B):
        raise ValueError(f"Ordo tidak sama: {shape(A)} vs {shape(B)}")
    r, c = shape(A)
    return [[A[i][j] - B[i][j] for j in range(c)] for i in range(r)]


def scalar_mul(k, A):
    return [[k * x for x in row] for row in A]


def matmul(A, B):
    """
    ALGORITMA INTI #1 — Perkalian matriks manual.
        C_ij = Σ_{k=1..p} A_ik · B_kj
    """
    ra, ca = shape(A)
    rb, cb = shape(B)
    if ca != rb:
        raise ValueError(f"Tidak bisa dikalikan: kolom A ({ca}) ≠ baris B ({rb})")
    C = [[0.0] * cb for _ in range(ra)]
    for i in range(ra):
        for j in range(cb):
            total = 0.0
            for k in range(ca):
                total += A[i][k] * B[k][j]
            C[i][j] = total
    return C


def matvec(A, v):
    col = [[float(x)] for x in v]
    return [row[0] for row in matmul(A, col)]


def mean_per_student(X):
    """Rata-rata per mahasiswa memakai perkalian matriks dengan vektor satuan: (1/p)·X·1_p."""
    _, p = shape(X)
    res = scalar_mul(1.0 / p, matmul(X, ones_col(p)))
    return [clean(row[0]) for row in res]


def mean_per_component(X):
    """Rata-rata per komponen memakai perkalian matriks: (1/n)·1_n^T·X."""
    n, _ = shape(X)
    res = scalar_mul(1.0 / n, matmul(ones_row(n), X))
    return [clean(x) for x in res[0]]


def std_per_component(X):
    """Simpangan baku sampel per komponen (pembagi n - 1)."""
    n, p = shape(X)
    means = mean_per_component(X)
    if n <= 1:
        return [0.0] * p
    stds = []
    for j in range(p):
        var = sum((X[i][j] - means[j]) ** 2 for i in range(n)) / (n - 1)
        stds.append(math.sqrt(var))
    return stds


# =============================================================================
# 2. DETERMINAN (EKSPANSI KOFAKTOR)
# =============================================================================
def minor_matrix(A, i, j):
    return [row[:j] + row[j + 1:] for k, row in enumerate(A) if k != i]


def det(A):
    """
    ALGORITMA INTI #2 — Determinan matriks persegi n×n via ekspansi kofaktor baris 1:
        det(A) = Σ_j (-1)^(0+j) · a_0j · det(M_0j)
    Cocok untuk 2×2, 3×3, dan 4×4 (koefisien SPL pembobotan / sub-matriks kovarians).
    """
    n, m = shape(A)
    if n != m:
        raise ValueError("Determinan hanya untuk matriks persegi")
    if n == 1:
        return float(A[0][0])
    if n == 2:
        return float(A[0][0] * A[1][1] - A[0][1] * A[1][0])
    total = 0.0
    for j in range(n):
        if abs(A[0][j]) < EPS:
            continue
        total += ((-1) ** j) * A[0][j] * det(minor_matrix(A, 0, j))
    return total


def det_steps_2x2(A):
    a, b = A[0]
    c, d = A[1]
    val = a * d - b * c
    return [
        "det(S_sub) = s11·s22 − s12·s21",
        f"           = ({fmt(a)})({fmt(d)}) − ({fmt(b)})({fmt(c)})",
        f"           = {fmt(a * d)} − {fmt(b * c)} = {fmt(val)}",
    ]


def interpret_det_spl(d):
    d = clean(d)
    if d == 0:
        return {
            "status": "SINGULAR (det = 0)",
            "meaning": "Skenario target nilai saling bergantung linier → bobot w TIDAK tunggal (tak hingga solusi atau tidak konsisten).",
            "invertible": False,
        }
    return {
        "status": "NON-SINGULAR (det ≠ 0)",
        "meaning": "Matriks skenario memiliki invers (rank penuh) → terdapat SATU vektor bobot w yang unik untuk A·w = b.",
        "invertible": True,
    }


def interpret_det_cov(d):
    d = clean(d)
    if d == 0:
        return (
            "SINGULAR (det = 0): variansi salah satu kombinasi komponen bernilai 0 "
            "(ada komponen penilaian yang berkorelasi sempurna / kolinear)."
        )
    return (
        f"NON-SINGULAR (det = {fmt(d)} > 0): kedua komponen memiliki variansi independen "
        "(tidak kolinear sempurna). Catatan: determinan BUKAN indeks prestasi mahasiswa!"
    )


# =============================================================================
# 3. OPERASI BARIS ELEMENTER (OBE) — GAUSS-JORDAN
# =============================================================================
def gauss_jordan(M, n_coef=None):
    """
    ALGORITMA INTI #3 — Eliminasi Gauss-Jordan dengan partial pivoting sampai RREF.
    Return: (rref, steps, pivot_cols)
    """
    A = copy_matrix(M)
    rows, cols = shape(A)
    if n_coef is None:
        n_coef = cols
    steps = [("Matriks awal", clean_matrix(A))]
    pivot_cols = []
    r = 0
    for c in range(n_coef):
        if r >= rows:
            break
        p = max(range(r, rows), key=lambda i: abs(A[i][c]))
        if abs(A[p][c]) < EPS:
            continue
        if p != r:
            A[r], A[p] = A[p], A[r]
            steps.append((f"Tukar baris: R{r + 1} ↔ R{p + 1}", clean_matrix(A)))
        pv = A[r][c]
        if abs(pv - 1.0) > EPS:
            A[r] = [x / pv for x in A[r]]
            steps.append((f"Skala baris: R{r + 1} → (1/{fmt(pv)})·R{r + 1}", clean_matrix(A)))
        for i in range(rows):
            if i != r and abs(A[i][c]) > EPS:
                f = A[i][c]
                A[i] = [A[i][k] - f * A[r][k] for k in range(cols)]
                steps.append((f"Eliminasi: R{i + 1} → R{i + 1} − ({fmt(f)})·R{r + 1}", clean_matrix(A)))
        pivot_cols.append(c)
        r += 1
    return clean_matrix(A), steps, pivot_cols


def rank(M):
    _, _, piv = gauss_jordan(M)
    return len(piv)


# =============================================================================
# 4. SISTEM PERSAMAAN LINEAR (SPL PEMBOBOTAN A·w = b)
# =============================================================================
def solve_linear_system(A, b):
    """
    ALGORITMA INTI #4 — Menyelesaikan A·w = b dengan Gauss-Jordan pada [A | b].
    Mengidentifikasi jenis solusi (tunggal, tak hingga, tidak ada) sekaligus
    menguji syarat bobot akademik: w_i >= 0 dan Σ w_i = 1.
    """
    m, n = shape(A)
    aug = [[float(x) for x in A[i]] + [float(b[i])] for i in range(m)]
    R, steps, piv = gauss_jordan(aug, n_coef=n)
    rank_A = len(piv)
    inconsistent = any(
        all(abs(x) < EPS for x in row[:n]) and abs(row[n]) > EPS for row in R
    )
    rank_aug = rank_A + (1 if inconsistent else 0)
    res = {
        "rref": R,
        "steps": steps,
        "rank_A": rank_A,
        "rank_aug": rank_aug,
        "pivots": piv,
    }

    if inconsistent:
        res["type"] = "none"
        return res

    particular = [0.0] * n
    for i, c in enumerate(piv):
        particular[c] = R[i][n]

    if rank_A == n:
        w = [clean(x) for x in particular]
        w_sum = clean(sum(w))
        non_neg = all(x >= -1e-7 for x in w)
        sum_one = abs(w_sum - 1.0) < 1e-6
        res.update(
            type="unique",
            solution=w,
            weight_sum=w_sum,
            non_negative=non_neg,
            sum_equals_one=sum_one,
            valid_weights=(non_neg and sum_one),
        )
        return res

    free = [c for c in range(n) if c not in piv]
    basis = []
    for f in free:
        v = [0.0] * n
        v[f] = 1.0
        for i, c in enumerate(piv):
            v[c] = -R[i][f]
        basis.append([clean(x) for x in v])
    res.update(
        type="infinite",
        particular=[clean(x) for x in particular],
        null_basis=basis,
        free_vars=free,
    )
    return res


def compute_final_scores(X, w):
    """Transformasi linier R^4 -> R^1: y = X · w."""
    return [clean(v) for v in matvec(X, w)]


def grade_letter(score):
    """Konversi nilai akhir ke huruf mutu (skala standar perguruan tinggi)."""
    if score >= 85:
        return "A"
    if score >= 78:
        return "AB"
    if score >= 70:
        return "B"
    if score >= 63:
        return "BC"
    if score >= 55:
        return "C"
    if score >= 40:
        return "D"
    return "E"


# =============================================================================
# 5. RUANG VEKTOR (R^4)
# =============================================================================
def dot(u, v):
    if len(u) != len(v):
        raise ValueError("Panjang vektor tidak sama")
    return sum(u[i] * v[i] for i in range(len(u)))


def norm(v):
    return math.sqrt(dot(v, v))


def linear_combination(c1, u, c2, v):
    return [clean(c1 * u[i] + c2 * v[i]) for i in range(len(u))]


def cosine_similarity(u, v):
    nu, nv = norm(u), norm(v)
    if nu < EPS or nv < EPS:
        return 0.0
    return dot(u, v) / (nu * nv)


def orthogonal_projection(u, ref):
    """
    Proyeksi ortogonal vektor profil u ke vektor referensi r:
        proj_r(u) = ((u · r) / (r · r)) · r
    Komponen ortogonal (residu): e = u - proj_r(u), memenuhi e · r = 0.
    """
    rr = dot(ref, ref)
    if rr < EPS:
        raise ValueError("Vektor referensi tidak boleh vektor nol")
    alpha = dot(u, ref) / rr
    proj = [clean(alpha * x) for x in ref]
    resid = [clean(u[i] - proj[i]) for i in range(len(u))]
    ortho_check = clean(dot(resid, ref))
    return {
        "alpha": clean(alpha),
        "proj": proj,
        "residual": resid,
        "ortho_dot": ortho_check,
        "proj_norm": norm(proj),
        "resid_norm": norm(resid),
    }


# =============================================================================
# 6. MATRIKS KOVARIANS & NILAI/VEKTOR EIGEN (ALGORITMA JACOBI MANUAL)
# =============================================================================
def center_data(X):
    """Data terpusat (mean-centered): X_c = X - 1·μ^T."""
    means = mean_per_component(X)
    Xc = [[row[j] - means[j] for j in range(len(means))] for row in X]
    return clean_matrix(Xc), means


def covariance_matrix(X):
    """
    ALGORITMA INTI #5 — Matriks kovarians sampel manual:
        S = (1 / (n - 1)) · X_c^T · X_c
    """
    n, _ = shape(X)
    if n < 2:
        raise ValueError("Minimal 2 baris data untuk menghitung kovarians")
    Xc, means = center_data(X)
    S = scalar_mul(1.0 / (n - 1), matmul(transpose(Xc), Xc))
    return clean_matrix(S), Xc, means


def jacobi_eigen_symmetric(S, max_iter=200, tol=1e-11):
    """
    ALGORITMA INTI #6 — Algoritma Rotasi Jacobi manual untuk matriks simetris n×n.
    Secara iteratif menolkan elemen off-diagonal terbesar |A_pq| dengan rotasi Givens:
        A' = J^T · A · J ,  V' = V · J
    Hasil: seluruh pasangan (λ_i, v_i) terurut menurun (λ_1 >= λ_2 >= ...),
    beserta verifikasi numerik S·v_i ≈ λ_i·v_i.
    """
    n, m = shape(S)
    if n != m:
        raise ValueError("Matriks harus persegi")
    A = copy_matrix(S)
    V = identity(n)
    iters = 0

    for it in range(max_iter):
        iters = it + 1
        # Cari elemen off-diagonal terbesar |A[p][q]| (p < q)
        p, q, max_off = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(A[i][j]) > max_off:
                    max_off = abs(A[i][j])
                    p, q = i, j
        if max_off < tol:
            break

        app, aqq, apq = A[p][p], A[q][q], A[p][q]
        if abs(app - aqq) < 1e-15:
            theta = math.pi / 4.0 if apq >= 0 else -math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * apq, app - aqq)
        c, s = math.cos(theta), math.sin(theta)

        # Update baris & kolom p, q pada A = J^T A J
        for i in range(n):
            if i != p and i != q:
                aip, aiq = A[i][p], A[i][q]
                A[i][p] = A[p][i] = c * aip + s * aiq
                A[i][q] = A[q][i] = -s * aip + c * aiq
        A[p][p] = c * c * app + 2.0 * s * c * apq + s * s * aqq
        A[q][q] = s * s * app - 2.0 * s * c * apq + c * c * aqq
        A[p][q] = A[q][p] = 0.0

        # Akumulasi eigenvector: V = V · J
        for i in range(n):
            vip, viq = V[i][p], V[i][q]
            V[i][p] = c * vip + s * viq
            V[i][q] = -s * vip + c * viq

    # Ekstrak & urutkan menurun berdasarkan λ
    order = sorted(range(n), key=lambda k: A[k][k], reverse=True)
    pairs = []
    total_var = sum(max(0.0, A[k][k]) for k in range(n))

    for idx in order:
        lam = clean(A[idx][idx])
        v = [V[i][idx] for i in range(n)]
        # Normalisasi & konvensi tanda (komponen dominan dibuat positif agar stabil)
        nv = norm(v)
        if nv > EPS:
            v = [x / nv for x in v]
        dom = max(range(n), key=lambda i: abs(v[i]))
        if v[dom] < 0:
            v = [-x for x in v]
        v = [clean(x) for x in v]

        # Verifikasi S·v ≈ λ·v
        Sv = matvec(S, v)
        lv = [lam * x for x in v]
        err = max(abs(Sv[i] - lv[i]) for i in range(n))
        ratio = (max(0.0, lam) / total_var) if total_var > EPS else 0.0

        pairs.append({
            "lambda": lam,
            "v": v,
            "Sv": [clean(x) for x in Sv],
            "lv": [clean(x) for x in lv],
            "error": err,
            "ok": err < 1e-6,
            "explained_ratio": ratio,
        })

    return {
        "pairs": pairs,
        "eigenvalues": [p["lambda"] for p in pairs],
        "eigenvectors": [p["v"] for p in pairs],
        "iterations": iters,
        "total_variance": clean(total_var),
    }


# =============================================================================
# 7. TRANSFORMASI LINIER PCA (R^4 -> R^2)
# =============================================================================
def pca_project(X, n_components=2):
    """
    Pipeline lengkap PCA manual:
      1. Mean-centering X_c & Kovarians S = (1/(n-1)) X_c^T X_c
      2. Eigenvalue & eigenvector S dengan Jacobi manual
      3. Matriks proyeksi V_k (kolom = k eigenvector utama)
      4. Transformasi linier Z = X_c · V_k  (R^4 -> R^k)
    """
    S, Xc, means = covariance_matrix(X)
    eg = jacobi_eigen_symmetric(S)
    V_k = transpose([eg["eigenvectors"][j] for j in range(n_components)])  # p × k
    Z = clean_matrix(matmul(Xc, V_k))                                      # n × k
    return {
        "means": means,
        "Xc": Xc,
        "S": S,
        "eigen": eg,
        "V_k": clean_matrix(V_k),
        "Z": Z,
    }


# =============================================================================
# SKENARIO SPL PEMBOBOTAN BAWAAN (NORMAL & KASUS BATAS)
# =============================================================================
SPL_PRESETS = {
    "Normal (Bobot Valid: 0.20, 0.15, 0.30, 0.35)": {
        "desc": "4 profil skenario mahasiswa dengan target nilai akhir realistis (det ≠ 0, w_i ≥ 0, Σw_i = 1).",
        "A": [
            [100.0, 100.0, 100.0, 100.0],  # mahasiswa sempurna -> target 100 (memastikan Σw_i = 1)
            [100.0, 0.0, 0.0, 0.0],        # hanya Tugas = 100  -> target 20 (w1 = 0.20)
            [60.0, 100.0, 60.0, 60.0],     # kuat di Kuis       -> target 66 (w2 = 0.15)
            [80.0, 80.0, 100.0, 80.0],     # kuat di UTS        -> target 86 (w3 = 0.30, w4 = 0.35)
        ],
        "b": [100.0, 20.0, 66.0, 86.0],
    },
    "Normal — Solusi Tunggal tapi Bobot TIDAK Valid (ada w_i < 0)": {
        "desc": "Secara matematis SPL punya solusi tunggal, tetapi menghasilkan bobot negatif (melanggar syarat w_i ≥ 0).",
        "A": [
            [100.0, 100.0, 100.0, 100.0],
            [100.0, 0.0, 0.0, 0.0],
            [0.0, 100.0, 0.0, 0.0],
            [0.0, 0.0, 100.0, 0.0],
        ],
        "b": [100.0, 45.0, 40.0, 35.0],    # w = [0.45, 0.40, 0.35, -0.20] -> w4 < 0!
    },
    "Kasus Batas Singular — Tak Hingga Solusi (det = 0)": {
        "desc": "Baris ke-2 adalah kelipatan baris ke-1 (det = 0, rank(A) = rank([A|b]) < 4) → bobot tidak unik.",
        "A": [
            [100.0, 100.0, 100.0, 100.0],
            [50.0, 50.0, 50.0, 50.0],
            [100.0, 0.0, 0.0, 0.0],
            [0.0, 100.0, 0.0, 0.0],
        ],
        "b": [100.0, 50.0, 20.0, 15.0],
    },
    "Kasus Batas Singular — Tidak Ada Solusi / Inkonsisten (det = 0)": {
        "desc": "Dua skenario identik meminta target berbeda (det = 0, rank(A) < rank([A|b])) → kontradiksi.",
        "A": [
            [100.0, 100.0, 100.0, 100.0],
            [50.0, 50.0, 50.0, 50.0],
            [100.0, 0.0, 0.0, 0.0],
            [0.0, 100.0, 0.0, 0.0],
        ],
        "b": [100.0, 60.0, 20.0, 15.0],    # 50·Σw = 60 bertentangan dengan 100·Σw = 100
    },
}
