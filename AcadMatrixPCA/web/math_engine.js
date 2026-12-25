/**
 * math_engine.js — CORE ENGINE MANUAL AcadMatrix PCA (Proyek 3)
 * ==============================================================
 * Seluruh 6 algoritma inti ditulis 100% MANUAL dari nol (tanpa library aljabar):
 *   1. matmul()                 -> Perkalian matriks C_ij = Σ A_ik · B_kj
 *   2. det()                    -> Determinan ekspansi kofaktor (2×2, 3×3, 4×4)
 *   3. gaussJordan()            -> OBE dengan partial pivoting hingga RREF
 *   4. solveLinearSystem()      -> SPL A·w = b + jenis solusi + uji w_i >= 0, Σw_i = 1
 *   5. covarianceMatrix()       -> Mean-centering X_c & S = (1/(n-1)) X_c^T X_c
 *   6. jacobiEigenSymmetric()   -> Algoritma Rotasi Jacobi 4×4 + cek S·v ≈ λ·v
 *
 * Algoritma ini identik 1-ke-1 dengan acad_core.py (Python).
 */

const EPS = 1e-9;

const COMP_NAMES = ["Tugas", "Kuis", "UTS", "UAS"];

const DEFAULT_STUDENTS = [
  { id: "MHS-01", scores: [92, 88, 90, 94] },
  { id: "MHS-02", scores: [88, 85, 84, 89] },
  { id: "MHS-03", scores: [95, 90, 92, 96] },
  { id: "MHS-04", scores: [84, 80, 78, 82] },
  { id: "MHS-05", scores: [90, 72, 68, 70] },
  { id: "MHS-06", scores: [86, 75, 65, 68] },
  { id: "MHS-07", scores: [74, 82, 88, 90] },
  { id: "MHS-08", scores: [70, 78, 85, 88] },
  { id: "MHS-09", scores: [78, 76, 74, 77] },
  { id: "MHS-10", scores: [80, 74, 72, 75] },
  { id: "MHS-11", scores: [65, 62, 60, 58] },
  { id: "MHS-12", scores: [60, 58, 55, 54] },
  { id: "MHS-13", scores: [55, 52, 48, 50] },
  { id: "MHS-14", scores: [82, 84, 86, 85] },
  { id: "MHS-15", scores: [68, 66, 70, 72] },
];

const SPL_PRESETS = {
  valid: {
    name: "Normal — Bobot Valid (0.20, 0.15, 0.30, 0.35)",
    short: "Bobot Valid",
    desc: "4 skenario target realistis (det ≠ 0, semua w_i ≥ 0, Σw_i = 1).",
    A: [
      [100, 100, 100, 100],
      [100, 0, 0, 0],
      [60, 100, 60, 60],
      [80, 80, 100, 80],
    ],
    b: [100, 20, 66, 86],
  },
  negative: {
    name: "Normal — Solusi Tunggal tapi Bobot Negatif",
    short: "Bobot Negatif",
    desc: "Solusi tunggal secara matematis, tetapi menghasilkan w4 = -0.20 (tidak valid secara akademik).",
    A: [
      [100, 100, 100, 100],
      [100, 0, 0, 0],
      [0, 100, 0, 0],
      [0, 0, 100, 0],
    ],
    b: [100, 45, 40, 35],
  },
  infinite: {
    name: "Kasus Batas Singular — Tak Hingga Solusi (det = 0)",
    short: "Tak Hingga (det=0)",
    desc: "Baris ke-2 kelipatan baris ke-1 (det = 0, rank(A) = rank([A|b]) = 3 < 4).",
    A: [
      [100, 100, 100, 100],
      [50, 50, 50, 50],
      [100, 0, 0, 0],
      [0, 100, 0, 0],
    ],
    b: [100, 50, 20, 15],
  },
  inconsistent: {
    name: "Kasus Batas Singular — Tidak Ada Solusi (det = 0)",
    short: "Inkonsisten (det=0)",
    desc: "Dua skenario proporsional meminta target berbeda (rank(A) = 3 < rank([A|b]) = 4).",
    A: [
      [100, 100, 100, 100],
      [50, 50, 50, 50],
      [100, 0, 0, 0],
      [0, 100, 0, 0],
    ],
    b: [100, 60, 20, 15],
  },
};

const TEST_CASES = [
  { id: "TC-01", nama: "Kovarians simetris normal", S: [[10, 4], [4, 10]], det: 84, rank: 2, lam: [14, 6], kat: "Normal" },
  { id: "TC-02", nama: "Kovarians diagonal", S: [[25, 0], [0, 9]], det: 225, rank: 2, lam: [25, 9], kat: "Normal" },
  { id: "TC-03", nama: "Korelasi negatif", S: [[13, -5], [-5, 13]], det: 144, rank: 2, lam: [18, 8], kat: "Normal" },
  { id: "TC-04", nama: "Isotropik (λ kembar)", S: [[16, 0], [0, 16]], det: 256, rank: 2, lam: [16, 16], kat: "Batas" },
  { id: "TC-05", nama: "Singular korelasi +1", S: [[9, 9], [9, 9]], det: 0, rank: 1, lam: [18, 0], kat: "Singular" },
  { id: "TC-06", nama: "Singular korelasi -1", S: [[4, -4], [-4, 4]], det: 0, rank: 1, lam: [8, 0], kat: "Singular" },
  { id: "TC-07", nama: "Komponen 2 konstan", S: [[12, 0], [0, 0]], det: 0, rank: 1, lam: [12, 0], kat: "Singular" },
  { id: "TC-08", nama: "Matriks nol (rank 0)", S: [[0, 0], [0, 0]], det: 0, rank: 0, lam: [0, 0], kat: "Singular" },
  { id: "TC-09", nama: "Asimetris non-bulat", S: [[20, 6], [6, 5]], det: 64, rank: 2, lam: [22.104686, 2.895314], kat: "Normal" },
  { id: "TC-10", nama: "Identitas terstandarisasi", S: [[1, 0], [0, 1]], det: 1, rank: 2, lam: [1, 1], kat: "Normal" },
];

const MathCore = {
  clean(x, eps = EPS) {
    if (Math.abs(x) < eps) return 0;
    const r = Math.round(x);
    if (Math.abs(x - r) < eps) return r;
    return x;
  },

  cleanMatrix(M) {
    return M.map(row => row.map(x => this.clean(x)));
  },

  fmt(x, dec = 4) {
    const v = this.clean(Number(x));
    if (Number.isInteger(v)) return String(v);
    return v.toFixed(dec).replace(/0+$/, "").replace(/\.$/, "");
  },

  copy(M) {
    return M.map(r => r.map(Number));
  },

  identity(n) {
    return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  },

  transpose(M) {
    const r = M.length, c = M[0].length;
    return Array.from({ length: c }, (_, j) => Array.from({ length: r }, (_, i) => M[i][j]));
  },

  scalarMul(k, M) {
    return M.map(row => row.map(x => k * x));
  },

  /** ALGORITMA INTI #1 — Perkalian Matriks Manual */
  matmul(A, B) {
    const ra = A.length, ca = A[0].length, rb = B.length, cb = B[0].length;
    if (ca !== rb) throw new Error(`Ordo tidak cocok: ${ra}×${ca} vs ${rb}×${cb}`);
    const C = Array.from({ length: ra }, () => Array(cb).fill(0));
    for (let i = 0; i < ra; i++) {
      for (let j = 0; j < cb; j++) {
        let s = 0;
        for (let k = 0; k < ca; k++) s += A[i][k] * B[k][j];
        C[i][j] = s;
      }
    }
    return C;
  },

  matvec(A, v) {
    const col = v.map(x => [Number(x)]);
    return this.matmul(A, col).map(r => r[0]);
  },

  meanPerStudent(X) {
    const p = X[0].length;
    const ones = Array.from({ length: p }, () => [1]);
    return this.scalarMul(1 / p, this.matmul(X, ones)).map(r => this.clean(r[0]));
  },

  meanPerComponent(X) {
    const n = X.length;
    const ones = [Array(n).fill(1)];
    return this.scalarMul(1 / n, this.matmul(ones, X))[0].map(x => this.clean(x));
  },

  stdPerComponent(X) {
    const n = X.length, p = X[0].length;
    const means = this.meanPerComponent(X);
    if (n <= 1) return Array(p).fill(0);
    return Array.from({ length: p }, (_, j) => {
      const v = X.reduce((acc, row) => acc + (row[j] - means[j]) ** 2, 0) / (n - 1);
      return Math.sqrt(v);
    });
  },

  minor(A, row, col) {
    return A.filter((_, i) => i !== row).map(r => r.filter((_, j) => j !== col));
  },

  /** ALGORITMA INTI #2 — Determinan Ekspansi Kofaktor */
  det(A) {
    const n = A.length;
    if (n === 1) return A[0][0];
    if (n === 2) return A[0][0] * A[1][1] - A[0][1] * A[1][0];
    let total = 0;
    for (let j = 0; j < n; j++) {
      if (Math.abs(A[0][j]) < EPS) continue;
      total += (j % 2 === 0 ? 1 : -1) * A[0][j] * this.det(this.minor(A, 0, j));
    }
    return this.clean(total);
  },

  trace(A) {
    let s = 0;
    for (let i = 0; i < A.length; i++) s += A[i][i];
    return this.clean(s);
  },

  /** ALGORITMA INTI #3 — Eliminasi Gauss-Jordan (OBE) dengan Partial Pivoting */
  gaussJordan(M, nCoef = null) {
    const A = this.copy(M);
    const rows = A.length, cols = A[0].length;
    const nc = nCoef === null ? cols : nCoef;
    const steps = [{ desc: "Matriks awal", mat: this.cleanMatrix(A) }];
    const pivots = [];
    let r = 0;

    for (let c = 0; c < nc && r < rows; c++) {
      let p = r;
      for (let i = r + 1; i < rows; i++) {
        if (Math.abs(A[i][c]) > Math.abs(A[p][c])) p = i;
      }
      if (Math.abs(A[p][c]) < EPS) continue;
      if (p !== r) {
        [A[r], A[p]] = [A[p], A[r]];
        steps.push({ desc: `Tukar baris: R${r + 1} <-> R${p + 1}`, mat: this.cleanMatrix(A) });
      }
      const pv = A[r][c];
      if (Math.abs(pv - 1) > EPS) {
        A[r] = A[r].map(x => x / pv);
        steps.push({ desc: `Skala baris: R${r + 1} <- (1/${this.fmt(pv)}) · R${r + 1}`, mat: this.cleanMatrix(A) });
      }
      for (let i = 0; i < rows; i++) {
        if (i !== r && Math.abs(A[i][c]) > EPS) {
          const f = A[i][c];
          A[i] = A[i].map((x, k) => x - f * A[r][k]);
          steps.push({ desc: `Eliminasi: R${i + 1} <- R${i + 1} - (${this.fmt(f)}) · R${r + 1}`, mat: this.cleanMatrix(A) });
        }
      }
      pivots.push(c);
      r++;
    }
    return { rref: this.cleanMatrix(A), steps, pivots };
  },

  rank(M) {
    return this.gaussJordan(M).pivots.length;
  },

  /** ALGORITMA INTI #4 — Solver SPL A·w = b + Uji Kendala Bobot */
  solveLinearSystem(A, b) {
    const m = A.length, n = A[0].length;
    const aug = A.map((row, i) => [...row.map(Number), Number(b[i])]);
    const { rref, steps, pivots } = this.gaussJordan(aug, n);
    const rankA = pivots.length;
    const inconsistent = rref.some(row => row.slice(0, n).every(x => Math.abs(x) < EPS) && Math.abs(row[n]) > EPS);
    const rankAug = rankA + (inconsistent ? 1 : 0);

    const out = { rref, steps, rankA, rankAug, pivots };
    if (inconsistent) return { ...out, type: "none" };

    const particular = Array(n).fill(0);
    pivots.forEach((c, i) => { particular[c] = rref[i][n]; });

    if (rankA === n) {
      const sol = particular.map(x => this.clean(x));
      const wSum = this.clean(sol.reduce((a, x) => a + x, 0));
      const nonNeg = sol.every(x => x >= -1e-7);
      const sumOne = Math.abs(wSum - 1) < 1e-6;
      return { ...out, type: "unique", solution: sol, weightSum: wSum, nonNegative: nonNeg, sumEqualsOne: sumOne, validWeights: nonNeg && sumOne };
    }

    const free = [];
    for (let c = 0; c < n; c++) if (!pivots.includes(c)) free.push(c);
    const nullBasis = free.map(f => {
      const v = Array(n).fill(0);
      v[f] = 1;
      pivots.forEach((c, i) => { v[c] = -rref[i][f]; });
      return v.map(x => this.clean(x));
    });
    return { ...out, type: "infinite", particular: particular.map(x => this.clean(x)), nullBasis, free };
  },

  /** Ruang Vektor R^4 */
  dot(u, v) { return u.reduce((acc, x, i) => acc + x * v[i], 0); },
  norm(v) { return Math.sqrt(this.dot(v, v)); },
  linearCombination(c1, u, c2, v) { return u.map((x, i) => this.clean(c1 * x + c2 * v[i])); },
  cosineSimilarity(u, v) {
    const d = this.norm(u) * this.norm(v);
    return d < EPS ? 0 : this.dot(u, v) / d;
  },
  orthogonalProjection(u, r) {
    const rr = this.dot(r, r);
    const alpha = this.dot(u, r) / rr;
    const proj = r.map(x => this.clean(alpha * x));
    const residual = u.map((x, i) => this.clean(x - proj[i]));
    return {
      alpha: this.clean(alpha),
      proj,
      residual,
      orthoDot: this.clean(this.dot(residual, r)),
      projNorm: this.norm(proj),
      residNorm: this.norm(residual),
    };
  },

  /** ALGORITMA INTI #5 — Mean-Centering & Matriks Kovarians Sampel */
  covarianceMatrix(X) {
    const n = X.length;
    const means = this.meanPerComponent(X);
    const Xc = X.map(row => row.map((v, j) => this.clean(v - means[j])));
    const S = this.cleanMatrix(this.scalarMul(1 / (n - 1), this.matmul(this.transpose(Xc), Xc)));
    return { S, Xc, means };
  },

  /** ALGORITMA INTI #6 — Algoritma Rotasi Jacobi Manual untuk Matriks Simetris n×n */
  jacobiEigenSymmetric(S, maxIter = 200, tol = 1e-11) {
    const n = S.length;
    const A = this.copy(S);
    const V = this.identity(n);
    const history = [];
    let iterations = 0;

    for (let it = 0; it < maxIter; it++) {
      let p = 0, q = 1, maxOff = 0;
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          if (Math.abs(A[i][j]) > maxOff) { maxOff = Math.abs(A[i][j]); p = i; q = j; }
        }
      }
      history.push(maxOff);
      if (maxOff < tol) break;
      iterations = it + 1;
      const app = A[p][p], aqq = A[q][q], apq = A[p][q];
      const theta = Math.abs(app - aqq) < 1e-15 ? (apq >= 0 ? Math.PI / 4 : -Math.PI / 4) : 0.5 * Math.atan2(2 * apq, app - aqq);
      const c = Math.cos(theta), s = Math.sin(theta);

      for (let i = 0; i < n; i++) {
        if (i !== p && i !== q) {
          const aip = A[i][p], aiq = A[i][q];
          A[i][p] = A[p][i] = c * aip + s * aiq;
          A[i][q] = A[q][i] = -s * aip + c * aiq;
        }
      }
      A[p][p] = c * c * app + 2 * s * c * apq + s * s * aqq;
      A[q][q] = s * s * app - 2 * s * c * apq + c * c * aqq;
      A[p][q] = A[q][p] = 0;

      for (let i = 0; i < n; i++) {
        const vip = V[i][p], viq = V[i][q];
        V[i][p] = c * vip + s * viq;
        V[i][q] = -s * vip + c * viq;
      }
    }

    const order = Array.from({ length: n }, (_, k) => k).sort((a, b) => A[b][b] - A[a][a]);
    const totalVar = order.reduce((acc, k) => acc + Math.max(0, A[k][k]), 0);
    const pairs = order.map(idx => {
      const lam = this.clean(A[idx][idx]);
      let v = Array.from({ length: n }, (_, i) => V[i][idx]);
      const nv = this.norm(v);
      if (nv > EPS) v = v.map(x => x / nv);
      let dom = 0;
      for (let i = 1; i < n; i++) if (Math.abs(v[i]) > Math.abs(v[dom])) dom = i;
      if (v[dom] < 0) v = v.map(x => -x);
      v = v.map(x => this.clean(x));

      const Sv = this.matvec(S, v);
      const lv = v.map(x => lam * x);
      const error = Math.max(...Sv.map((x, i) => Math.abs(x - lv[i])));
      return {
        lambda: lam,
        v,
        Sv: Sv.map(x => this.clean(x)),
        lv: lv.map(x => this.clean(x)),
        error,
        ok: error < 1e-6,
        explainedRatio: totalVar > EPS ? Math.max(0, lam) / totalVar : 0,
      };
    });

    return {
      pairs,
      eigenvalues: pairs.map(p => p.lambda),
      eigenvectors: pairs.map(p => p.v),
      iterations,
      history,
      totalVariance: this.clean(totalVar),
    };
  },

  pcaProject(X, k = 2) {
    const t0 = performance.now();
    const { S, Xc, means } = this.covarianceMatrix(X);
    const eigen = this.jacobiEigenSymmetric(S);
    const Vk = this.transpose(eigen.eigenvectors.slice(0, k));
    const Z = this.cleanMatrix(this.matmul(Xc, Vk));
    const elapsedMs = performance.now() - t0;
    return { means, Xc, S, eigen, Vk: this.cleanMatrix(Vk), Z, elapsedMs };
  },

  gradeLetter(sc) {
    if (sc >= 85) return "A";
    if (sc >= 78) return "AB";
    if (sc >= 70) return "B";
    if (sc >= 63) return "BC";
    if (sc >= 55) return "C";
    if (sc >= 40) return "D";
    return "E";
  },
};
