/**
 * app.js — Controller UI AcadMatrix Studio
 * Menghubungkan 6 algoritma manual di math_engine.js ke 8 workspace interaktif.
 */

const state = {
  students: DEFAULT_STUDENTS.map(s => ({ id: s.id, scores: [...s.scores] })),
  splKey: "valid",
  view: "pca",
  pcaZoom: 1.0,
  pcaMode: "biplot",
  pcaFilter: "all",
  showLabels: true,
  showZones: true,
  pcaMorph: 0.0,       // 0 = ruang 3D penuh (PC1, PC2, PC3), 1 = bidang PCA 2D (PC1, PC2)
  yaw: -0.58,
  pitch: 0.44,
  autoOrbit: true,
  pcaHovered: null,
  selectedId: null,
  simEnabled: true,
  simScores: [84, 78, 82, 88],
  vecMode: "comb",
  vecA: 0,
  vecB: 4,
  vecC1: 0.5,
  vecRef: "ideal",
  covC1: 2,
  covC2: 3,
  dashSelected: 0,
  splStepIdx: 0,
  splShowAll: false,
  autoDemoRunning: false,
};

let computed = null;
let animFrame = null;
let orbitFrame = null;
let lastOrbitTs = null;
let splTimer = null;
let demoTimers = [];
let dragging3D = false;
let dragMoved = false;
let dragStart = { x: 0, y: 0, yaw: 0, pitch: 0 };

function syncSliderFill(el) {
  if (!el) return;
  const min = Number(el.min || 0), max = Number(el.max || 100), val = Number(el.value || 0);
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  el.style.setProperty("--pct", pct.toFixed(1) + "%");
}
function syncAllSliders() {
  document.querySelectorAll('input[type="range"]').forEach(syncSliderFill);
}

function isLight() {
  return document.body.classList.contains("light-mode");
}

function getActiveWeights(splRes) {
  if (splRes.type === "unique" && splRes.validWeights) {
    return { w: splRes.solution, fromSpl: true };
  }
  return { w: [0.20, 0.15, 0.30, 0.35], fromSpl: false };
}

function recompute() {
  const X = state.students.map(s => s.scores);
  const ids = state.students.map(s => s.id);
  const preset = SPL_PRESETS[state.splKey];
  const tSpl0 = performance.now();
  const splRes = MathCore.solveLinearSystem(preset.A, preset.b);
  const detSpl = MathCore.det(preset.A);
  const splMs = performance.now() - tSpl0;
  const { w, fromSpl } = getActiveWeights(splRes);
  const meanMhs = MathCore.meanPerStudent(X);
  const meanComp = MathCore.meanPerComponent(X);
  const stdComp = MathCore.stdPerComponent(X);
  const finals = MathCore.matvec(X, w).map(v => MathCore.clean(v));
  const pca = MathCore.pcaProject(X, 3); // 3 komponen (PC1, PC2, PC3) untuk proyeksi 3D -> 2D

  computed = { X, ids, preset, splRes, detSpl, splMs, w, fromSpl, meanMhs, meanComp, stdComp, finals, pca };
}

function renderMatrixBracket(el, M, dec = 3) {
  const cols = M[0].length;
  el.innerHTML = M.map(row =>
    `<div class="mat-row" style="grid-template-columns:repeat(${cols},1fr);">${
      row.map(x => `<span>${MathCore.fmt(x, dec)}</span>`).join("")
    }</div>`
  ).join("");
}

function gradeBadgeClass(gr) {
  if (gr === "A") return "pill-ok";
  if (gr === "AB" || gr === "B") return "pill-blue";
  if (gr === "BC" || gr === "C") return "pill-warn";
  return "pill-err";
}

function scoreColor(sc) {
  if (sc >= 80) return "#10b981";
  if (sc >= 65) return "#3b82f6";
  return "#f43f5e";
}

// =============================================================================
// 1. PCA BIPLOT CANVAS (60 FPS + ZOOM + HOVER + EXPORT PNG)
// =============================================================================
function fitCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const rect = cv.getBoundingClientRect();
  cv.width = Math.max(1, Math.round(rect.width * dpr));
  cv.height = Math.max(1, Math.round(rect.height * dpr));
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, W: rect.width, H: rect.height };
}

function getPcaPoints() {
  const { ids, X, finals, pca } = computed;
  return ids.map((id, i) => ({
    id,
    pc1: pca.Z[i][0],
    pc2: pca.Z[i][1],
    pc3: pca.Z[i][2] || 0,
    scores: X[i],
    final: finals[i],
    grade: MathCore.gradeLetter(finals[i]),
    cat: finals[i] >= 80 ? "high" : (finals[i] >= 65 ? "mid" : "low"),
    isSim: false,
  }));
}

function getSimPoint() {
  const { pca, w } = computed;
  const centered = state.simScores.map((v, j) => v - pca.means[j]);
  const coords = MathCore.matmul([centered], pca.Vk)[0]; // [pc1, pc2, pc3]
  const finalSc = MathCore.clean(MathCore.dot(state.simScores, w));
  return {
    id: "MHS-SIM",
    pc1: coords[0],
    pc2: coords[1],
    pc3: coords[2] || 0,
    scores: [...state.simScores],
    final: finalSc,
    grade: MathCore.gradeLetter(finalSc),
    cat: finalSc >= 80 ? "high" : (finalSc >= 65 ? "mid" : "low"),
    isSim: true,
  };
}

function updateSimReadout() {
  if (!computed) return;
  const sp = getSimPoint();
  document.getElementById("simReadout").innerHTML =
    `Akhir: <strong style="color:${scoreColor(sp.final)};">${sp.final.toFixed(1)} (${sp.grade})</strong> &middot; PC1 ${sp.pc1.toFixed(1)}, PC2 ${sp.pc2.toFixed(1)}`;
}

function renderSelectedCard() {
  const box = document.getElementById("selectedStudentCard");
  if (!state.selectedId || !computed) {
    box.style.display = "none";
    return;
  }
  const all = getPcaPoints();
  const sim = state.simEnabled ? getSimPoint() : null;
  const target = state.selectedId === "MHS-SIM" ? sim : all.find(p => p.id === state.selectedId);
  if (!target) { box.style.display = "none"; return; }

  const neighbors = all
    .filter(p => p.id !== target.id)
    .map(p => ({ id: p.id, sim: MathCore.cosineSimilarity(target.scores, p.scores), final: p.final }))
    .sort((a, b) => b.sim - a.sim)
    .slice(0, 3);

  const barCols = ["#22d3ee", "#10b981", "#3b82f6", "#f59e0b"];
  box.style.display = "block";
  box.innerHTML = `
    <div class="sc-head">
      <span>${target.id} &middot; ${target.final.toFixed(1)} (${target.grade})</span>
      <button class="btn btn-ghost" id="btnClearSel" style="padding:2px 6px;font-size:0.68rem;">Tutup</button>
    </div>
    <div class="mini-bars">
      ${COMP_NAMES.map((nm, j) => `<div class="mb-row">
        <span style="color:var(--text-dim);">${nm}</span>
        <div class="mb-trk"><div class="mb-fl" style="width:${target.scores[j]}%;background:${barCols[j]};"></div></div>
        <span class="mono" style="text-align:right;color:var(--text-main);">${target.scores[j]}</span>
      </div>`).join("")}
    </div>
    <div style="font-size:0.69rem;color:var(--text-dim);margin-bottom:3px;">3 Tetangga Terdekat (Cosine Similarity):</div>
    <div class="mono" style="font-size:0.71rem;line-height:1.45;">
      ${neighbors.map(nb => `${nb.id} &rarr; cos=${nb.sim.toFixed(4)} (${nb.final.toFixed(1)})`).join("<br/>")}
    </div>`;
  document.getElementById("btnClearSel").onclick = () => {
    state.selectedId = null;
    renderSelectedCard();
    drawPcaCanvas();
  };
}

function drawPcaCanvas() {
  const cv = document.getElementById("pcaCanvas");
  if (!cv || !computed) return;
  const { ctx, W, H } = fitCanvas(cv);
  const ptsAll = getPcaPoints();
  const pts = state.pcaFilter === "all" ? ptsAll : ptsAll.filter(p => p.cat === state.pcaFilter);
  const simPt = state.simEnabled ? getSimPoint() : null;
  const { pca } = computed;
  const ratios = pca.eigen.pairs.slice(0, 3).map(p => (p.explainedRatio * 100).toFixed(1));

  // Skala ruang berdasarkan PC1, PC2, PC3
  const maxVal = Math.max(
    12,
    ...ptsAll.map(p => Math.max(Math.abs(p.pc1), Math.abs(p.pc2), Math.abs(p.pc3))),
    simPt ? Math.max(Math.abs(simPt.pc1), Math.abs(simPt.pc2), Math.abs(simPt.pc3)) : 0
  ) * 1.24;

  const m = state.pcaMorph; // 0 = 3D, 1 = 2D penuh
  const curYaw = state.yaw * (1 - m);
  const curPitch = state.pitch * (1 - m);
  const zKeep = 1 - m; // komponen PC3 meluncur ke 0 saat diproyeksikan ke 2D

  const cy = Math.cos(curYaw), sy = Math.sin(curYaw);
  const cp = Math.cos(curPitch), sp = Math.sin(curPitch);
  const cx = W / 2, cyScr = H / 2 + 4;
  const baseScale = (Math.min(W, H) * 0.41 * state.pcaZoom) / maxVal;
  const camDist = maxVal * 5.2;

  function project3D(x, y, z) {
    // Rotasi Y (yaw) lalu X (pitch); sumbu Z (PC3) dibuat arah vertikal di 3D saat diputar
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    const persp = 1 - (1 - m) * 0.35 + ((1 - m) * 0.35) * (camDist / (camDist - z2));
    const sc = baseScale * persp;
    return { sx: cx + x1 * sc, sy: cyScr - y2 * sc, depth: z2, sc };
  }

  ctx.clearRect(0, 0, W, H);
  const light = isLight();

  // 1) Bidang Proyeksi 2D (Lantai PC1–PC2) + Wireframe Kubus 3D + Corner Reticles
  const gLim = maxVal * 0.88;
  const zH = gLim * 0.45 * zKeep;
  const corners = [
    project3D(-gLim, -gLim, 0), project3D(gLim, -gLim, 0),
    project3D(gLim, gLim, 0), project3D(-gLim, gLim, 0),
  ];
  ctx.save();
  ctx.beginPath();
  corners.forEach((c, i) => (i === 0 ? ctx.moveTo(c.sx, c.sy) : ctx.lineTo(c.sx, c.sy)));
  ctx.closePath();
  ctx.fillStyle = light ? "rgba(2, 132, 199, 0.045)" : "rgba(34, 211, 238, 0.05)";
  ctx.fill();
  ctx.strokeStyle = light ? "rgba(2, 132, 199, 0.32)" : "rgba(34, 211, 238, 0.30)";
  ctx.lineWidth = 1.1;
  ctx.stroke();

  // Wireframe ruang 3D halus (tiang sudut & bingkai atas saat zKeep > 0.05)
  if (zKeep > 0.05) {
    const topC = [
      project3D(-gLim, -gLim, zH), project3D(gLim, -gLim, zH),
      project3D(gLim, gLim, zH), project3D(-gLim, gLim, zH),
    ];
    ctx.strokeStyle = light ? "rgba(100, 116, 139, 0.16)" : "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 0.85;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    topC.forEach((c, i) => (i === 0 ? ctx.moveTo(c.sx, c.sy) : ctx.lineTo(c.sx, c.sy)));
    ctx.closePath();
    ctx.stroke();
    for (let i = 0; i < 4; i++) {
      ctx.beginPath();
      ctx.moveTo(corners[i].sx, corners[i].sy);
      ctx.lineTo(topC[i].sx, topC[i].sy);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  // Garis grid pada bidang proyeksi PC1–PC2
  const steps = 4;
  for (let k = -steps; k <= steps; k++) {
    const v = (k / steps) * gLim;
    const a1 = project3D(v, -gLim, 0), a2 = project3D(v, gLim, 0);
    const b1 = project3D(-gLim, v, 0), b2 = project3D(gLim, v, 0);
    ctx.strokeStyle = k === 0
      ? (light ? "rgba(15, 23, 42, 0.35)" : "rgba(148, 163, 184, 0.42)")
      : (light ? "rgba(148, 163, 184, 0.22)" : "rgba(51, 65, 85, 0.42)");
    ctx.lineWidth = k === 0 ? 1.35 : 0.75;
    ctx.beginPath(); ctx.moveTo(a1.sx, a1.sy); ctx.lineTo(a2.sx, a2.sy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(b1.sx, b1.sy); ctx.lineTo(b2.sx, b2.sy); ctx.stroke();
  }
  ctx.restore();

  // Sumbu PC3 (hanya terlihat saat mode 3D / morph < 0.95)
  if (zKeep > 0.05) {
    const zBot = project3D(0, 0, -gLim * 0.55 * zKeep);
    const zTop = project3D(0, 0, gLim * 0.55 * zKeep);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = light ? "rgba(100, 116, 139, 0.5)" : "rgba(148, 163, 184, 0.45)";
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(zBot.sx, zBot.sy); ctx.lineTo(zTop.sx, zTop.sy); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = light ? "#64748b" : "#94a3b8";
    ctx.font = "600 10.5px 'JetBrains Mono', monospace";
    ctx.fillText(`PC3 (${ratios[2]}%)`, zTop.sx + 6, zTop.sy + 3);
    ctx.restore();
  }

  // Label ujung sumbu PC1 & PC2
  const pXEnd = project3D(gLim * 1.04, 0, 0);
  const pYEnd = project3D(0, gLim * 1.04, 0);
  ctx.fillStyle = light ? "#0284c7" : "#22d3ee";
  ctx.font = "700 11px 'JetBrains Mono', monospace";
  ctx.fillText(`PC1 (${ratios[0]}%)`, pXEnd.sx - 28, pXEnd.sy - 8);
  ctx.fillText(`PC2 (${ratios[1]}%)`, pYEnd.sx + 6, pYEnd.sy + 4);

  // 2) Area Klaster pada bidang 2D
  if (state.showZones && state.pcaMode !== "vectors") {
    [["high", "#10b981"], ["mid", "#3b82f6"], ["low", "#ef4444"]].forEach(([cat, col]) => {
      const sub = pts.filter(p => p.cat === cat);
      if (!sub.length) return;
      const mx = sub.reduce((a, p) => a + p.pc1, 0) / sub.length;
      const my = sub.reduce((a, p) => a + p.pc2, 0) / sub.length;
      const c2 = project3D(mx, my, 0);
      const rad = Math.max(24, ...sub.map(p => {
        const pp = project3D(p.pc1, p.pc2, 0);
        return Math.hypot(pp.sx - c2.sx, pp.sy - c2.sy) + 16;
      }));
      ctx.save();
      ctx.beginPath(); ctx.arc(c2.sx, c2.sy, rad, 0, Math.PI * 2);
      ctx.fillStyle = col + "12"; ctx.fill();
      ctx.setLineDash([4, 4]); ctx.strokeStyle = col + "50"; ctx.lineWidth = 1; ctx.stroke();
      ctx.restore();
    });
  }

  // 3) Vektor Loading Fitur (Biplot) pada bidang PC1–PC2
  if (state.pcaMode !== "scatter") {
    const o3 = project3D(0, 0, 0);
    const vLen = gLim * 0.72;
    COMP_NAMES.forEach((name, j) => {
      const tip3 = project3D(pca.Vk[j][0] * vLen, pca.Vk[j][1] * vLen, (pca.Vk[j][2] || 0) * vLen * zKeep);
      ctx.save();
      ctx.strokeStyle = "#f59e0b"; ctx.fillStyle = "#f59e0b"; ctx.lineWidth = 1.7;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(o3.sx, o3.sy); ctx.lineTo(tip3.sx, tip3.sy); ctx.stroke();
      ctx.setLineDash([]);
      const ang = Math.atan2(tip3.sy - o3.sy, tip3.sx - o3.sx), hl = 8;
      ctx.beginPath(); ctx.moveTo(tip3.sx, tip3.sy);
      ctx.lineTo(tip3.sx - hl * Math.cos(ang - 0.38), tip3.sy - hl * Math.sin(ang - 0.38));
      ctx.lineTo(tip3.sx - hl * Math.cos(ang + 0.38), tip3.sy - hl * Math.sin(ang + 0.38));
      ctx.closePath(); ctx.fill();

      ctx.font = "600 10.5px 'JetBrains Mono', monospace";
      const tw = ctx.measureText(name).width + 10;
      const bx = tip3.sx + (tip3.sx >= o3.sx ? 6 : -tw - 6), by = tip3.sy - 9;
      ctx.fillStyle = light ? "#fffbeb" : "#1c1911";
      ctx.strokeStyle = "#d97706";
      ctx.beginPath(); ctx.roundRect(bx, by, tw, 18, 4); ctx.fill(); ctx.stroke();
      ctx.fillStyle = light ? "#92400e" : "#fcd34d";
      ctx.fillText(name, bx + 5, by + 12.5);
      ctx.restore();
    });
  }

  // 4) Gabungkan semua titik + garis tetangga terdekat jika ada yang dipilih
  const renderList = state.pcaMode === "vectors" ? [] : [...pts, ...(simPt ? [simPt] : [])];
  const projected = renderList.map((p, idx) => {
    const zCur = p.pc3 * zKeep;
    return {
      ...p,
      idx,
      pt3: project3D(p.pc1, p.pc2, zCur),
      ptFlat: project3D(p.pc1, p.pc2, 0),
    };
  });

  // Garis koneksi ke 3 tetangga terdekat (jika ada titik diklik) + Spotlight set
  const focusId = state.selectedId || state.pcaHovered;
  const spotlightIds = new Set();
  if (focusId) spotlightIds.add(focusId);

  if (state.selectedId && projected.length) {
    const sel = projected.find(p => p.id === state.selectedId);
    if (sel) {
      const nbs = projected
        .filter(p => p.id !== sel.id && !p.isSim)
        .map(p => ({ p, sim: MathCore.cosineSimilarity(sel.scores, p.scores) }))
        .sort((a, b) => b.sim - a.sim)
        .slice(0, 3);
      nbs.forEach(({ p, sim }) => {
        spotlightIds.add(p.id);
        ctx.save();
        ctx.strokeStyle = light ? "rgba(2, 132, 199, 0.72)" : "rgba(34, 211, 238, 0.78)";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(sel.pt3.sx, sel.pt3.sy); ctx.lineTo(p.pt3.sx, p.pt3.sy); ctx.stroke();
        ctx.setLineDash([]);
        const mx = (sel.pt3.sx + p.pt3.sx) / 2, my = (sel.pt3.sy + p.pt3.sy) / 2;
        ctx.fillStyle = light ? "#0284c7" : "#22d3ee";
        ctx.font = "600 9.5px 'JetBrains Mono', monospace";
        ctx.fillText(sim.toFixed(3), mx + 4, my - 4);
        ctx.restore();
      });
    }
  }

  // Urutkan depth agar titik depan menutupi titik belakang
  const sorted = [...projected].sort((a, b) => a.pt3.depth - b.pt3.depth);

  sorted.forEach(p => {
    const { sx, sy } = p.pt3;
    const { sx: fx, sy: fy } = p.ptFlat;
    const col = p.isSim ? "#22d3ee" : scoreColor(p.final);
    const isH = state.pcaHovered === p.id;
    const isSel = state.selectedId === p.id;
    const dimmed = Boolean(state.selectedId) && !spotlightIds.has(p.id) && !p.isSim;

    ctx.save();
    if (dimmed) ctx.globalAlpha = 0.25;

    // Garis jatuh ortogonal ke bidang PC1–PC2 (menunjukkan reduksi dimensi!)
    if (zKeep > 0.03 && Math.hypot(sx - fx, sy - fy) > 2) {
      ctx.save();
      ctx.strokeStyle = col + "66";
      ctx.lineWidth = 1.1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(fx, fy); ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(fx, fy, 2.6, 0, Math.PI * 2);
      ctx.fillStyle = col + "88"; ctx.fill();
      ctx.restore();
    }

    // Gambar titik (Berlian untuk MHS-SIM, Node 3D Berlapis untuk mahasiswa dataset)
    if (p.isSim) {
      const r = isH || isSel ? 10 : 8.5;
      ctx.save();
      ctx.beginPath(); ctx.arc(sx, sy, r + 5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(34, 211, 238, 0.16)"; ctx.fill();
      ctx.beginPath();
      ctx.moveTo(sx, sy - r); ctx.lineTo(sx + r, sy); ctx.lineTo(sx, sy + r); ctx.lineTo(sx - r, sy);
      ctx.closePath();
      ctx.fillStyle = "#22d3ee"; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = light ? "#0f172a" : "#ffffff"; ctx.stroke();
      ctx.restore();
    } else {
      const baseR = 5.2 + Math.max(0, (p.final - 45) / 55) * 3.4;
      const r = isH || isSel ? baseR + 2.4 : baseR;
      ctx.beginPath(); ctx.arc(sx, sy, r + 3.2, 0, Math.PI * 2);
      ctx.fillStyle = col + "22"; ctx.fill();
      const sg = ctx.createRadialGradient(sx - r * 0.35, sy - r * 0.35, r * 0.15, sx, sy, r);
      sg.addColorStop(0, "#ffffff");
      sg.addColorStop(0.32, col);
      sg.addColorStop(1, col);
      ctx.beginPath(); ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.fillStyle = sg; ctx.fill();
      ctx.lineWidth = isH || isSel ? 2.2 : 1.2;
      ctx.strokeStyle = isH || isSel ? (light ? "#0f172a" : "#ffffff") : (light ? "#ffffff" : "#070b12");
      ctx.stroke();
    }

    if (isSel) {
      ctx.beginPath(); ctx.arc(sx, sy, 14, 0, Math.PI * 2);
      ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 1.6; ctx.stroke();
    }

    if (state.showLabels || isH || isSel || p.isSim) {
      ctx.font = (isH || isSel || p.isSim) ? "700 11px 'JetBrains Mono', monospace" : "500 10px 'JetBrains Mono', monospace";
      ctx.fillStyle = p.isSim ? (light ? "#0284c7" : "#22d3ee") : (isH || isSel ? (light ? "#0f172a" : "#ffffff") : (light ? "#475569" : "#94a3b8"));
      ctx.fillText(p.id, sx + 11, sy + 4);
    }
    ctx.restore();
  });

  // Update HUD kamera live
  const yawDeg = Math.round(((curYaw * 180 / Math.PI) % 360 + 540) % 360 - 180);
  const pitchDeg = Math.round(curPitch * 180 / Math.PI);
  const hudCam = document.getElementById("hudCam");
  if (hudCam) {
    hudCam.textContent = m > 0.96 ? "Tampilan Ortografik 2D" : `Yaw ${yawDeg}° · Pitch ${pitchDeg}°`;
  }

  // Simpan daftar titik terproyeksi untuk hover & klik
  cv._pcaProjected = projected;
}

function startOrbitLoop() {
  if (orbitFrame) cancelAnimationFrame(orbitFrame);
  lastOrbitTs = null;
  function tick(ts) {
    if (state.view === "pca" && state.autoOrbit && !dragging3D && state.pcaMorph < 0.95 && !animFrame) {
      if (lastOrbitTs !== null) {
        const dt = Math.min(50, ts - lastOrbitTs);
        state.yaw += dt * 0.00028;
        drawPcaCanvas();
      }
      lastOrbitTs = ts;
    } else {
      lastOrbitTs = null;
    }
    orbitFrame = requestAnimationFrame(tick);
  }
  orbitFrame = requestAnimationFrame(tick);
}

function animateMorphTo(targetMorph) {
  if (animFrame) cancelAnimationFrame(animFrame);
  const startMorph = state.pcaMorph;
  let t0 = null;
  const dur = 850;
  function step(ts) {
    if (t0 === null) t0 = ts;
    const p = Math.min(1, (ts - t0) / dur);
    const ease = p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
    state.pcaMorph = startMorph + (targetMorph - startMorph) * ease;
    const pct = Math.round(state.pcaMorph * 100);
    const mEl = document.getElementById("pcaMorph");
    mEl.value = pct;
    syncSliderFill(mEl);
    document.getElementById("pcaMorphLbl").textContent = pct + "%";
    document.getElementById("btnView3D").classList.toggle("active", pct < 50);
    document.getElementById("btnView2D").classList.toggle("active", pct >= 50);
    drawPcaCanvas();
    if (p < 1) {
      animFrame = requestAnimationFrame(step);
    } else {
      animFrame = null;
    }
  }
  animFrame = requestAnimationFrame(step);
}

function playPcaAnim() {
  state.pcaMorph = 0;
  animateMorphTo(1);
}

// =============================================================================
// 2. RENDER INSPEKTOR & VIEWS
// =============================================================================
function renderPcaView() {
  const { pca, X } = computed;
  const eg = pca.eigen;
  const v12 = ((eg.pairs[0].explainedRatio + eg.pairs[1].explainedRatio) * 100).toFixed(2);
  const detS = MathCore.det(pca.S);

  document.getElementById("pcaDimText").textContent = `${X.length} × 4  ->  ${X.length} × 2`;
  renderMatrixBracket(document.getElementById("inspV2"), pca.Vk.map(r => r.slice(0, 2)), 4);

  // Stacked Variance Bar + HUD Top-Left
  const vCols = ["#22d3ee", "#10b981", "#3b82f6", "#475569"];
  const pcts = eg.pairs.map(p => (p.explainedRatio * 100));
  document.getElementById("inspVarBar").innerHTML = pcts.map((v, i) =>
    `<div class="var-seg" style="width:${v.toFixed(2)}%;background:${vCols[i]};" title="PC${i + 1}: ${v.toFixed(1)}%"></div>`
  ).join("");
  document.getElementById("inspVarLeg").innerHTML =
    `<span>PC1 ${pcts[0].toFixed(1)}%</span><span>PC2 ${pcts[1].toFixed(1)}%</span><span>Total ${v12}%</span>`;
  document.getElementById("hudTopLeft").textContent =
    `PC1 ${pcts[0].toFixed(1)}% · PC2 ${pcts[1].toFixed(1)}% · Variansi Terjaga ${v12}%`;

  document.getElementById("inspPcaKv").innerHTML = `
    <div class="kv"><span class="k">Determinan S</span><span class="v">${MathCore.fmt(detS, 1)}</span></div>
    <div class="kv"><span class="k">Trace S</span><span class="v">${MathCore.fmt(eg.totalVariance, 2)}</span></div>
    <div class="kv"><span class="k">Rank S</span><span class="v">${MathCore.rank(pca.S)} / 4</span></div>
    <div class="kv"><span class="k">Eigen PC1, PC2</span><span class="v accent">${MathCore.fmt(eg.eigenvalues[0], 1)}, ${MathCore.fmt(eg.eigenvalues[1], 1)}</span></div>
    <div class="kv"><span class="k">Status S</span><span class="v ${Math.abs(detS) > EPS ? "ok" : "err"}">${Math.abs(detS) > EPS ? "Nonsingular" : "Singular"}</span></div>
    <div class="kv"><span class="k">Rotasi Jacobi</span><span class="v">${eg.iterations} iter &middot; ${pca.elapsedMs.toFixed(2)} ms</span></div>
  `;
  document.getElementById("inspPcaNote").innerHTML =
    `<strong>Ringkasan:</strong> Geser slider <em>Proyeksi 3D &rarr; 2D</em> untuk mereduksi komponen PC3 ke bidang PC1–PC2 (${v12}% variansi).`;

  updateSimReadout();
  renderSelectedCard();
  drawPcaCanvas();
}

function renderDashboardView() {
  const { ids, X, finals, meanMhs, meanComp, stdComp } = computed;
  const n = ids.length;
  const avg = finals.reduce((a, b) => a + b, 0) / n;
  const bestI = finals.reduce((bi, v, i, arr) => (v > arr[bi] ? i : bi), 0);
  const lowI = finals.reduce((li, v, i, arr) => (v < arr[li] ? i : li), 0);
  const passCnt = finals.filter(v => v >= 65).length;

  document.getElementById("dashKpis").innerHTML = `
    <div class="kpi-card" style="--kpi-c:#22d3ee;"><div class="k">Rata-rata Kelas</div><div class="v">${avg.toFixed(2)}</div><div class="s">Transformasi y = X · w</div></div>
    <div class="kpi-card" style="--kpi-c:#10b981;"><div class="k">Performa Tertinggi</div><div class="v">${ids[bestI]} (${finals[bestI].toFixed(1)})</div><div class="s">Mutu ${MathCore.gradeLetter(finals[bestI])}</div></div>
    <div class="kpi-card" style="--kpi-c:#f59e0b;"><div class="k">Ketuntasan (&ge; 65)</div><div class="v">${(passCnt / n * 100).toFixed(1)}%</div><div class="s">${passCnt} dari ${n} mahasiswa</div></div>
    <div class="kpi-card" style="--kpi-c:#ef4444;"><div class="k">Perlu Bimbingan</div><div class="v">${ids[lowI]} (${finals[lowI].toFixed(1)})</div><div class="s">Mutu ${MathCore.gradeLetter(finals[lowI])}</div></div>
  `;

  // Bar Chart Canvas
  const cB = document.getElementById("barCanvas");
  const { ctx: cb, W: wb, H: hb } = fitCanvas(cB);
  const light = isLight();
  const cols = ["#22d3ee", "#10b981", "#3b82f6", "#f59e0b"];
  const padL = 34, padR = 14, padT = 22, padB = 34, pw = wb - padL - padR, ph = hb - padT - padB;
  [0, 25, 50, 75, 100].forEach(g => {
    const y = padT + ph * (1 - g / 100);
    cb.strokeStyle = light ? "#e2e8f0" : "#1e2c44";
    cb.beginPath(); cb.moveTo(padL, y); cb.lineTo(wb - padR, y); cb.stroke();
    cb.fillStyle = "#64748b"; cb.font = "10px 'JetBrains Mono', monospace";
    cb.fillText(String(g), 6, y + 3);
  });
  const slot = pw / 4, bw = Math.min(48, slot * 0.52);
  COMP_NAMES.forEach((nm, i) => {
    const x = padL + i * slot + (slot - bw) / 2;
    const bh = (meanComp[i] / 100) * ph, y = padT + ph - bh;
    cb.fillStyle = cols[i];
    cb.beginPath(); cb.roundRect(x, y, bw, Math.max(2, bh), [5, 5, 0, 0]); cb.fill();
    cb.textAlign = "center";
    cb.fillStyle = light ? "#0f172a" : "#f1f5f9"; cb.font = "600 11px 'JetBrains Mono', monospace";
    cb.fillText(meanComp[i].toFixed(1), x + bw / 2, y - 6);
    cb.fillStyle = light ? "#334155" : "#cbd5e1"; cb.font = "600 11px Inter, sans-serif";
    cb.fillText(nm, x + bw / 2, hb - 15);
    cb.fillStyle = "#64748b"; cb.font = "9.5px 'JetBrains Mono', monospace";
    cb.fillText(`SD ${stdComp[i].toFixed(1)}`, x + bw / 2, hb - 3);
  });
  cb.textAlign = "start";

  // Donut Chart Canvas
  const cD = document.getElementById("donutCanvas");
  const { ctx: cd, W: wd, H: hd } = fitCanvas(cD);
  const grades = finals.map(s => MathCore.gradeLetter(s));
  const buckets = [
    ["A (>=85)", grades.filter(g => g === "A").length, "#10b981"],
    ["AB (78-84)", grades.filter(g => g === "AB").length, "#22d3ee"],
    ["B (70-77)", grades.filter(g => g === "B").length, "#3b82f6"],
    ["BC-C (55-69)", grades.filter(g => g === "BC" || g === "C").length, "#f59e0b"],
    ["D-E (<55)", grades.filter(g => g === "D" || g === "E").length, "#ef4444"],
  ].filter(b => b[1] > 0);
  const cx = Math.min(wd * 0.3, 108), cy = hd * 0.5, rad = Math.min(cx - 16, hd * 0.38);
  let ang = -Math.PI / 2;
  buckets.forEach(([, val, col]) => {
    const sw = (val / n) * Math.PI * 2;
    cd.beginPath(); cd.arc(cx, cy, rad, ang, ang + sw);
    cd.strokeStyle = col; cd.lineWidth = 17; cd.stroke();
    ang += sw;
  });
  cd.textAlign = "center";
  cd.fillStyle = light ? "#0f172a" : "#f1f5f9"; cd.font = "700 18px 'JetBrains Mono', monospace";
  cd.fillText(avg.toFixed(1), cx, cy + 4);
  cd.fillStyle = "#64748b"; cd.font = "500 10px Inter, sans-serif";
  cd.fillText("Rata-rata", cx, cy + 18);
  cd.textAlign = "start";
  const lx = cx + rad + 22;
  let ly = cy - (buckets.length * 23) / 2 + 12;
  buckets.forEach(([lbl, val, col]) => {
    cd.fillStyle = col; cd.beginPath(); cd.roundRect(lx, ly - 9, 10, 10, 2); cd.fill();
    cd.fillStyle = light ? "#1e293b" : "#e2e8f0"; cd.font = "500 11.5px Inter, sans-serif";
    cd.fillText(lbl, lx + 16, ly);
    cd.fillStyle = "#64748b"; cd.font = "600 11px 'JetBrains Mono', monospace";
    cd.fillText(`${val} mhs`, wd - 50, ly);
    ly += 24;
  });

  // Ranking Table (clickable rows -> update Dashboard Spotlight!)
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => finals[b] - finals[a]);
  if (state.dashSelected >= n) state.dashSelected = order[0];
  document.getElementById("dashTable").innerHTML = `
    <table><thead><tr><th>Rank</th><th>ID</th><th>Tugas</th><th>Kuis</th><th>UTS</th><th>UAS</th><th>Rata</th><th>Nilai Akhir (X·w)</th><th>Mutu</th></tr></thead>
    <tbody>${order.map((i, rk) => {
      const sc = finals[i], gr = MathCore.gradeLetter(sc);
      const act = i === state.dashSelected ? "row-active" : "";
      return `<tr class="row-clickable ${act}" data-dash-i="${i}"><td>${String(rk + 1).padStart(2, "0")}</td><td><strong>${ids[i]}</strong></td>
        <td>${X[i][0]}</td><td>${X[i][1]}</td><td>${X[i][2]}</td><td>${X[i][3]}</td>
        <td>${meanMhs[i].toFixed(1)}</td>
        <td><strong>${sc.toFixed(2)}</strong><span class="bar-track"><span class="bar-fill" style="width:${Math.min(100, sc)}%;background:${scoreColor(sc)};"></span></span></td>
        <td><span class="pill ${gradeBadgeClass(gr)}">${gr}</span></td></tr>`;
    }).join("")}</tbody></table>`;

  document.querySelectorAll("[data-dash-i]").forEach(tr => {
    tr.onclick = () => {
      state.dashSelected = Number(tr.dataset.dashI);
      renderDashboardView();
    };
  });

  // Render Dashboard Spotlight (Mini Radar + KV)
  const si = state.dashSelected;
  const scSel = finals[si], grSel = MathCore.gradeLetter(scSel);
  const { pca } = computed;
  const mCv = document.getElementById("dashMiniRadar");
  const { ctx: mr, W: mw, H: mh } = fitCanvas(mCv);
  const mcx = mw / 2, mcy = mh / 2, mR = Math.min(mw, mh) * 0.35;
  const angs = COMP_NAMES.map((_, i) => -Math.PI / 2 + (i * Math.PI * 2) / 4);
  mr.clearRect(0, 0, mw, mh);
  [33, 66, 100].forEach(lv => {
    mr.beginPath();
    angs.forEach((a, i) => {
      const x = mcx + Math.cos(a) * (lv / 100) * mR, y = mcy + Math.sin(a) * (lv / 100) * mR;
      if (i === 0) mr.moveTo(x, y); else mr.lineTo(x, y);
    });
    mr.closePath();
    mr.strokeStyle = light ? "#cbd5e1" : "#22314a"; mr.stroke();
  });
  angs.forEach((a, i) => {
    mr.fillStyle = light ? "#334155" : "#94a3b8"; mr.font = "600 10.5px Inter, sans-serif";
    mr.textAlign = "center"; mr.textBaseline = "middle";
    mr.fillText(COMP_NAMES[i], mcx + Math.cos(a) * (mR + 18), mcy + Math.sin(a) * (mR + 14));
  });
  // Rata-rata kelas (garis putus-putus)
  mr.save(); mr.beginPath();
  meanComp.forEach((v, i) => {
    const x = mcx + Math.cos(angs[i]) * (v / 100) * mR, y = mcy + Math.sin(angs[i]) * (v / 100) * mR;
    if (i === 0) mr.moveTo(x, y); else mr.lineTo(x, y);
  });
  mr.closePath(); mr.setLineDash([4, 3]); mr.strokeStyle = "#64748b"; mr.lineWidth = 1.4; mr.stroke(); mr.restore();
  // Profil mahasiswa terpilih
  const pCol = scoreColor(scSel);
  mr.beginPath();
  X[si].forEach((v, i) => {
    const x = mcx + Math.cos(angs[i]) * (v / 100) * mR, y = mcy + Math.sin(angs[i]) * (v / 100) * mR;
    if (i === 0) mr.moveTo(x, y); else mr.lineTo(x, y);
  });
  mr.closePath(); mr.fillStyle = pCol + "2a"; mr.fill(); mr.strokeStyle = pCol; mr.lineWidth = 2; mr.stroke();

  document.getElementById("dashSpotlightKv").innerHTML = `
    <div class="kv"><span class="k">Mahasiswa</span><span class="v accent">${ids[si]}</span></div>
    <div class="kv"><span class="k">Nilai Akhir / Mutu</span><span class="v">${scSel.toFixed(2)} (${grSel})</span></div>
    <div class="kv"><span class="k">Koordinat PCA</span><span class="v">(${pca.Z[si][0].toFixed(1)}, ${pca.Z[si][1].toFixed(1)})</span></div>
    <div class="kv"><span class="k">Skor [T, K, UTS, UAS]</span><span class="v">[${X[si].join(", ")}]</span></div>
  `;
}

function renderMatrixView() {
  const { ids, X, meanComp, meanMhs } = computed;
  document.getElementById("editableMatrix").innerHTML = `
    <table><thead><tr><th>ID</th><th>Tugas</th><th>Kuis</th><th>UTS</th><th>UAS</th><th>Rata-rata</th><th>Aksi</th></tr></thead>
    <tbody>${state.students.map((st, i) => `<tr>
      <td><strong>${st.id}</strong></td>
      ${st.scores.map((v, j) => `<td><input class="cell-inp" type="number" min="0" max="100" value="${v}" data-row="${i}" data-col="${j}" /></td>`).join("")}
      <td>${meanMhs[i].toFixed(2)}</td>
      <td><button class="btn btn-ghost" data-del="${i}" style="padding:3px 7px;font-size:0.72rem;" ${state.students.length <= 4 ? "disabled" : ""}>Hapus</button></td>
    </tr>`).join("")}</tbody></table>`;

  const XT = MathCore.transpose(X);
  document.getElementById("transposeTable").innerHTML = `
    <table><thead><tr><th>Komponen</th>${ids.map(id => `<th>${id}</th>`).join("")}</tr></thead>
    <tbody>${COMP_NAMES.map((nm, i) => `<tr><td><strong>${nm}</strong></td>${XT[i].map(v => `<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table>`;

  document.getElementById("inspMatrixKv").innerHTML = `
    <div class="kv"><span class="k">Ordo Matriks X</span><span class="v">${X.length} × 4</span></div>
    <div class="kv"><span class="k">Ordo Transpose Xᵀ</span><span class="v">4 × ${X.length}</span></div>
    <div class="kv"><span class="k">Elemen x(1,4)</span><span class="v accent">${X[0][3]}</span></div>
    <div class="kv"><span class="k">Mean Tugas</span><span class="v">${meanComp[0].toFixed(2)}</span></div>
    <div class="kv"><span class="k">Mean Kuis</span><span class="v">${meanComp[1].toFixed(2)}</span></div>
    <div class="kv"><span class="k">Mean UTS</span><span class="v">${meanComp[2].toFixed(2)}</span></div>
    <div class="kv"><span class="k">Mean UAS</span><span class="v">${meanComp[3].toFixed(2)}</span></div>
  `;

  document.querySelectorAll(".cell-inp").forEach(inp => {
    inp.onchange = () => {
      const r = Number(inp.dataset.row), c = Number(inp.dataset.col);
      state.students[r].scores[c] = Math.max(0, Math.min(100, Number(inp.value) || 0));
      recompute();
      renderMatrixView();
    };
  });
  document.querySelectorAll("[data-del]").forEach(btn => {
    btn.onclick = () => {
      state.students.splice(Number(btn.dataset.del), 1);
      recompute();
      syncStudentSelects();
      renderMatrixView();
    };
  });
}

function renderProfileView() {
  const { ids, X } = computed;
  const idxA = Math.min(state.vecA, ids.length - 1);
  const idxB = Math.min(state.vecB, ids.length - 1);
  const u = X[idxA], v = X[idxB];
  const refMap = {
    ideal: [100, 100, 100, 100],
    exam: [60, 70, 100, 100],
    task: [100, 90, 65, 65],
  };

  let series = [];
  if (state.vecMode === "comb") {
    const c1 = state.vecC1, c2 = MathCore.clean(1 - c1);
    const comb = MathCore.linearCombination(c1, u, c2, v);
    const cos = MathCore.cosineSimilarity(u, v);
    const deg = Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI;
    series = [
      { name: ids[idxA], vals: u, color: "#22d3ee", dashed: false },
      { name: ids[idxB], vals: v, color: "#ef4444", dashed: false },
      { name: `${c1}u + ${c2}v`, vals: comb, color: "#f59e0b", dashed: true },
    ];
    document.getElementById("radarSubhead").textContent = `Kombinasi Linier: ${c1}·${ids[idxA]} + ${c2}·${ids[idxB]}`;
    document.getElementById("inspVecKv").innerHTML = `
      <div class="kv"><span class="k">u (${ids[idxA]})</span><span class="v">[${u.join(", ")}]</span></div>
      <div class="kv"><span class="k">v (${ids[idxB]})</span><span class="v">[${v.join(", ")}]</span></div>
      <div class="kv"><span class="k">c1·u + c2·v</span><span class="v accent">[${comb.map(x => MathCore.fmt(x, 1)).join(", ")}]</span></div>
      <div class="kv"><span class="k">Dot Product u·v</span><span class="v">${MathCore.fmt(MathCore.dot(u, v), 1)}</span></div>
      <div class="kv"><span class="k">Norma ||u||, ||v||</span><span class="v">${MathCore.norm(u).toFixed(1)}, ${MathCore.norm(v).toFixed(1)}</span></div>
      <div class="kv"><span class="k">Cosine Similarity</span><span class="v ok">${cos.toFixed(5)}</span></div>
      <div class="kv"><span class="k">Sudut Vektor</span><span class="v">${deg.toFixed(2)} deg</span></div>
    `;
    document.getElementById("inspVecNote").textContent =
      "Semakin mendekati 1.00000 nilai cosine similarity, semakin identik pola distribusi nilai antar dua mahasiswa di ruang R4.";
  } else {
    const r = refMap[state.vecRef];
    const pr = MathCore.orthogonalProjection(u, r);
    series = [
      { name: ids[idxA], vals: u, color: "#22d3ee", dashed: false },
      { name: "Proyeksi proj_r(u)", vals: pr.proj, color: "#10b981", dashed: true },
      { name: "Referensi r", vals: r, color: "#64748b", dashed: true },
    ];
    document.getElementById("radarSubhead").textContent = `Proyeksi Ortogonal ${ids[idxA]} ke Vektor Referensi`;
    document.getElementById("inspVecKv").innerHTML = `
      <div class="kv"><span class="k">Skalar alpha</span><span class="v accent">${pr.alpha.toFixed(4)}</span></div>
      <div class="kv"><span class="k">Proyeksi p</span><span class="v">[${pr.proj.map(x => MathCore.fmt(x, 1)).join(", ")}]</span></div>
      <div class="kv"><span class="k">Residu e = u - p</span><span class="v">[${pr.residual.map(x => MathCore.fmt(x, 1)).join(", ")}]</span></div>
      <div class="kv"><span class="k">Uji Ortogonal e·r</span><span class="v ok">${pr.orthoDot.toExponential(1)} (PASS)</span></div>
      <div class="kv"><span class="k">Deviasi ||e||</span><span class="v">${pr.residNorm.toFixed(2)}</span></div>
    `;
    document.getElementById("inspVecNote").textContent =
      "Residu e tegak lurus sempurna terhadap vektor referensi r (e·r = 0). Nilai ||e|| mengukur besar penyimpangan pola mahasiswa dari acuan.";
  }

  // Gambar Radar Canvas
  const cv = document.getElementById("radarCanvas");
  const { ctx, W, H } = fitCanvas(cv);
  const light = isLight();
  const cx = W / 2, cy = H / 2, R = Math.min(W, H) * 0.36;
  const angles = COMP_NAMES.map((_, i) => -Math.PI / 2 + (i * Math.PI * 2) / 4);
  ctx.clearRect(0, 0, W, H);

  [25, 50, 75, 100].forEach(lv => {
    const rr = (lv / 100) * R;
    ctx.beginPath();
    angles.forEach((a, i) => {
      const x = cx + Math.cos(a) * rr, y = cy + Math.sin(a) * rr;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.strokeStyle = light ? "#cbd5e1" : "#22314a"; ctx.lineWidth = 1; ctx.stroke();
  });
  angles.forEach((a, i) => {
    ctx.strokeStyle = light ? "#cbd5e1" : "#22314a";
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(a) * R, cy + Math.sin(a) * R); ctx.stroke();
    ctx.fillStyle = light ? "#0f172a" : "#e2e8f0"; ctx.font = "600 12px Inter, sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(COMP_NAMES[i], cx + Math.cos(a) * (R + 26), cy + Math.sin(a) * (R + 20));
  });

  series.forEach(sr => {
    ctx.save();
    ctx.beginPath();
    sr.vals.forEach((val, i) => {
      const rr = (Math.max(0, Math.min(100, val)) / 100) * R;
      const x = cx + Math.cos(angles[i]) * rr, y = cy + Math.sin(angles[i]) * rr;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.fillStyle = sr.color + "22"; ctx.fill();
    ctx.strokeStyle = sr.color; ctx.lineWidth = 2.2;
    if (sr.dashed) ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.restore();
    sr.vals.forEach((val, i) => {
      const rr = (Math.max(0, Math.min(100, val)) / 100) * R;
      const x = cx + Math.cos(angles[i]) * rr, y = cy + Math.sin(angles[i]) * rr;
      ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fillStyle = light ? "#ffffff" : "#0b111d"; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = sr.color; ctx.stroke();
    });
  });

  // Legend top-left
  let ly = 20;
  ctx.textAlign = "start";
  series.forEach(sr => {
    ctx.fillStyle = sr.color; ctx.fillRect(16, ly - 5, 10, 10);
    ctx.fillStyle = light ? "#334155" : "#cbd5e1"; ctx.font = "600 11.5px Inter, sans-serif";
    ctx.fillText(sr.name, 32, ly + 3);
    ly += 20;
  });
}

function renderSplView() {
  const { preset, splRes, detSpl, splMs } = computed;
  renderMatrixBracket(document.getElementById("inspSplA"), preset.A, 0);

  let solHtml = "";
  let noteTxt = "";
  if (splRes.type === "unique") {
    const w = splRes.solution;
    solHtml = `
      <div class="kv"><span class="k">Jenis Solusi</span><span class="v ok">Tunggal</span></div>
      <div class="kv"><span class="k">w (Tugas,Kuis,UTS,UAS)</span><span class="v accent">[${w.map(x => MathCore.fmt(x, 2)).join(", ")}]</span></div>
      <div class="kv"><span class="k">Jumlah Bobot (Sum w)</span><span class="v ${splRes.sumEqualsOne ? "ok" : "err"}">${MathCore.fmt(splRes.weightSum, 3)}</span></div>
      <div class="kv"><span class="k">Syarat w_i >= 0</span><span class="v ${splRes.nonNegative ? "ok" : "err"}">${splRes.nonNegative ? "Terpenuhi" : "Melanggar"}</span></div>
      <div class="kv"><span class="k">Validitas Akademik</span><span class="v ${splRes.validWeights ? "ok" : "err"}">${splRes.validWeights ? "VALID" : "TIDAK VALID"}</span></div>`;
    noteTxt = splRes.validWeights
      ? "Bobot valid dan otomatis digunakan untuk menghitung nilai akhir mahasiswa pada Dashboard dan PCA."
      : "Meskipun determinan != 0 (solusi tunggal), terdapat bobot negatif sehingga ditolak secara akademik.";
  } else if (splRes.type === "infinite") {
    solHtml = `<div class="kv"><span class="k">Jenis Solusi</span><span class="v err">Tak Hingga</span></div>`;
    noteTxt = "Determinan = 0 dan rank(A) = rank([A|b]) < 4. Terdapat variabel bebas sehingga bobot tidak unik.";
  } else {
    solHtml = `<div class="kv"><span class="k">Jenis Solusi</span><span class="v err">Tidak Ada (Inkonsisten)</span></div>`;
    noteTxt = "Determinan = 0 dan rank(A) < rank([A|b]). Terdapat baris kontradiksi [0 0 0 0 | != 0] pada RREF.";
  }

  document.getElementById("inspSplKv").innerHTML = `
    <div class="kv"><span class="k">Determinan 4×4</span><span class="v ${Math.abs(detSpl) > EPS ? "ok" : "err"}">${MathCore.fmt(detSpl, 0)}</span></div>
    <div class="kv"><span class="k">rank(A) / rank([A|b])</span><span class="v">${splRes.rankA} / ${splRes.rankAug}</span></div>
    ${solHtml}
    <div class="kv"><span class="k">Waktu Proses</span><span class="v">${splMs.toFixed(2)} ms</span></div>
  `;
  document.getElementById("inspSplNote").textContent = noteTxt;

  // Interactive OBE Stepper Player
  const totalSteps = splRes.steps.length;
  state.splStepIdx = Math.max(0, Math.min(state.splStepIdx, totalSteps - 1));
  const curStep = splRes.steps[state.splStepIdx];
  const mRow = curStep.desc.match(/R(\d)/);
  const hlRow = mRow ? Number(mRow[1]) - 1 : -1;

  document.getElementById("splStepCounter").textContent = `Langkah ${state.splStepIdx} / ${totalSteps - 1}`;
  document.getElementById("splProgressFill").style.width = `${totalSteps > 1 ? (state.splStepIdx / (totalSteps - 1)) * 100 : 100}%`;
  document.getElementById("splFocusBox").innerHTML = `
    <div class="step-focus">
      <div class="sf-badge">Tahap ${state.splStepIdx} dari ${totalSteps - 1}</div>
      <div class="sf-desc">${curStep.desc}</div>
      <div class="mat-bracket" style="margin:0;">
        ${curStep.mat.map((row, ri) => `<div class="mat-row ${ri === hlRow ? "hl-row" : ""}" style="grid-template-columns:repeat(4,1fr) 14px 1fr;">
          ${row.slice(0, 4).map(v => `<span>${MathCore.fmt(v, 3)}</span>`).join("")}
          <span style="text-align:center;color:var(--text-dim);">|</span>
          <span style="color:var(--accent);">${MathCore.fmt(row[4], 3)}</span>
        </div>`).join("")}
      </div>
    </div>`;

  const allBox = document.getElementById("splStepsBox");
  allBox.style.display = state.splShowAll ? "block" : "none";
  allBox.innerHTML = splRes.steps.map((st, idx) => `
    <div class="step-card">
      <div class="st-h">Langkah ${idx}: ${st.desc}</div>
      <div class="mat-bracket" style="margin:0;">
        ${st.mat.map(row => `<div class="mat-row" style="grid-template-columns:repeat(4,1fr) 14px 1fr;">
          ${row.slice(0, 4).map(v => `<span>${MathCore.fmt(v, 3)}</span>`).join("")}
          <span style="text-align:center;color:var(--text-dim);">|</span>
          <span style="color:var(--accent);">${MathCore.fmt(row[4], 3)}</span>
        </div>`).join("")}
      </div>
    </div>
  `).join("");
}

function renderCovView() {
  const { pca } = computed;
  const S = pca.S, eg = pca.eigen;
  const maxAbs = Math.max(...S.flat().map(Math.abs)) || 1;
  const light = isLight();

  let hm = `<div></div>` + COMP_NAMES.map(n => `<div class="mono" style="text-align:center;font-size:0.75rem;color:var(--text-dim);padding:4px;">${n}</div>`).join("");
  COMP_NAMES.forEach((rn, i) => {
    hm += `<div style="display:flex;align-items:center;font-size:0.78rem;font-weight:600;color:var(--text-muted);">${rn}</div>`;
    for (let j = 0; j < 4; j++) {
      const val = S[i][j], r = Math.abs(val) / maxAbs;
      const a = 0.14 + 0.56 * r;
      const bg = val >= 0 ? `rgba(34, 211, 238, ${a.toFixed(2)})` : `rgba(244, 63, 94, ${a.toFixed(2)})`;
      const fg = light ? (r > 0.65 ? "#06131c" : "#0f172a") : "#f8fafc";
      const isSel = (i === state.covC1 && j === state.covC2) || (i === state.covC2 && j === state.covC1);
      hm += `<div class="hm-cell clickable ${isSel ? "hm-selected" : ""}" data-hi="${i}" data-hj="${j}" style="background:${bg};color:${fg};" title="Klik untuk cek det sub-matriks 2×2">${val.toFixed(1)}</div>`;
    }
  });
  document.getElementById("covHeatmap").innerHTML = hm;
  document.querySelectorAll(".hm-cell.clickable").forEach(cell => {
    cell.onclick = () => {
      const hi = Number(cell.dataset.hi), hj = Number(cell.dataset.hj);
      if (hi !== hj) {
        state.covC1 = hi; state.covC2 = hj;
        document.getElementById("covC1").value = String(hi);
        document.getElementById("covC2").value = String(hj);
        renderCovView();
      }
    };
  });

  // Sub-matriks 2x2
  const i1 = state.covC1, i2 = state.covC2;
  const Ssub = [[S[i1][i1], S[i1][i2]], [S[i2][i1], S[i2][i2]]];
  const dSub = MathCore.det(Ssub);
  document.getElementById("covDetBox").innerHTML =
    `det(S_sub [${COMP_NAMES[i1]}, ${COMP_NAMES[i2]}]) = (${MathCore.fmt(Ssub[0][0], 2)})(${MathCore.fmt(Ssub[1][1], 2)}) - (${MathCore.fmt(Ssub[0][1], 2)})(${MathCore.fmt(Ssub[1][0], 2)}) = <strong>${MathCore.fmt(dSub, 2)}</strong><br/>` +
    `<span style="color:var(--text-muted);">${Math.abs(dSub) < EPS ? "SINGULAR: komponen kolinear sempurna." : "NONSINGULAR: komponen tidak kolinear sempurna (catatan: det bukan indeks prestasi)."}</span>`;

  // Scree Canvas
  const cS = document.getElementById("screeCanvas");
  const { ctx, W, H } = fitCanvas(cS);
  const pcts = eg.pairs.map(p => p.explainedRatio * 100);
  const cum = []; let acc = 0; pcts.forEach(v => { acc += v; cum.push(acc); });
  const padL = 36, padR = 16, padT = 20, padB = 26, pw = W - padL - padR, ph = H - padT - padB;
  ctx.clearRect(0, 0, W, H);
  [0, 25, 50, 75, 100].forEach(g => {
    const y = padT + ph * (1 - g / 100);
    ctx.strokeStyle = light ? "#e2e8f0" : "#1e2c44";
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillStyle = "#64748b"; ctx.font = "10px 'JetBrains Mono', monospace"; ctx.fillText(g + "%", 3, y + 3);
  });
  const slot = pw / 4, bw = Math.min(46, slot * 0.48), pts = [];
  const barCols = ["#22d3ee", "#10b981", "#3b82f6", "#475569"];
  pcts.forEach((v, i) => {
    const x = padL + i * slot + (slot - bw) / 2, bh = (v / 100) * ph, y = padT + ph - bh;
    ctx.fillStyle = barCols[i]; ctx.beginPath(); ctx.roundRect(x, y, bw, Math.max(2, bh), [4, 4, 0, 0]); ctx.fill();
    ctx.textAlign = "center";
    ctx.fillStyle = light ? "#0f172a" : "#f1f5f9"; ctx.font = "600 10.5px 'JetBrains Mono', monospace";
    ctx.fillText(v.toFixed(1) + "%", x + bw / 2, y - 5);
    ctx.fillStyle = "#94a3b8"; ctx.font = "600 11px Inter, sans-serif";
    ctx.fillText(`PC${i + 1}`, x + bw / 2, H - 7);
    pts.push([x + bw / 2, padT + ph * (1 - cum[i] / 100)]);
  });
  ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 2;
  ctx.beginPath(); pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]))); ctx.stroke();
  pts.forEach(p => { ctx.beginPath(); ctx.arc(p[0], p[1], 3.8, 0, Math.PI * 2); ctx.fillStyle = "#f59e0b"; ctx.fill(); });
  ctx.textAlign = "start";

  // Kurva Konvergensi Rotasi Jacobi (max |off-diagonal| menuju 0)
  const cConv = document.getElementById("convCanvas");
  if (cConv && eg.history && eg.history.length) {
    const { ctx: cc, W: cw, H: ch } = fitCanvas(cConv);
    const hist = eg.history;
    const maxH = Math.max(1e-6, ...hist);
    const pL = 34, pR = 12, pT = 22, pB = 24, cpw = cw - pL - pR, cph = ch - pT - pB;
    cc.clearRect(0, 0, cw, ch);
    cc.fillStyle = light ? "#475569" : "#94a3b8"; cc.font = "600 10px Inter, sans-serif";
    cc.fillText("Konvergensi Jacobi (max |off-diag|)", pL, 13);
    [0, 0.5, 1].forEach(r => {
      const y = pT + cph * (1 - r);
      cc.strokeStyle = light ? "#e2e8f0" : "#1e2c44";
      cc.beginPath(); cc.moveTo(pL, y); cc.lineTo(cw - pR, y); cc.stroke();
      cc.fillStyle = "#64748b"; cc.font = "9px 'JetBrains Mono', monospace";
      cc.fillText((maxH * r).toFixed(0), 4, y + 3);
    });
    const cPts = hist.map((val, idx) => [
      pL + (hist.length > 1 ? (idx / (hist.length - 1)) * cpw : cpw / 2),
      pT + cph * (1 - val / maxH),
    ]);
    cc.beginPath();
    cPts.forEach((p, i) => (i === 0 ? cc.moveTo(p[0], p[1]) : cc.lineTo(p[0], p[1])));
    cc.strokeStyle = "#22d3ee"; cc.lineWidth = 2; cc.stroke();
    cPts.forEach(p => { cc.beginPath(); cc.arc(p[0], p[1], 2.8, 0, Math.PI * 2); cc.fillStyle = "#22d3ee"; cc.fill(); });
    cc.fillStyle = "#64748b"; cc.font = "9.5px 'JetBrains Mono', monospace";
    cc.fillText(`0 → ${hist.length - 1} rotasi`, pL, ch - 6);
  }

  // Jacobi Table
  let cSum = 0;
  document.getElementById("jacobiTable").innerHTML = `
    <table><thead><tr><th>PC</th><th>Lambda</th><th>Var (%)</th><th>Kum (%)</th><th>Err ||Sv-lv||</th><th>Cek</th></tr></thead>
    <tbody>${eg.pairs.map((p, i) => {
      cSum += p.explainedRatio * 100;
      return `<tr><td>PC${i + 1}</td><td>${p.lambda.toFixed(4)}</td><td>${(p.explainedRatio * 100).toFixed(2)}%</td>
        <td>${cSum.toFixed(2)}%</td><td>${p.error.toExponential(1)}</td>
        <td><span class="pill ${p.ok ? "pill-ok" : "pill-err"}">${p.ok ? "PASS" : "FAIL"}</span></td></tr>`;
    }).join("")}</tbody></table>`;

  // Eigenvector Table
  document.getElementById("eigVecTable").innerHTML = `
    <table><thead><tr><th>Komponen</th><th>PC1 (v1)</th><th>PC2 (v2)</th><th>PC3 (v3)</th><th>PC4 (v4)</th></tr></thead>
    <tbody>${COMP_NAMES.map((nm, i) => `<tr><td><strong>${nm}</strong></td>${eg.eigenvectors.map(v => `<td>${v[i].toFixed(4)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

function renderValidationView() {
  let passCnt = 0;
  const rows = TEST_CASES.map(tc => {
    const dp = MathCore.det(tc.S), rp = MathCore.rank(tc.S);
    const ev = MathCore.jacobiEigenSymmetric(tc.S).eigenvalues;
    const ok = Math.abs(dp - tc.det) < 1e-5 && rp === tc.rank &&
               Math.abs(ev[0] - tc.lam[0]) < 1e-4 && Math.abs(ev[1] - tc.lam[1]) < 1e-4;
    if (ok) passCnt++;
    return `<tr><td>${tc.id}</td><td>${tc.nama}</td><td>${tc.kat}</td>
      <td>${MathCore.fmt(dp)} (man: ${tc.det})</td><td>${rp}/${tc.rank}</td>
      <td>${MathCore.fmt(ev[0], 4)}; ${MathCore.fmt(ev[1], 4)}</td>
      <td><span class="pill ${ok ? "pill-ok" : "pill-err"}">${ok ? "PASS" : "FAIL"}</span></td></tr>`;
  }).join("");
  document.getElementById("valBadge").textContent = `${passCnt} / ${TEST_CASES.length} PASS`;
  document.getElementById("valCasesTable").innerHTML = `
    <table><thead><tr><th>ID</th><th>Kasus Uji</th><th>Kategori</th><th>Determinan</th><th>Rank</th><th>Eigenvalue (Jacobi)</th><th>Hasil</th></tr></thead>
    <tbody>${rows}</tbody></table>`;
}

function renderActiveView() {
  if (state.view === "pca") renderPcaView();
  else if (state.view === "dashboard") renderDashboardView();
  else if (state.view === "matrix") renderMatrixView();
  else if (state.view === "profile") renderProfileView();
  else if (state.view === "spl") renderSplView();
  else if (state.view === "cov") renderCovView();
  else if (state.view === "validation") renderValidationView();
}

function switchView(viewId) {
  state.view = viewId;
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.getElementById(`view-${viewId}`).classList.add("active");
  document.querySelectorAll(".nav-item").forEach(btn => {
    const act = btn.dataset.view === viewId;
    btn.classList.toggle("active", act);
    if (act) {
      document.getElementById("bcGroup").textContent = btn.dataset.group;
      document.getElementById("bcTitle").textContent = btn.dataset.title;
    }
  });
  renderActiveView();
}

function syncStudentSelects() {
  const opts = state.students.map((s, i) => `<option value="${i}">${s.id}</option>`).join("");
  const va = document.getElementById("vecA"), vb = document.getElementById("vecB");
  va.innerHTML = opts; vb.innerHTML = opts;
  va.value = String(Math.min(state.vecA, state.students.length - 1));
  vb.value = String(Math.min(state.vecB, state.students.length - 1));
}

// =============================================================================
// INIT & EVENT BINDING
// =============================================================================
function init() {
  // Populate SPL select & buttons
  const splSel = document.getElementById("pcaSplSelect");
  const splBtns = document.getElementById("splPresetBtns");
  Object.entries(SPL_PRESETS).forEach(([k, p]) => {
    splSel.innerHTML += `<option value="${k}">${p.short}</option>`;
    const b = document.createElement("button");
    b.className = "btn" + (k === state.splKey ? " btn-accent" : "");
    b.textContent = p.short;
    b.dataset.spl = k;
    b.onclick = () => {
      state.splKey = k;
      state.splStepIdx = 0;
      if (splTimer) { clearInterval(splTimer); splTimer = null; }
      splSel.value = k;
      document.querySelectorAll("[data-spl]").forEach(x => x.classList.toggle("btn-accent", x.dataset.spl === k));
      recompute();
      renderActiveView();
    };
    splBtns.appendChild(b);
  });

  // Populate Cov component selects
  const c1 = document.getElementById("covC1"), c2 = document.getElementById("covC2");
  COMP_NAMES.forEach((nm, i) => {
    c1.innerHTML += `<option value="${i}">${nm}</option>`;
    c2.innerHTML += `<option value="${i}">${nm}</option>`;
  });
  c1.value = "2"; c2.value = "3";
  c1.onchange = () => { state.covC1 = Number(c1.value); renderCovView(); };
  c2.onchange = () => { state.covC2 = Number(c2.value); renderCovView(); };

  syncStudentSelects();

  // Sidebar navigation
  document.querySelectorAll(".nav-item").forEach(btn => {
    btn.onclick = () => switchView(btn.dataset.view);
  });
  document.querySelectorAll("[data-jump]").forEach(btn => {
    btn.onclick = () => switchView(btn.dataset.jump);
  });

  // Theme & Presentation toggle
  document.getElementById("btnTheme").onclick = () => {
    document.body.classList.toggle("light-mode");
    renderActiveView();
  };
  document.getElementById("btnPresent").onclick = () => {
    document.body.classList.toggle("present-mode");
    setTimeout(renderActiveView, 220);
  };

  // Cinematic Auto Demo (sangat cocok untuk rekam Video Shorts / pamer ke dosen!)
  const btnDemo = document.getElementById("btnAutoDemo");
  const stopDemo = () => {
    demoTimers.forEach(clearTimeout);
    demoTimers = [];
    state.autoDemoRunning = false;
    btnDemo.classList.remove("btn-accent");
  };
  btnDemo.onclick = () => {
    if (state.autoDemoRunning) { stopDemo(); return; }
    state.autoDemoRunning = true;
    btnDemo.classList.add("btn-accent");
    switchView("pca");
    state.selectedId = null;
    state.autoOrbit = true;
    animateMorphTo(0);
    demoTimers.push(setTimeout(() => animateMorphTo(1), 2200));
    demoTimers.push(setTimeout(() => { state.selectedId = "MHS-05"; renderSelectedCard(); drawPcaCanvas(); }, 3500));
    demoTimers.push(setTimeout(() => {
      document.getElementById("tabSim").click();
      document.querySelector('[data-sim-preset="95,92,94,96"]').click();
      state.selectedId = "MHS-SIM"; renderSelectedCard(); drawPcaCanvas();
    }, 5600));
    demoTimers.push(setTimeout(() => {
      document.querySelector('[data-sim-preset="56,54,48,52"]').click();
      renderSelectedCard(); drawPcaCanvas();
    }, 7400));
    demoTimers.push(setTimeout(() => {
      state.selectedId = null; renderSelectedCard(); animateMorphTo(0); stopDemo();
    }, 9400));
  };

  // OBE Stepper Controls
  document.getElementById("splFirst").onclick = () => { state.splStepIdx = 0; renderSplView(); };
  document.getElementById("splPrev").onclick = () => { state.splStepIdx = Math.max(0, state.splStepIdx - 1); renderSplView(); };
  document.getElementById("splNext").onclick = () => { state.splStepIdx = Math.min(computed.splRes.steps.length - 1, state.splStepIdx + 1); renderSplView(); };
  document.getElementById("splLast").onclick = () => { state.splStepIdx = computed.splRes.steps.length - 1; renderSplView(); };
  document.getElementById("splToggleAll").onclick = e => {
    state.splShowAll = !state.splShowAll;
    e.target.textContent = state.splShowAll ? "Sembunyikan Daftar" : "Lihat Semua";
    renderSplView();
  };
  document.getElementById("splPlay").onclick = e => {
    if (splTimer) {
      clearInterval(splTimer); splTimer = null; e.target.textContent = "Putar OBE";
      return;
    }
    state.splStepIdx = 0; renderSplView();
    e.target.textContent = "Jeda";
    splTimer = setInterval(() => {
      if (state.splStepIdx >= computed.splRes.steps.length - 1) {
        clearInterval(splTimer); splTimer = null; e.target.textContent = "Putar OBE";
      } else {
        state.splStepIdx++; renderSplView();
      }
    }, 900);
  };

  // PCA Controls
  splSel.onchange = () => {
    state.splKey = splSel.value;
    document.querySelectorAll("[data-spl]").forEach(x => x.classList.toggle("btn-accent", x.dataset.spl === state.splKey));
    recompute(); renderPcaView();
  };
  document.getElementById("pcaModeSelect").onchange = e => { state.pcaMode = e.target.value; drawPcaCanvas(); };
  document.getElementById("pcaFilter").onchange = e => { state.pcaFilter = e.target.value; drawPcaCanvas(); };
  document.getElementById("chkLabels").onchange = e => { state.showLabels = e.target.checked; drawPcaCanvas(); };
  document.getElementById("chkZones").onchange = e => { state.showZones = e.target.checked; drawPcaCanvas(); };
  document.getElementById("chkSim").onchange = e => { state.simEnabled = e.target.checked; drawPcaCanvas(); };

  // Left Panel Mini-Tabs (Kontrol | Simulasi Live)
  document.getElementById("tabCtrl").onclick = () => {
    document.getElementById("tabCtrl").classList.add("active");
    document.getElementById("tabSim").classList.remove("active");
    document.getElementById("paneCtrl").style.display = "block";
    document.getElementById("paneSim").style.display = "none";
  };
  document.getElementById("tabSim").onclick = () => {
    document.getElementById("tabSim").classList.add("active");
    document.getElementById("tabCtrl").classList.remove("active");
    document.getElementById("paneSim").style.display = "block";
    document.getElementById("paneCtrl").style.display = "none";
    syncAllSliders();
  };

  // Preset Profil Simulasi MHS-SIM
  document.querySelectorAll("[data-sim-preset]").forEach(btn => {
    btn.onclick = () => {
      const vals = btn.dataset.simPreset.split(",").map(Number);
      vals.forEach((v, i) => {
        state.simScores[i] = v;
        const sl = document.getElementById(`simS${i}`);
        sl.value = v;
        syncSliderFill(sl);
        document.getElementById(`simL${i}`).textContent = v;
      });
      state.simEnabled = true;
      document.getElementById("chkSim").checked = true;
      updateSimReadout();
      if (state.selectedId === "MHS-SIM") renderSelectedCard();
      drawPcaCanvas();
    };
  });

  // Auto-Orbit Toggle
  const btnOrbit = document.getElementById("btnOrbit");
  btnOrbit.onclick = () => {
    state.autoOrbit = !state.autoOrbit;
    btnOrbit.textContent = state.autoOrbit ? "Orbit: Aktif" : "Orbit: Jeda";
    btnOrbit.classList.toggle("btn-accent", state.autoOrbit);
  };
  btnOrbit.classList.add("btn-accent");

  // Live What-If Sliders (MHS-SIM)
  [0, 1, 2, 3].forEach(i => {
    const sl = document.getElementById(`simS${i}`);
    sl.oninput = () => {
      state.simScores[i] = Number(sl.value);
      syncSliderFill(sl);
      document.getElementById(`simL${i}`).textContent = sl.value;
      updateSimReadout();
      if (state.selectedId === "MHS-SIM") renderSelectedCard();
      drawPcaCanvas();
    };
  });

  // 3D <-> 2D Morph & View Toggle
  document.getElementById("pcaMorph").oninput = e => {
    const pct = Number(e.target.value);
    syncSliderFill(e.target);
    state.pcaMorph = pct / 100;
    document.getElementById("pcaMorphLbl").textContent = pct + "%";
    document.getElementById("btnView3D").classList.toggle("active", pct < 50);
    document.getElementById("btnView2D").classList.toggle("active", pct >= 50);
    drawPcaCanvas();
  };
  document.getElementById("btnView3D").onclick = () => animateMorphTo(0);
  document.getElementById("btnView2D").onclick = () => animateMorphTo(1);
  document.getElementById("btnFullscreen").onclick = () => {
    document.getElementById("pcaCanvasPanel").classList.toggle("is-full");
    setTimeout(drawPcaCanvas, 60);
  };

  const setZoom = pct => {
    pct = Math.max(70, Math.min(180, pct));
    state.pcaZoom = pct / 100;
    document.getElementById("zoomReadout").textContent = pct + "%";
    drawPcaCanvas();
  };
  document.getElementById("btnZoomIn").onclick = () => setZoom(Math.round(state.pcaZoom * 100) + 15);
  document.getElementById("btnZoomOut").onclick = () => setZoom(Math.round(state.pcaZoom * 100) - 15);
  document.getElementById("pcaReplay").onclick = playPcaAnim;
  document.getElementById("pcaReset").onclick = () => {
    state.pcaMode = "biplot"; state.pcaFilter = "all"; state.showLabels = true; state.showZones = true;
    state.yaw = -0.58; state.pitch = 0.44; state.selectedId = null;
    document.getElementById("pcaModeSelect").value = "biplot";
    document.getElementById("pcaFilter").value = "all";
    document.getElementById("chkLabels").checked = true;
    document.getElementById("chkZones").checked = true;
    renderSelectedCard();
    setZoom(100);
    animateMorphTo(0);
  };
  document.getElementById("pcaSave").onclick = () => {
    const a = document.createElement("a");
    a.download = "acadmatrix_pca_studio.png";
    a.href = document.getElementById("pcaCanvas").toDataURL("image/png");
    a.click();
  };

  // PCA 3D Orbit Drag + Hover Tooltip + Click Select Nearest Neighbors
  const pcaCv = document.getElementById("pcaCanvas");
  const pcaTip = document.getElementById("pcaTooltip");

  pcaCv.onmousedown = e => {
    dragging3D = true;
    dragMoved = false;
    dragStart = { x: e.clientX, y: e.clientY, yaw: state.yaw, pitch: state.pitch };
  };
  window.addEventListener("mouseup", () => { dragging3D = false; });

  pcaCv.onmousemove = e => {
    if (dragging3D) {
      const dx = e.clientX - dragStart.x, dy = e.clientY - dragStart.y;
      if (Math.hypot(dx, dy) > 3) dragMoved = true;
      state.yaw = dragStart.yaw + dx * 0.008;
      state.pitch = Math.max(-1.25, Math.min(1.25, dragStart.pitch + dy * 0.008));
      if (state.pcaMorph > 0.85) {
        state.pcaMorph = 0.35;
        document.getElementById("pcaMorph").value = 35;
        document.getElementById("pcaMorphLbl").textContent = "35%";
        document.getElementById("btnView3D").classList.add("active");
        document.getElementById("btnView2D").classList.remove("active");
      }
      drawPcaCanvas();
      return;
    }
    if (!pcaCv._pcaProjected) return;
    const r = pcaCv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = null, bestD = 16;
    pcaCv._pcaProjected.forEach(p => {
      const d = Math.hypot(mx - p.pt3.sx, my - p.pt3.sy);
      if (d < bestD) { bestD = d; best = p; }
    });
    state.pcaHovered = best ? best.id : null;
    drawPcaCanvas();
    if (best) {
      pcaTip.style.display = "block";
      pcaTip.style.left = Math.min(r.width - 210, mx + 14) + "px";
      pcaTip.style.top = Math.max(8, my - 20) + "px";
      pcaTip.innerHTML = `<strong>${best.id} — Akhir: ${best.final.toFixed(2)} (${best.grade})</strong>
        <div class="mono">Tugas: ${best.scores[0]} | Kuis: ${best.scores[1]}<br/>UTS: ${best.scores[2]} | UAS: ${best.scores[3]}<br/>PC1: ${best.pc1.toFixed(2)} | PC2: ${best.pc2.toFixed(2)}</div>`;
    } else {
      pcaTip.style.display = "none";
    }
  };
  pcaCv.onclick = e => {
    if (dragMoved || !pcaCv._pcaProjected) return;
    const r = pcaCv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = null, bestD = 18;
    pcaCv._pcaProjected.forEach(p => {
      const d = Math.hypot(mx - p.pt3.sx, my - p.pt3.sy);
      if (d < bestD) { bestD = d; best = p; }
    });
    state.selectedId = best ? best.id : null;
    renderSelectedCard();
    drawPcaCanvas();
  };
  pcaCv.onmouseleave = () => { state.pcaHovered = null; pcaTip.style.display = "none"; drawPcaCanvas(); };

  // CSV Upload & Reset
  document.getElementById("btnUploadCsv").onclick = () => document.getElementById("csvUpload").click();
  document.getElementById("csvUpload").onchange = e => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = ev => {
      const lines = ev.target.result.trim().split(/\r?\n/).slice(1);
      const parsed = [];
      lines.forEach((ln, idx) => {
        const parts = ln.split(",").map(s => s.trim());
        if (parts.length >= 5) {
          const sc = parts.slice(1, 5).map(Number);
          if (sc.every(v => !Number.isNaN(v))) parsed.push({ id: parts[0] || `MHS-${idx + 1}`, scores: sc });
        }
      });
      if (parsed.length >= 3) {
        state.students = parsed;
        recompute(); syncStudentSelects(); renderActiveView();
      } else {
        alert("Format CSV tidak valid. Wajib 5 kolom: id_mhs,Tugas,Kuis,UTS,UAS (min. 3 baris).");
      }
    };
    reader.readAsText(file);
  };
  const restoreDefault = () => {
    state.students = DEFAULT_STUDENTS.map(s => ({ id: s.id, scores: [...s.scores] }));
    recompute(); syncStudentSelects(); renderActiveView();
  };
  document.getElementById("btnResetData").onclick = restoreDefault;
  document.getElementById("btnRestoreMatrix").onclick = restoreDefault;
  document.getElementById("btnAddStudent").onclick = () => {
    const nextNum = String(state.students.length + 1).padStart(2, "0");
    state.students.push({ id: `MHS-${nextNum}`, scores: [78, 75, 80, 82] });
    recompute(); syncStudentSelects(); renderMatrixView();
  };

  // Vector Profile Controls
  document.getElementById("vecMode").onchange = e => {
    state.vecMode = e.target.value;
    document.getElementById("grpVecB").style.display = state.vecMode === "comb" ? "block" : "none";
    document.getElementById("grpSliderC1").style.display = state.vecMode === "comb" ? "block" : "none";
    document.getElementById("grpRef").style.display = state.vecMode === "proj" ? "block" : "none";
    renderProfileView();
  };
  document.getElementById("vecA").onchange = e => { state.vecA = Number(e.target.value); renderProfileView(); };
  document.getElementById("vecB").onchange = e => { state.vecB = Number(e.target.value); renderProfileView(); };
  document.getElementById("vecC1").oninput = e => {
    state.vecC1 = Number(e.target.value);
    syncSliderFill(e.target);
    document.getElementById("c1Lbl").textContent = state.vecC1.toFixed(1);
    renderProfileView();
  };
  document.getElementById("vecRef").onchange = e => { state.vecRef = e.target.value; renderProfileView(); };
  document.getElementById("radarSave").onclick = () => {
    const a = document.createElement("a");
    a.download = "acadmatrix_vector_r4.png";
    a.href = document.getElementById("radarCanvas").toDataURL("image/png");
    a.click();
  };

  window.addEventListener("resize", renderActiveView);
  syncAllSliders();
  recompute();
  renderActiveView();
  startOrbitLoop();
}

window.addEventListener("DOMContentLoaded", init);
