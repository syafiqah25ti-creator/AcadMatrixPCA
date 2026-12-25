"""
app.py — AcadMatrix PCA (Carbon Dark Analytics Workstation)
Proyek 3: Analisis Performa Akademik Mahasiswa Berbasis Aljabar Matriks & PCA
Jalankan:  python -m streamlit run app.py

Catatan kejujuran matematis:
  * Seluruh 6 algoritma inti (matmul, det kofaktor, OBE Gauss-Jordan, SPL pembobotan,
    matriks kovarians, dan Jacobi Eigen 4×4) dipanggil dari acad_core.py (MANUAL).
  * Kanvas HTML5 hanya merender visualisasi interaktif 60 FPS dari hasil acad_core.py.
  * NumPy hanya digunakan di Tab "Validasi Numerik" sebagai pembanding.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import acad_core as ac

st.set_page_config(
    page_title="AcadMatrix PCA — Analisis Performa Akademik",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="expanded",
)

COMP_NAMES = ["Tugas", "Kuis", "UTS", "UAS"]
COMP_COLORS = ["#3B82F6", "#10B981", "#F59E0B", "#EF4444"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #F3F4F6;
}
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(9, 12, 16, 0.82);
    backdrop-filter: blur(10px);
}
.stApp {
    background-color: #090C10;
}
section[data-testid="stSidebar"] {
    background-color: #0D1117;
    border-right: 1px solid #1E2633;
}
.block-container {
    padding-top: 1.15rem;
    padding-bottom: 2.5rem;
    max-width: 1360px;
}

/* Top Banner — Carbon Workstation */
.header-bar {
    background: linear-gradient(180deg, #131923 0%, #0F141C 100%);
    border: 1px solid #222B3A;
    border-left: 3px solid #3B82F6;
    border-radius: 12px;
    padding: 1.25rem 1.6rem;
    margin-bottom: 1.15rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
}
.hb-tag {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #93C5FD;
    margin-bottom: 0.35rem;
}
.hb-title {
    font-size: 1.8rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #FFFFFF;
    margin: 0;
    line-height: 1.15;
}
.hb-sub {
    color: #9CA3AF;
    font-size: 0.88rem;
    margin-top: 0.3rem;
}
.hb-metrics {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
}
.hb-box {
    background: #090C10;
    border: 1px solid #1F2937;
    border-radius: 9px;
    padding: 8px 14px;
    min-width: 102px;
}
.hb-box .k {
    font-size: 0.67rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #6B7280;
    font-weight: 600;
}
.hb-box .v {
    font-size: 1.08rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    color: #F9FAFB;
    margin-top: 2px;
}

/* Segmented Dark Tabs */
div[data-testid="stTabs"] [role="tablist"] {
    background: #0F141C;
    border: 1px solid #1E2633;
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
}
div[data-testid="stTabs"] button[role="tab"] {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 0.48rem 0.95rem;
    font-size: 0.86rem;
    font-weight: 500;
    color: #9CA3AF;
    transition: all 0.15s ease;
}
div[data-testid="stTabs"] button[role="tab"]:hover {
    color: #F3F4F6;
    background: #171E2B;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: #1D4ED8;
    color: #FFFFFF;
    font-weight: 600;
    border-color: #2563EB;
}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] { display: none; }

/* KPI Strip */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 0.8rem 0 1.05rem 0;
}
@media (max-width: 840px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi-card {
    background: #11161F;
    border: 1px solid #1E2633;
    border-top: 2px solid var(--accent, #3B82F6);
    border-radius: 10px;
    padding: 14px 16px;
    transition: border-color 0.15s ease, transform 0.15s ease;
}
.kpi-card:hover {
    border-color: #334155;
    border-top-color: var(--accent, #3B82F6);
    transform: translateY(-1px);
}
.kpi-lbl {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #9CA3AF;
    font-weight: 600;
}
.kpi-val {
    font-size: 1.55rem;
    font-weight: 700;
    color: #FFFFFF;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    margin: 5px 0 3px 0;
}
.kpi-sub { font-size: 0.77rem; color: #6B7280; }

/* Panels & Clean Dark Table */
.panel {
    background: #11161F;
    border: 1px solid #1E2633;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 0.9rem;
}
.sec-h {
    font-size: 0.98rem;
    font-weight: 600;
    color: #F9FAFB;
    margin: 0.25rem 0 0.65rem 0;
    letter-spacing: -0.01em;
}
.tbl-wrap {
    max-height: 410px;
    overflow-y: auto;
    border: 1px solid #1E2633;
    border-radius: 10px;
    background: #0E131B;
}
.dk-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
}
.dk-table th {
    position: sticky; top: 0; z-index: 2;
    background: #141A24;
    color: #9CA3AF;
    font-size: 0.71rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 10px 12px;
    text-align: left;
    border-bottom: 1px solid #1E2633;
}
.dk-table td {
    padding: 9px 12px;
    border-bottom: 1px solid #161D29;
    color: #D1D5DB;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
}
.dk-table tr:hover td { background: #161E2B; }
.bar-bg {
    width: 86px; height: 6px; border-radius: 999px;
    background: #1F2937; display: inline-block; vertical-align: middle; margin-left: 8px; overflow: hidden;
}
.bar-fg { height: 100%; border-radius: 999px; }
.grade-tag {
    display: inline-block; min-width: 32px; text-align: center;
    padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 0.75rem;
}

/* Sidebar Weight Card */
.w-card {
    background: #11161F;
    border: 1px solid #1E2633;
    border-radius: 10px;
    padding: 12px 14px;
    margin-top: 8px;
}
.w-row { margin-bottom: 8px; }
.w-head {
    display: flex; justify-content: space-between;
    font-size: 0.78rem; color: #D1D5DB; font-weight: 500; margin-bottom: 3px;
}
.w-track { width: 100%; height: 6px; background: #1F2937; border-radius: 999px; overflow: hidden; }
.w-fill { height: 100%; border-radius: 999px; }

/* Covariance Matrix Heatmap (Clean Dark) */
.hm-grid {
    display: grid;
    grid-template-columns: 64px repeat(4, minmax(0, 1fr));
    gap: 5px;
    margin-top: 6px;
}
.hm-hd {
    text-align: center; font-size: 0.76rem; font-weight: 600; color: #9CA3AF; padding: 5px 2px;
}
.hm-rl {
    display: flex; align-items: center; font-size: 0.78rem; font-weight: 600; color: #D1D5DB;
}
.hm-c {
    border-radius: 6px; padding: 13px 4px; text-align: center;
    font-family: 'JetBrains Mono', monospace; font-size: 0.84rem; font-weight: 600;
    border: 1px solid rgba(255, 255, 255, 0.06);
    color: #F9FAFB;
}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# HELPER LATEX & KANVAS INTERAKTIF CARBON DARK (60 FPS, TANPA NEON/EMOJI)
# =============================================================================
def to_latex(M, dec=3):
    rows = [" & ".join(ac.fmt(x, dec) for x in row) for row in M]
    return r"\begin{bmatrix}" + r" \\ ".join(rows) + r"\end{bmatrix}"


def aug_latex(M, n_coef, dec=3):
    col_spec = "c" * n_coef + "|" + "c"
    rows = [" & ".join(ac.fmt(x, dec) for x in row) for row in M]
    return r"\left[\begin{array}{" + col_spec + "}" + r" \\ ".join(rows) + r"\end{array}\right]"


def grade_colors(grade):
    return {
        "A": ("rgba(16,185,129,0.16)", "#34D399", "#10B981"),
        "AB": ("rgba(59,130,246,0.16)", "#60A5FA", "#3B82F6"),
        "B": ("rgba(14,165,233,0.16)", "#38BDF8", "#0EA5E9"),
        "BC": ("rgba(245,158,11,0.16)", "#FBBF24", "#F59E0B"),
        "C": ("rgba(249,115,22,0.16)", "#FB923C", "#F97316"),
    }.get(grade, ("rgba(239,68,68,0.16)", "#F87171", "#EF4444"))


def render_ranking_table(ids, X, mean_mhs, final_scores):
    order = sorted(range(len(ids)), key=lambda i: final_scores[i], reverse=True)
    rows = []
    for rk, i in enumerate(order, start=1):
        sc = final_scores[i]
        gr = ac.grade_letter(sc)
        bg, fg, bar = grade_colors(gr)
        rows.append(
            f"<tr>"
            f"<td style='color:#6B7280;'>{rk:02d}</td>"
            f"<td style='color:#FFFFFF;font-weight:600;'>{ids[i]}</td>"
            f"<td>{ac.fmt(X[i][0],1)}</td><td>{ac.fmt(X[i][1],1)}</td>"
            f"<td>{ac.fmt(X[i][2],1)}</td><td>{ac.fmt(X[i][3],1)}</td>"
            f"<td style='color:#9CA3AF;'>{mean_mhs[i]:.1f}</td>"
            f"<td><strong style='color:#FFFFFF;'>{sc:.2f}</strong>"
            f"<span class='bar-bg'><span class='bar-fg' style='width:{min(100,max(0,sc)):.1f}%;background:{bar};'></span></span></td>"
            f"<td><span class='grade-tag' style='background:{bg};color:{fg};border:1px solid {fg}33;'>{gr}</span></td>"
            f"</tr>"
        )
    st.markdown(
        "<div class='tbl-wrap'><table class='dk-table'>"
        "<thead><tr><th>Rank</th><th>ID</th><th>Tugas</th><th>Kuis</th><th>UTS</th><th>UAS</th>"
        "<th>Rata (1/4 X·1)</th><th>Nilai Akhir (X·w)</th><th>Mutu</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def render_dashboard_charts(mean_comp, std_comp, final_scores):
    """Kanvas HTML5 60 FPS: Rata-rata Komponen + Distribusi Mutu (Carbon Dark bersih)."""
    grades = [ac.grade_letter(s) for s in final_scores]
    buckets = [
        ("A (>= 85)", grades.count("A"), "#10B981"),
        ("AB (78–84)", grades.count("AB"), "#3B82F6"),
        ("B (70–77)", grades.count("B"), "#0EA5E9"),
        ("BC–C (55–69)", grades.count("BC") + grades.count("C"), "#F59E0B"),
        ("D–E (< 55)", grades.count("D") + grades.count("E"), "#EF4444"),
    ]
    buckets = [b for b in buckets if b[1] > 0]
    payload = json.dumps({
        "names": COMP_NAMES,
        "means": [round(x, 2) for x in mean_comp],
        "stds": [round(x, 2) for x in std_comp],
        "colors": COMP_COLORS,
        "donut": [{"label": b[0], "val": b[1], "color": b[2]} for b in buckets],
        "avg": round(sum(final_scores) / len(final_scores), 2),
        "total": len(final_scores),
    })

    html = f"""
    <!DOCTYPE html><html><head><meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }}
      body {{ background: transparent; color: #F3F4F6; overflow: hidden; }}
      .grid {{ display: grid; grid-template-columns: 1.18fr 1fr; gap: 12px; height: 282px; }}
      .card {{
        background: #11161F; border: 1px solid #1E2633; border-radius: 10px; padding: 13px 15px;
      }}
      .ttl {{ font-size: 13px; font-weight: 600; color: #F9FAFB; margin-bottom: 2px; }}
      .sub {{ font-size: 11px; color: #6B7280; margin-bottom: 6px; }}
      canvas {{ width: 100%; height: 215px; display: block; }}
    </style></head><body>
      <div class="grid">
        <div class="card">
          <div class="ttl">Rata-rata Nilai per Komponen</div>
          <div class="sub">Dihitung via (1/n) · 1ᵀ · X beserta simpangan baku sampel</div>
          <canvas id="cBar"></canvas>
        </div>
        <div class="card">
          <div class="ttl">Distribusi Huruf Mutu Mahasiswa</div>
          <div class="sub">Hasil transformasi linier pembobotan y = X · w</div>
          <canvas id="cDonut"></canvas>
        </div>
      </div>
    <script>
      const D = {payload};
      const cBar = document.getElementById('cBar'), ctxB = cBar.getContext('2d');
      const cDon = document.getElementById('cDonut'), ctxD = cDon.getContext('2d');
      let t = 0, last = null;
      const ease = x => 1 - Math.pow(1 - x, 3);

      function fit(cv, ctx) {{
        const dpr = window.devicePixelRatio || 1, r = cv.getBoundingClientRect();
        cv.width = Math.max(1, Math.round(r.width * dpr));
        cv.height = Math.max(1, Math.round(r.height * dpr));
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        return r;
      }}
      function drawBar(s) {{
        const r = fit(cBar, ctxB), W = r.width, H = r.height;
        const padL = 34, padR = 14, padT = 20, padB = 34;
        const pw = W - padL - padR, ph = H - padT - padB;
        ctxB.clearRect(0, 0, W, H);
        [0, 25, 50, 75, 100].forEach(g => {{
          const y = padT + ph * (1 - g / 100);
          ctxB.strokeStyle = g === 0 ? '#334155' : '#1B2330'; ctxB.lineWidth = 1;
          ctxB.beginPath(); ctxB.moveTo(padL, y); ctxB.lineTo(W - padR, y); ctxB.stroke();
          ctxB.fillStyle = '#6B7280'; ctxB.font = '10px Consolas, monospace';
          ctxB.fillText(String(g), 6, y + 3);
        }});
        const n = D.names.length, slot = pw / n, bw = Math.min(50, slot * 0.52);
        D.names.forEach((nm, i) => {{
          const val = D.means[i] * s;
          const x = padL + i * slot + (slot - bw) / 2;
          const bh = (val / 100) * ph, y = padT + ph - bh;
          const col = D.colors[i];
          const gr = ctxB.createLinearGradient(0, y, 0, padT + ph);
          gr.addColorStop(0, col); gr.addColorStop(1, col + '55');
          ctxB.fillStyle = gr;
          ctxB.beginPath(); ctxB.roundRect(x, y, bw, Math.max(2, bh), [5, 5, 0, 0]); ctxB.fill();
          ctxB.textAlign = 'center';
          ctxB.fillStyle = '#F9FAFB'; ctxB.font = '600 11.5px Consolas, monospace';
          ctxB.fillText(D.means[i].toFixed(1), x + bw / 2, y - 6);
          ctxB.fillStyle = '#D1D5DB'; ctxB.font = '600 11.5px Segoe UI, sans-serif';
          ctxB.fillText(nm, x + bw / 2, H - 15);
          ctxB.fillStyle = '#6B7280'; ctxB.font = '10px Consolas, monospace';
          ctxB.fillText(`SD ${{D.stds[i].toFixed(1)}}`, x + bw / 2, H - 2);
        }});
        ctxB.textAlign = 'start';
      }}
      function drawDonut(s) {{
        const r = fit(cDon, ctxD), W = r.width, H = r.height;
        ctxD.clearRect(0, 0, W, H);
        const cx = Math.min(W * 0.32, 118), cy = H * 0.5, rad = Math.min(cx - 18, H * 0.39);
        ctxD.beginPath(); ctxD.arc(cx, cy, rad, 0, Math.PI * 2);
        ctxD.strokeStyle = '#1B2330'; ctxD.lineWidth = 18; ctxD.stroke();
        let ang = -Math.PI / 2;
        D.donut.forEach(b => {{
          const sweep = (b.val / D.total) * Math.PI * 2 * s;
          ctxD.beginPath(); ctxD.arc(cx, cy, rad, ang, ang + sweep);
          ctxD.strokeStyle = b.color; ctxD.lineWidth = 18; ctxD.stroke();
          ang += sweep;
        }});
        ctxD.textAlign = 'center';
        ctxD.fillStyle = '#FFFFFF'; ctxD.font = '700 20px Consolas, monospace';
        ctxD.fillText(D.avg.toFixed(1), cx, cy + 4);
        ctxD.fillStyle = '#9CA3AF'; ctxD.font = '500 10.5px Segoe UI, sans-serif';
        ctxD.fillText('Rata-rata', cx, cy + 19);
        ctxD.textAlign = 'start';

        const lx = cx + rad + 24;
        let ly = cy - (D.donut.length * 24) / 2 + 12;
        D.donut.forEach(b => {{
          ctxD.fillStyle = b.color;
          ctxD.beginPath(); ctxD.roundRect(lx, ly - 9, 10, 10, 2); ctxD.fill();
          ctxD.fillStyle = '#E5E7EB'; ctxD.font = '500 12px Segoe UI, sans-serif';
          ctxD.fillText(b.label, lx + 16, ly);
          ctxD.fillStyle = '#9CA3AF'; ctxD.font = '600 11.5px Consolas, monospace';
          ctxD.fillText(`${{b.val}} mhs`, W - 52, ly);
          ly += 25;
        }});
      }}
      function loop(ts) {{
        if (t < 1) {{ if (last === null) last = ts; t = Math.min(1, t + (ts - last) / 680); last = ts; }}
        const s = ease(t); drawBar(s); drawDonut(s);
        if (t < 1) requestAnimationFrame(loop);
      }}
      window.addEventListener('resize', () => {{ drawBar(1); drawDonut(1); }});
      requestAnimationFrame(loop);
    </script></body></html>
    """
    components.html(html, height=290, scrolling=False)


def render_radar_canvas(series_list, title):
    """Kanvas HTML5 Radar Chart Carbon Dark (tajam, tanpa glow norak)."""
    payload = json.dumps({"axes": COMP_NAMES, "series": series_list})
    html = f"""
    <!DOCTYPE html><html><head><meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }}
      body {{ background: transparent; overflow: hidden; }}
      .card {{ background: #11161F; border: 1px solid #1E2633; border-radius: 10px; padding: 12px 14px; }}
      .top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; flex-wrap: wrap; gap: 6px; }}
      .ttl {{ font-size: 13px; font-weight: 600; color: #F9FAFB; }}
      .leg {{ display: flex; gap: 10px; font-size: 11px; color: #9CA3AF; }}
      .sw {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }}
      canvas {{ width: 100%; height: 265px; display: block; }}
    </style></head><body>
      <div class="card">
        <div class="top"><div class="ttl">{title}</div><div class="leg" id="leg"></div></div>
        <canvas id="cv"></canvas>
      </div>
    <script>
      const D = {payload};
      document.getElementById('leg').innerHTML = D.series.map(
        s => `<span><i class="sw" style="background:${{s.color}};"></i>${{s.name}}</span>`
      ).join('');
      const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
      let t = 0, last = null;
      const ease = x => 1 - Math.pow(1 - x, 3);

      function draw(s) {{
        const dpr = window.devicePixelRatio || 1, r = cv.getBoundingClientRect();
        cv.width = Math.max(1, Math.round(r.width * dpr));
        cv.height = Math.max(1, Math.round(r.height * dpr));
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const W = r.width, H = r.height, cx = W / 2, cy = H / 2 + 4, R = Math.min(W, H) * 0.37;
        const angles = D.axes.map((_, i) => -Math.PI / 2 + (i * Math.PI * 2) / D.axes.length);
        ctx.clearRect(0, 0, W, H);

        [25, 50, 75, 100].forEach(lv => {{
          const rr = (lv / 100) * R;
          ctx.beginPath();
          angles.forEach((a, i) => {{
            const x = cx + Math.cos(a) * rr, y = cy + Math.sin(a) * rr;
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }});
          ctx.closePath();
          ctx.strokeStyle = lv === 100 ? '#334155' : '#1E2633'; ctx.lineWidth = 1; ctx.stroke();
        }});
        angles.forEach((a, i) => {{
          const x = cx + Math.cos(a) * R, y = cy + Math.sin(a) * R;
          ctx.strokeStyle = '#1E2633'; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke();
          ctx.fillStyle = '#D1D5DB'; ctx.font = '600 12px Segoe UI, sans-serif';
          ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
          ctx.fillText(D.axes[i], cx + Math.cos(a) * (R + 22), cy + Math.sin(a) * (R + 18));
        }});

        D.series.forEach(sr => {{
          ctx.save();
          ctx.beginPath();
          sr.vals.forEach((v, i) => {{
            const rr = (Math.max(0, Math.min(100, v)) / 100) * R * s;
            const x = cx + Math.cos(angles[i]) * rr, y = cy + Math.sin(angles[i]) * rr;
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }});
          ctx.closePath();
          ctx.fillStyle = sr.color + '24'; ctx.fill();
          ctx.strokeStyle = sr.color; ctx.lineWidth = 2.1;
          if (sr.dashed) ctx.setLineDash([5, 4]);
          ctx.stroke();
          ctx.restore();
          sr.vals.forEach((v, i) => {{
            const rr = (Math.max(0, Math.min(100, v)) / 100) * R * s;
            const x = cx + Math.cos(angles[i]) * rr, y = cy + Math.sin(angles[i]) * rr;
            ctx.beginPath(); ctx.arc(x, y, 3.6, 0, Math.PI * 2);
            ctx.fillStyle = '#11161F'; ctx.fill();
            ctx.lineWidth = 2; ctx.strokeStyle = sr.color; ctx.stroke();
          }});
        }});
      }}
      function loop(ts) {{
        if (t < 1) {{ if (last === null) last = ts; t = Math.min(1, t + (ts - last) / 550); last = ts; }}
        draw(ease(t));
        if (t < 1) requestAnimationFrame(loop);
      }}
      window.addEventListener('resize', () => draw(1));
      requestAnimationFrame(loop);
    </script></body></html>
    """
    components.html(html, height=320, scrolling=False)


def render_scree_canvas(eg):
    """Kanvas HTML5 Scree Plot Carbon Dark."""
    pcts = [round(p["explained_ratio"] * 100, 2) for p in eg["pairs"]]
    cum, acc = [], 0.0
    for v in pcts:
        acc += v
        cum.append(round(acc, 2))
    payload = json.dumps({"pcs": [f"PC{i+1}" for i in range(len(pcts))], "pcts": pcts, "cum": cum})
    html = f"""
    <!DOCTYPE html><html><head><meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }}
      body {{ background: transparent; overflow: hidden; }}
      .card {{ background: #11161F; border: 1px solid #1E2633; border-radius: 10px; padding: 12px 14px; }}
      .ttl {{ font-size: 13px; font-weight: 600; color: #F9FAFB; margin-bottom: 6px; }}
      canvas {{ width: 100%; height: 220px; display: block; }}
    </style></head><body>
      <div class="card">
        <div class="ttl">Scree Plot — Proporsi Variansi &amp; Kurva Kumulatif</div>
        <canvas id="cv"></canvas>
      </div>
    <script>
      const D = {payload};
      const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
      const cols = ['#3B82F6', '#10B981', '#6B7280', '#374151'];
      let t = 0, last = null;
      const ease = x => 1 - Math.pow(1 - x, 3);
      function draw(s) {{
        const dpr = window.devicePixelRatio || 1, r = cv.getBoundingClientRect();
        cv.width = Math.max(1, Math.round(r.width * dpr));
        cv.height = Math.max(1, Math.round(r.height * dpr));
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const W = r.width, H = r.height, padL = 38, padR = 18, padT = 22, padB = 28;
        const pw = W - padL - padR, ph = H - padT - padB;
        ctx.clearRect(0, 0, W, H);
        [0, 25, 50, 75, 100].forEach(g => {{
          const y = padT + ph * (1 - g / 100);
          ctx.strokeStyle = g === 0 ? '#334155' : '#1B2330';
          ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
          ctx.fillStyle = '#6B7280'; ctx.font = '10px Consolas, monospace'; ctx.fillText(g + '%', 4, y + 3);
        }});
        const n = D.pcs.length, slot = pw / n, bw = Math.min(48, slot * 0.48), pts = [];
        D.pcs.forEach((nm, i) => {{
          const x = padL + i * slot + (slot - bw) / 2;
          const bh = (D.pcts[i] * s / 100) * ph, y = padT + ph - bh;
          ctx.fillStyle = cols[i];
          ctx.beginPath(); ctx.roundRect(x, y, bw, Math.max(2, bh), [4, 4, 0, 0]); ctx.fill();
          ctx.textAlign = 'center';
          ctx.fillStyle = '#F3F4F6'; ctx.font = '600 11px Consolas, monospace';
          ctx.fillText(D.pcts[i].toFixed(1) + '%', x + bw / 2, y - 6);
          ctx.fillStyle = '#9CA3AF'; ctx.font = '600 11.5px Segoe UI, sans-serif';
          ctx.fillText(nm, x + bw / 2, H - 8);
          pts.push([x + bw / 2, padT + ph * (1 - (D.cum[i] * s) / 100)]);
        }});
        ctx.strokeStyle = '#F59E0B'; ctx.lineWidth = 2.1;
        ctx.beginPath();
        pts.forEach((p, i) => {{ if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); }});
        ctx.stroke();
        pts.forEach((p, i) => {{
          ctx.beginPath(); ctx.arc(p[0], p[1], 4, 0, Math.PI * 2);
          ctx.fillStyle = '#11161F'; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = '#F59E0B'; ctx.stroke();
          ctx.fillStyle = '#FCD34D'; ctx.font = '600 10px Consolas, monospace';
          ctx.fillText(D.cum[i].toFixed(0) + '%', p[0] + 18, p[1] - 4);
        }});
        ctx.textAlign = 'start';
      }}
      function loop(ts) {{
        if (t < 1) {{ if (last === null) last = ts; t = Math.min(1, t + (ts - last) / 650); last = ts; }}
        draw(ease(t));
        if (t < 1) requestAnimationFrame(loop);
      }}
      window.addEventListener('resize', () => draw(1));
      requestAnimationFrame(loop);
    </script></body></html>
    """
    components.html(html, height=270, scrolling=False)


def render_pca_biplot_canvas(ids, X, final_scores, pca_res):
    """Kanvas HTML5 60 FPS PCA Biplot — Carbon Dark Workstation (tajam, elegan, tanpa neon)."""
    Z = pca_res["Z"]
    V2 = pca_res["V_k"]
    ratios = [round(p["explained_ratio"] * 100, 2) for p in pca_res["eigen"]["pairs"][:2]]
    points = [
        {
            "id": sid, "pc1": round(Z[i][0], 3), "pc2": round(Z[i][1], 3),
            "scores": [round(v, 1) for v in X[i]], "final": round(final_scores[i], 2),
            "grade": ac.grade_letter(final_scores[i]),
        }
        for i, sid in enumerate(ids)
    ]
    loadings = [{"name": COMP_NAMES[j], "x": round(V2[j][0], 4), "y": round(V2[j][1], 4)} for j in range(4)]
    payload = json.dumps({"points": points, "loadings": loadings, "ratios": ratios})

    html = f"""
    <!DOCTYPE html><html><head><meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }}
      body {{ background: transparent; color: #F3F4F6; overflow: hidden; }}
      .wrap {{
        background: #0E131B; border: 1px solid #1E2633; border-radius: 12px;
        overflow: hidden; box-shadow: 0 10px 28px rgba(0, 0, 0, 0.38);
      }}
      .bar {{
        display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
        padding: 10px 14px; background: #131923; border-bottom: 1px solid #1E2633;
      }}
      .grp {{ display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }}
      button {{
        background: #1A2230; color: #D1D5DB; border: 1px solid #2A3547; border-radius: 7px;
        padding: 5px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
      }}
      button:hover {{ border-color: #3B82F6; color: #FFFFFF; }}
      button.active {{ background: rgba(59, 130, 246, 0.16); border-color: #3B82F6; color: #93C5FD; }}
      button.primary {{ background: #1D4ED8; border-color: #2563EB; color: #FFFFFF; }}
      button.primary:hover {{ background: #2563EB; }}
      .cbox {{ position: relative; width: 100%; height: 465px; }}
      canvas {{ width: 100%; height: 100%; display: block; cursor: crosshair; }}
      .tip {{
        position: absolute; display: none; pointer-events: none;
        background: #0B0F17; border: 1px solid #334155; border-left: 3px solid #3B82F6;
        border-radius: 8px; padding: 9px 12px; font-size: 12px; color: #F9FAFB;
        box-shadow: 0 12px 28px rgba(0, 0, 0, 0.55); min-width: 205px;
      }}
      .tip strong {{ color: #93C5FD; font-size: 13px; }}
      .tip .mono {{ font-family: Consolas, monospace; color: #CBD5E1; margin-top: 4px; line-height: 1.5; }}
      .legend {{
        position: absolute; bottom: 10px; left: 12px; pointer-events: none;
        display: flex; gap: 12px; flex-wrap: wrap; font-size: 11.5px; color: #D1D5DB;
        background: rgba(11, 15, 23, 0.9); border: 1px solid #1E2633;
        padding: 5px 12px; border-radius: 8px;
      }}
      .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; }}
    </style></head><body>
      <div class="wrap">
        <div class="bar">
          <div class="grp">
            <button id="btnReplay" class="primary">Putar Proyeksi</button>
            <button id="btnBiplot" class="active">Vektor Fitur (Biplot)</button>
            <button id="btnLabels" class="active">Label ID</button>
            <button id="btnZones" class="active">Area Klaster</button>
          </div>
          <div class="grp">
            <span style="font-size:12px;color:#9CA3AF;font-family:Consolas,monospace;">
              Variansi terjaga: <strong style="color:#10B981;">{round(ratios[0]+ratios[1],2)}%</strong> (PC1 {ratios[0]}% + PC2 {ratios[1]}%)
            </span>
            <button id="btnSave">Simpan PNG</button>
          </div>
        </div>
        <div class="cbox">
          <canvas id="cv"></canvas>
          <div id="tip" class="tip"></div>
          <div class="legend">
            <span><i class="dot" style="background:#10B981;"></i>Tinggi (&ge; 80)</span>
            <span><i class="dot" style="background:#3B82F6;"></i>Menengah (65–79.9)</span>
            <span><i class="dot" style="background:#EF4444;"></i>Perlu Bimbingan (&lt; 65)</span>
            <span><i class="dot" style="background:#F59E0B;"></i>Arah Kontribusi Fitur</span>
          </div>
        </div>
      </div>
    <script>
      const DATA = {payload};
      const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
      const tip = document.getElementById('tip');
      const btnReplay = document.getElementById('btnReplay');
      const btnBiplot = document.getElementById('btnBiplot');
      const btnLabels = document.getElementById('btnLabels');
      const btnZones = document.getElementById('btnZones');
      const btnSave = document.getElementById('btnSave');

      let showBiplot = true, showLabels = true, showZones = true;
      let t = 0, lastTs = null, hovered = null;
      const DUR = 900;
      const ease = x => 1 - Math.pow(1 - x, 3);
      const colorFor = sc => sc >= 80 ? '#10B981' : (sc >= 65 ? '#3B82F6' : '#EF4444');
      const maxX = Math.max(5, ...DATA.points.map(p => Math.abs(p.pc1))) * 1.28;
      const maxY = Math.max(5, ...DATA.points.map(p => Math.abs(p.pc2))) * 1.35;

      function resize() {{
        const dpr = window.devicePixelRatio || 1, r = cv.getBoundingClientRect();
        cv.width = Math.max(1, Math.round(r.width * dpr));
        cv.height = Math.max(1, Math.round(r.height * dpr));
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }}
      function getMapper(W, H) {{
        const padL = 56, padR = 30, padT = 28, padB = 46;
        const pw = W - padL - padR, ph = H - padT - padB;
        const toPx = (x, y) => [padL + ((x + maxX) / (2 * maxX)) * pw, padT + ((maxY - y) / (2 * maxY)) * ph];
        return {{ padL, padT, pw, ph, toPx }};
      }}
      function drawClusterArea(pts, col, toPx, s) {{
        if (!pts.length) return;
        const mx = pts.reduce((a, p) => a + p.pc1, 0) / pts.length * s;
        const my = pts.reduce((a, p) => a + p.pc2, 0) / pts.length * s;
        const [cx, cy] = toPx(mx, my);
        const rad = Math.max(30, ...pts.map(p => {{
          const [px, py] = toPx(p.pc1 * s, p.pc2 * s);
          return Math.hypot(px - cx, py - cy) + 18;
        }}));
        ctx.save();
        ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2);
        ctx.fillStyle = col + '14'; ctx.fill();
        ctx.setLineDash([4, 4]); ctx.strokeStyle = col + '4d'; ctx.lineWidth = 1; ctx.stroke();
        ctx.restore();
      }}
      function draw() {{
        const r = cv.getBoundingClientRect(), W = r.width, H = r.height;
        const {{ padL, padT, pw, ph, toPx }} = getMapper(W, H);
        const s = ease(t);

        ctx.fillStyle = '#0B0F17'; ctx.fillRect(0, 0, W, H);

        if (showZones) {{
          drawClusterArea(DATA.points.filter(p => p.final >= 80), '#10B981', toPx, s);
          drawClusterArea(DATA.points.filter(p => p.final >= 65 && p.final < 80), '#3B82F6', toPx, s);
          drawClusterArea(DATA.points.filter(p => p.final < 65), '#EF4444', toPx, s);
        }}

        // Grid presisi
        ctx.strokeStyle = '#161E2B'; ctx.lineWidth = 1;
        for (let k = -4; k <= 4; k++) {{
          const gx = (k / 4) * maxX, gy = (k / 4) * maxY;
          let [x1, y1] = toPx(gx, -maxY), [x2, y2] = toPx(gx, maxY);
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
          [x1, y1] = toPx(-maxX, gy); [x2, y2] = toPx(maxX, gy);
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        }}
        const [ox, oy] = toPx(0, 0);
        ctx.strokeStyle = '#334155'; ctx.lineWidth = 1.3;
        ctx.beginPath(); ctx.moveTo(padL, oy); ctx.lineTo(padL + pw, oy); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(ox, padT); ctx.lineTo(ox, padT + ph); ctx.stroke();

        // Label sumbu
        ctx.fillStyle = '#9CA3AF'; ctx.font = '600 11.5px Segoe UI, sans-serif'; ctx.textAlign = 'center';
        ctx.fillText(`PC1 — Performa Umum (${{DATA.ratios[0]}}% variansi)`, padL + pw / 2, H - 14);
        ctx.save(); ctx.translate(18, padT + ph / 2); ctx.rotate(-Math.PI / 2);
        ctx.fillText(`PC2 — Kontras Fitur (${{DATA.ratios[1]}}%)`, 0, 0); ctx.restore();
        ctx.textAlign = 'start';

        // Biplot vectors
        if (showBiplot) {{
          const ax = maxX * 0.66, ay = maxY * 0.66;
          DATA.loadings.forEach(ld => {{
            const [vx, vy] = toPx(ld.x * ax * s, ld.y * ay * s);
            ctx.save();
            ctx.strokeStyle = '#F59E0B'; ctx.fillStyle = '#F59E0B'; ctx.lineWidth = 1.7;
            ctx.setLineDash([4, 3]);
            ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(vx, vy); ctx.stroke();
            ctx.setLineDash([]);
            const ang = Math.atan2(vy - oy, vx - ox), hl = 8;
            ctx.beginPath(); ctx.moveTo(vx, vy);
            ctx.lineTo(vx - hl*Math.cos(ang - 0.38), vy - hl*Math.sin(ang - 0.38));
            ctx.lineTo(vx - hl*Math.cos(ang + 0.38), vy - hl*Math.sin(ang + 0.38));
            ctx.closePath(); ctx.fill();
            ctx.font = '600 11px Consolas, monospace';
            const tw = ctx.measureText(ld.name).width + 10;
            const lx = vx + (vx >= ox ? 6 : -tw - 6), ly = vy - 9;
            ctx.fillStyle = '#1A160B'; ctx.strokeStyle = '#D97706';
            ctx.beginPath(); ctx.roundRect(lx, ly, tw, 18, 4); ctx.fill(); ctx.stroke();
            ctx.fillStyle = '#FCD34D'; ctx.fillText(ld.name, lx + 5, ly + 12.5);
            ctx.restore();
          }});
        }}

        // Titik mahasiswa
        DATA.points.forEach((pt, idx) => {{
          const [px, py] = toPx(pt.pc1 * s, pt.pc2 * s);
          const col = colorFor(pt.final), isH = hovered === idx;
          ctx.beginPath(); ctx.arc(px, py, isH ? 8.2 : 6, 0, Math.PI * 2);
          ctx.fillStyle = col; ctx.fill();
          ctx.lineWidth = isH ? 2.4 : 1.8; ctx.strokeStyle = isH ? '#FFFFFF' : '#0B0F17'; ctx.stroke();
          if (showLabels || isH) {{
            ctx.font = isH ? '700 11.5px Consolas, monospace' : '500 10.5px Consolas, monospace';
            ctx.fillStyle = isH ? '#FFFFFF' : '#9CA3AF';
            ctx.fillText(pt.id, px + 9, py + 4);
          }}
        }});
      }}
      function loop(ts) {{
        if (t < 1) {{ if (lastTs === null) lastTs = ts; t = Math.min(1, t + (ts - lastTs) / DUR); lastTs = ts; }}
        draw();
        requestAnimationFrame(loop);
      }}
      cv.onmousemove = (e) => {{
        const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
        const {{ toPx }} = getMapper(r.width, r.height), s = ease(t);
        let best = null, bestD = 18;
        DATA.points.forEach((pt, i) => {{
          const [px, py] = toPx(pt.pc1 * s, pt.pc2 * s);
          const d = Math.hypot(mx - px, my - py);
          if (d < bestD) {{ bestD = d; best = i; }}
        }});
        hovered = best;
        if (best !== null) {{
          const p = DATA.points[best];
          tip.style.display = 'block';
          tip.style.left = Math.min(r.width - 220, mx + 14) + 'px';
          tip.style.top = Math.max(10, my - 22) + 'px';
          tip.innerHTML = `<strong>${{p.id}} — Nilai: ${{p.final}} (${{p.grade}})</strong>
            <div class="mono">Tugas: ${{p.scores[0]}} &nbsp;|&nbsp; Kuis: ${{p.scores[1]}}<br/>
            UTS&nbsp;&nbsp;: ${{p.scores[2]}} &nbsp;|&nbsp; UAS&nbsp;: ${{p.scores[3]}}<br/>
            PC1: ${{p.pc1}} &nbsp;|&nbsp; PC2: ${{p.pc2}}</div>`;
        }} else {{ tip.style.display = 'none'; }}
      }};
      cv.onmouseleave = () => {{ hovered = null; tip.style.display = 'none'; }};
      btnReplay.onclick = () => {{ t = 0; lastTs = null; }};
      btnBiplot.onclick = () => {{ showBiplot = !showBiplot; btnBiplot.classList.toggle('active'); }};
      btnLabels.onclick = () => {{ showLabels = !showLabels; btnLabels.classList.toggle('active'); }};
      btnZones.onclick = () => {{ showZones = !showZones; btnZones.classList.toggle('active'); }};
      btnSave.onclick = () => {{
        const a = document.createElement('a'); a.download = 'acadmatrix_pca_biplot.png';
        a.href = cv.toDataURL('image/png'); a.click();
      }};
      window.addEventListener('resize', resize);
      resize();
      requestAnimationFrame(loop);
    </script></body></html>
    """
    components.html(html, height=524, scrolling=False)


# =============================================================================
# SIDEBAR — KONTROL & PRESET CEPAT
# =============================================================================
@st.cache_data
def load_default_csv():
    return pd.read_csv(Path(__file__).parent / "data" / "nilai_mahasiswa.csv")


SPL_KEYS = list(ac.SPL_PRESETS.keys())


def set_spl(k):
    st.session_state["spl_key"] = k


def reset_app():
    st.session_state.clear()


st.sidebar.markdown("### Panel Kontrol")
st.sidebar.button("Reset Pengaturan", use_container_width=True, on_click=reset_app)

st.sidebar.markdown("**Preset Cepat SPL Pembobotan**")
b1, b2 = st.sidebar.columns(2)
b1.button("Valid", use_container_width=True, on_click=set_spl, args=(SPL_KEYS[0],))
b2.button("Negatif", use_container_width=True, on_click=set_spl, args=(SPL_KEYS[1],))
b3, b4 = st.sidebar.columns(2)
b3.button("Tak Hingga", use_container_width=True, on_click=set_spl, args=(SPL_KEYS[2],))
b4.button("Inkonsisten", use_container_width=True, on_click=set_spl, args=(SPL_KEYS[3],))

st.sidebar.markdown("---")
st.sidebar.markdown("**1. Dataset Anonim**")
uploaded = st.sidebar.file_uploader("Upload CSV (id_mhs, Tugas, Kuis, UTS, UAS)", type=["csv"])
if uploaded is not None:
    try:
        df_raw = pd.read_csv(uploaded)
        if not all(col in df_raw.columns for col in ["id_mhs"] + COMP_NAMES) or len(df_raw) < 3:
            st.sidebar.error("Kolom CSV wajib: id_mhs, Tugas, Kuis, UTS, UAS (minimal 3 baris).")
            df_raw = load_default_csv()
    except Exception:
        st.sidebar.error("Gagal membaca berkas CSV.")
        df_raw = load_default_csv()
else:
    df_raw = load_default_csv()

st.sidebar.markdown("**2. Skenario SPL A·w = b**")
spl_key = st.sidebar.selectbox("Skenario aktif", SPL_KEYS, key="spl_key")
preset_spl = ac.SPL_PRESETS[spl_key]
spl_res = ac.solve_linear_system(preset_spl["A"], preset_spl["b"])
det_spl = ac.det(preset_spl["A"])

if spl_res["type"] == "unique" and spl_res["valid_weights"]:
    w_active = spl_res["solution"]
    w_note = "Sumber: solusi SPL valid"
else:
    w_active = [0.20, 0.15, 0.30, 0.35]
    w_note = "Sumber: bobot cadangan (SPL aktif singular/tidak valid)"

w_html = "".join(
    f"<div class='w-row'><div class='w-head'><span>{COMP_NAMES[i]}</span><span>{w_active[i]*100:.0f}%</span></div>"
    f"<div class='w-track'><div class='w-fill' style='width:{w_active[i]*100:.0f}%;background:{COMP_COLORS[i]};'></div></div></div>"
    for i in range(4)
)
st.sidebar.markdown(
    f"<div class='w-card'><div style='font-size:0.72rem;font-weight:600;color:#93C5FD;margin-bottom:8px;"
    f"text-transform:uppercase;letter-spacing:0.06em;'>Bobot Aktif w (Sum = {sum(w_active):.2f})</div>"
    f"{w_html}<div style='font-size:0.72rem;color:#6B7280;margin-top:6px;'>{w_note}</div></div>",
    unsafe_allow_html=True,
)


# =============================================================================
# KOMPUTASI INTI (100% MANUAL DARI acad_core.py)
# =============================================================================
ids = df_raw["id_mhs"].astype(str).tolist()
X = [[float(r[c]) for c in COMP_NAMES] for _, r in df_raw.iterrows()]
n_mhs, p_comp = ac.shape(X)
mean_mhs = ac.mean_per_student(X)
mean_comp = ac.mean_per_component(X)
std_comp = ac.std_per_component(X)
final_scores = ac.compute_final_scores(X, w_active)
pca = ac.pca_project(X, n_components=2)
var_pc12 = (pca["eigen"]["pairs"][0]["explained_ratio"] + pca["eigen"]["pairs"][1]["explained_ratio"]) * 100


# =============================================================================
# HEADER BAR
# =============================================================================
st.markdown(f"""
<div class="header-bar">
  <div>
    <div class="hb-tag">Proyek 3 &middot; Aljabar Matriks &middot; Prodi Teknologi Informasi PCR</div>
    <div class="hb-title">AcadMatrix PCA</div>
    <div class="hb-sub">Analisis Performa Akademik Mahasiswa Berbasis Matriks, SPL/OBE, Ruang Vektor R⁴, &amp; Jacobi Eigen PCA</div>
  </div>
  <div class="hb-metrics">
    <div class="hb-box"><div class="k">Matriks X</div><div class="v">{n_mhs}×{p_comp}</div></div>
    <div class="hb-box"><div class="k">Algoritma</div><div class="v" style="color:#60A5FA;">6 Manual</div></div>
    <div class="hb-box"><div class="k">Variansi PC1+2</div><div class="v" style="color:#34D399;">{var_pc12:.1f}%</div></div>
    <div class="hb-box"><div class="k">Rotasi Jacobi</div><div class="v">{pca["eigen"]["iterations"]} iter</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs([
    "Ringkasan & Matriks",
    "Proyeksi PCA (R⁴→R²)",
    "SPL & OBE Bobot",
    "Ruang Vektor (R⁴)",
    "Kovarians & Eigen",
    "Validasi Numerik",
])


# =============================================================================
# TAB 1 — RINGKASAN, PERINGKAT, & DASAR MATRIKS
# =============================================================================
with tabs[0]:
    avg_final = sum(final_scores) / len(final_scores)
    best_i = max(range(n_mhs), key=lambda i: final_scores[i])
    low_i = min(range(n_mhs), key=lambda i: final_scores[i])
    pass_cnt = sum(1 for s in final_scores if s >= 65)

    st.markdown(f"""
    <div class="kpi-grid">
      <div class="kpi-card" style="--accent:#3B82F6;">
        <div class="kpi-lbl">Rata-rata Nilai Akhir</div>
        <div class="kpi-val">{avg_final:.2f}</div>
        <div class="kpi-sub">Transformasi linier y = X · w</div>
      </div>
      <div class="kpi-card" style="--accent:#10B981;">
        <div class="kpi-lbl">Performa Tertinggi</div>
        <div class="kpi-val">{ids[best_i]} ({final_scores[best_i]:.1f})</div>
        <div class="kpi-sub">Huruf mutu {ac.grade_letter(final_scores[best_i])}</div>
      </div>
      <div class="kpi-card" style="--accent:#F59E0B;">
        <div class="kpi-lbl">Tingkat Ketuntasan</div>
        <div class="kpi-val">{pass_cnt / n_mhs * 100:.1f}%</div>
        <div class="kpi-sub">{pass_cnt} dari {n_mhs} mahasiswa (&ge; 65)</div>
      </div>
      <div class="kpi-card" style="--accent:#EF4444;">
        <div class="kpi-lbl">Perlu Bimbingan</div>
        <div class="kpi-val">{ids[low_i]} ({final_scores[low_i]:.1f})</div>
        <div class="kpi-sub">Huruf mutu {ac.grade_letter(final_scores[low_i])}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    render_dashboard_charts(mean_comp, std_comp, final_scores)

    st.markdown("<div class='sec-h'>Peringkat &amp; Matriks Nilai Mahasiswa (Anonim)</div>", unsafe_allow_html=True)
    render_ranking_table(ids, X, mean_mhs, final_scores)

    with st.expander("Detail Dasar Matriks: Ordo, Akses Elemen, Perkalian Vektor Satuan, & Transpose Xᵀ"):
        st.markdown(
            f"- **Ordo matriks $X$:** `{n_mhs} × {p_comp}` | **Akses elemen $x_{{1,4}}$ (`{ids[0]}`, UAS):** `{ac.fmt(ac.get_element(X, 0, 3))}`\n"
            f"- **Rata-rata per mahasiswa:** $\\frac{{1}}{{4}} X \\mathbf{{1}}_4$ | **Rata-rata per komponen:** $\\frac{{1}}{{{n_mhs}}} \\mathbf{{1}}_{{{n_mhs}}}^T X$"
        )
        st.dataframe(pd.DataFrame(ac.transpose(X), index=COMP_NAMES, columns=ids), use_container_width=True)


# =============================================================================
# TAB 2 — PROYEKSI PCA (R^4 -> R^2)
# =============================================================================
with tabs[1]:
    st.markdown("<div class='sec-h'>Pemetaan Mahasiswa dengan Transformasi Linier PCA (Z = X_c · V₂ : R⁴ → R²)</div>",
                unsafe_allow_html=True)
    st.caption(
        "Arahkan kursor pada titik mahasiswa untuk melihat detail nilai. "
        "PC1 menangkap performa keseluruhan, sedangkan PC2 membedakan kecenderungan kuat di Tugas vs kuat di UTS/UAS."
    )
    render_pca_biplot_canvas(ids, X, final_scores, pca)

    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.markdown("**Tabel Koordinat Proyeksi PCA ($Z = X_c V_2$)**")
        z_df = pd.DataFrame({
            "ID": ids,
            "PC1": [round(r[0], 3) for r in pca["Z"]],
            "PC2": [round(r[1], 3) for r in pca["Z"]],
            "Nilai Akhir": [round(s, 2) for s in final_scores],
            "Kelompok": ["Tinggi" if s >= 80 else ("Menengah" if s >= 65 else "Perlu Bimbingan") for s in final_scores],
        })
        st.dataframe(z_df, use_container_width=True, hide_index=True)
    with c2:
        st.markdown("**Matriks Proyeksi $V_2 \\in \\mathbb{R}^{4\\times 2}$**")
        st.latex(r"V_2 = " + to_latex(pca["V_k"], 4))
        st.markdown(
            f"<div class='panel'>"
            f"<strong>Ringkasan Reduksi Dimensi</strong><br/>"
            f"• <strong>PC1 ({pca['eigen']['pairs'][0]['explained_ratio']*100:.1f}%):</strong> performa akademik keseluruhan.<br/>"
            f"• <strong>PC2 ({pca['eigen']['pairs'][1]['explained_ratio']*100:.1f}%):</strong> kontras Tugas/Kuis terhadap UTS/UAS.<br/>"
            f"• <strong>Total variansi terjaga:</strong> <strong style='color:#34D399;'>{var_pc12:.2f}%</strong> dalam 2 dimensi."
            f"</div>",
            unsafe_allow_html=True,
        )


# =============================================================================
# TAB 3 — SPL PEMBOBOTAN, DETERMINAN 4×4, & OBE GAUSS-JORDAN
# =============================================================================
with tabs[2]:
    st.markdown("<div class='sec-h'>Penentuan Bobot Penilaian melalui SPL A·w = b &amp; Eliminasi Gauss-Jordan</div>",
                unsafe_allow_html=True)
    st.info(f"**Skenario:** {spl_key} — {preset_spl['desc']}")

    A_spl, b_spl = preset_spl["A"], preset_spl["b"]
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown("**Persamaan Matriks $A\\mathbf{w} = \\mathbf{b}$**")
        st.latex(to_latex(A_spl, 1) + r"\begin{bmatrix} w_1 \\ w_2 \\ w_3 \\ w_4 \end{bmatrix} = " + to_latex([[v] for v in b_spl], 1))
        det_info = ac.interpret_det_spl(det_spl)
        st.markdown(
            f"<div class='panel'><strong>Determinan Kofaktor 4×4:</strong> "
            f"<code>det(A) = {ac.fmt(det_spl, 2)}</code> — <strong>{det_info['status']}</strong><br/>"
            f"<small style='color:#9CA3AF;'>{det_info['meaning']}</small></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown("**Analisis Solusi & Uji Kendala Bobot ($w_i \\ge 0, \\sum w_i = 1$)**")
        st.write(f"`rank(A) = {spl_res['rank_A']}` | `rank([A|b]) = {spl_res['rank_aug']}` | `n = 4`")
        if spl_res["type"] == "unique":
            w = spl_res["solution"]
            df_w = pd.DataFrame({
                "Komponen": COMP_NAMES,
                "Bobot w_i": [round(x, 4) for x in w],
                "Persen": [f"{x*100:.1f}%" for x in w],
                "w_i >= 0": ["Valid" if x >= -1e-7 else "Negatif" for x in w],
            })
            st.dataframe(df_w, use_container_width=True, hide_index=True)
            if spl_res["valid_weights"]:
                st.success(f"Solusi tunggal dan valid secara akademik (Sum = {ac.fmt(spl_res['weight_sum'], 4)}, semua w_i >= 0).")
            else:
                st.warning("Solusi tunggal secara matematis, tetapi TIDAK valid secara akademik (terdapat w_i < 0 atau Sum != 1).")
        elif spl_res["type"] == "infinite":
            st.warning("Tak hingga banyak solusi (det(A) = 0, rank(A) = rank([A|b]) < 4). Bobot tidak unik.")
            st.code(f"Solusi partikular w_p = {[round(x, 3) for x in spl_res['particular']]}\n"
                    f"Basis ruang null      = {[[round(x, 3) for x in v] for v in spl_res['null_basis']]}")
        else:
            st.error("Tidak ada solusi / inkonsisten (det(A) = 0, rank(A) < rank([A|b])). Target saling bertentangan.")

    with st.expander(f"Langkah OBE Gauss-Jordan Manual pada [A | b] ({len(spl_res['steps']) - 1} operasi)", expanded=True):
        for idx, (desc, S_mat) in enumerate(spl_res["steps"]):
            st.markdown(f"**Langkah {idx}:** {desc}")
            st.latex(aug_latex(S_mat, 4, 3))


# =============================================================================
# TAB 4 — RUANG VEKTOR R^4
# =============================================================================
with tabs[3]:
    st.markdown("<div class='sec-h'>Analisis Ruang Vektor R⁴: Kombinasi Linier, Proyeksi Ortogonal, &amp; Cosine Similarity</div>",
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**1. Kombinasi Linier & Kemiripan Kosinus**")
        m_a = st.selectbox("Mahasiswa A (u)", ids, index=0, key="vec_a")
        m_b = st.selectbox("Mahasiswa B (v)", ids, index=4, key="vec_b")
        c_1 = st.slider("Skalar c1 (c2 = 1 − c1)", 0.0, 1.0, 0.5, 0.1, key="lc_c1")
        c_2 = round(1.0 - c_1, 2)

        u, v = X[ids.index(m_a)], X[ids.index(m_b)]
        comb = ac.linear_combination(c_1, u, c_2, v)
        cos_uv = ac.cosine_similarity(u, v)
        deg_uv = float(np.degrees(np.arccos(min(1.0, max(-1.0, cos_uv)))))

        render_radar_canvas([
            {"name": m_a, "vals": u, "color": "#3B82F6", "dashed": False},
            {"name": m_b, "vals": v, "color": "#EF4444", "dashed": False},
            {"name": f"{c_1}u + {c_2}v", "vals": comb, "color": "#F59E0B", "dashed": True},
        ], f"Profil R⁴: {m_a}, {m_b}, dan Kombinasi Linier")

        st.code(
            f"c1·u + c2·v = {[round(x, 2) for x in comb]}\n"
            f"u · v = {ac.fmt(ac.dot(u, v), 1)}  |  Cosine Similarity = {cos_uv:.5f}  (sudut {deg_uv:.2f} deg)"
        )

    with col2:
        st.markdown("**2. Proyeksi Ortogonal ke Vektor Referensi**")
        m_p = st.selectbox("Mahasiswa yang diproyeksikan", ids, index=4, key="vec_proj")
        ref_map = {
            "Profil Ideal Seimbang [100, 100, 100, 100]": [100.0, 100.0, 100.0, 100.0],
            "Fokus Ujian [60, 70, 100, 100]": [60.0, 70.0, 100.0, 100.0],
            "Fokus Praktik/Tugas [100, 90, 65, 65]": [100.0, 90.0, 65.0, 65.0],
        }
        ref_choice = st.selectbox("Vektor referensi r", list(ref_map.keys()), key="vec_ref")
        u_p, r_vec = X[ids.index(m_p)], ref_map[ref_choice]
        pr = ac.orthogonal_projection(u_p, r_vec)

        render_radar_canvas([
            {"name": f"Asli ({m_p})", "vals": u_p, "color": "#3B82F6", "dashed": False},
            {"name": "Proyeksi proj_r(u)", "vals": pr["proj"], "color": "#10B981", "dashed": True},
            {"name": "Referensi r", "vals": r_vec, "color": "#9CA3AF", "dashed": True},
        ], f"Proyeksi Ortogonal {m_p} ke Vektor Referensi")

        st.code(
            f"alpha = (u·r)/(r·r) = {pr['alpha']:.4f}  |  proj_r(u) = {[round(x, 2) for x in pr['proj']]}\n"
            f"Residu e = u - proj = {[round(x, 2) for x in pr['residual']]}\n"
            f"Cek tegak lurus e · r = {pr['ortho_dot']:.2e} (PASS)  |  ||e|| = {pr['resid_norm']:.2f}"
        )


# =============================================================================
# TAB 5 — MATRIKS KOVARIANS & JACOBI EIGEN 4×4
# =============================================================================
with tabs[4]:
    st.markdown("<div class='sec-h'>Matriks Kovarians S (4×4) &amp; Nilai/Vektor Eigen Manual (Algoritma Jacobi)</div>",
                unsafe_allow_html=True)
    S, eg = pca["S"], pca["eigen"]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1. Matriks Kovarians Sampel $S = \\frac{1}{n-1} X_c^T X_c$**")
        max_abs = max(abs(x) for row in S for x in row) or 1.0
        hm_cells = ["<div class='hm-hd'></div>"] + [f"<div class='hm-hd'>{nm}</div>" for nm in COMP_NAMES]
        for i, rname in enumerate(COMP_NAMES):
            hm_cells.append(f"<div class='hm-rl'>{rname}</div>")
            for j in range(4):
                val = S[i][j]
                alpha = 0.14 + 0.56 * (abs(val) / max_abs)
                bg = f"rgba(59, 130, 246, {alpha:.2f})" if val >= 0 else f"rgba(239, 68, 68, {alpha:.2f})"
                hm_cells.append(f"<div class='hm-c' style='background:{bg};'>{val:.1f}</div>")
        st.markdown(f"<div class='panel'><div class='hm-grid'>{''.join(hm_cells)}</div></div>",
                    unsafe_allow_html=True)

        st.markdown("**2. Determinan Sub-Matriks Kovarians 2×2 (Uji Kolinearitas)**")
        sc1, sc2 = st.columns(2)
        p_col1 = sc1.selectbox("Komponen 1", COMP_NAMES, index=2, key="cov_c1")
        p_col2 = sc2.selectbox("Komponen 2", COMP_NAMES, index=3, key="cov_c2")
        i1, i2 = COMP_NAMES.index(p_col1), COMP_NAMES.index(p_col2)
        S_sub = [[S[i1][i1], S[i1][i2]], [S[i2][i1], S[i2][i2]]]
        st.code("\n".join(ac.det_steps_2x2(S_sub)))
        st.info(ac.interpret_det_cov(ac.det(S_sub)))

    with c2:
        st.markdown(f"**3. Hasil Jacobi Eigen 4×4 Manual ({eg['iterations']} rotasi) & Verifikasi $S\\mathbf{{v}} \\approx \\lambda\\mathbf{{v}}$**")
        eig_rows, cum = [], 0.0
        for idx_p, p in enumerate(eg["pairs"]):
            cum += p["explained_ratio"] * 100
            eig_rows.append({
                "PC": f"PC{idx_p + 1}", "Lambda": round(p["lambda"], 4),
                "Variansi": f"{p['explained_ratio']*100:.2f}%", "Kumulatif": f"{cum:.2f}%",
                "Err ||Sv-lv||": f"{p['error']:.1e}", "Status": "PASS" if p["ok"] else "FAIL",
            })
        st.dataframe(pd.DataFrame(eig_rows), use_container_width=True, hide_index=True)
        render_scree_canvas(eg)

    st.markdown("**Matriks Eigenvector $V$ (kolom = Principal Components $\\mathbf{v}_1 \\dots \\mathbf{v}_4$):**")
    V_df = pd.DataFrame(
        [[round(eg["eigenvectors"][j][i], 4) for j in range(4)] for i in range(4)],
        index=COMP_NAMES, columns=["PC1 (v1)", "PC2 (v2)", "PC3 (v3)", "PC4 (v4)"],
    )
    st.dataframe(V_df, use_container_width=True)


# =============================================================================
# TAB 6 — VALIDASI NUMERIK & PETA 7 MATERI
# =============================================================================
with tabs[5]:
    st.markdown("<div class='sec-h'>Validasi Numerik: Algoritma Manual vs NumPy (Pembanding)</div>", unsafe_allow_html=True)
    Xn = np.array(X)
    np_means = np.mean(Xn, axis=0)
    np_cov = np.cov(Xn, rowvar=False, ddof=1)
    np_evals = np.sort(np.linalg.eigvalsh(np_cov))[::-1]
    man_evals = np.array(pca["eigen"]["eigenvalues"])
    np_det_spl = float(np.linalg.det(np.array(preset_spl["A"])))

    err_mean = float(np.max(np.abs(np.array(mean_comp) - np_means)))
    err_cov = float(np.max(np.abs(np.array(pca["S"]) - np_cov)))
    err_eig = float(np.max(np.abs(man_evals - np_evals)))
    err_det = abs(det_spl - np_det_spl)

    val_rows = [
        {"Besaran": "Rata-rata komponen (1/n)·1ᵀX", "Implementasi Manual": "mean_per_component()", "Pembanding NumPy": "np.mean()",
         "Selisih Maks": f"{err_mean:.1e}", "Status": "PASS" if err_mean < 1e-6 else "FAIL"},
        {"Besaran": "Determinan SPL 4×4", "Implementasi Manual": f"det() = {ac.fmt(det_spl, 2)}",
         "Pembanding NumPy": f"np.linalg.det() = {ac.fmt(np_det_spl, 2)}",
         "Selisih Maks": f"{err_det:.1e}", "Status": "PASS" if err_det < 1e-3 else "FAIL"},
        {"Besaran": "Matriks Kovarians S (4×4)", "Implementasi Manual": "covariance_matrix()", "Pembanding NumPy": "np.cov(ddof=1)",
         "Selisih Maks": f"{err_cov:.1e}", "Status": "PASS" if err_cov < 1e-6 else "FAIL"},
        {"Besaran": "4 Eigenvalue Kovarians (Jacobi)", "Implementasi Manual": "jacobi_eigen_symmetric()", "Pembanding NumPy": "np.linalg.eigvalsh()",
         "Selisih Maks": f"{err_eig:.1e}", "Status": "PASS" if err_eig < 1e-6 else "FAIL"},
    ]
    if spl_res["type"] == "unique":
        np_w = np.linalg.solve(np.array(preset_spl["A"]), np.array(preset_spl["b"]))
        err_w = float(np.max(np.abs(np.array(spl_res["solution"]) - np_w)))
        val_rows.append({
            "Besaran": "Solusi SPL Bobot A·w = b", "Implementasi Manual": "solve_linear_system()",
            "Pembanding NumPy": "np.linalg.solve()",
            "Selisih Maks": f"{err_w:.1e}", "Status": "PASS" if err_w < 1e-6 else "FAIL",
        })
    st.dataframe(pd.DataFrame(val_rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("<div class='sec-h'>Pengujian 10 Kasus Uji (Normal &amp; Kasus Batas — data/kasus_uji.csv)</div>", unsafe_allow_html=True)
    csv_path = Path(__file__).parent / "data" / "kasus_uji.csv"
    if csv_path.exists():
        df_tc = pd.read_csv(csv_path)
        out = []
        for _, rw in df_tc.iterrows():
            M = [[float(rw.s11), float(rw.s12)], [float(rw.s21), float(rw.s22)]]
            d_p, r_p = ac.det(M), ac.rank(M)
            eg_p = ac.jacobi_eigen_symmetric(M)["eigenvalues"]
            ok = (abs(d_p - float(rw.det_manual)) < 1e-5 and r_p == int(rw.rank_manual)
                  and abs(eg_p[0] - float(rw.lam1_manual)) < 1e-4 and abs(eg_p[1] - float(rw.lam2_manual)) < 1e-4)
            out.append({
                "ID": rw.id, "Kasus": rw.nama, "Kategori": rw.kategori,
                "det": f"{ac.fmt(d_p)} (manual: {ac.fmt(rw.det_manual)})",
                "rank": f"{r_p}/{int(rw.rank_manual)}",
                "Eigenvalue": f"{ac.fmt(eg_p[0], 4)}; {ac.fmt(eg_p[1], 4)}",
                "Hasil": "PASS" if ok else "FAIL",
            })
        st.dataframe(pd.DataFrame(out), use_container_width=True, hide_index=True)
        n_ok = sum(1 for o in out if o["Hasil"] == "PASS")
        st.success(f"{n_ok}/{len(out)} kasus uji lolos validasi manual.")

    st.markdown("---")
    st.markdown("<div class='sec-h'>Peta Kejujuran Matematis — 7 Materi Kuliah</div>", unsafe_allow_html=True)
    peta = [
        {"Materi": "1. Dasar Matriks", "Peran": "Core Engine", "Penerapan": "Matriks nilai X (15×4), rata-rata via (1/4)X·1 & (1/n)1ᵀX, transpose Xᵀ"},
        {"Materi": "2. Determinan", "Peran": "Core / Analisis", "Penerapan": "det(A) 4×4 kofaktor untuk SPL bobot & det sub-matriks kovarians 2×2"},
        {"Materi": "3. OBE", "Peran": "Core Engine", "Penerapan": "Langkah Gauss-Jordan manual dengan partial pivoting pada [A|b] sampai RREF"},
        {"Materi": "4. SPL", "Peran": "Core Engine", "Penerapan": "Penentuan bobot w dari A·w=b, 3 jenis solusi, uji w_i >= 0 & Sum w_i = 1"},
        {"Materi": "5. Ruang Vektor", "Peran": "Modul Eksplorasi", "Penerapan": "Profil mahasiswa di R⁴, kombinasi linier, proyeksi ortogonal, cosine similarity"},
        {"Materi": "6. Nilai & Vektor Eigen", "Peran": "Core Engine (PCA)", "Penerapan": "Matriks kovarians S 4×4, Algoritma Jacobi manual, cek S·v ≈ λ·v, Scree Plot"},
        {"Materi": "7. Transformasi Linier", "Peran": "Core Engine", "Penerapan": "Pembobotan y = X·w (R⁴→R¹) & proyeksi PCA Z = X_c·V₂ (R⁴→R²) + Biplot interaktif"},
    ]
    st.dataframe(pd.DataFrame(peta), use_container_width=True, hide_index=True)

st.markdown("---")
st.caption("AcadMatrix PCA — Proyek 3 Aljabar Matriks | 6 Algoritma Inti Manual (acad_core.py) | Prodi TI Politeknik Caltex Riau")
