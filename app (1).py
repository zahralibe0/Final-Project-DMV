import json
import os
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import chi2_contingency
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings('ignore')
st.set_page_config(page_title='Hotel Cancellation Dashboard', page_icon='🏨', layout='wide')

# ---------- colors (edit colors.json or use the Theme panel in the sidebar) ----------
C = dict(burgundy='#74182D', red='#B5546A', gold='#D5AD27', green='#5FA58F', orange='#E5906A',
         bg='#F5F1E9', text='#383838')
if os.path.exists('colors.json'):
    C.update(json.load(open('colors.json')))
C.update({k: st.session_state[f'c_{k}'] for k in C if f'c_{k}' in st.session_state})
BURGUNDY, GOLD, GREEN, ORANGE, CREAM, CHARCOAL = (C[k] for k in ['burgundy', 'gold', 'green', 'orange', 'bg', 'text'])
RED, CREAM_DARK = '#B51F2B', '#E8DFCE'
C_BUR, C_GOLD, C_GRN, C_ORG, C_BLU, C_GRY = C['red'], C['gold'], C['green'], C['orange'], '#7FA3C7', '#B7AFA6'
PALETTE = [C_BUR, C_GOLD, C_GRN, C_ORG, C_BLU, BURGUNDY, CHARCOAL, C_GRY]
STATUS = {'Canceled': C_BUR, 'Not_Canceled': C_GRN}
RISK_COLOR = {'Low': C_GRN, 'Medium': C_GOLD, 'High': C_BUR}
FONT_HEAD = "'Playfair Display', Georgia, serif"
FONT_BODY = "'DM Sans', 'Segoe UI', sans-serif"

URL = 'https://drive.google.com/uc?id=11iIlkzbY2g3tto3xCFebuLlsNygTLOUf'
# features chosen by feature selection in the notebook
FITUR = ['no_of_weekend_nights', 'no_of_week_nights', 'required_car_parking_space', 'room_type_reserved',
         'lead_time', 'arrival_year', 'arrival_month', 'arrival_date', 'market_segment_type',
         'avg_price_per_room', 'no_of_special_requests']
CAT = ['room_type_reserved', 'market_segment_type']
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {{ font-family: {FONT_BODY}; color: {CHARCOAL}; }}
.stApp {{ background: {CREAM}; }}
h1, h2, h3, h4 {{ font-family: {FONT_HEAD} !important; color: {BURGUNDY}; letter-spacing: .2px; }}
#MainMenu, footer, header[data-testid="stHeader"] {{ background: transparent; }}
footer {{ visibility: hidden; }}
.block-container {{ padding-top: 1.6rem; max-width: 1280px; }}

/* ---------- animasi ---------- */
@keyframes fadeUp   {{ from {{opacity:0; transform:translateY(22px);}} to {{opacity:1; transform:none;}} }}
@keyframes fadeIn   {{ from {{opacity:0;}} to {{opacity:1;}} }}
@keyframes slideRight {{ from {{opacity:0; transform:translateX(-26px);}} to {{opacity:1; transform:none;}} }}
@keyframes shimmer  {{ 0% {{background-position:-200% 0;}} 100% {{background-position:200% 0;}} }}
@keyframes floaty   {{ 0%,100% {{transform:translateY(0) rotate(-4deg);}} 50% {{transform:translateY(-10px) rotate(4deg);}} }}
@keyframes twinkle  {{ 0%,100% {{opacity:1; transform:scale(1);}} 50% {{opacity:.45; transform:scale(.82);}} }}
@keyframes pulseRing{{ 0% {{box-shadow:0 0 0 0 rgba(213,173,39,.55);}} 100% {{box-shadow:0 0 0 18px rgba(213,173,39,0);}} }}
@keyframes drawLine {{ from {{width:0;}} to {{width:120px;}} }}

div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"],
div[data-testid="stForm"], div[data-testid="stExpander"], .lumos-card, .lumos-note {{
    animation: fadeUp .7s cubic-bezier(.2,.7,.2,1) both;
}}
div[data-testid="stPlotlyChart"] {{
    background:#fff; border:1px solid {CREAM_DARK}; border-radius:16px;
    padding:8px 10px; box-shadow:0 4px 18px rgba(116,24,45,.06);
    transition: transform .3s ease, box-shadow .3s ease;
}}
div[data-testid="stPlotlyChart"]:hover {{ transform:translateY(-3px); box-shadow:0 12px 28px rgba(116,24,45,.14); }}

/* ---------- hero ---------- */
.hero {{
    position:relative; overflow:hidden; border-radius:30px; padding:2.2rem 10rem 2.2rem 2.6rem;
    background: linear-gradient(120deg, #4d0f1e 0%, {BURGUNDY} 45%, #9a2a3f 100%);
    color:#fff; margin-bottom:1.3rem; animation: fadeIn .9s ease both;
    box-shadow:0 18px 44px rgba(116,24,45,.22);
}}
.hero::before {{
    content:""; position:absolute; inset:0; opacity:.14;
    background-image: repeating-linear-gradient(45deg, #fff 0 1px, transparent 1px 22px),
                      repeating-linear-gradient(-45deg, #fff 0 1px, transparent 1px 22px);
}}
.hero::after {{
    content:""; position:absolute; top:0; left:0; right:0; height:5px;
    background: linear-gradient(90deg, transparent, {GOLD}, #fff3c4, {GOLD}, transparent);
    background-size:200% 100%; animation: shimmer 3.2s linear infinite;
}}
.hero .stars {{ color:{GOLD}; font-size:1.05rem; letter-spacing:6px; animation: slideRight .8s .1s both; }}
.hero .stars span {{ display:inline-block; animation: twinkle 2.4s infinite; }}
.hero .stars span:nth-child(2) {{ animation-delay:.25s; }} .hero .stars span:nth-child(3) {{ animation-delay:.5s; }}
.hero .stars span:nth-child(4) {{ animation-delay:.75s; }} .hero .stars span:nth-child(5) {{ animation-delay:1s; }}
.hero h1 {{ color:#fff !important; font-size:2.35rem; margin:.35rem 0 .2rem; animation: slideRight .8s .2s both; }}
.hero p  {{ color:#f3e6cf; max-width:640px; margin:.3rem 0 0; font-size:1.02rem; animation: slideRight .8s .35s both; }}
.hero .rule {{ height:3px; background:{GOLD}; border-radius:3px; margin-top:.9rem; animation: drawLine 1.2s .5s both; }}
.hero .bell {{ position:absolute; right:2.6rem; top:50%; margin-top:-48px; font-size:5rem;
               animation: floaty 5s ease-in-out infinite; filter: drop-shadow(0 10px 16px rgba(0,0,0,.35)); }}

@media (max-width: 900px) {{ .hero {{ padding:1.8rem 1.4rem; }} .hero .bell {{ display:none; }} .hero h1 {{ font-size:1.8rem; }} }}

/* ---------- kartu & catatan ---------- */
.lumos-card {{ background:linear-gradient(150deg,#fff,#FCF7EE); border:none;
    border-radius:24px; padding:1.1rem 1.3rem; box-shadow:0 12px 30px rgba(116,24,45,.08);
    transition: transform .3s, box-shadow .3s; }}
.lumos-card:hover {{ transform: translateY(-4px); box-shadow:0 18px 38px rgba(116,24,45,.14); }}
.lumos-card h4 {{ margin:0 0 .25rem; font-size:1.05rem; }}
.lumos-card p {{ margin:0; font-size:.92rem; color:#5b5149; }}
.lumos-note {{ background:linear-gradient(150deg,#FFF9EA,#FFF3D6); border:none; border-radius:20px; padding:.9rem 1.2rem;
    font-size:.9rem; color:#6a5a1c; box-shadow:0 8px 22px rgba(213,173,39,.12); }}
.section-title {{ display:flex; align-items:center; gap:.6rem; margin:1.4rem 0 .6rem; animation: slideRight .7s both; }}
.section-title .dot {{ width:12px; height:12px; background:{GOLD}; border-radius:50%; animation: pulseRing 2s infinite; }}
.section-title h3 {{ margin:0; font-size:1.45rem; }}
.badge {{ display:inline-block; padding:.28rem .8rem; border-radius:999px; color:#fff; font-weight:700;
    font-size:.85rem; letter-spacing:.5px; animation: fadeIn .8s both; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #3d0c19 0%, {BURGUNDY} 60%, #5d1224 100%);
    border-right:3px solid {GOLD};
}}
section[data-testid="stSidebar"] * {{ color:#f6ead6; }}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{ color:{GOLD} !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    background: rgba(255,255,255,.06); border:1px solid rgba(213,173,39,.22); border-radius:999px;
    padding:.55rem 1rem; margin-bottom:.45rem; width:100%; transition: all .25s ease;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
    background: rgba(213,173,39,.22); transform: translateX(6px); border-color:{GOLD};
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
    background: linear-gradient(90deg, {GOLD}, #e8c85a); border-color:{GOLD};
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {{ color:#3d0c19 !important; font-weight:700; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{ display:none; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{
    background: rgba(255,255,255,.08); border:1.5px dashed {GOLD}; border-radius:14px; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{
    background: {GOLD}; border:none; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button * {{ color:#3d0c19 !important; font-weight:700; }}
section[data-testid="stSidebar"] code {{ background: rgba(255,255,255,.15); color:{GOLD}; }}
.section-title h3 {{ color:{BURGUNDY} !important; }}
.brand {{ text-align:center; padding:.6rem 0 1rem; animation: fadeIn 1s both; }}
.brand .logo {{ font-size:2.6rem; display:inline-block; animation: floaty 5s ease-in-out infinite; }}
.brand .name {{ font-family:{FONT_HEAD}; font-size:1.25rem; font-weight:800; color:{GOLD}; letter-spacing:3px; line-height:1.3; margin-top:.2rem; }}
.brand .sub {{ font-size:.7rem; letter-spacing:3.5px; text-transform:uppercase; opacity:.85; margin-top:.35rem; }}

/* ---------- tombol, tab, input ---------- */
.stButton > button, .stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {{
    background: linear-gradient(90deg, {BURGUNDY}, {RED}); color:#fff; border:none; border-radius:12px;
    font-weight:700; padding:.6rem 1.4rem; transition: all .25s ease; box-shadow:0 6px 16px rgba(116,24,45,.3);
}}
.stButton > button:hover, .stDownloadButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {{
    transform: translateY(-2px) scale(1.02); box-shadow:0 12px 24px rgba(116,24,45,.4); color:#fff; border:none;
}}
button[data-baseweb="tab"] {{ font-weight:600; font-size:.95rem; transition: color .2s; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color:{BURGUNDY}; }}
div[data-baseweb="tab-highlight"] {{ background-color:{GOLD} !important; height:3px; }}
div[data-testid="stForm"] {{ background:linear-gradient(160deg,#fff,#FCF7EE); border:none; border-radius:28px; padding:1.4rem;
    box-shadow:0 12px 32px rgba(116,24,45,.08); }}
div[data-testid="stMetric"] {{ background:linear-gradient(150deg,#fff,#FCF7EE); border:none; border-radius:24px; padding:1rem 1.3rem;
    box-shadow:0 12px 30px rgba(116,24,45,.08); animation: fadeUp .7s both; transition: transform .3s, box-shadow .3s; }}
div[data-testid="stMetric"]:hover {{ transform: translateY(-4px); box-shadow:0 18px 38px rgba(116,24,45,.14); }}
div[data-testid="stMetricValue"] {{ font-family:{FONT_HEAD}; color:{BURGUNDY}; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(f"""<style>
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{padding-left:1rem; padding-right:1rem;}}
section[data-testid="stSidebar"] [data-testid="stRadio"], section[data-testid="stSidebar"] [data-testid="stRadio"] > div {{width:100%;}}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:not(:has([data-testid="stMarkdownContainer"])) {{display:none;}}
section[data-testid="stSidebar"] div[role="radiogroup"] label * {{color:#fff !important; font-weight:500; white-space:nowrap;}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{background:rgba(255,255,255,.18); border-color:{GOLD};}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {{color:#fff !important; font-weight:800;}}
[data-testid="stSidebar"] [data-baseweb="select"] *, [data-testid="stSidebar"] input {{color:{CHARCOAL} !important;}}
[data-testid="stSidebar"] button {{background:{GOLD}; border:0;}}
[data-testid="stSidebar"] button * {{color:#3d0c19 !important; font-weight:700;}}
.block-container {{padding:1.4rem 2.4rem 2rem; max-width:none;}}
.stApp [data-testid="stHorizontalBlock"], .stApp [data-testid="stVerticalBlock"] {{gap:.8rem;}}
.vd {{font-size:.72rem; letter-spacing:1px; opacity:.85; margin-top:.4rem; text-align:center;}}
</style>""", unsafe_allow_html=True)

def hero(title: str, subtitle: str, icon: str = "🛎️") -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="stars"><span>★</span><span>★</span><span>★</span><span>★</span><span>★</span></div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
            <div class="rule"></div>
            <div class="bell">{icon}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    st.markdown(
        f'<div class="section-title"><div class="dot"></div><h3>{title}</h3></div>',
        unsafe_allow_html=True,
    )


def info_card(title: str, body: str) -> str:
    return f'<div class="lumos-card"><h4>{title}</h4><p>{body}</p></div>'



def render_html(html: str, height: int) -> None:
    """Tampilkan HTML+JS interaktif. Memakai st.iframe (Streamlit baru), fallback ke components.html."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:  # Streamlit versi lama
        import streamlit.components.v1 as components
        components.html(html, height=height)


def kpi_row(items: list[dict], height: int = 165) -> None:
    """Kartu KPI lembut dengan animasi count-up (HTML + JS di iframe)."""
    payload = json.dumps(items)
    html = f"""
    <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;700&family=Playfair+Display:wght@700&display=swap" rel="stylesheet">
    <style>
      html, body {{ overflow:hidden; }}
      body {{ margin:0; padding:6px 4px 24px; font-family:'DM Sans',sans-serif; background:transparent; }}
      .row {{ display:grid; grid-template-columns:repeat({len(items)},1fr); gap:16px; }}
      .k {{ position:relative; overflow:hidden; background:linear-gradient(150deg,#fff 0%,#FCF7EE 100%);
            border-radius:26px; padding:18px 20px; box-shadow:0 12px 32px rgba(116,24,45,.09);
            opacity:0; transform:translateY(24px); animation:up .8s cubic-bezier(.2,.7,.2,1) forwards;
            transition:transform .35s ease, box-shadow .35s ease; }}
      .k:hover {{ transform:translateY(-5px); box-shadow:0 18px 40px rgba(116,24,45,.15); }}
      .k::after {{ content:""; position:absolute; right:-34px; top:-34px; width:120px; height:120px; border-radius:50%;
                   background:radial-gradient(circle, var(--c) 0%, transparent 70%); opacity:.16; }}
      .ic {{ position:absolute; right:16px; bottom:14px; width:44px; height:44px; border-radius:50%;
             display:flex; align-items:center; justify-content:center; font-size:22px;
             background:color-mix(in srgb, var(--c) 15%, white); }}
      .l {{ font-size:11.5px; letter-spacing:1.4px; text-transform:uppercase; color:#8a7e72; font-weight:700; max-width:85%; }}
      .v {{ font-family:'Playfair Display',serif; font-size:31px; font-weight:700; color:var(--c); margin-top:8px; }}
      .s {{ font-size:12px; color:#978b7f; margin-top:2px; max-width:calc(100% - 58px); }}
      @keyframes up {{ to {{ opacity:1; transform:none; }} }}
    </style>
    <div class="row" id="row"></div>
    <script>
      const items = {payload};
      const row = document.getElementById('row');
      const fmt = (v, d) => v.toLocaleString('en-US', {{minimumFractionDigits:d, maximumFractionDigits:d}});
      items.forEach((it, i) => {{
        const el = document.createElement('div');
        el.className = 'k'; el.style.animationDelay = (i*0.12)+'s'; el.style.setProperty('--c', it.color);
        el.innerHTML = `<div class="l">${{it.label}}</div><div class="v">0</div><div class="s">${{it.sub||''}}</div><div class="ic">${{it.icon||''}}</div>`;
        row.appendChild(el);
        const out = el.querySelector('.v'); const dur = 1600; const t0 = performance.now() + i*120;
        const tick = (t) => {{
          const p = Math.min(Math.max((t - t0)/dur, 0), 1); const e = 1 - Math.pow(1-p, 3);
          out.textContent = (it.prefix||'') + fmt(it.value*e, it.decimals||0) + (it.suffix||'');
          if (p < 1) requestAnimationFrame(tick);
        }};
        requestAnimationFrame(tick);
      }});
    </script>"""
    render_html(html, height)


def gauge_html(prob: float, level: str, color: str) -> None:
    """Gauge setengah lingkaran lembut dengan animasi jarum + count-up."""
    html = f"""
    <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@600&family=Playfair+Display:wght@700&display=swap" rel="stylesheet">
    <style>
      html, body {{ overflow:hidden; }}
      body {{ margin:0; padding:6px 6px 22px; font-family:'DM Sans',sans-serif; text-align:center; background:transparent; }}
      .box {{ background:linear-gradient(160deg,#fff,#FCF7EE); border-radius:28px; padding:14px 14px 18px;
              box-shadow:0 12px 32px rgba(116,24,45,.09); animation:in .9s both; }}
      @keyframes in {{ from {{opacity:0; transform:scale(.92);}} to {{opacity:1; transform:none;}} }}
      .pct {{ font-family:'Playfair Display',serif; font-size:44px; color:{color}; margin-top:-30px; }}
      .lv  {{ font-weight:700; letter-spacing:2px; color:{color}; font-size:13px; text-transform:uppercase; }}
    </style>
    <div class="box">
      <svg viewBox="0 0 200 112" width="100%">
        <defs><linearGradient id="g" x1="0" x2="1">
          <stop offset="0" stop-color="{C_GRN}"/><stop offset=".5" stop-color="{C_GOLD}"/><stop offset="1" stop-color="{C_BUR}"/>
        </linearGradient></defs>
        <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#F1EADC" stroke-width="16" stroke-linecap="round"/>
        <path id="arc" d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="url(#g)" stroke-width="16"
              stroke-linecap="round" stroke-dasharray="251.3" stroke-dashoffset="251.3"/>
        <g id="needle" transform="rotate(-90 100 100)">
          <polygon points="97.5,100 102.5,100 100,36" fill="#5b4b43"/><circle cx="100" cy="100" r="7" fill="{C_GOLD}" stroke="#fff" stroke-width="3"/>
        </g>
      </svg>
      <div class="pct" id="pct">0%</div><div class="lv">{level} Risk</div>
    </div>
    <script>
      const target = {prob:.6f}; const arc = document.getElementById('arc');
      const needle = document.getElementById('needle'); const pct = document.getElementById('pct');
      const t0 = performance.now(); const dur = 1700;
      const tick = (t) => {{
        const p = Math.min((t-t0)/dur,1); const e = 1-Math.pow(1-p,4); const v = target*e;
        arc.style.strokeDashoffset = 251.3*(1-v);
        needle.setAttribute('transform', 'rotate(' + (-90 + 180*v) + ' 100 100)');
        pct.textContent = (v*100).toFixed(1) + '%';
        if (p<1) requestAnimationFrame(tick);
      }}; requestAnimationFrame(tick);
    </script>"""
    render_html(html, 290)


def style_fig(fig: go.Figure, title: str | None = None, height: int = 400) -> go.Figure:
    """Gaya grafik lembut: sudut membulat, garis halus, grid tipis, legenda di bawah judul."""
    is_pie = any(t.type == "pie" for t in fig.data)
    named = [t for t in fig.data if getattr(t, "name", None) and t.showlegend is not False]
    legend_on = (len(named) > 1) and not is_pie
    fig.update_layout(
        title=dict(text=title, x=0.02, y=0.98, yref="container", yanchor="top", pad=dict(t=14),
                   font=dict(family=FONT_HEAD, size=18, color=BURGUNDY)) if title else None,
        font=dict(family=FONT_BODY, color=CHARCOAL, size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETTE, height=height,
        margin=dict(l=24, r=24, t=(104 if legend_on else 70) if title else 24, b=28),
        showlegend=legend_on,
        legend=dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom",
                    font=dict(size=13), itemsizing="constant"),
        hoverlabel=dict(font_family=FONT_BODY, bgcolor="#fff", bordercolor="#EADFC9"),
        bargap=0.38, bargroupgap=0.08,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False, ticks="", automargin=True,
                     title_standoff=12, ticklabelstandoff=10)
    fig.update_yaxes(gridcolor="#F1EADC", gridwidth=1, zeroline=False, showline=False, ticks="",
                     automargin=True, title_standoff=22, ticklabelstandoff=10)
    fig.update_traces(marker_cornerradius=10, selector=dict(type="bar"))
    for t in fig.data:
        if t.type == "scatter" and t.mode and "lines" in t.mode:
            t.update(line=dict(shape="spline", smoothing=1.1, width=3))
            if t.mode and "markers" in t.mode:
                t.update(marker=dict(size=8, line=dict(color="#fff", width=2)))
    return fig


def style_pie(fig: go.Figure) -> go.Figure:
    """Pie/donut: tanpa tulisan di irisan; keterangan berupa legenda titik di bawah, mis. 'Canceled (11.885)'."""
    pie = fig.data[0]
    vals = np.asarray(pie.values, dtype=float)
    names = [f"{lab} ({int(v):,})".replace(",", ".") for lab, v in zip(pie.labels, vals)]
    pie.labels = names
    pie.textinfo = "none"
    pie.hovertemplate = "%{label}<br>%{percent}<extra></extra>"
    fig.update_layout(
        showlegend=True, margin=dict(l=24, r=24, t=70, b=76),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.02, yanchor="top",
                    font=dict(size=15), itemsizing="constant", tracegroupgap=30),
    )
    return fig


def with_play(fig: go.Figure, kind: str = "bar", horizontal: bool = False, steps: int = 20) -> go.Figure:
    """Siapkan animasi otomatis: batang tumbuh / garis tergambar (diputar saat grafik terlihat)."""
    traces = list(fig.data)
    if not traces:
        return fig
    if kind == "bar":
        key = "x" if horizontal else "y"
        arrs = [np.asarray(getattr(t, key), dtype=float) for t in traces]
        if fig.layout.barmode in ("stack", "relative"):
            top = np.nansum(np.vstack(arrs), axis=0).max()
        else:
            top = max(np.nanmax(a) for a in arrs)
        (fig.update_xaxes if horizontal else fig.update_yaxes)(range=[0, float(top) * 1.18])
        frames = [go.Frame(name=str(k), data=[go.Bar(**{key: a * (k / steps)}) for a in arrs],
                           traces=list(range(len(traces)))) for k in range(steps + 1)]
        for t, a in zip(traces, arrs):
            t[key] = a * 0
    else:
        xs = [np.asarray(t.x) for t in traces]
        ys = [np.asarray(t.y, dtype=float) for t in traces]
        ymax = max(np.nanmax(y) for y in ys)
        ymin = min(np.nanmin(y) for y in ys)
        pad = (ymax - ymin) * 0.12 or 1
        fig.update_yaxes(range=[min(0, ymin - pad) if ymin >= 0 else ymin - pad, ymax + pad])
        xall = pd.Series(np.concatenate([np.asarray(x) for x in xs]))
        if np.issubdtype(xall.dtype, np.datetime64):
            fig.update_xaxes(range=[xall.min().isoformat(), xall.max().isoformat()])
        else:
            fig.update_xaxes(range=[xall.min() - 0.5, xall.max() + 0.5])
        cut = lambda n, k: max(2, int(n * k / steps))
        frames = [go.Frame(name=str(k), data=[go.Scatter(x=x[: cut(len(x), k)], y=y[: cut(len(y), k)])
                                              for x, y in zip(xs, ys)],
                           traces=list(range(len(traces)))) for k in range(1, steps + 1)]
        for t, x, y in zip(traces, xs, ys):
            t.x, t.y = x[:2], y[:2]
    fig.frames = frames
    return fig


def with_spin(fig: go.Figure, steps: int = 36) -> go.Figure:
    """Donut/pie berputar masuk dari sudut jauh ke posisi akhir (ease-out)."""
    pie = fig.data[0]
    end = float(pie.rotation or 0)
    start = end - 300
    ease = lambda p: 1 - (1 - p) ** 3
    fig.frames = [go.Frame(name=str(k), data=[go.Pie(rotation=start + (end - start) * ease(k / steps))],
                           traces=[0]) for k in range(steps + 1)]
    pie.rotation = start
    return fig


def plot_html(fig: go.Figure) -> None:
    """Render grafik Plotly dalam kartu lembut.
    Grafik baru digambar setelah iframe terlihat (mis. tab dibuka) dan font sudah termuat,
    lalu animasi berjalan otomatis."""
    from plotly.offline import get_plotlyjs_version
    height = int(fig.layout.height or 400)
    payload = fig.to_json().replace("</", "<\\/")
    doc = f"""<!doctype html><html><head><meta charset="utf-8">
    <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Playfair+Display:wght@600;700&display=swap" rel="stylesheet">
    <style>
      html, body {{ margin:0; padding:0; background:transparent; overflow:hidden; font-family:{FONT_BODY}; }}
      .card {{ margin:6px 6px 20px; padding:8px 12px 6px; border-radius:28px;
               background:linear-gradient(160deg,#fff 0%,#FCF7EE 100%);
               box-shadow:0 12px 32px rgba(116,24,45,.09); animation:in .9s cubic-bezier(.2,.7,.2,1) both;
               transition:box-shadow .35s ease, transform .35s ease; }}
      .card:hover {{ box-shadow:0 18px 42px rgba(116,24,45,.15); transform:translateY(-3px); }}
      #gd {{ width:100%; height:{height}px; }}
      @keyframes in {{ from {{opacity:0; transform:translateY(18px);}} to {{opacity:1; transform:none;}} }}
    </style></head>
    <body><div class="card" id="wrap"><div id="gd"></div></div>
    <script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script>
    <script>
    (function() {{
      var FIG = {payload};
      var wrap = document.getElementById('wrap'), gd = document.getElementById('gd');
      var fonts = Promise.race([
        Promise.all([document.fonts.load('13px "DM Sans"'), document.fonts.load('600 18px "Playfair Display"')]),
        new Promise(function(r) {{ setTimeout(r, 1800); }})
      ]).catch(function() {{}});
      function draw() {{
        Plotly.newPlot(gd, FIG.data, FIG.layout, {{displayModeBar:false, responsive:true}}).then(function() {{
          if (!(FIG.frames && FIG.frames.length)) return;
          return Plotly.addFrames(gd, FIG.frames).then(function() {{
            return Plotly.animate(gd, null, {{frame:{{duration:38, redraw:true}},
              transition:{{duration:30, easing:'cubic-out'}}, fromcurrent:false, mode:'immediate'}});
          }});
        }});
      }}
      var started = false;
      var io = new IntersectionObserver(function(es) {{
        es.forEach(function(e) {{
          if (!started && e.isIntersecting && wrap.clientWidth > 0) {{ started = true; io.disconnect(); fonts.then(draw); }}
        }});
      }}, {{threshold: 0.15}});
      io.observe(wrap);
    }})();
    </script></body></html>"""
    render_html(doc, height + 50)


def soft_table(frame: pd.DataFrame, fmt: dict, cols: list[str]):
    """Styler dengan gradasi hangat lembut — tanpa matplotlib."""
    lo_rgb, hi_rgb = (255, 251, 241), (240, 204, 128)

    def _shade(s: pd.Series):
        lo, hi = s.min(), s.max()
        out = []
        for v in s:
            t = 0.0 if (pd.isna(v) or hi == lo) else (v - lo) / (hi - lo)
            r, g, b = (int(a + (b_ - a) * t) for a, b_ in zip(lo_rgb, hi_rgb))
            out.append(f"background-color: rgb({r},{g},{b}); color:#383838")
        return out

    sty = frame.style.format(fmt)
    for c in cols:
        sty = sty.apply(_shade, subset=[c])
    return sty





# ---------------------------------------------------------------- data & models
@st.cache_data
def load_data():
    d = pd.read_csv('hotel_reservations.csv' if os.path.exists('hotel_reservations.csv') else URL)
    d['cancel_flag'] = (d.booking_status == 'Canceled').astype(int)
    d['total_nights'] = d.no_of_weekend_nights + d.no_of_week_nights
    d['estimated_booking_value'] = d.avg_price_per_room * d.total_nights
    d['arrival_month_date'] = pd.to_datetime(dict(year=d.arrival_year, month=d.arrival_month, day=1))
    d['lead_time_group'] = pd.cut(d.lead_time, [-1, 30, 90, 180, 365, np.inf],
                                  labels=['0–30', '31–90', '91–180', '181–365', '>365'])
    return d


@st.cache_resource(show_spinner='Training models, please wait...')
def train(d):
    X, y = d[FITUR], d.cancel_flag
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    num = [c for c in FITUR if c not in CAT]
    idx = list(range(len(num), len(FITUR)))

    def build(model, smote):
        steps = [('prep', make_column_transformer(
            (StandardScaler(), num),
            (OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), CAT), sparse_threshold=0))]
        if smote:
            steps.append(('smote', SMOTENC(categorical_features=idx, random_state=42)))
        steps.append(('ohe', make_column_transformer((OneHotEncoder(handle_unknown='ignore'), idx),
                                                     remainder='passthrough', sparse_threshold=0)))
        steps.append(('model', model))
        return ImbPipeline(steps).fit(X_tr, y_tr)

    rf = lambda: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    models = {'Random Forest + SMOTE-NC': build(rf(), True), 'Random Forest': build(rf(), False),
              'Naive Bayes + SMOTE-NC': build(GaussianNB(), True), 'Naive Bayes': build(GaussianNB(), False)}
    rows, cm, roc, prob = [], {}, {}, {}
    for n, m in models.items():
        p = m.predict_proba(X_te)[:, 1]
        pred = (p >= 0.5).astype(int)
        prob[n], cm[n] = p, confusion_matrix(y_te, pred)
        roc[n] = roc_curve(y_te, p)[:2]
        rows.append({'Model': n, 'Accuracy': accuracy_score(y_te, pred), 'Precision': precision_score(y_te, pred),
                     'Recall': recall_score(y_te, pred), 'F1': f1_score(y_te, pred),
                     'AUC': roc_auc_score(y_te, p), 'PR-AUC': average_precision_score(y_te, p)})
    return dict(models=models, results=pd.DataFrame(rows), cm=cm, roc=roc, prob=prob, X_test=X_te, y_test=y_te)


@st.cache_resource(show_spinner=False)
def importance(_model, _X, _y, key):
    imp = permutation_importance(_model, _X, _y, scoring='f1', n_repeats=3, random_state=42)
    return pd.DataFrame({'Feature': _X.columns, 'Importance': imp.importances_mean}).sort_values('Importance', ascending=False)


def level(p):
    return 'Low' if p <= 0.40 else 'Medium' if p <= 0.70 else 'High'


# ---------------------------------------------------------------- chart helpers
def show(fig, title, h=400, note=None, legend=None, key=None, play=True, bottom=False):
    kinds = {t.type for t in fig.data}
    style_fig(fig, title, h)
    if legend is not None:
        fig.update_layout(showlegend=legend)
    if bottom:
        fig.update_layout(margin=dict(l=24, r=24, t=70, b=130),
                          legend=dict(orientation='h', x=0.5, xanchor='center', y=-0.22, yanchor='top'))
    try:
        if kinds == {'pie'}:
            style_pie(fig)
            with_spin(fig)
        elif kinds == {'bar'}:
            with_play(fig, 'bar', horizontal=fig.data[0].orientation == 'h')
        elif play and kinds == {'scatter'} and all(t.mode and 'lines' in t.mode for t in fig.data):
            with_play(fig, 'line')
    except Exception:
        pass  # if a chart cannot be animated, show it without animation
    plot_html(fig)
    if note:
        st.caption(note)


def rate_bar(d, col, title, label, order=True, rename=None):
    g = d[col].cat.remove_unused_categories() if hasattr(d[col], 'cat') else d[col]
    if rename:
        g = g.map(rename)
    t = pd.crosstab(g, d.booking_status, normalize='index').reindex(columns=['Canceled', 'Not_Canceled'], fill_value=0) * 100
    if order:
        t = t.sort_values('Canceled')
    t.index = t.index.astype(str)
    fig = px.bar(t, orientation='h', color_discrete_map=STATUS, labels={'value': 'Percentage (%)', 'index': ''})
    fig.update_traces(texttemplate='%{x:.0f}%', textposition='inside', insidetextanchor='middle')
    fig.update_yaxes(title='', type='category')
    n = g.value_counts()
    ok = t[t.index.isin(n[n >= 30].index.astype(str))].Canceled
    note = f'Highest risk: {label} **{ok.idxmax()}**, {ok.max():.0f}% canceled.' if len(ok) > 1 and d.booking_status.nunique() > 1 else None
    show(fig, title, 400, note)


# ---------------------------------------------------------------- sidebar
df = load_data()
T = train(df)
ss = st.session_state
ss.setdefault('page', 1)
PAGES = ['Home', 'Exploration', 'Model Performance', 'Prediction', 'Risk & Overbooking']
ICON = dict(zip(PAGES, ['🏠', '🔎', '🎯', '🔮', '🛎️']))


def reset():
    for k in ['Year', 'Month', 'Status', 'Meal Plan']:
        ss[k] = []
    ss.page = 1


def move(n):
    ss.page += n


data = df
with st.sidebar:
    ts = df.arrival_month_date
    st.markdown('<div class="brand"><div class="logo">🏨</div><div class="name">REVENUE<br>MANAGEMENT</div>'
                f'<div class="sub">Hotel Reservations</div><div class="vd">DATA VALID · {ts.min():%b %Y} – {ts.max():%b %Y}</div></div>',
                unsafe_allow_html=True)
    page = st.radio('Menu', PAGES, format_func=lambda p: f'{ICON[p]}  {p}', label_visibility='collapsed')

    st.subheader('Filters')
    for label, col in [('Year', 'arrival_year'), ('Month', 'arrival_month'),
                       ('Status', 'booking_status'), ('Meal Plan', 'type_of_meal_plan')]:
        pick = st.multiselect(label, sorted(df[col].unique()), key=label)
        if pick:
            data = data[data[col].isin(pick)]
    st.button('Reset Filters', on_click=reset, width='stretch')

    st.subheader('Pagination')
    per_page = st.selectbox('Rows per page', [25, 50, 100, 500])
    total = max(1, -(-len(data) // per_page))
    ss.page = min(max(ss.page, 1), total)
    a, b = st.columns(2)
    a.button('◀ Prev', on_click=move, args=(-1,))
    b.button('Next ▶', on_click=move, args=(1,))
    st.markdown(f'<p>Page {ss.page} / {total}</p>', unsafe_allow_html=True)

    st.subheader('Export')
    st.download_button('Download CSV', data.to_csv(index=False), 'hotel_filtered.csv')

    st.subheader('Theme')
    with st.expander('Customize colors'):
        for k, name in [('burgundy', 'Banner & sidebar'), ('red', 'Canceled'), ('green', 'Not canceled'),
                        ('gold', 'Accent (gold)'), ('orange', 'Highlight'), ('bg', 'Background'), ('text', 'Text')]:
            st.color_picker(name, C[k], key=f'c_{k}')
        st.button('Reset colors', on_click=lambda: [ss.pop(f'c_{k}', None) for k in C])

if data.empty:
    st.warning('No data for these filters. Click Reset Filters.')
    data = df
lost = data[data.cancel_flag == 1]

# risk table (test data, follows the filters)
best = 'Random Forest + SMOTE-NC'
rt = df.loc[T['X_test'].index, ['Booking_ID', 'arrival_month_date', 'avg_price_per_room', 'total_nights',
                                'estimated_booking_value', 'cancel_flag', 'booking_status']].copy()
rt['Cancellation Probability'] = T['prob'][best]
rt['Risk Level'] = pd.cut(rt['Cancellation Probability'], [-0.001, 0.40, 0.70, 1.001], labels=['Low', 'Medium', 'High'])
rt['Expected Value at Risk'] = rt['Cancellation Probability'] * rt.estimated_booking_value
rt = rt[rt.Booking_ID.isin(data.Booking_ID)] if rt.Booking_ID.isin(data.Booking_ID).any() else rt

# ---------------------------------------------------------------- pages
if page == 'Home':
    hero('Hotel Revenue Management', 'Predicting reservation cancellations to protect revenue and set smarter overbooking limits.')
    kpi_row([dict(label='Total Bookings', value=int(len(data)), color=GOLD, icon='🏨', sub='Active records'),
             dict(label='Cancellation Rate', value=float(len(lost) / len(data) * 100), decimals=2, suffix='%', color=C_BUR, icon='⚠️', sub='Canceled / total'),
             dict(label='Average Daily Rate', value=float(data.avg_price_per_room.mean()), decimals=2, color=C_GRN, icon='💰', sub='Average per room'),
             dict(label='Canceled Booking Value', value=float(lost.estimated_booking_value.sum()), decimals=0, color=C_ORG, icon='📊', sub='Estimated, not actual revenue')])
    t = data.groupby(['arrival_month_date', 'booking_status']).size().reset_index(name='Bookings')
    show(px.bar(t, x='arrival_month_date', y='Bookings', color='booking_status', color_discrete_map=STATUS,
                labels={'arrival_month_date': ''}), 'Monthly Arrivals', 430)
    lm = lost.groupby('arrival_month_date').estimated_booking_value.sum().reset_index()
    fig = go.Figure(go.Scatter(x=lm.arrival_month_date, y=lm.estimated_booking_value, mode='lines+markers', fill='tozeroy',
                               line=dict(color=C_BUR), fillcolor='rgba(181,84,106,.12)'))
    show(fig, 'Lost Revenue per Month (estimated)', 380, 'Estimated value = average price × nights stayed. Not actual revenue.')
    a, b = st.columns(2)
    a.markdown(info_card('📖 Background', 'Reservation cancellations lead to lost revenue and make overbooking limits harder '
                         'to set. This dashboard predicts cancellation risk using Naive Bayes and Random Forest, with and without SMOTE-NC.'),
               unsafe_allow_html=True)
    b.markdown(info_card('🗂️ Dataset', f'<b>{len(df):,} reservations</b> containing stay details, guest information, room types, '
                         'market segments, prices, and booking status.'), unsafe_allow_html=True)

elif page == 'Exploration':
    hero('Exploration', 'Descriptive charts, segments, guest behavior, cancellations, statistics, and raw records.', '🔎')
    tabs = st.tabs(['📊 Descriptive Charts', '🛏️ Room & Segment', '🧳 Guest Behavior', '⚠️ Cancellation Analysis', '📈 Summary', '🗂️ Data'])
    with tabs[0]:
        st.caption('Guests, length of stay, seasons, and average rates by market segment.')
        a, b = st.columns(2)
        with a:
            people = data[['no_of_adults', 'no_of_children']].sum()
            show(go.Figure(go.Pie(labels=['Adults', 'Children'], values=people.values, hole=0.55, sort=False, rotation=90,
                                  marker=dict(colors=[C_GRN, C_GOLD], line=dict(color='#fff', width=3)))), 'Adults vs Children', 420)
            adr = data.groupby('market_segment_type', as_index=False).avg_price_per_room.mean()
            show(go.Figure(go.Bar(x=adr.market_segment_type, y=adr.avg_price_per_room, marker_color=PALETTE[:len(adr)],
                                  text=[f'{v:.0f}' for v in adr.avg_price_per_room], textposition='outside')),
                 'Average Daily Rate by Market Segment')
        with b:
            show(px.histogram(data, x='total_nights', color_discrete_sequence=[C_GOLD]), 'Total Nights Distribution')
            season = data.arrival_month.map(lambda m: ['Winter', 'Spring', 'Summer', 'Autumn'][m % 12 // 3]).value_counts()
            show(go.Figure(go.Pie(labels=season.index, values=season.values, hole=0.55, sort=False,
                                  marker=dict(colors=PALETTE, line=dict(color='#fff', width=3)))), 'Guests by Season', 420)

    with tabs[1]:
        st.caption('How market segments and room types relate to cancellations.')
        a, b = st.columns(2)
        with a:
            seg = data.market_segment_type.value_counts()
            show(go.Figure(go.Bar(y=seg.index[::-1], x=seg.values[::-1], orientation='h', marker_color=C_GOLD,
                                  text=seg.values[::-1], textposition='outside')), 'Bookings per Market Segment', 380)
            rate_bar(data, 'market_segment_type', 'Cancellation Rate by Market Segment', 'segment')
        with b:
            adr = data.groupby('market_segment_type').avg_price_per_room.mean().sort_values(ascending=False)
            show(go.Figure(go.Bar(x=adr.index, y=adr.values, marker_color=C_BUR, text=[f'{v:.1f}' for v in adr.values],
                                  textposition='outside')), 'Average Room Price by Market Segment', 380)
            rate_bar(data, 'room_type_reserved', 'Cancellation Rate by Room Type', 'room')

    with tabs[2]:
        st.caption('Special requests, repeat guests, and cancellation history.')
        a, b = st.columns(2)
        with a:
            rate_bar(data, 'no_of_special_requests', 'Cancellation Rate by Special Requests', 'special requests', order=False)
            rate_bar(data[data.no_of_previous_cancellations.map(data.no_of_previous_cancellations.value_counts()) >= 30],
                     'no_of_previous_cancellations', 'Cancellation Rate by Previous Cancellations', 'previous cancellations', order=False)
        with b:
            rate_bar(data, 'repeated_guest', 'New vs Repeat Guests', 'guest type', order=False, rename={0: 'New guest', 1: 'Repeat guest'})
            rate_bar(data, 'type_of_meal_plan', 'Cancellation Rate by Meal Plan', 'meal plan')

    with tabs[3]:
        st.caption('Cancellation rates, room bookings, and lead-time behavior.')
        a, b = st.columns(2)
        with a:
            rate_bar(data, 'lead_time_group', 'How Far Ahead Do Guests Book? (days)', 'lead time', order=False)
            adr = data.groupby('booking_status', as_index=False).avg_price_per_room.mean()
            show(go.Figure(go.Bar(x=adr.booking_status, y=adr.avg_price_per_room,
                                  marker_color=[STATUS[v] for v in adr.booking_status],
                                  text=[f'{v:.1f}' for v in adr.avg_price_per_room], textposition='outside')),
                 'Average Daily Rate by Status')
            mr = data.groupby('arrival_month').cancel_flag.mean() * 100
            fig = go.Figure(go.Scatter(x=mr.index, y=mr.values, mode='lines+markers', line=dict(color=C_BUR)))
            fig.update_xaxes(tickmode='array', tickvals=list(range(1, 13)), ticktext=MONTHS)
            show(fig, 'Cancellation Rate per Arrival Month (%)')
        with b:
            rate_bar(data, 'no_of_special_requests', 'Number of Special Requests', 'special requests', order=False)
            show(px.scatter(data.sample(min(3000, len(data)), random_state=42), x='lead_time', y='avg_price_per_room',
                            color='booking_status', color_discrete_map=STATUS, opacity=0.55), 'Lead Time vs Daily Rate (sample)')
            show(px.box(data, x='booking_status', y='avg_price_per_room', color='booking_status', color_discrete_map=STATUS),
                 'Room Price vs Booking Status', legend=False)
        show(px.histogram(data, x='lead_time', color='booking_status', nbins=15, barnorm='percent', color_discrete_map=STATUS),
             'Booking Status by Lead Time (%)')

    with tabs[4]:
        st.caption('Summary statistics, chi-square tests, and correlations.')
        s = data.describe(include='all').T
        s['missing'] = data.isna().sum()
        st.dataframe(s.astype(str).replace('nan', ''), height=520)
        section('Chi-square Test vs Booking Status')
        rows = []
        for col in ['type_of_meal_plan', 'room_type_reserved', 'market_segment_type']:
            tab = pd.crosstab(data[col], data.booking_status)
            if tab.shape[0] > 1 and tab.shape[1] > 1:
                chi, p, _, _ = chi2_contingency(tab)
                rows.append({'Variable': col, 'Chi-square': chi, 'p-value': p,
                             "Cramér's V": np.sqrt(chi / (tab.to_numpy().sum() * (min(tab.shape) - 1)))})
        if rows:
            st.dataframe(soft_table(pd.DataFrame(rows).sort_values("Cramér's V", ascending=False),
                                    {'Chi-square': '{:,.2f}', 'p-value': '{:.2e}', "Cramér's V": '{:.3f}'}, ["Cramér's V"]),
                         width='stretch', hide_index=True)
        corr = data.select_dtypes('number').drop(columns=['cancel_flag']).assign(booking_status=data.cancel_flag).corr()
        fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, zmin=-1, zmax=1,
                                   colorscale=[[0, C_GRN], [0.5, '#FAF8F3'], [1, C_BUR]], text=np.round(corr.values, 2),
                                   texttemplate='%{text}', textfont=dict(size=9), xgap=4, ygap=4))
        fig.update_xaxes(tickangle=-40)
        fig.update_yaxes(autorange='reversed')
        show(fig, 'Correlation of Numeric Variables', 640)

    with tabs[5]:
        st.caption('Dataset preview. Follows the filters and pagination in the left panel.')
        st.dataframe(data[df.columns[:19].tolist() + ['total_nights']].iloc[(ss.page - 1) * per_page:ss.page * per_page],
                     hide_index=True, height=600)

elif page == 'Model Performance':
    hero('Model Performance', 'Naive Bayes vs Random Forest, with and without SMOTE-NC. Evaluated on the 20% test data.', '🎯')
    res = T['results']
    st.dataframe(soft_table(res, {c: '{:.3f}' for c in res.columns[1:]}, ['F1', 'AUC']), width='stretch', hide_index=True)
    show(px.bar(res.melt('Model'), x='Model', y='value', color='variable', barmode='group', color_discrete_sequence=PALETTE,
                labels={'value': 'Score', 'Model': ''}), 'Model Comparison')
    a, b = st.columns(2)
    with a:
        m = st.selectbox('Confusion matrix for', list(T['models']))
        cm = T['cm'][m]
        lab = ['Not_Canceled', 'Canceled']
        fig = go.Figure(go.Heatmap(z=cm, x=lab, y=lab, colorscale=[[0, '#FAF8F3'], [1, C_GRN]], text=cm,
                                   texttemplate='<b>%{text}</b>', textfont=dict(size=20), showscale=False, xgap=6, ygap=6))
        fig.update_xaxes(title='Predicted')
        fig.update_yaxes(title='Actual', autorange='reversed')
        show(fig, f'Confusion Matrix: {m}', 400)
    with b:
        auc = T['results'].set_index('Model').AUC
        short = {'Random Forest + SMOTE-NC': 'RF + SMOTE-NC', 'Random Forest': 'RF', 'Naive Bayes + SMOTE-NC': 'NB + SMOTE-NC', 'Naive Bayes': 'NB'}
        fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(color=C_GRY, dash='dash'), showlegend=False))
        for (n, (fpr, tpr)), col in zip(T['roc'].items(), PALETTE):
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'{short[n]} ({auc[n]:.3f})', line=dict(color=col, width=3)))
        fig.update_xaxes(title='False Positive Rate', range=[-0.02, 1.02], tickvals=[0, 0.25, 0.5, 0.75, 1])
        fig.update_yaxes(title='True Positive Rate', range=[0, 1.04], tickvals=[0, 0.25, 0.5, 0.75, 1])
        show(fig, 'ROC Curves (test data)', 480, legend=True, play=False, bottom=True)
    imp = importance(T['models'][best], T['X_test'], T['y_test'], len(df)).head(10).iloc[::-1]
    show(go.Figure(go.Bar(y=imp.Feature, x=imp.Importance.clip(lower=0), orientation='h', marker_color=C_GOLD,
                          text=[f'{v:.3f}' for v in imp.Importance], textposition='outside')),
         'Top 10 Cancellation Factors (permutation importance, F1)', 430)

elif page == 'Prediction':
    hero('Prediction', 'Predict the cancellation risk of a new booking, one at a time or from a CSV file.', '🔮')
    pick = st.multiselect('Choose prediction models', list(T['models']), default=[best])
    thr = st.slider('Probability threshold for cancellation', 0.1, 0.9, 0.5, 0.05)
    how = st.radio('Input method', ['Manual input', 'Upload CSV'], horizontal=True)
    if not pick:
        st.info('Choose at least one model.')
    elif how == 'Manual input':
        with st.form('new'):
            cols = st.columns(3)
            vals = {}
            for i, f in enumerate(FITUR):
                with cols[i % 3]:
                    if f in CAT:
                        vals[f] = st.selectbox(f, sorted(df[f].unique()))
                    elif f == 'required_car_parking_space':
                        vals[f] = st.selectbox(f, [0, 1])
                    else:
                        typ = float if f == 'avg_price_per_room' else int
                        vals[f] = st.number_input(f, min_value=typ(0 if f != 'arrival_year' else 2017), value=typ(df[f].median()))
            go_btn = st.form_submit_button('Predict Cancellation', type='primary')
        if go_btn:
            x = pd.DataFrame([vals])
            out = []
            for n in pick:
                p = float(T['models'][n].predict_proba(x)[0, 1])
                out.append({'Model': n, 'Cancel Probability': p, 'Prediction': 'Canceled' if p >= thr else 'Not_Canceled', 'Risk': level(p)})
            value = vals['avg_price_per_room'] * (vals['no_of_week_nights'] + vals['no_of_weekend_nights'])
            for col, r in zip(st.columns(len(out)), out):
                with col:
                    gauge_html(r['Cancel Probability'], r['Risk'], RISK_COLOR[r['Risk']])
                    st.metric(r['Model'], f"{r['Cancel Probability']:.1%}")
                    st.caption(f"Expected value at risk: {r['Cancel Probability'] * value:,.1f}")
                    (st.error if r['Prediction'] == 'Canceled' else st.success)(f"{r['Prediction']} ({r['Risk']} risk)")
            ss.history = ss.get('history', []) + [{**vals, **r} for r in out]
        if ss.get('history'):
            section('Prediction History')
            h = pd.DataFrame(ss.history)
            st.dataframe(h, hide_index=True)
            st.download_button('Download history', h.to_csv(index=False), 'prediction_history.csv')
    else:
        st.download_button('Download template CSV', df[FITUR].head(3).to_csv(index=False), 'template.csv')
        up = st.file_uploader('Upload new data', type='csv')
        if up:
            new = pd.read_csv(up)
            missing = [f for f in FITUR if f not in new.columns]
            if missing:
                st.error(f'Missing columns: {", ".join(missing)}')
            elif new[FITUR].isna().any().any():
                st.error('Some cells are empty. Fill them in and upload again.')
            else:
                for n in pick:
                    p = T['models'][n].predict_proba(new[FITUR])[:, 1]
                    new[f'Prob {n}'] = p.round(4)
                    new[f'Prediction {n}'] = np.where(p >= thr, 'Canceled', 'Not_Canceled')
                    new[f'Risk {n}'] = [level(v) for v in p]
                st.dataframe(new, hide_index=True)
                st.download_button('Download results', new.to_csv(index=False), 'prediction_results.csv')

else:
    hero('Risk & Overbooking', 'Booking risk levels, value at risk, and an overbooking simulator (test data).', '🛎️')
    thr = st.slider('Classification threshold (probability ≥ threshold → predicted Canceled)', 0.10, 0.90, 0.50, 0.05)
    pred = (rt['Cancellation Probability'] >= thr).astype(int)
    kpi_row([dict(label='High Risk', value=int((rt['Risk Level'] == 'High').sum()), color=C_BUR, icon='🚨', sub='probability > 0.70'),
             dict(label='Medium Risk', value=int((rt['Risk Level'] == 'Medium').sum()), color=C_GOLD, icon='🔔', sub='0.40 – 0.70'),
             dict(label='Low Risk', value=int((rt['Risk Level'] == 'Low').sum()), color=C_GRN, icon='✅', sub='≤ 0.40'),
             dict(label='Expected Value at Risk', value=float(rt['Expected Value at Risk'].sum()), decimals=0, color=C_ORG, icon='🧾', sub='not actual lost revenue')])
    a, b, c = st.columns(3)
    a.metric('Precision', f'{precision_score(rt.cancel_flag, pred, zero_division=0):.3f}')
    b.metric('Recall (Canceled)', f'{recall_score(rt.cancel_flag, pred, zero_division=0):.3f}')
    c.metric('F1-score', f'{f1_score(rt.cancel_flag, pred, zero_division=0):.3f}')
    a, b = st.columns(2)
    with a:
        rc = rt['Risk Level'].value_counts().reindex(['Low', 'Medium', 'High'])
        show(go.Figure(go.Bar(x=rc.index.astype(str), y=rc.values, marker_color=[RISK_COLOR[i] for i in rc.index],
                              text=rc.values, textposition='outside')), 'Bookings per Risk Level')
    with b:
        ob = rt.groupby('arrival_month_date').agg(Predicted=('Cancellation Probability', 'mean'), Actual=('cancel_flag', 'mean')) * 100
        fig = go.Figure()
        for col, colr in [('Predicted', C_GOLD), ('Actual', C_BUR)]:
            fig.add_trace(go.Scatter(x=ob.index, y=ob[col], name=col, mode='lines+markers', line=dict(color=colr)))
        show(fig, 'Cancel Rate: Predicted vs Actual (%)')
    section('Overbooking Simulator')
    months = sorted(rt.arrival_month_date.dropna().unique())
    a, b = st.columns(2)
    sel = a.selectbox('Arrival month', months, format_func=lambda m: pd.Timestamp(m).strftime('%b %Y'))
    safety = b.slider('Safety factor (% of expected cancellations)', 0, 100, 60, 5)
    sub = rt[rt.arrival_month_date == sel]
    exp = float(sub['Cancellation Probability'].sum())
    a, b, c = st.columns(3)
    a.metric('Bookings this month', len(sub))
    b.metric('Expected cancellations', f'{exp:.1f}')
    c.metric('Suggested overbooking rooms', int(np.floor(exp * safety / 100)))
    st.markdown('<div class="lumos-note">ℹ️ Uses a sample of the test data and uncalibrated model probabilities. Adjust for hotel '
                'capacity, walk-away cost, and management policy.</div>', unsafe_allow_html=True)
    section('Top 15 Bookings by Expected Value at Risk')
    top = rt.sort_values('Expected Value at Risk', ascending=False).head(15)[
        ['Booking_ID', 'avg_price_per_room', 'total_nights', 'estimated_booking_value', 'booking_status',
         'Cancellation Probability', 'Risk Level', 'Expected Value at Risk']]
    st.dataframe(soft_table(top, {'avg_price_per_room': '{:.1f}', 'estimated_booking_value': '{:,.1f}',
                                  'Cancellation Probability': '{:.1%}', 'Expected Value at Risk': '{:,.1f}'},
                            ['Cancellation Probability']), width='stretch', hide_index=True)
    st.download_button('Download risk table (CSV)', rt.drop(columns=['cancel_flag']).sort_values(
        'Expected Value at Risk', ascending=False).to_csv(index=False), 'risk_table.csv')

st.markdown(f'<div style="text-align:center; color:{C_GRY}; font-size:.8rem; margin-top:2.5rem; letter-spacing:2px;">'
            '🏨 REVENUE MANAGEMENT · HOTEL RESERVATIONS</div>', unsafe_allow_html=True)
