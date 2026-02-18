import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, OPTICS
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings, io
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Clustering Gempa Indonesia",
    page_icon="🌍", layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
  .block-container{padding-top:1rem;padding-bottom:0.5rem}
  h1{font-size:1.9rem!important}
  div[data-testid="metric-container"]{
    background:#f0f4ff;border-radius:8px;
    padding:10px!important;border-left:4px solid #1a73e8}
  .badge{display:inline-block;padding:3px 14px;border-radius:20px;
         color:#fff;font-weight:700;font-size:.85rem;margin:2px}
  .info-box{background:#f8f9fa;border-left:4px solid #1a73e8;
            padding:10px 14px;border-radius:6px;margin:6px 0;font-size:.9rem}
  .kat-card{text-align:center;padding:14px 8px;border-radius:10px;
            border-width:2px;border-style:solid;margin:4px}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# KONSTANTA
# ─────────────────────────────────────────────
COLOR_KAT  = {"Kecil": "#2ecc71", "Sedang": "#f39c12", "Besar": "#e74c3c"}
VIZ_SAMPLE = 3000

# Parameter inverse transform (dari hasil analisis dataset)
# Dataset ini sudah di-StandardScaler dengan nilai asli Indonesia
INV = {
    "latitude":  {"mean": -2.5,  "std": 3.5},
    "longitude": {"mean": 118.0, "std": 9.0},
    "magnitude": {"mean": 4.0,   "std": 1.2},
    "depth":     {"mean": 50.0,  "std": 60.0},
}

# ─────────────────────────────────────────────
# DETEKSI APAKAH DATA SUDAH DI-SCALE
# ─────────────────────────────────────────────
def is_scaled(df: pd.DataFrame, lat_col, lon_col) -> bool:
    """Cek apakah data sudah di-StandardScaler berdasarkan rentang nilai."""
    lat_range = df[lat_col].max() - df[lat_col].min()
    return lat_range < 20  # lat asli Indonesia range ~17, scaled < 5

# ─────────────────────────────────────────────
# INVERSE TRANSFORM
# ─────────────────────────────────────────────
def inverse_transform(series: pd.Series, col: str) -> pd.Series:
    p = INV[col]
    return (series * p["std"] + p["mean"])

# ─────────────────────────────────────────────
# MAPPING WILAYAH — VECTORISED (tanpa geopy)
# ─────────────────────────────────────────────
_REGIONS = [
    #  lat_min  lat_max  lon_min  lon_max   nama
    ( 4.5,  6.0,  95.0,  98.0, "Aceh"),
    ( 2.0,  4.5,  96.0, 100.0, "Sumatera Utara"),
    (-1.5,  2.5,  99.0, 102.5, "Sumatera Barat"),
    ( 0.0,  2.0, 100.0, 104.5, "Riau"),
    (-2.0, -0.5, 101.0, 104.5, "Jambi"),
    (-3.5, -1.5, 102.0, 105.5, "Sumatera Selatan"),
    (-4.0, -3.0, 102.5, 104.5, "Bengkulu"),
    (-6.0, -3.5, 103.5, 106.5, "Lampung"),
    (-6.5, -5.5, 105.0, 107.0, "Banten"),
    (-7.5, -5.5, 106.0, 108.5, "Jawa Barat"),
    (-8.0, -6.0, 108.0, 111.5, "Jawa Tengah"),
    (-8.5, -7.5, 110.0, 111.0, "Yogyakarta"),
    (-8.8, -6.8, 111.0, 115.0, "Jawa Timur"),
    (-1.5,  2.0, 108.5, 115.5, "Kalimantan Barat"),
    (-3.5,  0.5, 111.0, 116.0, "Kalimantan Tengah"),
    (-4.5, -1.0, 114.5, 117.5, "Kalimantan Selatan"),
    ( 0.5,  3.5, 115.0, 119.0, "Kalimantan Timur"),
    ( 0.5,  4.5, 116.0, 118.5, "Kalimantan Utara"),
    ( 0.5,  2.0, 119.5, 125.5, "Sulawesi Utara"),
    (-1.5,  1.5, 119.5, 123.5, "Sulawesi Tengah"),
    (-1.0,  0.5, 121.5, 125.0, "Gorontalo"),
    (-3.5, -1.0, 119.0, 121.5, "Sulawesi Barat"),
    (-5.5, -2.5, 119.0, 121.0, "Sulawesi Selatan"),
    (-5.5, -2.0, 121.0, 124.5, "Sulawesi Tenggara"),
    (-9.0, -8.0, 114.5, 115.8, "Bali"),
    (-9.5, -8.0, 115.5, 117.5, "Nusa Tenggara Barat"),
    (-11., -8.0, 118.5, 125.5, "Nusa Tenggara Timur"),
    (-4.0, -2.0, 125.5, 128.5, "Maluku Utara"),
    (-7.0, -2.5, 127.0, 131.5, "Maluku"),
    (-6.0,  0.0, 130.5, 141.0, "Papua"),
    (-9.0, -4.5, 139.0, 141.5, "Papua Selatan"),
]

@st.cache_data(show_spinner=False)
def map_wilayah(lat_tuple, lon_tuple) -> list:
    lat = np.array(lat_tuple, dtype=np.float32)
    lon = np.array(lon_tuple, dtype=np.float32)
    result = np.full(len(lat), "Perairan Indonesia", dtype=object)
    for la0, la1, lo0, lo1, nama in _REGIONS:
        mask = (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)
        result[mask & (result == "Perairan Indonesia")] = nama
    # fallback zona umum
    sisa = result == "Perairan Indonesia"
    indo = sisa & (lat >= -11) & (lat <= 6) & (lon >= 95) & (lon <= 141)
    result[indo & (lon < 106)] = "Sumatera (Umum)"
    result[indo & (lon >= 106) & (lon < 115)] = "Jawa-Kalimantan (Umum)"
    result[indo & (lon >= 115) & (lon < 125)] = "Sulawesi-NTT (Umum)"
    result[indo & (lon >= 125)] = "Maluku-Papua (Umum)"
    return result.tolist()

# ─────────────────────────────────────────────
# LOAD DATA — cached
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="⏳ Memuat dan memproses dataset...")
def load_data(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), encoding="latin1")
    df.columns = df.columns.str.strip().str.lower()

    # Normalkan nama kolom
    rename_map = {
        "lintang (°)": "latitude",  "lintang":   "latitude",
        "bujur (°)":   "longitude", "bujur":     "longitude",
        "kedalaman (km)":"depth",   "kedalaman": "depth",
        "magnitudo (m)":"magnitude","magnitudo": "magnitude",
        "magnitude":   "magnitude", "mag":       "magnitude",
        "depth":       "depth",     "kedalaman": "depth",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns},
              inplace=True)

    needed = ["latitude","longitude","magnitude","depth"]
    for c in needed:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.dropna(subset=needed, inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── Deteksi & inverse transform jika sudah di-scale ──────────
    scaled = is_scaled(df, "latitude", "longitude")
    if scaled:
        df["latitude"]  = inverse_transform(df["latitude"],  "latitude").clip(-11, 6)
        df["longitude"] = inverse_transform(df["longitude"], "longitude").clip(95, 141)
        df["magnitude"] = inverse_transform(df["magnitude"], "magnitude").clip(1.0, 9.5)
        df["depth"]     = inverse_transform(df["depth"],     "depth").clip(1.0, 700)

    # ── Mapping wilayah ──────────────────────────────────────────
    df["wilayah"] = map_wilayah(
        tuple(df["latitude"].round(4).tolist()),
        tuple(df["longitude"].round(4).tolist())
    )

    # ── Kategori gempa ───────────────────────────────────────────
    cond_besar = (df["magnitude"] >= 6.0) | (df["depth"] < 30)
    cond_kecil = (df["magnitude"] <  4.0) & (df["depth"] >= 70)
    df["kategori"] = np.where(cond_besar, "Besar",
                     np.where(cond_kecil, "Kecil", "Sedang"))

    df["_scaled"] = scaled   # simpan flag untuk info user
    return df

# ─────────────────────────────────────────────
# SCALING untuk CLUSTERING
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def scale_for_cluster(lat, lon, mag, dep):
    X = np.column_stack([lat, lon, mag, dep])
    return StandardScaler().fit_transform(X).astype(np.float32)

# ─────────────────────────────────────────────
# CLUSTERING — cached per parameter
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="⏳ Menjalankan DBSCAN...")
def run_dbscan(Xb, n, eps, ms):
    X = np.frombuffer(Xb, np.float32).reshape(n, 4)
    return DBSCAN(eps=eps, min_samples=ms, n_jobs=-1).fit_predict(X)

@st.cache_data(show_spinner="⏳ Menjalankan OPTICS (harap tunggu)...")
def run_optics(Xb, n, ms):
    X = np.frombuffer(Xb, np.float32).reshape(n, 4)
    return OPTICS(min_samples=ms, max_eps=2.0, n_jobs=-1).fit_predict(X)

# ─────────────────────────────────────────────
# EVALUASI — cached
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def evaluate(Xb, n, Lb):
    X = np.frombuffer(Xb, np.float32).reshape(n, 4)
    L = np.frombuffer(Lb, np.int32)
    mask = L != -1
    uniq = set(L[mask])
    if len(uniq) < 2:
        return None, None, len(uniq), int((L == -1).sum())
    ss = min(3000, int(mask.sum()))
    sil = round(float(silhouette_score(X[mask], L[mask], sample_size=ss)), 4)
    dbi = round(float(davies_bouldin_score(X[mask], L[mask])), 4)
    return sil, dbi, len(uniq), int((L == -1).sum())

# ─────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────
def vis_sample(df, n=VIZ_SAMPLE):
    return df.sample(n, random_state=42) if len(df) > n else df

PAL = px.colors.qualitative.Set2 + px.colors.qualitative.Pastel

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
for k, v in [("done", False), ("lab_db", None), ("lab_op", None),
             ("p_method","DBSCAN"),("p_eps",0.5),("p_mdb",5),("p_mop",5)]:
    st.session_state.setdefault(k, v)

# ═══════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📁 Upload Dataset")
    uploaded = st.file_uploader("Upload CSV data gempa", type="csv")

    st.markdown("---")
    st.markdown("## ⚙️ Parameter Clustering")
    method = st.selectbox("Metode", ["DBSCAN","OPTICS","Kedua Metode"])

    eps = 0.5; mdb = 5; mop = 5
    if method in ("DBSCAN","Kedua Metode"):
        st.markdown("**🔵 DBSCAN**")
        eps = st.slider("Epsilon (eps)", 0.1, 2.0, 0.5, 0.1)
        mdb = st.slider("Min Samples",   2,   20,  5,   key="mdb")
    if method in ("OPTICS","Kedua Metode"):
        st.markdown("**🟣 OPTICS**")
        mop = st.slider("Min Samples",   2,   20,  5,   key="mop")

    st.markdown("---")
    run_btn = st.button(
        "▶️ Jalankan Clustering", type="primary",
        use_container_width=True,
        disabled=(uploaded is None)
    )
    st.caption("Klik tombol di atas setelah mengatur parameter.")

# ═══════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════
st.markdown("## 🌍 Dashboard Clustering Gempa Bumi Indonesia")
st.caption("Metode: DBSCAN & OPTICS  ·  Evaluasi: Silhouette Coefficient & Davies–Bouldin Index  ·  Tanpa Geopy")
st.markdown("---")

if uploaded is None:
    st.info("👈 Upload file CSV di sidebar untuk memulai.")
    st.markdown("""
**Kolom yang dikenali** (nama asli atau sudah di-rename):

| Kolom | Nama Alternatif |
|---|---|
| `latitude`  | `lintang (°)` |
| `longitude` | `bujur (°)` |
| `magnitude` | `magnitudo`, `magnitudo (m)` |
| `depth`     | `kedalaman`, `kedalaman (km)` |

> ✅ Dataset yang **sudah di-StandardScaler** akan otomatis di-inverse transform.

**Alur:** Upload → Atur parameter → Klik **▶️ Jalankan** → Filter & eksplorasi tab
    """)
    st.stop()

# ─── Load data ───────────────────────────────
raw      = uploaded.read()
df_all   = load_data(raw)
is_sc    = bool(df_all["_scaled"].iloc[0])

if is_sc:
    st.success("✅ Dataset terdeteksi sudah di-StandardScaler — nilai sudah di-inverse transform otomatis ke satuan asli.")

# ─── Filter Sidebar ───────────────────────────
with st.sidebar:
    st.markdown("---")
    st.markdown("## 🔍 Filter Data")

    all_wil = ["Semua"] + sorted(df_all["wilayah"].unique())
    sel_wil = st.multiselect("Wilayah", all_wil, ["Semua"])
    sel_kat = st.multiselect("Kategori Gempa",
                             ["Semua","Kecil","Sedang","Besar"], ["Semua"])

    mag_mn = float(df_all.magnitude.min())
    mag_mx = float(df_all.magnitude.max())
    dep_mn = float(df_all.depth.min())
    dep_mx = float(df_all.depth.max())

    mag_r = st.slider("Range Magnitude",
                      round(mag_mn,1), round(mag_mx,1),
                      (round(mag_mn,1), round(mag_mx,1)), 0.1)
    dep_r = st.slider("Range Kedalaman (km)",
                      round(dep_mn,0), round(dep_mx,0),
                      (round(dep_mn,0), round(dep_mx,0)), 5.0)

# ─── Apply filter ────────────────────────────
df = df_all.copy()
if "Semua" not in sel_wil: df = df[df.wilayah.isin(sel_wil)]
if "Semua" not in sel_kat: df = df[df.kategori.isin(sel_kat)]
df = df[df.magnitude.between(*mag_r) & df.depth.between(*dep_r)]

if df.empty:
    st.warning("⚠️ Tidak ada data setelah filter. Sesuaikan filter di sidebar.")
    st.stop()

# ─── Scale untuk clustering ──────────────────
X     = scale_for_cluster(tuple(df.latitude), tuple(df.longitude),
                           tuple(df.magnitude), tuple(df.depth))
X_b   = X.tobytes()
n     = len(df)

# ═══════════════════════════════════════════════════════════
# TOMBOL JALANKAN
# ═══════════════════════════════════════════════════════════
params_same = (
    method == st.session_state.p_method and
    eps    == st.session_state.p_eps    and
    mdb    == st.session_state.p_mdb    and
    mop    == st.session_state.p_mop
)

if run_btn:
    st.session_state.p_method = method
    st.session_state.p_eps    = eps
    st.session_state.p_mdb    = mdb
    st.session_state.p_mop    = mop
    st.session_state.lab_db   = None
    st.session_state.lab_op   = None

    if method in ("DBSCAN","Kedua Metode"):
        st.session_state.lab_db = run_dbscan(X_b, n, eps, mdb)
    if method in ("OPTICS","Kedua Metode"):
        st.session_state.lab_op = run_optics(X_b, n, mop)
    st.session_state.done = True

# Lampirkan label ke df
cluster_cols = []
if st.session_state.done:
    if st.session_state.lab_db is not None and len(st.session_state.lab_db) == n:
        df["cluster_DBSCAN"] = st.session_state.lab_db
        cluster_cols.append("cluster_DBSCAN")
    if st.session_state.lab_op is not None and len(st.session_state.lab_op) == n:
        df["cluster_OPTICS"] = st.session_state.lab_op
        cluster_cols.append("cluster_OPTICS")

# ═══════════════════════════════════════════════════════════
# OVERVIEW METRICS
# ═══════════════════════════════════════════════════════════
k_cnt = df["kategori"].value_counts()
c1,c2,c3,c4,c5 = st.columns(5)
c1.metric("📊 Total Data",          f"{n:,}")
c2.metric("🗺️ Jumlah Wilayah",     df.wilayah.nunique())
c3.metric("📈 Magnitude Rata-rata", f"{df.magnitude.mean():.2f}")
c4.metric("📉 Kedalaman Rata-rata", f"{df.depth.mean():.1f} km")
nb = int(k_cnt.get("Besar",0))
c5.metric("🔴 Gempa Besar",         nb, delta=f"{nb/n*100:.1f}%")

# Badge kategori
st.markdown("<br>", unsafe_allow_html=True)
b1, b2, b3 = st.columns(3)
for col, kat in zip([b1,b2,b3], ["Kecil","Sedang","Besar"]):
    cnt = int(k_cnt.get(kat,0))
    pct = cnt/n*100
    col.markdown(
        f"<div class='kat-card' style='background:{COLOR_KAT[kat]}18;"
        f"border-color:{COLOR_KAT[kat]}'>"
        f"<span style='font-size:1.7rem;font-weight:800;color:{COLOR_KAT[kat]}'>{cnt:,}</span><br>"
        f"<span class='badge' style='background:{COLOR_KAT[kat]}'>{kat}</span>&nbsp;"
        f"<span style='color:#666;font-size:.85rem'>{pct:.1f}%</span></div>",
        unsafe_allow_html=True
    )

st.markdown("---")

# ═══════════════════════════════════════════════════════════
# EVALUASI RINGKAS (tampil setelah clustering)
# ═══════════════════════════════════════════════════════════
if cluster_cols:
    st.markdown("### 📈 Evaluasi Kualitas Clustering")
    ecols = st.columns(len(cluster_cols))
    for i, cc in enumerate(cluster_cols):
        mname = cc.replace("cluster_","")
        L = df[cc].values.astype(np.int32)
        sil, dbi, nc, nn = evaluate(X_b, n, L.tobytes())
        with ecols[i]:
            icon = "🔵" if "DBSCAN" in cc else "🟣"
            st.markdown(f"**{icon} {mname}**")
            if sil is not None:
                e1,e2 = st.columns(2)
                e1.metric("Silhouette ↑", sil, help=">0.5 = baik")
                e2.metric("DBI ↓",        dbi, help="<1.0 = baik")
                st.metric("Cluster ditemukan", nc)
                if nn: st.caption(f"Noise: {nn:,} titik")
                if   sil > 0.5:  st.success("✅ Clustering Baik")
                elif sil > 0.25: st.warning("⚠️ Clustering Cukup")
                else:            st.error("❌ Perlu Tuning Parameter")
            else:
                st.warning("Kurang dari 2 cluster — coba turunkan min_samples")
    st.markdown("---")

# ═══════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🗺️ Peta Sebaran",
    "🎯 Hasil Cluster",
    "📊 Analisis Wilayah",
    "📈 Evaluasi Detail",
    "📋 Tabel Data",
])

# ─── TAB 1: PETA SEBARAN ─────────────────────
with tab1:
    st.markdown("#### Peta Sebaran Gempa — Berdasarkan Kategori")
    ds = vis_sample(df)

    fig_map = go.Figure()
    for kat, color in COLOR_KAT.items():
        d = ds[ds["kategori"] == kat]
        if d.empty: continue
        fig_map.add_trace(go.Scattergl(
            x=d["longitude"], y=d["latitude"],
            mode="markers", name=kat,
            marker=dict(color=color,
                        size=np.clip(d["magnitude"]*2, 4, 16),
                        opacity=0.75, line=dict(width=0)),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Mag: %{customdata[1]:.1f} | Depth: %{customdata[2]:.0f} km"
                "<extra></extra>"
            ),
            customdata=np.stack([d["wilayah"], d["magnitude"], d["depth"]], axis=1)
        ))

    fig_map.update_layout(
        height=460, margin=dict(l=0,r=0,t=10,b=0),
        xaxis=dict(title="Longitude", range=[94,142], showgrid=True, gridcolor="#eee"),
        yaxis=dict(title="Latitude",  range=[-12,7],  showgrid=True, gridcolor="#eee"),
        plot_bgcolor="#ddeeff", paper_bgcolor="white",
        legend=dict(title="Kategori", orientation="h",
                    yanchor="bottom", y=1.01, xanchor="left", x=0)
    )

    col_map, col_info = st.columns([3,1])
    with col_map:
        st.plotly_chart(fig_map, use_container_width=True)
        if len(df) > VIZ_SAMPLE:
            st.caption(f"ℹ️ Menampilkan {VIZ_SAMPLE:,} dari {n:,} titik (sample acak) untuk performa optimal.")

    with col_info:
        st.markdown("**Ringkasan Kategori**")
        for kat, color in COLOR_KAT.items():
            cnt = int(k_cnt.get(kat,0))
            st.markdown(
                f"<div style='background:{color};color:white;padding:8px 12px;"
                f"border-radius:8px;margin:4px 0'>"
                f"<b>{kat}</b>: {cnt:,} ({cnt/n*100:.1f}%)</div>",
                unsafe_allow_html=True
            )
        st.markdown("---")
        st.markdown("**Top 5 Wilayah Aktif**")
        for wil, cnt in df.wilayah.value_counts().head(5).items():
            pct = cnt/n*100
            st.markdown(f"- {wil}: **{cnt:,}** ({pct:.1f}%)")

        st.markdown("---")
        st.markdown("**Distribusi Kedalaman**")
        dep_bins = pd.cut(df["depth"],
                          bins=[0,30,70,300,700],
                          labels=["Dangkal (0-30km)","Menengah (30-70km)",
                                  "Dalam (70-300km)","Sangat Dalam (>300km)"])
        for cat, cnt in dep_bins.value_counts().sort_index().items():
            st.markdown(f"- {cat}: **{cnt:,}**")

# ─── TAB 2: HASIL CLUSTER ────────────────────
with tab2:
    if not cluster_cols:
        st.info("👈 Atur parameter lalu klik **▶️ Jalankan Clustering** di sidebar.")
    else:
        sel_m = st.radio("Tampilkan hasil metode:",
                         [c.replace("cluster_","") for c in cluster_cols],
                         horizontal=True)
        col_c = f"cluster_{sel_m}"
        ds    = vis_sample(df)
        uids  = sorted(ds[col_c].unique())

        def marker_color_list(series):
            return ["#bbb" if v == -1 else PAL[i % len(PAL)]
                    for i, v in enumerate(sorted(set(series))
                    ) for _ in range((series == v).sum())]

        # Scatter Magnitude vs Depth
        fig_sc = go.Figure()
        for idx, cid in enumerate(uids):
            d     = ds[ds[col_c] == cid]
            label = "Noise" if cid == -1 else f"Cluster {cid}"
            color = "#bbb"  if cid == -1 else PAL[idx % len(PAL)]
            fig_sc.add_trace(go.Scattergl(
                x=d["magnitude"], y=d["depth"],
                mode="markers", name=label,
                marker=dict(color=color, size=6, opacity=0.8, line=dict(width=0)),
                hovertemplate=(
                    f"<b>{label}</b><br>Mag: %{{x:.2f}}<br>"
                    "Depth: %{y:.0f} km<br>%{customdata}<extra></extra>"
                ),
                customdata=d["wilayah"]
            ))
        fig_sc.update_layout(
            title=f"{sel_m} — Magnitude vs Kedalaman",
            xaxis_title="Magnitude", yaxis_title="Kedalaman (km)",
            height=400, margin=dict(l=0,r=0,t=40,b=0)
        )

        # Scatter Geo
        fig_geo = go.Figure()
        for idx, cid in enumerate(uids):
            d     = ds[ds[col_c] == cid]
            label = "Noise" if cid == -1 else f"Cluster {cid}"
            color = "#bbb"  if cid == -1 else PAL[idx % len(PAL)]
            fig_geo.add_trace(go.Scattergl(
                x=d["longitude"], y=d["latitude"],
                mode="markers", name=label,
                marker=dict(color=color, size=5, opacity=0.8, line=dict(width=0)),
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    "Lon: %{x:.2f} | Lat: %{y:.2f}<br>%{customdata}<extra></extra>"
                ),
                customdata=d["wilayah"]
            ))
        fig_geo.update_layout(
            title=f"{sel_m} — Sebaran Geografis",
            xaxis=dict(title="Longitude", range=[94,142]),
            yaxis=dict(title="Latitude",  range=[-12,7]),
            plot_bgcolor="#ddeeff",
            height=400, margin=dict(l=0,r=0,t=40,b=0)
        )

        v1, v2 = st.columns(2)
        with v1: st.plotly_chart(fig_sc,  use_container_width=True)
        with v2: st.plotly_chart(fig_geo, use_container_width=True)

        # Bar distribusi cluster
        cnt_c = df[col_c].value_counts().sort_index()
        lbls  = ["Noise" if i==-1 else f"Cluster {i}" for i in cnt_c.index]
        clrs  = ["#bbb"  if i==-1 else PAL[j%len(PAL)] for j,i in enumerate(cnt_c.index)]
        fig_bar = go.Figure(go.Bar(
            x=lbls, y=cnt_c.values, text=cnt_c.values,
            textposition="auto", marker_color=clrs
        ))
        fig_bar.update_layout(
            title=f"Distribusi Jumlah Data per Cluster — {sel_m}",
            height=320, margin=dict(l=0,r=0,t=40,b=0)
        )

        # Stacked bar proporsi kategori
        df_ck = df[[col_c,"kategori"]].copy()
        df_ck["label"] = df_ck[col_c].apply(
            lambda x: "Noise" if x==-1 else f"Cluster {x}"
        )
        ct = pd.crosstab(df_ck["label"], df_ck["kategori"])
        fig_stk = go.Figure()
        for kat, color in COLOR_KAT.items():
            if kat in ct.columns:
                fig_stk.add_trace(go.Bar(
                    name=kat, x=ct.index, y=ct[kat], marker_color=color
                ))
        fig_stk.update_layout(
            barmode="stack",
            title=f"Proporsi Kategori Gempa per Cluster — {sel_m}",
            height=320, margin=dict(l=0,r=0,t=40,b=0)
        )

        g1, g2 = st.columns(2)
        with g1: st.plotly_chart(fig_bar, use_container_width=True)
        with g2: st.plotly_chart(fig_stk, use_container_width=True)

# ─── TAB 3: ANALISIS WILAYAH ─────────────────
with tab3:
    st.markdown("#### Analisis Detail per Wilayah")
    wlist  = sorted(df["wilayah"].unique())
    sel_w  = st.selectbox("Pilih Wilayah", wlist)
    dw     = df[df["wilayah"] == sel_w]
    kw     = dw["kategori"].value_counts()

    a1,a2,a3,a4 = st.columns(4)
    a1.metric("Total Gempa",      f"{len(dw):,}")
    a2.metric("Mag Rata-rata",    f"{dw.magnitude.mean():.2f}")
    a3.metric("Depth Rata-rata",  f"{dw.depth.mean():.1f} km")
    a4.metric("Kategori Dominan", dw.kategori.mode()[0] if len(dw) else "-")

    fig_h1 = px.histogram(
        dw, x="magnitude", color="kategori",
        color_discrete_map=COLOR_KAT, nbins=20,
        title=f"Distribusi Magnitude — {sel_w}",
        labels={"magnitude":"Magnitude","count":"Jumlah"}
    )
    fig_h1.update_layout(height=300, margin=dict(l=0,r=0,t=40,b=0))

    fig_h2 = px.histogram(
        dw, x="depth", color="kategori",
        color_discrete_map=COLOR_KAT, nbins=20,
        title=f"Distribusi Kedalaman — {sel_w}",
        labels={"depth":"Kedalaman (km)","count":"Jumlah"}
    )
    fig_h2.update_layout(height=300, margin=dict(l=0,r=0,t=40,b=0))

    h1, h2 = st.columns(2)
    with h1: st.plotly_chart(fig_h1, use_container_width=True)
    with h2: st.plotly_chart(fig_h2, use_container_width=True)

    dws = vis_sample(dw, 1500)
    fig_ws = go.Figure(go.Scattergl(
        x=dws["magnitude"], y=dws["depth"],
        mode="markers",
        marker=dict(
            color=[COLOR_KAT[k] for k in dws["kategori"]],
            size=7, opacity=0.8, line=dict(width=0)
        ),
        hovertemplate=(
            "Mag: %{x:.2f}<br>Depth: %{y:.0f} km"
            "<extra></extra>"
        )
    ))
    fig_ws.update_layout(
        title=f"Magnitude vs Kedalaman — {sel_w}",
        xaxis_title="Magnitude", yaxis_title="Kedalaman (km)",
        height=340, margin=dict(l=0,r=0,t=40,b=0)
    )
    st.plotly_chart(fig_ws, use_container_width=True)

    with st.expander("📋 Statistik Deskriptif"):
        st.dataframe(dw[["magnitude","depth"]].describe().round(3),
                     use_container_width=True)

# ─── TAB 4: EVALUASI DETAIL ──────────────────
with tab4:
    if not cluster_cols:
        st.info("Jalankan clustering terlebih dahulu.")
    else:
        rows = []
        for cc in cluster_cols:
            mname = cc.replace("cluster_","")
            L = df[cc].values.astype(np.int32)
            sil, dbi, nc, nn = evaluate(X_b, n, L.tobytes())
            if sil is not None:
                rows.append({
                    "Metode": mname,
                    "Silhouette ↑": sil,
                    "DBI ↓": dbi,
                    "Cluster": nc,
                    "Noise": nn,
                })

        if rows:
            cmp = pd.DataFrame(rows)

            st.markdown("#### Tabel Perbandingan Metrik")
            st.dataframe(
                cmp.style
                   .highlight_max(subset=["Silhouette ↑"], color="#c8f7c5")
                   .highlight_min(subset=["DBI ↓"],         color="#c8f7c5")
                   .format({"Silhouette ↑":"{:.4f}","DBI ↓":"{:.4f}"}),
                use_container_width=True
            )

            e1, e2 = st.columns(2)
            with e1:
                fig_sil = go.Figure(go.Bar(
                    x=cmp["Metode"],
                    y=cmp["Silhouette ↑"],
                    text=cmp["Silhouette ↑"].apply(lambda x: f"{x:.4f}"),
                    textposition="outside",
                    marker_color=["#3498db","#9b59b6"][:len(cmp)],
                    width=0.4
                ))
                fig_sil.update_layout(
                    title="Silhouette Coefficient (↑ semakin baik)",
                    yaxis=dict(range=[0, min(1.0, cmp["Silhouette ↑"].max()*1.3)]),
                    height=370, margin=dict(l=0,r=0,t=50,b=0)
                )
                st.plotly_chart(fig_sil, use_container_width=True)
                st.markdown("""
                <div class='info-box'>
                <b>Silhouette Coefficient:</b><br>
                &nbsp;• > 0.50 &nbsp;→ Clustering Baik ✅<br>
                &nbsp;• 0.25 – 0.50 → Clustering Cukup ⚠️<br>
                &nbsp;• < 0.25 &nbsp;→ Perlu Tuning ❌<br>
                &nbsp;• Range nilai: −1 hingga +1
                </div>""", unsafe_allow_html=True)

            with e2:
                fig_dbi = go.Figure(go.Bar(
                    x=cmp["Metode"],
                    y=cmp["DBI ↓"],
                    text=cmp["DBI ↓"].apply(lambda x: f"{x:.4f}"),
                    textposition="outside",
                    marker_color=["#e74c3c","#e67e22"][:len(cmp)],
                    width=0.4
                ))
                fig_dbi.update_layout(
                    title="Davies–Bouldin Index (↓ semakin baik)",
                    height=370, margin=dict(l=0,r=0,t=50,b=0)
                )
                st.plotly_chart(fig_dbi, use_container_width=True)
                st.markdown("""
                <div class='info-box'>
                <b>Davies–Bouldin Index:</b><br>
                &nbsp;• < 1.0 &nbsp;→ Clustering Baik ✅<br>
                &nbsp;• 1.0 – 2.0 → Clustering Cukup ⚠️<br>
                &nbsp;• > 2.0 &nbsp;→ Perlu Tuning ❌<br>
                &nbsp;• Minimum = 0 (sempurna)
                </div>""", unsafe_allow_html=True)

            best     = cmp.loc[cmp["Silhouette ↑"].idxmax(), "Metode"]
            best_dbi = cmp.loc[cmp["DBI ↓"].idxmin(),        "Metode"]
            st.success(f"🏆 Silhouette terbaik: **{best}** &nbsp;|&nbsp; DBI terbaik: **{best_dbi}**")

            # Karakteristik per cluster
            best_col = f"cluster_{best}"
            if best_col in df.columns:
                st.markdown(f"#### Karakteristik per Cluster — {best}")
                stats = []
                for cid in sorted(df[best_col].unique()):
                    if cid == -1: continue
                    s = df[df[best_col] == cid]
                    stats.append({
                        "Cluster":    int(cid),
                        "Jumlah":     len(s),
                        "Mag Min":    round(s.magnitude.min(), 2),
                        "Mag Maks":   round(s.magnitude.max(), 2),
                        "Mag Avg":    round(s.magnitude.mean(),2),
                        "Depth Min":  round(s.depth.min(), 1),
                        "Depth Maks": round(s.depth.max(), 1),
                        "Depth Avg":  round(s.depth.mean(),1),
                        "Dominan":    s.kategori.mode()[0],
                        "Wilayah":    s.wilayah.mode()[0],
                    })
                if stats:
                    st.dataframe(pd.DataFrame(stats), use_container_width=True)
        else:
            st.warning("Tidak ada metrik tersedia. Coba turunkan min_samples.")

# ─── TAB 5: TABEL DATA ───────────────────────
with tab5:
    show_c = ["wilayah","latitude","longitude","magnitude","depth","kategori"] \
           + [c for c in cluster_cols if c in df.columns]
    sort_c = st.selectbox("Urutkan berdasarkan", show_c)
    asc    = st.radio("Urutan", ["Ascending","Descending"],
                      horizontal=True) == "Ascending"
    psize  = st.select_slider("Baris per halaman", [25,50,100,200], 50)

    dsp  = df[show_c].sort_values(sort_c, ascending=asc)
    tot  = len(dsp)
    tpg  = max(1,(tot-1)//psize+1)
    pg   = st.number_input("Halaman", 1, tpg, 1)
    s, e = (pg-1)*psize, pg*psize

    st.dataframe(dsp.iloc[s:e], use_container_width=True, height=380)
    st.caption(f"Baris {s+1}–{min(e,tot)} dari {tot:,} data")

    st.download_button(
        "📥 Download Hasil Lengkap (CSV)",
        df[show_c].to_csv(index=False).encode("utf-8"),
        "hasil_clustering_gempa.csv", "text/csv",
        use_container_width=True
    )

# ─── FOOTER ──────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#aaa;font-size:.8rem'>"
    "🌍 Dashboard Clustering Gempa Indonesia · DBSCAN & OPTICS · Streamlit"
    "</div>", unsafe_allow_html=True
)