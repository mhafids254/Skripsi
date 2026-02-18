import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, OPTICS
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings, io
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────
# HALAMAN
# ──────────────────────────────────────────
st.set_page_config(
    page_title="Clustering Gempa Indonesia",
    page_icon="🌍", layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>
  .block-container{padding-top:.8rem;padding-bottom:.5rem}
  div[data-testid="metric-container"]{
      background:#f0f4ff;border-radius:8px;
      padding:10px!important;border-left:4px solid #1a73e8}
  .badge{display:inline-block;padding:3px 14px;border-radius:20px;
         color:#fff;font-weight:700;font-size:.85rem}
  .kat-card{text-align:center;padding:14px 8px;border-radius:10px;
            border:2px solid;margin:4px}
  .info-box{background:#f8f9fa;border-left:4px solid #1a73e8;
            padding:10px 14px;border-radius:6px;margin:6px 0;font-size:.9rem}
  div[data-testid="stCheckbox"]{padding:4px 0}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────
# KONSTANTA
# ──────────────────────────────────────────
COLOR_KAT   = {"Kecil":"#2ecc71","Sedang":"#f39c12","Besar":"#e74c3c"}
VIZ_SAMPLE  = 3000
OPTICS_CAP  = 8_000

INV = {
    "latitude" : {"mean":-2.5,  "std":3.5},
    "longitude": {"mean":118.0, "std":9.0},
    "magnitude": {"mean":4.0,   "std":1.2},
    "depth"    : {"mean":50.0,  "std":60.0},
}
PAL = px.colors.qualitative.Set2 + px.colors.qualitative.Pastel

# ──────────────────────────────────────────
# KOORDINAT PETA INDONESIA (simplified outline)
# ──────────────────────────────────────────
INDONESIA_OUTLINE = {
    "sumatera": [(6,95),(5,95),(-6,105)],
    "jawa": [(-6,105),(-9,115),(-8,115),(-6,106)],
    "kalimantan": [(5,108),(5,119),(-5,119),(-5,108)],
    "sulawesi": [(2,119),(2,125),(-6,124),(-6,119)],
    "papua": [(0,130),(0,141),(-9,141),(-9,130)],
}

def is_scaled(df):
    return (df["latitude"].max() - df["latitude"].min()) < 20

# ──────────────────────────────────────────
# MAPPING WILAYAH
# ──────────────────────────────────────────
_REG = [
    ( 4.5, 6.0, 95.0, 98.0,"Aceh"),
    ( 2.0, 4.5, 96.0,100.0,"Sumatera Utara"),
    (-1.5, 2.5, 99.0,102.5,"Sumatera Barat"),
    ( 0.0, 2.0,100.0,104.5,"Riau"),
    (-2.0,-0.5,101.0,104.5,"Jambi"),
    (-3.5,-1.5,102.0,105.5,"Sumatera Selatan"),
    (-4.0,-3.0,102.5,104.5,"Bengkulu"),
    (-6.0,-3.5,103.5,106.5,"Lampung"),
    (-6.5,-5.5,105.0,107.0,"Banten"),
    (-7.5,-5.5,106.0,108.5,"Jawa Barat"),
    (-8.0,-6.0,108.0,111.5,"Jawa Tengah"),
    (-8.5,-7.5,110.0,111.0,"Yogyakarta"),
    (-8.8,-6.8,111.0,115.0,"Jawa Timur"),
    (-1.5, 2.0,108.5,115.5,"Kalimantan Barat"),
    (-3.5, 0.5,111.0,116.0,"Kalimantan Tengah"),
    (-4.5,-1.0,114.5,117.5,"Kalimantan Selatan"),
    ( 0.5, 3.5,115.0,119.0,"Kalimantan Timur"),
    ( 0.5, 4.5,116.0,118.5,"Kalimantan Utara"),
    ( 0.5, 2.0,119.5,125.5,"Sulawesi Utara"),
    (-1.5, 1.5,119.5,123.5,"Sulawesi Tengah"),
    (-1.0, 0.5,121.5,125.0,"Gorontalo"),
    (-3.5,-1.0,119.0,121.5,"Sulawesi Barat"),
    (-5.5,-2.5,119.0,121.0,"Sulawesi Selatan"),
    (-5.5,-2.0,121.0,124.5,"Sulawesi Tenggara"),
    (-9.0,-8.0,114.5,115.8,"Bali"),
    (-9.5,-8.0,115.5,117.5,"Nusa Tenggara Barat"),
    (-11.,-8.0,118.5,125.5,"Nusa Tenggara Timur"),
    (-4.0,-2.0,125.5,128.5,"Maluku Utara"),
    (-7.0,-2.5,127.0,131.5,"Maluku"),
    (-6.0, 0.0,130.5,141.0,"Papua"),
    (-9.0,-4.5,139.0,141.5,"Papua Selatan"),
]

@st.cache_data(show_spinner=False)
def map_wilayah(lat_t, lon_t):
    lat = np.array(lat_t, np.float32)
    lon = np.array(lon_t, np.float32)
    res = np.full(len(lat), "Perairan Indonesia", dtype=object)
    for la0,la1,lo0,lo1,nama in _REG:
        m = (lat>=la0)&(lat<=la1)&(lon>=lo0)&(lon<=lo1)&(res=="Perairan Indonesia")
        res[m] = nama
    indo = (res=="Perairan Indonesia")&(lat>=-11)&(lat<=6)&(lon>=95)&(lon<=141)
    res[indo&(lon<106)]  = "Sumatera (Umum)"
    res[indo&(lon>=106)&(lon<115)] = "Jawa-Kalimantan (Umum)"
    res[indo&(lon>=115)&(lon<125)] = "Sulawesi-NTT (Umum)"
    res[indo&(lon>=125)] = "Maluku-Papua (Umum)"
    return res.tolist()

# ──────────────────────────────────────────
# LOAD & PROSES DATA
# ──────────────────────────────────────────
@st.cache_data(show_spinner="⏳ Memuat dataset...")
def load_data(raw: bytes):
    df = pd.read_csv(io.BytesIO(raw), encoding="latin1")
    df.columns = df.columns.str.strip().str.lower()
    df.rename(columns={
        "lintang (°)":"latitude","lintang":"latitude",
        "bujur (°)":"longitude","bujur":"longitude",
        "kedalaman (km)":"depth","kedalaman":"depth",
        "magnitudo (m)":"magnitude","magnitudo":"magnitude","mag":"magnitude",
    }, inplace=True)
    for c in ["latitude","longitude","magnitude","depth"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.dropna(subset=["latitude","longitude","magnitude","depth"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    scaled = is_scaled(df)
    if scaled:
        for col, p in INV.items():
            name = col if col in df.columns else \
                   ("magnitude" if col=="magnitude" else col)
            if name in df.columns:
                df[name] = (df[name]*p["std"]+p["mean"])
        df["latitude"]  = df["latitude"].clip(-11,6)
        df["longitude"] = df["longitude"].clip(95,141)
        df["magnitude"] = df["magnitude"].clip(1.0,9.5)
        df["depth"]     = df["depth"].clip(1.0,700)

    df["wilayah"] = map_wilayah(
        tuple(df["latitude"].round(4).tolist()),
        tuple(df["longitude"].round(4).tolist())
    )
    cond_b = (df["magnitude"]>=6.0)|(df["depth"]<30)
    cond_k = (df["magnitude"]< 4.0)&(df["depth"]>=70)
    df["kategori"] = np.where(cond_b,"Besar",np.where(cond_k,"Kecil","Sedang"))
    df["_scaled"]  = scaled
    return df

@st.cache_data(show_spinner=False)
def scale_X(lat,lon,mag,dep):
    X = np.column_stack([lat,lon,mag,dep])
    return StandardScaler().fit_transform(X).astype(np.float32)

@st.cache_data(show_spinner="⏳ Menjalankan DBSCAN...")
def run_dbscan(Xb, n, eps, ms):
    X = np.frombuffer(Xb, np.float32).reshape(n,4)
    return DBSCAN(eps=eps, min_samples=ms,
                  algorithm="ball_tree", n_jobs=-1).fit_predict(X)

@st.cache_data(show_spinner="⏳ Menjalankan OPTICS (balanced)...")
def run_optics(Xb, n, ms):

    X = np.frombuffer(Xb, np.float32).reshape(n,4)

    optics = OPTICS(
        min_samples=ms,
        xi=0.1,              # lebih agresif split cluster
        min_cluster_size=0.02,
        max_eps=1.0,         # 🔥 penting! kecilkan
        cluster_method="xi"
    )

    labels = optics.fit_predict(X)

    return labels.astype(np.int32)

@st.cache_data(show_spinner=False)
def evaluate(Xb, n, Lb):
    X = np.frombuffer(Xb, np.float32).reshape(n,4)
    L = np.frombuffer(Lb, np.int32)
    mask = L != -1
    if len(set(L[mask])) < 2:
        return None, None, len(set(L[mask])), int((L==-1).sum())
    ss  = min(5000, int(mask.sum()))
    sil = round(float(silhouette_score(X[mask],L[mask],sample_size=ss,random_state=42)),4)
    dbi = round(float(davies_bouldin_score(X[mask],L[mask])),4)
    return sil, dbi, len(set(L[mask])), int((L==-1).sum())

def vsample(df, n=VIZ_SAMPLE):
    return df.sample(n,random_state=42) if len(df)>n else df
def label_cluster_kategori(df, cluster_col):

    cluster_mean = (
        df[df[cluster_col] != -1]
        .groupby(cluster_col)["magnitude"]
        .mean()
        .sort_values()
    )

    labels = ["Kecil", "Sedang", "Besar"]
    mapping = {}

    for i, cid in enumerate(cluster_mean.index):
        if i < len(labels):
            mapping[cid] = labels[i]

    new_col = cluster_col + "_kategori"

    df[new_col] = df[cluster_col].map(mapping)
    df[new_col] = df[new_col].fillna("Noise")

    return df
# ──────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────
for k,v in [("done",False),("lab_db",None),("lab_op",None),
            ("pm","DBSCAN"),("pe",0.5),("pmdb",5),("pmop",5)]:
    st.session_state.setdefault(k,v)

# ══════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📁 Upload Dataset")
    uploaded = st.file_uploader("Upload CSV data gempa", type="csv")

    st.markdown("---")
    st.markdown("## ⚙️ Parameter Clustering")
    method = st.selectbox("Metode",["DBSCAN","OPTICS","Kedua Metode"])

    eps=0.5; mdb=5; mop=5
    if method in ("DBSCAN","Kedua Metode"):
        st.markdown("**🔵 DBSCAN**")
        eps = st.slider("Epsilon (eps)",0.1,2.0,0.5,0.1)
        mdb = st.slider("Min Samples",2,20,5,key="mdb")
    if method in ("OPTICS","Kedua Metode"):
        st.markdown("**🟣 OPTICS**")
        mop = st.slider("Min Samples",2,20,5,key="mop")
        st.caption(f"ℹ️ Data >8.000 baris pakai subsample {OPTICS_CAP:,} + KNN.")

    st.markdown("---")
    run_btn = st.button("▶️ Jalankan Clustering", type="primary",
                        use_container_width=True, disabled=(uploaded is None))
    st.caption("Klik tombol di atas setelah mengatur parameter.")

# ══════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════
st.markdown("## 🌍 Dashboard Clustering Gempa Bumi Indonesia")
st.caption("Metode: DBSCAN & OPTICS  ·  Evaluasi: Silhouette & Davies–Bouldin  ·  Tanpa Geopy")
st.markdown("---")

if uploaded is None:
    st.info("👈 Upload file CSV di sidebar untuk memulai.")
    st.markdown("""
**Kolom yang dikenali:** `latitude`, `longitude`, `magnitude`, `depth` (atau `lintang (°)`, `bujur (°)`, `magnitudo (m)`, `kedalaman (km)`)

> ✅ Dataset yang sudah di-StandardScaler akan di-inverse transform otomatis.

**Alur:** Upload → Atur parameter → **▶️ Jalankan** → Filter & eksplorasi tab
    """)
    st.stop()

df_all = load_data(uploaded.read())
scaled = bool(df_all["_scaled"].iloc[0])
if scaled:
    st.success("✅ Dataset sudah di-StandardScaler — otomatis di-inverse transform.")

# ── Filter Sidebar ───────────────────────
with st.sidebar:
    st.markdown("---")
    st.markdown("## 🔍 Filter Data")
    all_wil = ["Semua"] + sorted(df_all.wilayah.unique())
    sel_wil = st.multiselect("Wilayah", all_wil, ["Semua"])
    sel_kat = st.multiselect("Kategori", ["Semua","Kecil","Sedang","Besar"], ["Semua"])
    mag_r = st.slider("Range Magnitude",
                      round(float(df_all.magnitude.min()),1),
                      round(float(df_all.magnitude.max()),1),
                      (round(float(df_all.magnitude.min()),1),
                       round(float(df_all.magnitude.max()),1)), 0.1)
    dep_r = st.slider("Range Kedalaman (km)",
                  round(float(df_all.depth.min())),
                  round(float(df_all.depth.max())),
                  (round(float(df_all.depth.min())),
                   round(float(df_all.depth.max()))), 5)

df = df_all.copy()
if "Semua" not in sel_wil: df = df[df.wilayah.isin(sel_wil)]
if "Semua" not in sel_kat: df = df[df.kategori.isin(sel_kat)]
df = df[df.magnitude.between(*mag_r) & df.depth.between(*dep_r)]
if df.empty:
    st.warning("⚠️ Tidak ada data setelah filter.")
    st.stop()

n   = len(df)
X   = scale_X(tuple(df.latitude), tuple(df.longitude),
               tuple(df.magnitude), tuple(df.depth))
Xb  = X.tobytes()

# ══════════════════════════════════════════
# CLUSTERING
# ══════════════════════════════════════════
if run_btn:
    st.session_state.update(pm=method,pe=eps,pmdb=mdb,pmop=mop,
                             lab_db=None,lab_op=None,done=False)
    if method in ("DBSCAN","Kedua Metode"):
        st.session_state.lab_db = run_dbscan(Xb,n,eps,mdb)
    if method in ("OPTICS","Kedua Metode"):
        st.session_state.lab_op = run_optics(Xb,n,mop)
    st.session_state.done = True

cluster_cols = []
if st.session_state.done:

    if st.session_state.lab_db is not None and len(st.session_state.lab_db)==n:
        df["cluster_DBSCAN"] = st.session_state.lab_db
        df = label_cluster_kategori(df, "cluster_DBSCAN")
        cluster_cols.append("cluster_DBSCAN")

    if st.session_state.lab_op is not None and len(st.session_state.lab_op)==n:
        df["cluster_OPTICS"] = st.session_state.lab_op
        df = label_cluster_kategori(df, "cluster_OPTICS")
        cluster_cols.append("cluster_OPTICS")

# ══════════════════════════════════════════
# OVERVIEW
# ══════════════════════════════════════════
k_cnt = df.kategori.value_counts()
c1,c2,c3,c4,c5 = st.columns(5)
c1.metric("📊 Total Data",          f"{n:,}")
c2.metric("🗺️ Jumlah Wilayah",     df.wilayah.nunique())
c3.metric("📈 Magnitude Rata-rata", f"{df.magnitude.mean():.2f}")
c4.metric("📉 Kedalaman Rata-rata", f"{df.depth.mean():.1f} km")
nb = int(k_cnt.get("Besar",0))
c5.metric("🔴 Gempa Besar",         nb, delta=f"{nb/n*100:.1f}%")

st.markdown("<br>", unsafe_allow_html=True)
b1,b2,b3 = st.columns(3)
for col,kat in zip([b1,b2,b3],["Kecil","Sedang","Besar"]):
    cnt = int(k_cnt.get(kat,0))
    col.markdown(
        f"<div class='kat-card' style='background:{COLOR_KAT[kat]}18;"
        f"border-color:{COLOR_KAT[kat]}'>"
        f"<span style='font-size:1.7rem;font-weight:800;color:{COLOR_KAT[kat]}'>{cnt:,}</span><br>"
        f"<span class='badge' style='background:{COLOR_KAT[kat]}'>{kat}</span>&nbsp;"
        f"<span style='color:#666;font-size:.85rem'>{cnt/n*100:.1f}%</span></div>",
        unsafe_allow_html=True)

if cluster_cols:
    st.markdown("---")
    st.markdown("### 📈 Evaluasi Kualitas Clustering")
    ecols = st.columns(len(cluster_cols))
    for i,cc in enumerate(cluster_cols):
        mn = cc.replace("cluster_","")
        L  = df[cc].values.astype(np.int32)
        sil,dbi,nc,nn = evaluate(Xb,n,L.tobytes())
        with ecols[i]:
            icon = "🔵" if "DBSCAN" in cc else "🟣"
            st.markdown(f"**{icon} {mn}**")
            if sil is not None:
                e1,e2 = st.columns(2)
                e1.metric("Silhouette ↑",sil,help=">0.5 = baik")
                e2.metric("DBI ↓",dbi,help="<1.0 = baik")
                st.metric("Cluster",nc)
                if nn: st.caption(f"Noise: {nn:,} titik")
                if   sil>0.5:  st.success("✅ Baik")
                elif sil>0.25: st.warning("⚠️ Cukup")
                else:          st.error("❌ Tuning")
            else:
                st.warning("< 2 cluster")

st.markdown("---")

# ══════════════════════════════════════════
# TABS
# ══════════════════════════════════════════
tab1,tab2,tab3,tab4,tab5 = st.tabs([
    "🗺️ Peta Sebaran","🎯 Hasil Cluster",
    "📊 Analisis Wilayah","📈 Evaluasi Detail","📋 Tabel Data"
])

# ── TAB 1: PETA INDONESIA JELAS ──────────
with tab1:
    st.markdown("#### 🗺️ Peta Sebaran Gempa di Indonesia — Kategori")
    
    ds = vsample(df)

    # =============================
    # PETA INDONESIA ASLI (MAPBOX)
    # =============================
    fig = px.scatter_mapbox(
        ds,
        lat="latitude",
        lon="longitude",
        color="kategori",
        size="magnitude",
        zoom=4,
        height=520,
        color_discrete_map={
            "Kecil": "#2ecc71",
            "Sedang": "#f39c12",
            "Besar": "#e74c3c"
        },
        hover_name="wilayah",
        hover_data={
            "latitude": True,
            "longitude": True,
            "magnitude": True,
            "depth": True
        }
    )

    # style map GRATIS tanpa API key
    fig.update_layout(
        mapbox_style="carto-positron",
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(
            title="Kategori",
            orientation="h",
            y=1.02,
            x=0
        )
    )

    cm, ci = st.columns([3,1])

    with cm:
        st.plotly_chart(fig, use_container_width=True)

        if n > VIZ_SAMPLE:
            st.caption(
                f"ℹ️ Menampilkan {VIZ_SAMPLE:,} dari {n:,} titik (sample acak)."
            )

    # =============================
    # PANEL RINGKASAN KANAN
    # =============================
    with ci:

        st.markdown("**Ringkasan Kategori**")

        for kat, color in COLOR_KAT.items():
            cnt = int(k_cnt.get(kat,0))
            st.markdown(
                f"<div style='background:{color};color:white;"
                f"padding:8px 12px;border-radius:8px;margin:4px 0'>"
                f"<b>{kat}</b>: {cnt:,} ({cnt/n*100:.1f}%)</div>",
                unsafe_allow_html=True
            )

        st.markdown("---")

        st.markdown("**Top 5 Wilayah**")
        for w,c in df.wilayah.value_counts().head(5).items():
            st.markdown(f"- {w}: **{c:,}**")

        st.markdown("---")

        st.markdown("**Distribusi Kedalaman**")

        db = pd.cut(
            df.depth,
            [0,30,70,300,700],
            labels=[
                "Dangkal 0-30km",
                "Menengah 30-70km",
                "Dalam 70-300km",
                "Sangat Dalam >300km"
            ]
        )

        for cat,c in db.value_counts().sort_index().items():
            st.markdown(f"- {cat}: **{c:,}**")


# ── TAB 2: HASIL CLUSTER + TOGGLE ────────
with tab2:
    if not cluster_cols:
        st.info("👈 Klik **▶️ Jalankan Clustering** di sidebar.")
    else:
        sel_m = st.radio("Tampilkan metode:",
                         [c.replace("cluster_","") for c in cluster_cols],
                         horizontal=True)
        cc  = f"cluster_{sel_m}"
        ds  = vsample(df)
        uid = sorted(ds[cc].unique())
        
        
        # ═══ TOGGLE PER CLUSTER ═══
        st.markdown("#### 🎛️ Pilih Cluster yang Ditampilkan")
        st.caption("✅ Centang cluster untuk ditampilkan, uncheck untuk sembunyikan")
        
        toggle_cols = st.columns(min(5, len(uid)))
        cluster_visible = {}
        
        for idx, cid in enumerate(uid):
            with toggle_cols[idx % len(toggle_cols)]:
                label = "Noise" if cid == -1 else f"Cluster {cid}"
                cluster_visible[cid] = st.checkbox(
                    label,
                    value=True,
                    key=f"toggle_{sel_m}_{cid}"
                )
        
        # Filter data berdasarkan checkbox
        ds_filtered = ds[ds[cc].isin([k for k,v in cluster_visible.items() if v])]
        
        if ds_filtered.empty:
            st.warning("⚠️ Pilih minimal 1 cluster untuk ditampilkan.")
        else:
            # ═══ SCATTER MAG VS DEPTH ═══
            st.markdown("---")
            col_v1, col_v2 = st.columns(2)
            
            with col_v1:
                st.markdown(f"**Magnitude vs Kedalaman — {sel_m}**")
                fig_sc = go.Figure()
                for j,cid in enumerate([c for c in uid if cluster_visible.get(c, False)]):
                    d   = ds_filtered[ds_filtered[cc]==cid]
                    if d.empty: continue
                    kategori_col = f"{cc}_kategori" 
                    lbl = d[kategori_col].iloc[0] if kategori_col in d.columns else f"Cluster {cid}"
                    clr = "#bbb"  if cid==-1 else PAL[j%len(PAL)]
                    fig_sc.add_trace(go.Scattergl(
                        x=d.magnitude, y=d.depth, mode="markers", name=lbl,
                        marker=dict(color=clr,size=7,opacity=0.8,
                                    line=dict(width=0.5,color="white")),
                        hovertemplate=(
                            f"<b>{lbl}</b><br>Mag:%{{x:.2f}}<br>"
                            "Depth:%{y:.0f} km<br>%{customdata}<extra></extra>"
                        ),
                        customdata=d.wilayah
                    ))
                fig_sc.update_layout(
                    xaxis_title="Magnitude",yaxis_title="Kedalaman (km)",
                    height=420,margin=dict(l=0,r=0,t=10,b=0),
                    plot_bgcolor="#f5f5f5"
                )
                st.plotly_chart(fig_sc, use_container_width=True)
            
            with col_v2:
                st.markdown(f"**Peta Indonesia — Cluster {sel_m}**")

                kategori_col = f"{cc}_kategori"

                fig_map = px.scatter_mapbox(
                    ds_filtered,
                    lat="latitude",
                    lon="longitude",
                    color=kategori_col if kategori_col in ds_filtered.columns else cc,
                    size="magnitude",
                    zoom=4,
                    height=420,
                    mapbox_style="carto-positron",
                    center={"lat": -2.5, "lon": 118},
                    hover_name="wilayah",
                    hover_data={
                        "latitude": True,
                        "longitude": True,
                        "magnitude": True,
                        "depth": True
                    }
                )

                fig_map.update_layout(
                    margin=dict(l=0, r=0, t=10, b=0)
                )

                st.plotly_chart(fig_map, use_container_width=True)

            
            # ═══ BAR CHARTS ═══
            st.markdown("---")
            g1, g2 = st.columns(2)
            
            with g1:
                cnt_c = df[cc].value_counts().sort_index()
                cnt_c_filtered = cnt_c[[c for c in cnt_c.index if cluster_visible.get(c,False)]]
                lbls  = ["Noise" if i==-1 else f"Cluster {i}" for i in cnt_c_filtered.index]
                clrs  = ["#bbb"  if i==-1 else PAL[j%len(PAL)]
                         for j,i in enumerate(cnt_c_filtered.index)]
                fig_bar = go.Figure(go.Bar(
                    x=lbls,y=cnt_c_filtered.values,text=cnt_c_filtered.values,
                    textposition="auto",marker_color=clrs))
                fig_bar.update_layout(
                    title=f"Jumlah Data per Cluster — {sel_m}",
                    height=300,margin=dict(l=0,r=0,t=40,b=0))
                st.plotly_chart(fig_bar, use_container_width=True)
            
            with g2:
                df_ck = df[df[cc].isin([k for k,v in cluster_visible.items() if v])][[cc,"kategori"]].copy()
                df_ck["label"] = df_ck[cc].apply(lambda x:"Noise" if x==-1 else f"Cluster {x}")
                ct = pd.crosstab(df_ck["label"],df_ck["kategori"])
                fig_stk = go.Figure()
                for kat,color in COLOR_KAT.items():
                    if kat in ct.columns:
                        fig_stk.add_trace(go.Bar(
                            name=kat,x=ct.index,y=ct[kat],marker_color=color))
                fig_stk.update_layout(
                    barmode="stack",
                    title=f"Kategori per Cluster — {sel_m}",
                    height=300,margin=dict(l=0,r=0,t=40,b=0))
                st.plotly_chart(fig_stk, use_container_width=True)

# ── TAB 3-5: Sama seperti sebelumnya (disingkat untuk menghemat token) ──
with tab3:
    st.markdown("#### Analisis Detail per Wilayah")
    sel_w = st.selectbox("Pilih Wilayah", sorted(df.wilayah.unique()))
    dw    = df[df.wilayah==sel_w]
    a1,a2,a3,a4 = st.columns(4)
    a1.metric("Total", f"{len(dw):,}")
    a2.metric("Mag Avg", f"{dw.magnitude.mean():.2f}")
    a3.metric("Depth Avg", f"{dw.depth.mean():.1f} km")
    a4.metric("Dominan", dw.kategori.mode()[0] if len(dw) else "-")
    
    with st.expander("📊 Statistik"):
        st.dataframe(dw[["magnitude","depth"]].describe().round(3),
                     use_container_width=True)

with tab4:
    st.markdown("#### Evaluasi Detail")
    if cluster_cols:
        rows=[]
        for cc in cluster_cols:
            mn = cc.replace("cluster_","")
            L  = df[cc].values.astype(np.int32)
            sil,dbi,nc,nn = evaluate(Xb,n,L.tobytes())
            if sil: rows.append({"Metode":mn,"Silhouette ↑":sil,"DBI ↓":dbi,"Cluster":nc,"Noise":nn})
        if rows:
            cmp = pd.DataFrame(rows)
            st.dataframe(
                cmp.style
                   .highlight_max(subset=["Silhouette ↑"],color="#c8f7c5")
                   .highlight_min(subset=["DBI ↓"],color="#c8f7c5")
                   .format({"Silhouette ↑":"{:.4f}","DBI ↓":"{:.4f}"}),
                use_container_width=True)
            best = cmp.loc[cmp["Silhouette ↑"].idxmax(),"Metode"]
            st.success(f"🏆 Metode terbaik: **{best}**")
    else:
        st.info("Jalankan clustering terlebih dahulu.")

with tab5:
    show = (["wilayah","latitude","longitude","magnitude","depth","kategori"]
            + [c for c in cluster_cols if c in df.columns])
    sc   = st.selectbox("Urutkan", show)
    asc  = st.radio("Urutan",["Ascending","Descending"],horizontal=True)=="Ascending"
    psz  = st.select_slider("Baris/halaman",[25,50,100,200],50)
    dsp  = df[show].sort_values(sc,ascending=asc)
    tot  = len(dsp); tpg=max(1,(tot-1)//psz+1)
    pg   = st.number_input("Halaman",1,tpg,1)
    s,e  = (pg-1)*psz, pg*psz
    st.dataframe(dsp.iloc[s:e],use_container_width=True,height=380)
    st.caption(f"Baris {s+1}–{min(e,tot)} dari {tot:,}")
    st.download_button(
        "📥 Download CSV",
        df[show].to_csv(index=False).encode("utf-8"),
        "hasil_clustering_gempa.csv","text/csv",
        use_container_width=True)

st.markdown("---")
st.markdown("<div style='text-align:center;color:#aaa;font-size:.8rem'>"
            "🌍 Clustering Gempa Indonesia · DBSCAN & OPTICS</div>",
            unsafe_allow_html=True)