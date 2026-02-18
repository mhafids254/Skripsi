import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, OPTICS
from sklearn.metrics import silhouette_score, davies_bouldin_score
from geopy.geocoders import Nominatim

# ===============================
# LOAD DATA
# ===============================

file_path = "Dataset Lengkap.csv"

df = pd.read_csv(file_path, encoding="latin1")

# Normalisasi nama kolom
df.columns = df.columns.str.lower().str.strip()

print("Kolom dataset:", df.columns)

# AUTO DETECT KOLOM
latitude_col = [c for c in df.columns if "lintang" in c or "lat" in c][0]
longitude_col = [c for c in df.columns if "bujur" in c or "lon" in c][0]
magnitude_col = [c for c in df.columns if "mag" in c][0]
depth_col = [c for c in df.columns if "kedalaman" in c or "depth" in c][0]

print("Latitude:", latitude_col)
print("Longitude:", longitude_col)

# ===============================
# REVERSE GEOCODING (DENGAN CACHE)
# ===============================

print("Mengubah koordinat menjadi wilayah...")

geolocator = Nominatim(user_agent="gempa_analysis")

region_cache = {}

def get_region(lat, lon):

    key = (round(lat,2), round(lon,2))

    if key in region_cache:
        return region_cache[key]

    try:
        location = geolocator.reverse(f"{lat}, {lon}", language="id")

        if location:
            address = location.raw["address"]
            region = address.get("state") or address.get("city") or "Unknown"
        else:
            region = "Unknown"

    except:
        region = "Unknown"

    region_cache[key] = region
    return region

df["wilayah"] = df.apply(
    lambda row: get_region(row[latitude_col], row[longitude_col]),
    axis=1
)

# ===============================
# KATEGORI GEMPA
# ===============================

def kategori_gempa(row):

    if row[magnitude_col] < 4:
        return "Kecil"
    elif row[magnitude_col] < 6:
        return "Sedang"
    else:
        return "Besar"

df["kategori_gempa"] = df.apply(kategori_gempa, axis=1)

# ===============================
# CLUSTERING
# ===============================

features = df[[latitude_col, longitude_col, magnitude_col, depth_col]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

dbscan = DBSCAN(eps=0.5, min_samples=5)
df["cluster_dbscan"] = dbscan.fit_predict(X_scaled)

optics = OPTICS(min_samples=5)
df["cluster_optics"] = optics.fit_predict(X_scaled)

# ===============================
# REMOVE NOISE
# ===============================

df_clean = df[df["cluster_dbscan"] != -1]

print("Jumlah data setelah remove noise:", len(df_clean))

# ===============================
# EVALUASI
# ===============================

if len(df_clean["cluster_dbscan"].unique()) > 1:

    mask = df["cluster_dbscan"] != -1

    sil_score = silhouette_score(
        X_scaled[mask],
        df.loc[mask, "cluster_dbscan"]
    )

    dbi_score = davies_bouldin_score(
        X_scaled[mask],
        df.loc[mask, "cluster_dbscan"]
    )

    print("Silhouette Score:", sil_score)
    print("Davies-Bouldin Index:", dbi_score)

# ===============================
# ANALISIS WILAYAH
# ===============================

wilayah_summary = df.groupby(
    ["wilayah","kategori_gempa"]
).size().unstack(fill_value=0)

print(wilayah_summary)

# ===============================
# SAVE OUTPUT
# ===============================

df.to_csv("hasil_clustering.csv", index=False)

print("File hasil_clustering.csv berhasil dibuat!")
