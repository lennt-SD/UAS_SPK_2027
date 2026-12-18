from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
st.set_page_config(page_title="Klasterisasi Potensi Kelautan dan Perikanan", layout="wide")
st.title("Klasterisasi Potensi Kelautan dan Perikanan Jawa Timur")
st.caption("Metode K-Means dengan normalisasi Z-Score")

KOLOM = ["Produksi Budidaya/ton", "Produksi Tangkapan/ton",
         "Unit Pengolahan UPI", "Unit Pemasaran", "Angka Konsumsi Ikan/Kg"]
NAMA_Z = ["BUDIDAYA", "TANGKAPAN", "PENGOLAHAN", "PEMASARAN", "KONSUMSI"]
FILE_BAWAAN = Path(__file__).parent / "DATASET_UAS.xlsx"

upload = st.sidebar.file_uploader("Upload dataset (.xlsx)", type="xlsx")
sumber = upload or (FILE_BAWAAN if FILE_BAWAAN.exists() else None)
if sumber is None:
    st.info("Silakan upload file DATASET_UAS.xlsx melalui sidebar.")
    st.stop()

try:
    df = pd.read_excel(sumber, sheet_name=0, header=2, usecols="A:G", nrows=38)
    df.columns = df.columns.str.strip()
except Exception as e:
    st.error(f"File tidak dapat dibaca: {e}")
    st.stop()

kurang = [k for k in KOLOM + ["Kab Kota"] if k not in df.columns]
if kurang:
    st.error("Kolom tidak ditemukan (header harus di baris ke-3): " + ", ".join(kurang))
    st.stop()

X = df[KOLOM].apply(pd.to_numeric, errors="coerce")
if X.isna().any().any():
    st.error("Ada sel kosong atau bukan angka pada kolom variabel. Periksa dataset.")
    st.stop()
if len(X) < 8 or (X.std(ddof=0) == 0).any():
    st.error("Data minimal 8 baris dan setiap variabel tidak boleh bernilai konstan.")
    st.stop()

K = st.sidebar.slider("Jumlah klaster (K)", 2, 7, 3)
Z = (X - X.mean()) / X.std(ddof=0)
Z.columns = NAMA_Z

t1, t2, t3, t4, t5 = st.tabs(["Data", "Normalisasi", "Jumlah klaster", "Hasil klaster", "Profil klaster"])

with t1:
    st.dataframe(df, hide_index=True)
    st.subheader("Statistik data")
    st.dataframe(pd.DataFrame({"TOTAL": X.sum(), "RATA-RATA": X.mean(),
                               "STANDAR DEVIASI": X.std(ddof=0)}).T.round(2))

with t2:
    st.dataframe(Z.set_index(df["Kab Kota"]))

with t3:
    ev = []
    for k in range(2, 8):
        m = KMeans(n_clusters=k, random_state=42, n_init=10).fit(Z)
        ev.append([k, m.inertia_, silhouette_score(Z, m.labels_)])
    ev = pd.DataFrame(ev, columns=["K", "Inertia", "Silhouette"])
    st.dataframe(ev, hide_index=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, kol, judul in zip(ax, ["Inertia", "Silhouette"], ["Metode Elbow", "Silhouette Score"]):
        a.plot(ev["K"], ev[kol], marker="o")
        a.set(xlabel="Jumlah Cluster (K)", ylabel=kol, title=judul)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

model = KMeans(n_clusters=K, random_state=42, n_init=10).fit(Z)
rata = X.groupby(model.labels_)["Produksi Budidaya/ton"].mean()
urutan = rata.sort_values(ascending=False).index.tolist()
centroid = model.cluster_centers_[urutan]

hasil = df.copy()
nama_jarak = []
for i in range(K):
    nama = f"Jarak_C{i + 1}"
    hasil[nama] = np.sqrt(((Z.values - centroid[i]) ** 2).sum(axis=1))
    nama_jarak.append(nama)
hasil["Cluster"] = hasil[nama_jarak].values.argmin(axis=1) + 1

with t4:
    st.metric("Silhouette Score", f"{silhouette_score(Z, hasil['Cluster']):.4f}")
    st.subheader("Centroid")
    st.dataframe(pd.DataFrame(centroid, index=[f"C{i + 1}" for i in range(K)], columns=NAMA_Z))
    st.subheader("Jarak ke centroid")
    st.dataframe(hasil[["Kab Kota"] + nama_jarak + ["Cluster"]], hide_index=True)
    st.download_button("Download hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                       "hasil_klaster.csv", "text/csv")

with t5:
    profil = hasil.groupby("Cluster")[KOLOM].mean()
    profil.insert(0, "Jumlah_Wilayah", hasil.groupby("Cluster").size())
    st.dataframe(profil.round(2))
    for c, grup in hasil.groupby("Cluster"):
        st.markdown(f"**Cluster {c}** ({len(grup)} wilayah)")
        st.write(", ".join(grup["Kab Kota"]))
