import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import pickle
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# --- SETUP HALAMAN ---
st.set_page_config(page_title="Dashboard Prediksi WHO", layout="wide")

# --- CACHE RESOURCE (Load Data & Model Pickle) ---
@st.cache_resource
def load_resources():
    # 1. Load Data
    df_raw = pd.read_csv('Life Expectancy Data.csv')
    df_raw.columns = df_raw.columns.str.strip()
    selected_features = ['GDP', 'Schooling', 'Adult Mortality', 'infant deaths', 'BMI', 'Polio']

    # 2. Replikasi Data Preparation (Sesuai Step 4)
    df_clean = df_raw[selected_features].copy()
    cols_no_zero = ['BMI', 'GDP', 'Schooling']
    for col in cols_no_zero:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].replace(0, np.nan)

    for col in selected_features:
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    for col in selected_features:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df_clean[col] = np.clip(df_clean[col], lower, upper)

    # 3. Load Pickle Models
    model_kmeans = pickle.load(open('model_kmeans.pkl', 'rb'))
    model_logreg = pickle.load(open('model_logreg.pkl', 'rb'))
    model_linreg = pickle.load(open('model_linreg.pkl', 'rb'))
    scaler = pickle.load(open('scaler.pkl', 'rb'))

    # 4. Generate Background PCA & Cluster
    scaled_data = scaler.transform(df_clean)
    clusters = model_kmeans.predict(scaled_data)
    df_clean['Cluster'] = clusters

    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(scaled_data)
    sil_score = silhouette_score(scaled_data, clusters)

    return df_raw, df_clean, scaled_data, pca_result, sil_score, clusters, scaler, pca, model_logreg, model_linreg, model_kmeans

try:
    df_raw, df_clean, scaled_data, pca_result, sil_score, clusters, scaler, pca, model_logreg, model_linreg, model_kmeans = load_resources()
except Exception as e:
    st.error(f"⚠️ Error memuat model! Pastikan sudah Run Step 1-15 terlebih dahulu. Detail: {e}")

# --- BIKIN TABS ---
tab1, tab2 = st.tabs(["📊 Dashboard Analisis (K-Means)", "🌍 Prediksi Harapan Hidup (Test)"])

# ==========================================
# TAB 1: DASHBOARD ANALISIS
# ==========================================
with tab1:
    st.title("📊 Dashboard Preprocessing & Clustering (WHO)")
    st.markdown("---")

    st.info(
        "ℹ️ **Apa itu dashboard ini?** Halaman ini menampilkan hasil pengelompokan "
        "(clustering) negara di dunia menggunakan algoritma **K-Means**, berdasarkan 6 indikator "
        "kesejahteraan (GDP, lama sekolah, kematian dewasa, kematian bayi, BMI, polio). "
        "Negara dibagi menjadi 3 kelompok: Maju, Berkembang, dan Tertinggal. "
        "Grafik & tabel di bawah adalah bukti hasil analisisnya."
    )

    # 1. STATISTIK DATA
    st.subheader("📋 Perbandingan Statistik Data (Sebelum & Sesudah Cleaning)")
    st.caption("Tabel ini membandingkan data sebelum dan sesudah dibersihkan. Tujuannya menunjukkan bahwa missing value sudah diisi (lihat baris 'count' yang jadi sama rata) dan outlier sudah ditangani (lihat 'max' yang turun jadi wajar), sehingga data siap untuk clustering.")
    col_stat1, col_stat2 = st.columns(2)
    with col_stat1:
        st.markdown("**Data Mentah**")
        st.dataframe(df_raw[['GDP', 'Schooling', 'Adult Mortality', 'infant deaths', 'BMI', 'Polio']].describe(), use_container_width=True)
    with col_stat2:
        st.markdown("**Data Bersih (Bebas Outlier & Imputasi Median)**")
        st.dataframe(df_clean.drop('Cluster', axis=1).describe(), use_container_width=True)

    st.markdown("---")

    # 2. PCA VISUALIZATION
    st.subheader("🌌 Visualisasi Clustering dengan PCA (K=3)")
    st.caption("Data punya 6 dimensi, jadi dipampatkan ke 2 sumbu (PC1 & PC2) dengan PCA agar bisa digambar. Tiap warna = satu kelompok negara, tanda X hitam = pusat (centroid) tiap kelompok.")
    centroids_pca = pca.transform(model_kmeans.cluster_centers_)
    fig4, ax4 = plt.subplots(figsize=(10, 4))
    colors = ['#1f77b4', '#ff9896', '#2ca02c']

    for i in range(3):
        ax4.scatter(pca_result[df_clean['Cluster'] == i, 0], pca_result[df_clean['Cluster'] == i, 1],
                    label=f'Cluster {i}', c=colors[i], alpha=0.5)

    ax4.scatter(centroids_pca[:, 0], centroids_pca[:, 1], marker='X', s=200, c='black', label='Centroid')
    ax4.set_xlabel('PC1')
    ax4.set_ylabel('PC2')
    ax4.legend()
    st.pyplot(fig4)
    st.info(f"📉 **Silhouette Score:** {sil_score:.4f}")
    st.caption("Silhouette Score mengukur seberapa rapat & terpisah antar kelompok (0–1, makin tinggi makin bagus pemisahannya).")

    st.markdown("---")

    # 3. KARAKTERISTIK CLUSTER
    st.markdown("#### 📑 Profil Rata-rata Tiap Cluster")
    st.caption("Tabel rata-rata tiap indikator per kelompok. Kelompok dengan GDP tertinggi = Negara Maju, terendah = Negara Tertinggal, sisanya = Negara Berkembang.")
    cluster_summary = df_clean.groupby('Cluster').mean().round(2)
    st.dataframe(cluster_summary, use_container_width=True)

# ==========================================
# TAB 2: APLIKASI PREDIKSI
# ==========================================
with tab2:
    st.title("🌍 Prediksi Usia Harapan Hidup Negara (WHO)")
    st.write("Menggunakan Logistic Regression (Klasifikasi) & Linear Regression (Prediksi Usia)")

    st.info(
        "ℹ️ **Cara pakai:** Geser slider di bawah untuk mengatur 6 indikator sebuah negara, "
        "lalu klik **Jalankan Prediksi**. Sistem akan menebak negara itu masuk kelompok apa "
        "(Maju/Berkembang/Tertinggal) dan memperkirakan angka harapan hidupnya."
    )

    # --- FORM INPUT PAKAI SLIDER (2 KOLOM) ---
    st.markdown("### 🔧 Input Parameter untuk Prediksi")
    c1, c2 = st.columns(2)
    with c1:
        gdp = st.slider("GDP", 0, 12000, 1000, step=50)
        adult_mortality = st.slider("Tingkat Kematian Dewasa", 0, 500, 150)
        bmi = st.slider("BMI Rata-rata", 0.0, 90.0, 30.0, step=0.1)
    with c2:
        school = st.slider("Lama Sekolah (Tahun)", 0.0, 20.0, 12.0, step=0.5)
        infant_deaths = st.slider("Kematian Bayi", 0, 60, 20)
        polio = st.slider("Cakupan Imunisasi Polio (%)", 0, 100, 80)

    submit = st.button("Jalankan Prediksi", type="primary")

    # --- HASIL PREDIKSI (muncul setelah tombol diklik) ---
    if submit:
        data_baru = pd.DataFrame([[gdp, school, adult_mortality, infant_deaths, bmi, polio]],
                                 columns=['GDP', 'Schooling', 'Adult Mortality', 'infant deaths', 'BMI', 'Polio'])

        # PREDIKSI CLUSTER (Logistic Regression) & UMUR (Linear Regression)
        hasil_cluster = model_logreg.predict(data_baru)[0]
        hasil_regresi = model_linreg.predict(data_baru)[0]

        # Terjemahkan nomor cluster jadi label yang gampang dimengerti
        profil_gdp = df_clean.groupby('Cluster')['GDP'].mean()
        c_maju = profil_gdp.idxmax()
        c_tertinggal = profil_gdp.idxmin()
        c_berkembang = [c for c in profil_gdp.index if c not in [c_maju, c_tertinggal]][0]
        label_kelas = {c_maju: "NEGARA MAJU 🏙️",
                       c_berkembang: "NEGARA BERKEMBANG 🌆",
                       c_tertinggal: "NEGARA TERTINGGAL 🏚️"}
        nama_kelas = label_kelas.get(hasil_cluster, f"Cluster {hasil_cluster}")

        st.markdown("---")
        st.header("📈 Hasil Prediksi")
        st.info(f"📌 Berdasarkan model **Logistic Regression**, negara ini masuk ke **Cluster {hasil_cluster}** ({nama_kelas})")

        # SPEEDOMETER UMUR
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = hasil_regresi,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Prediksi Umur Harapan Hidup (Tahun)", 'font': {'size': 18}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "black"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 55], 'color': "#ff4b4b"},
                    {'range': [55, 75], 'color': "#ffa600"},
                    {'range': [75, 100], 'color': "#00cc96"}
                ]
            }
        ))
        st.plotly_chart(fig_gauge, use_container_width=True)

        # PENJELASAN HASIL
        st.markdown("### 📝 Penjelasan Hasil")
        st.success(
            f"**1️⃣ Klasifikasi (Logistic Regression):** Berdasarkan 6 angka yang dimasukkan, "
            f"negara ini diprediksi termasuk **{nama_kelas}** (Cluster {hasil_cluster}). Artinya "
            f"karakteristik ekonomi, pendidikan, dan kesehatannya mirip dengan kelompok negara tersebut."
        )
        st.success(
            f"**2️⃣ Prediksi Usia (Linear Regression):** Model memperkirakan rata-rata harapan hidup "
            f"di negara ini sekitar **{hasil_regresi:.1f} tahun**. Angka ini dihitung dari hubungan "
            f"6 indikator tadi dengan data harapan hidup ribuan negara di dataset WHO."
        )
        st.info(
            "ℹ️ **Cara baca speedometer:** Merah = harapan hidup rendah (<55 th), kuning = sedang "
            "(55–75 th), hijau = tinggi (>75 th). Jarum menunjuk hasil prediksi negara ini."
        )

        # PETA CLUSTER TITIK MERAH
        st.markdown("#### 🗺️ Posisi Negara Anda di Peta Kesejahteraan Global")
        st.caption("Titik X merah besar = posisi negara yang kamu input, dibanding sebaran negara lain. Makin dekat ke satu kelompok warna, makin mirip karakteristiknya.")
        input_scaled = scaler.transform(data_baru)
        input_pca = pca.transform(input_scaled)

        fig_pca, ax_pca = plt.subplots(figsize=(8, 4))
        colors = ['#1f77b4', '#ff9896', '#2ca02c']
        for i in range(3):
            ax_pca.scatter(pca_result[df_clean['Cluster'] == i, 0], pca_result[df_clean['Cluster'] == i, 1],
                        c=colors[i], alpha=0.3)

        ax_pca.scatter(input_pca[:, 0], input_pca[:, 1], color='red', marker='X', s=300, edgecolors='black', label='Negara Fiktif Anda')
        ax_pca.set_title('Pemetaan Karakteristik Negara Berdasarkan Input')
        ax_pca.set_xlabel('Principal Component 1')
        ax_pca.set_ylabel('Principal Component 2')
        ax_pca.legend()
        st.pyplot(fig_pca)

        st.markdown("#### 📌 Penjelasan Peta")
        st.write(
            f"Titik **X merah** adalah posisi negara yang kamu input. Dari peta ini terlihat "
            f"negara tersebut paling dekat dengan kelompok **{nama_kelas}**. Semakin dekat titik merah "
            f"ke kumpulan warna tertentu, semakin mirip karakteristik negaramu dengan kelompok itu."
        )
