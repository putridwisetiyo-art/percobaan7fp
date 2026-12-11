# =====================================================
# HEALTH DATA ANALYSIS - STREAMLIT (PYTHON)
# Isi dashboard mengikuti output R kelompok.
# Pembagian data latih/uji, importance random forest, dan peluang random forest
# pada data uji diambil dari R (file hasil_r.xlsx) agar angkanya sama persis.
# Cara menjalankan: streamlit run app.py
# =====================================================

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve

st.set_page_config(page_title="Health Data Analysis", page_icon="🫀", layout="wide")


# =====================================================
# 1. WARNA DAN TAMPILAN
# =====================================================
UNGU = "#6C5CE7"
MERAH = "#FF6B81"
HIJAU = "#00B894"
BIRU = "#0984E3"
JINGGA = "#FD9644"
ABU = "#636e72"

WARNA_TARGET = {"Tidak": HIJAU, "Ya": MERAH}
WARNA_MODEL = {"Regresi Logistik": UNGU, "Random Forest": JINGGA}

CSS = """
<style>
header[data-testid="stHeader"] {display: none;}
.stApp {background: linear-gradient(180deg, #f7f5ff 0%, #fff6f8 100%);}
.block-container {padding-top: 0.8rem; padding-bottom: 0.3rem; max-width: 1400px;}
div[data-testid="stVerticalBlock"] {gap: 0.7rem;}
div[data-testid="stHorizontalBlock"] {gap: 1.2rem;}

.header {background: linear-gradient(90deg, #6C5CE7 0%, #a55eea 50%, #FF6B81 100%);
         color: white; padding: 0.6rem 1.3rem; border-radius: 16px; margin-bottom: 0.3rem;
         box-shadow: 0 6px 18px rgba(108,92,231,0.25);}
.header h2 {margin: 0; font-size: 1.3rem; color: white;}
.header p {margin: 0; font-size: 0.8rem; opacity: 0.92;}

div[data-testid="stTabs"] [role="tablist"] {background: white; border-radius: 12px; padding: 0.2rem 0.6rem;
                                            box-shadow: 0 2px 8px rgba(108,92,231,0.10);}
div[data-testid="stTabs"] button p {font-size: 0.88rem; font-weight: 700;}

div[data-testid="stPlotlyChart"] {background: white; border-radius: 14px; padding: 6px 8px;
                                  box-shadow: 0 3px 12px rgba(108,92,231,0.10);}
div[data-testid="stDataFrame"] {border-radius: 12px; overflow: hidden; box-shadow: 0 3px 12px rgba(108,92,231,0.08);}

.tile {border-radius: 14px; padding: 0.4rem 0.6rem; color: white; text-align: center;
       box-shadow: 0 4px 12px rgba(0,0,0,0.10); margin-bottom: 0.6rem;}
.tile .judul-tile {font-size: 0.76rem; opacity: 0.95;}
.tile .nilai-tile {font-size: 1.35rem; font-weight: 800; line-height: 1.25;}

.box {background: white; border-left: 5px solid #6C5CE7; border-radius: 10px; padding: 0.6rem 0.9rem;
      font-size: 0.84rem; box-shadow: 0 3px 10px rgba(108,92,231,0.08); margin-bottom: 0.6rem;}
.box-hijau {border-left-color: #00B894;}
.box-jingga {border-left-color: #FD9644;}
.mono {font-family: Consolas, monospace; font-size: 0.82rem; background: white; border-radius: 12px;
       padding: 0.7rem 1rem; white-space: pre; line-height: 1.6; box-shadow: 0 3px 10px rgba(108,92,231,0.08);}
.judul {font-weight: 700; color: #4b3f99; font-size: 0.95rem; margin-bottom: 0.3rem;}
.catatan {font-size: 0.75rem; color: #777;}
label p {font-size: 0.8rem !important; font-weight: 600; color: #4b3f99;}
button[kind="primary"] {background: linear-gradient(90deg, #6C5CE7, #FF6B81) !important; border: none !important;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def kotak_angka(judul, nilai, warna):
    """Menampilkan kotak berwarna berisi judul dan nilai."""
    html = '<div class="tile" style="background:' + warna + '">'
    html = html + '<div class="judul-tile">' + str(judul) + '</div>'
    html = html + '<div class="nilai-tile">' + str(nilai) + '</div></div>'
    st.markdown(html, unsafe_allow_html=True)


def tiga_desimal(angka):
    """Mengubah angka menjadi teks dengan tiga angka di belakang koma, misalnya 0.800."""
    return "{:.3f}".format(angka)


def kotak_teks(isi, jenis=""):
    """Menampilkan kotak keterangan berwarna putih."""
    st.markdown('<div class="box ' + jenis + '">' + isi + '</div>', unsafe_allow_html=True)


def judul(teks):
    st.markdown('<div class="judul">' + teks + '</div>', unsafe_allow_html=True)


def rapikan_grafik(fig, tinggi, judul_grafik=""):
    """Mengatur tinggi, judul, warna latar, dan posisi legenda grafik."""
    fig.update_layout(
        height=tinggi,
        title=judul_grafik,
        title_font_size=14,
        margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="#eeeeee")
    fig.update_yaxes(gridcolor="#eeeeee")
    return fig


def tampilkan_grafik(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# =====================================================
# 2. LABEL KATEGORI (sama dengan syntax R)
# =====================================================
PILIHAN = {
    "sex": {0: "Perempuan", 1: "Laki-laki"},
    "cp": {0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"},
    "fbs": {0: "Tidak (<= 120 mg/dl)", 1: "Ya (> 120 mg/dl)"},
    "restecg": {0: "Normal", 1: "Kelainan gelombang ST-T", 2: "Hipertrofi ventrikel kiri"},
    "exng": {0: "Tidak", 1: "Ya"},
    "slp": {0: "Downsloping", 1: "Flat", 2: "Upsloping"},
    "caa": {0: "0 pembuluh", 1: "1 pembuluh", 2: "2 pembuluh", 3: "3 pembuluh"},
    "thall": {1: "Fixed defect", 2: "Normal", 3: "Reversible defect"},
}
VARIABEL_KATEGORI = ["sex", "cp", "fbs", "restecg", "exng", "slp", "caa", "thall"]
VARIABEL_NUMERIK = ["age", "trtbps", "chol", "thalachh", "oldpeak"]

NAMA_NUMERIK = {"age": "Usia (age)", "trtbps": "Tekanan darah (trtbps)", "chol": "Kolesterol (chol)",
                "thalachh": "Denyut jantung maksimum (thalachh)", "oldpeak": "Oldpeak"}
NAMA_KATEGORI = {"sex": "Jenis kelamin (sex)", "cp": "Tipe nyeri dada (cp)", "fbs": "Gula darah puasa (fbs)",
                 "restecg": "Resting ECG (restecg)", "exng": "Angina akibat olahraga (exng)", "slp": "Slope (slp)",
                 "caa": "Jumlah pembuluh darah (caa)", "thall": "Thal (thall)"}


# =====================================================
# 3. MEMBACA DATA DAN PREPROCESSING
# =====================================================
@st.cache_data
def baca_data():
    heart_awal = pd.read_csv("heart.csv")

    # o2Saturation.csv tidak punya judul kolom
    spo2 = pd.read_csv("o2Saturation.csv", header=None, names=["spo2"])

    # hapus data duplikat
    jumlah_duplikat = heart_awal.duplicated().sum()
    heart = heart_awal.drop_duplicates()

    # hapus kode tidak valid: caa = 4 dan thall = 0
    tidak_valid = (heart["caa"] == 4) | (heart["thall"] == 0)
    jumlah_tidak_valid = tidak_valid.sum()
    heart = heart[~tidak_valid].reset_index(drop=True)

    # variabel target
    heart["target"] = heart["output"].map({0: "Tidak", 1: "Ya"})

    # pembagian data latih/uji dan peluang random forest dari R
    hasil_r = pd.read_excel("hasil_r.xlsx", sheet_name="data")
    heart["split"] = hasil_r["split"].values
    heart["prob_rf"] = hasil_r["prob_rf_r"].values

    # importance random forest dari R
    importance = pd.read_excel("hasil_r.xlsx", sheet_name="importance")

    info = {
        "awal": len(heart_awal),
        "duplikat": int(jumlah_duplikat),
        "tidak_valid": int(jumlah_tidak_valid),
        "akhir": len(heart),
        "spo2": len(spo2),
    }
    return heart, spo2, importance, info


heart, spo2, importance_df, info = baca_data()

data_latih = heart[heart["split"] == "train"]
data_uji = heart[heart["split"] == "test"]
info["latih"] = len(data_latih)
info["uji"] = len(data_uji)

# data dengan label teks untuk tabel dan grafik
heart_label = heart.copy()
for v in VARIABEL_KATEGORI:
    heart_label[v] = heart[v].map(PILIHAN[v])

# 8 variabel terpenting menurut Mean Decrease Gini
variabel_terpilih = list(importance_df["Variabel"].head(8))


# =====================================================
# 4. MODEL
# =====================================================
def buat_rumus(daftar_variabel):
    """Membuat rumus regresi, variabel kategorik ditulis C(...) seperti factor di R."""
    bagian = []
    for v in daftar_variabel:
        if v in VARIABEL_KATEGORI:
            bagian.append("C(" + v + ")")
        else:
            bagian.append(v)
    return "output ~ " + " + ".join(bagian)


@st.cache_resource
def latih_model(data_latih, daftar_variabel):
    rumus = buat_rumus(daftar_variabel)
    # regresi logistik (sama dengan glm di R)
    model_lr = smf.glm(rumus, data=data_latih, family=sm.families.Binomial()).fit()
    # random forest untuk prediksi pasien baru (ntree = 500, mtry = 2)
    model_rf = RandomForestClassifier(n_estimators=500, max_features=2, random_state=123)
    model_rf.fit(data_latih[daftar_variabel], data_latih["output"])
    return model_lr, model_rf, rumus


model_lr, model_rf, rumus = latih_model(data_latih, variabel_terpilih)

y_uji = data_uji["output"].values
prob_lr = model_lr.predict(data_uji).values
prob_rf = data_uji["prob_rf"].values


def evaluasi(prob, ambang=0.5):
    """Menghitung confusion matrix dan ukuran evaluasi seperti fungsi evaluasi_model di R."""
    prediksi = (prob >= ambang).astype(int)
    TP = int(((y_uji == 1) & (prediksi == 1)).sum())
    TN = int(((y_uji == 0) & (prediksi == 0)).sum())
    FP = int(((y_uji == 0) & (prediksi == 1)).sum())
    FN = int(((y_uji == 1) & (prediksi == 0)).sum())

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    hasil = {
        "TN": TN, "FP": FP, "FN": FN, "TP": TP,
        "Accuracy": (TP + TN) / len(y_uji),
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1_Score": f1,
        "AUC": roc_auc_score(y_uji, prob),
    }
    return hasil


METRIK = ["Accuracy", "Precision", "Recall", "Specificity", "F1_Score", "AUC"]
eval_lr = evaluasi(prob_lr)
eval_rf = evaluasi(prob_rf)
hasil_perbandingan = pd.DataFrame(
    [[eval_lr[m] for m in METRIK], [eval_rf[m] for m in METRIK]],
    index=["Regresi Logistik", "Random Forest"], columns=METRIK)


# =====================================================
# 5. STATISTIK KESESUAIAN MODEL REGRESI LOGISTIK
# =====================================================
G = model_lr.null_deviance - model_lr.deviance            # statistik uji serentak
db_G = int(model_lr.df_model)                               # derajat bebas
p_G = stats.chi2.sf(G, db_G)                                # p-value
chi_tabel = stats.chi2.ppf(0.95, db_G)

n = model_lr.nobs
ll_model = model_lr.llf
ll_nol = model_lr.llnull
r2_mcfadden = 1 - ll_model / ll_nol
r2_coxsnell = 1 - np.exp((2 / n) * (ll_nol - ll_model))
r2_nagelkerke = r2_coxsnell / (1 - np.exp((2 / n) * ll_nol))


def nama_parameter(nama):
    """Mengubah 'C(cp)[T.3]' menjadi 'cp: Asymptomatic'."""
    if nama.startswith("C("):
        variabel = nama[2:nama.index(")")]
        kode = int(float(nama[nama.index("[T.") + 3:-1]))
        return variabel + ": " + PILIHAN[variabel][kode]
    return nama


selang = model_lr.conf_int()
tabel_parameter = pd.DataFrame({
    "B": model_lr.params,
    "SE": model_lr.bse,
    "Wald": (model_lr.params / model_lr.bse) ** 2,
    "p-value": model_lr.pvalues,
    "OR": np.exp(model_lr.params),
    "OR bawah": np.exp(selang[0]),
    "OR atas": np.exp(selang[1]),
})
tabel_parameter = tabel_parameter.drop("Intercept")
tabel_parameter.index = [nama_parameter(x) for x in tabel_parameter.index]

# kategori acuan = kategori pertama (sama seperti R)
KATEGORI_ACUAN = {"cp": "Typical angina", "caa": "0 pembuluh", "thall": "Fixed defect",
                  "sex": "Perempuan", "fbs": "Tidak", "restecg": "Normal", "exng": "Tidak", "slp": "Downsloping"}


# =====================================================
# 6. SUMMARY STATISTICS
# =====================================================
data_numerik = heart[VARIABEL_NUMERIK]
summary_heart = pd.DataFrame({
    "Mean": data_numerik.mean(),
    "Median": data_numerik.median(),
    "SD": data_numerik.std(),
    "Minimum": data_numerik.min(),
    "Maksimum": data_numerik.max(),
})

s = spo2["spo2"]
summary_spo2 = pd.DataFrame({
    "Statistik": ["Jumlah Data", "Mean", "Median", "Standar Deviasi", "Minimum", "Kuartil 1", "Kuartil 3", "Maksimum"],
    "Nilai": [len(s), s.mean(), s.median(), s.std(), s.min(), s.quantile(0.25), s.quantile(0.75), s.max()],
})


# =====================================================
# 7. HALAMAN
# =====================================================
st.markdown('<div class="header"><h2>🫀 HEALTH DATA ANALYSIS</h2>'
            '<p>Analisis data kesehatan menggunakan Regresi Logistik, Random Forest, dan analisis saturasi oksigen</p></div>',
            unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "🏠 Dashboard", "🗂️ Data Jantung", "📊 Analisis Jantung", "🤖 Modeling",
    "✅ Kesesuaian Model", "⚖️ Kinerja & Perbandingan", "🫁 Saturasi Oksigen", "🔍 Prediksi"])


# ---------------- TAB 1: DASHBOARD ----------------
with tab1:
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kotak_angka("Data Penyakit Jantung", info["akhir"], UNGU)
    with k2:
        kotak_angka("Variabel Prediktor", 13, MERAH)
    with k3:
        kotak_angka("Data Saturasi Oksigen", info["spo2"], HIJAU)
    with k4:
        kotak_angka("Model Klasifikasi", 2, JINGGA)

    kiri, kanan = st.columns([1.5, 1])
    with kiri:
        jumlah = heart["target"].value_counts().reindex(["Tidak", "Ya"])
        fig = go.Figure(go.Bar(x=jumlah.index, y=jumlah.values, marker_color=[HIJAU, MERAH],
                               text=jumlah.values, textposition="outside", width=0.5))
        fig.update_layout(xaxis_title="Risiko Tinggi", yaxis_title="Jumlah Data", yaxis_range=[0, 185])
        tampilkan_grafik(rapikan_grafik(fig, 325, "Distribusi Risiko Serangan Jantung"))
    with kanan:
        judul("Informasi preprocessing")
        teks = ("Jumlah data awal heart        : " + str(info["awal"]) + "\n"
                "Data duplikat yang dihapus    : " + str(info["duplikat"]) + "\n"
                "Data kode tidak valid dihapus : " + str(info["tidak_valid"]) + "\n"
                "Jumlah data akhir heart       : " + str(info["akhir"]) + "\n"
                "Jumlah data saturasi oksigen  : " + str(info["spo2"]) + "\n"
                "Jumlah data training          : " + str(info["latih"]) + "\n"
                "Jumlah data testing           : " + str(info["uji"]))
        st.markdown('<div class="mono">' + teks + '</div>', unsafe_allow_html=True)
        st.write("")
        kotak_teks("Tidak = risiko rendah (output = 0); Ya = risiko tinggi (output = 1). Data dibagi 80:20 per kelas.")


# ---------------- TAB 2: DATA JANTUNG ----------------
with tab2:
    kiri, kanan = st.columns([1.5, 1])
    with kiri:
        p1, p2 = st.columns(2)
        with p1:
            tampilan = st.selectbox("Tampilan kategori", ["Label teks", "Kode angka"])
        with p2:
            filter_target = st.selectbox("Filter target", ["Semua", "Tidak", "Ya"])

        if tampilan == "Label teks":
            data_tampil = heart_label.copy()
        else:
            data_tampil = heart.copy()
        if filter_target != "Semua":
            data_tampil = data_tampil[data_tampil["target"] == filter_target]
        data_tampil = data_tampil.drop(columns=["output", "split", "prob_rf"])
        st.dataframe(data_tampil, height=320, width="stretch")
    with kanan:
        judul("Summary statistics variabel numerik")
        st.dataframe(summary_heart.style.format("{:.3f}"), width="stretch")
        kotak_teks("Mean, median, simpangan baku (SD), minimum, dan maksimum dari lima variabel numerik.")


# ---------------- TAB 3: ANALISIS JANTUNG ----------------
with tab3:
    kontrol, g1, g2, g3 = st.columns([0.75, 1, 1, 1])
    with kontrol:
        var_numerik = st.selectbox("Variabel numerik", VARIABEL_NUMERIK, format_func=NAMA_NUMERIK.get)
        jenis_grafik = st.selectbox("Jenis grafik", ["Boxplot", "Histogram"])
        var_kategorik = st.selectbox("Variabel kategorik", VARIABEL_KATEGORI, format_func=NAMA_KATEGORI.get)
        jenis_batang = st.selectbox("Tampilkan sebagai", ["Jumlah", "Proporsi"])

    with g1:
        fig = go.Figure()
        for kelas in ["Tidak", "Ya"]:
            nilai = heart[heart["target"] == kelas][var_numerik]
            if jenis_grafik == "Boxplot":
                fig.add_trace(go.Box(y=nilai, name=kelas, marker_color=WARNA_TARGET[kelas]))
            else:
                fig.add_trace(go.Histogram(x=nilai, name=kelas, marker_color=WARNA_TARGET[kelas], opacity=0.6, nbinsx=20))
        fig.update_layout(barmode="overlay")
        tampilkan_grafik(rapikan_grafik(fig, 380, var_numerik + " berdasarkan target"))

    with g2:
        tabel = pd.crosstab(heart_label[var_kategorik], heart_label["target"])
        if jenis_batang == "Proporsi":
            tabel = tabel.div(tabel.sum(axis=1), axis=0)
        fig = go.Figure()
        for kelas in ["Tidak", "Ya"]:
            fig.add_trace(go.Bar(x=tabel.index, y=tabel[kelas], name=kelas, marker_color=WARNA_TARGET[kelas]))
        if jenis_batang == "Proporsi":
            fig.update_layout(barmode="stack")
        else:
            fig.update_layout(barmode="group")
        fig.update_layout(yaxis_title=jenis_batang)
        tampilkan_grafik(rapikan_grafik(fig, 380, var_kategorik + " berdasarkan target"))

    with g3:
        korelasi = data_numerik.corr()
        fig = go.Figure(go.Heatmap(z=korelasi.values, x=korelasi.columns, y=korelasi.index, zmin=-1, zmax=1,
                                   text=korelasi.round(2).values, texttemplate="%{text}",
                                   colorscale=[[0, BIRU], [0.5, "white"], [1, MERAH]]))
        tampilkan_grafik(rapikan_grafik(fig, 380, "Korelasi antarvariabel numerik"))


# ---------------- TAB 4: MODELING ----------------
with tab4:
    sub_modeling = st.segmented_control("Sub-bab modeling", ["Feature selection", "Perbandingan performa"],
                                        default="Feature selection", key="sub_modeling", label_visibility="collapsed")

    if sub_modeling == "Perbandingan performa":
        kiri, kanan = st.columns([1, 1.3])
        with kiri:
            st.dataframe(hasil_perbandingan.style.format("{:.3f}"), width="stretch")
            judul("Metrik yang ditampilkan")
            c1, c2, c3 = st.columns(3)
            kolom_cek = [c1, c2, c3, c1, c2, c3]
            metrik_dipilih = []
            for i in range(len(METRIK)):
                with kolom_cek[i]:
                    if st.checkbox(METRIK[i], value=True, key="cek_" + METRIK[i]):
                        metrik_dipilih.append(METRIK[i])
        with kanan:
            fig = go.Figure()
            for model in ["Regresi Logistik", "Random Forest"]:
                nilai = hasil_perbandingan.loc[model, metrik_dipilih]
                fig.add_trace(go.Bar(x=metrik_dipilih, y=nilai, name=model, marker_color=WARNA_MODEL[model],
                                     text=[tiga_desimal(x) for x in nilai], textposition="outside"))
            fig.update_layout(barmode="group", yaxis_range=[0, 1.1], xaxis_title="Metrik", yaxis_title="Nilai")
            tampilkan_grafik(rapikan_grafik(fig, 370, "Perbandingan Performa Model"))

    else:
        kontrol, grafik, tabel = st.columns([0.75, 1.4, 1.1])
        with kontrol:
            ukuran = st.selectbox("Ukuran importance", ["MeanDecreaseGini", "MeanDecreaseAccuracy"])
            jumlah_var = st.slider("Jumlah variabel ditampilkan", 3, 13, 8)
            st.caption("Model tetap memakai 8 variabel teratas menurut Mean Decrease Gini.")
        data_plot = importance_df.sort_values(ukuran, ascending=False).head(jumlah_var)
        data_plot = data_plot.sort_values(ukuran)
        warna_batang = []
        for v in data_plot["Variabel"]:
            if v in variabel_terpilih:
                warna_batang.append(UNGU)
            else:
                warna_batang.append("#c8c8c8")
        with grafik:
            fig = go.Figure(go.Bar(x=data_plot[ukuran], y=data_plot["Variabel"], orientation="h", marker_color=warna_batang))
            fig.update_layout(xaxis_title=ukuran)
            tampilkan_grafik(rapikan_grafik(fig, 360, "Feature Importance (ungu = dipakai model)"))
        with tabel:
            st.dataframe(importance_df.head(jumlah_var).style.format({"MeanDecreaseGini": "{:.3f}", "MeanDecreaseAccuracy": "{:.3f}"}), hide_index=True, width="stretch")
            rumus_tampil = rumus.replace("C(", "").replace(")", "")
            kotak_teks("Rumus model: <code>" + rumus_tampil + "</code>")


# ---------------- TAB 5: KESESUAIAN MODEL ----------------
with tab5:
    sub_kesesuaian = st.segmented_control("Sub-bab kesesuaian", ["Uji serentak", "Uji parsial", "Odds ratio", "Ringkasan"],
                                          default="Uji serentak", key="sub_kesesuaian", label_visibility="collapsed")

    if sub_kesesuaian == "Uji parsial":
        kiri, kanan = st.columns([1, 1.5])
        with kiri:
            kotak_teks("<b>Hipotesis</b><br>H₀: βⱼ = 0 (prediktor ke-j tidak berpengaruh)<br>H₁: βⱼ ≠ 0<br>"
                       "<b>Statistik uji:</b> W = (β̂ⱼ / SE)² ~ χ²(1)<br>Tolak H₀ jika p-value &lt; 0,05")
            prediktor = st.selectbox("Pilih prediktor", list(tabel_parameter.index))
            baris = tabel_parameter.loc[prediktor]
            if baris["p-value"] < 0.05:
                keputusan = "Tolak H₀, berpengaruh signifikan."
                jenis_kotak = "box-hijau"
            else:
                keputusan = "Gagal tolak H₀, tidak signifikan."
                jenis_kotak = "box-jingga"
            kotak_teks("<b>" + prediktor + "</b><br>B = " + str(round(baris["B"], 4)) + ", SE = " + str(round(baris["SE"], 4))
                       + ", W = " + str(round(baris["Wald"], 3)) + ", p-value = " + str(round(baris["p-value"], 4))
                       + "<br><b>Keputusan:</b> " + keputusan, jenis_kotak)
        with kanan:
            data_plot = tabel_parameter.sort_values("Wald")
            warna_batang = []
            for p in data_plot["p-value"]:
                if p < 0.05:
                    warna_batang.append(HIJAU)
                else:
                    warna_batang.append("#c8c8c8")
            fig = go.Figure(go.Bar(x=data_plot["Wald"], y=data_plot.index, orientation="h", marker_color=warna_batang))
            fig.add_vline(x=stats.chi2.ppf(0.95, 1), line_dash="dash", line_color=MERAH, annotation_text="χ² tabel = 3,84")
            tampilkan_grafik(rapikan_grafik(fig, 375, "Statistik uji parsial (hijau = signifikan)"))

    elif sub_kesesuaian == "Odds ratio":
        kiri, kanan = st.columns([1.5, 1])
        data_plot = tabel_parameter.sort_values("OR")
        with kiri:
            warna_titik = []
            for p in data_plot["p-value"]:
                if p < 0.05:
                    warna_titik.append(MERAH)
                else:
                    warna_titik.append("#aaaaaa")
            fig = go.Figure(go.Scatter(
                x=data_plot["OR"], y=data_plot.index, mode="markers", marker=dict(size=12, color=warna_titik),
                error_x=dict(type="data", symmetric=False, array=data_plot["OR atas"] - data_plot["OR"],
                             arrayminus=data_plot["OR"] - data_plot["OR bawah"], color="#bbbbbb")))
            fig.add_vline(x=1, line_dash="dash", line_color=UNGU)
            fig.update_xaxes(type="log", title="Odds ratio (skala log) dan IK 95%")
            tampilkan_grafik(rapikan_grafik(fig, 375, "Odds ratio (merah = signifikan)"))
        with kanan:
            prediktor = st.selectbox("Pilih prediktor untuk ditafsirkan", list(data_plot.index[::-1]))
            baris = tabel_parameter.loc[prediktor]
            nilai_or = str(round(baris["OR"], 3))
            if ":" in prediktor:
                variabel = prediktor.split(":")[0]
                teks = ("Pasien dengan <b>" + prediktor + "</b> memiliki odds risiko tinggi <b>" + nilai_or
                        + " kali</b> dibandingkan pasien dengan kategori acuan <b>" + KATEGORI_ACUAN[variabel] + "</b>")
            else:
                teks = "Setiap kenaikan satu satuan <b>" + prediktor + "</b> mengalikan odds risiko tinggi sebesar <b>" + nilai_or + "</b>"
            teks = teks + ", dengan prediktor lain dianggap tetap.<br>IK 95%: " + str(round(baris["OR bawah"], 3)) + " – " + str(round(baris["OR atas"], 3))
            if baris["p-value"] < 0.05:
                kotak_teks(teks + "<br>Signifikan karena IK tidak memuat 1.", "box-hijau")
            else:
                kotak_teks(teks + "<br>Tidak signifikan karena IK memuat 1.", "box-jingga")

    elif sub_kesesuaian == "Ringkasan":
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            kotak_angka("Uji serentak G", tiga_desimal(G), UNGU)
        with k2:
            kotak_angka("R² Nagelkerke", tiga_desimal(r2_nagelkerke), BIRU)
        with k3:
            jumlah_sig = int((tabel_parameter["p-value"] < 0.05).sum())
            kotak_angka("Prediktor signifikan", str(jumlah_sig) + " dari " + str(len(tabel_parameter)), HIJAU)
        with k4:
            kotak_angka("AIC", round(model_lr.aic, 2), JINGGA)
        with k5:
            kotak_angka("Deviance residual", round(model_lr.deviance, 2), MERAH)
        st.dataframe(tabel_parameter[["B", "SE", "Wald", "p-value", "OR"]].style.format("{:.4f}"), height=310, width="stretch")

    else:  # Uji serentak
        kiri, kanan = st.columns([1, 1.2])
        with kiri:
            kotak_teks("<b>Hipotesis</b><br>H₀: β₁ = β₂ = … = β₁₃ = 0 (tidak ada prediktor yang berpengaruh)<br>"
                       "H₁: minimal ada satu βⱼ ≠ 0<br><b>Statistik uji:</b> G = −2 ln(L₀ / L₁) ~ χ²(db = " + str(db_G) + ")")
            k1, k2, k3 = st.columns(3)
            with k1:
                kotak_angka("G", tiga_desimal(G), UNGU)
            with k2:
                kotak_angka("χ² tabel", tiga_desimal(chi_tabel), BIRU)
            with k3:
                kotak_angka("p-value", "{:.2e}".format(p_G), MERAH)
            kotak_teks("<b>Keputusan:</b> G = " + str(tiga_desimal(G)) + " > χ² tabel sehingga H₀ ditolak. Minimal ada satu "
                       "prediktor yang berpengaruh signifikan terhadap risiko serangan jantung.", "box-hijau")
        with kanan:
            k1, k2, k3 = st.columns(3)
            with k1:
                kotak_angka("R² McFadden", tiga_desimal(r2_mcfadden), UNGU)
            with k2:
                kotak_angka("R² Cox–Snell", tiga_desimal(r2_coxsnell), BIRU)
            with k3:
                kotak_angka("R² Nagelkerke", tiga_desimal(r2_nagelkerke), HIJAU)
            x = np.linspace(0, G * 1.1, 400)
            fig = go.Figure(go.Scatter(x=x, y=stats.chi2.pdf(x, db_G), fill="tozeroy", line_color=BIRU))
            fig.add_vline(x=chi_tabel, line_dash="dash", line_color=JINGGA, annotation_text="χ² tabel")
            fig.add_vline(x=G, line_color=MERAH, line_width=3, annotation_text="G = " + str(round(G, 1)))
            tampilkan_grafik(rapikan_grafik(fig, 300, "Posisi statistik G pada distribusi χ²"))


# ---------------- TAB 6: KINERJA DAN PERBANDINGAN ----------------
with tab6:
    pilih_sub, pilih_ambang = st.columns([1, 2])
    with pilih_sub:
        sub_kinerja = st.segmented_control("Sub-bab kinerja", ["Matriks konfusi", "Kurva ROC"],
                                           default="Matriks konfusi", key="sub_kinerja", label_visibility="collapsed")
    with pilih_ambang:
        ambang = st.slider("Ambang klasifikasi (bawaan 0,5 sesuai output R)", 0.1, 0.9, 0.5, 0.05)

    if sub_kinerja == "Kurva ROC":
        kiri, kanan = st.columns([1.5, 1])
        with kiri:
            fig = go.Figure()
            daftar_model = [("Regresi Logistik", prob_lr, UNGU), ("Random Forest", prob_rf, JINGGA)]
            for nama, prob, warna in daftar_model:
                fpr, tpr, batas = roc_curve(y_uji, prob)
                hasil = evaluasi(prob, ambang)
                fig.add_trace(go.Scatter(x=fpr, y=tpr, name=nama + " (AUC " + str(tiga_desimal(hasil["AUC"])) + ")",
                                         line=dict(color=warna, width=3)))
                fig.add_trace(go.Scatter(x=[1 - hasil["Specificity"]], y=[hasil["Recall"]], mode="markers", showlegend=False,
                                         marker=dict(size=14, color=warna, line=dict(width=2, color="white"))))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="#bbbbbb"), showlegend=False))
            fig.update_layout(xaxis_title="1 − Specificity", yaxis_title="Sensitivity (Recall)")
            tampilkan_grafik(rapikan_grafik(fig, 340))
        with kanan:
            kotak_teks("Kurva ROC menggambarkan sensitivitas dan 1 − spesifisitas pada semua ambang. Titik pada kurva "
                       "menunjukkan posisi ambang yang dipilih. Semakin dekat kurva ke pojok kiri atas, semakin baik model.")
            kotak_angka("AUC Regresi Logistik", tiga_desimal(eval_lr["AUC"]), UNGU)
            kotak_angka("AUC Random Forest", tiga_desimal(eval_rf["AUC"]), JINGGA)
            kotak_teks("AUC kedua model berada pada rentang 0,8–0,9 sehingga keduanya tergolong baik. "
                       "Regresi logistik memiliki AUC sedikit lebih tinggi.", "box-hijau")

    else:  # Matriks konfusi
        kiri, kanan = st.columns(2)
        daftar = [(kiri, "Regresi Logistik", prob_lr, UNGU), (kanan, "Random Forest", prob_rf, JINGGA)]
        for kolom, nama, prob, warna in daftar:
            hasil = evaluasi(prob, ambang)
            with kolom:
                matriks = [[hasil["TN"], hasil["FP"]], [hasil["FN"], hasil["TP"]]]
                fig = go.Figure(go.Heatmap(z=matriks, x=["Tidak", "Ya"], y=["Tidak", "Ya"], text=matriks,
                                           texttemplate="%{text}", textfont=dict(size=24, color="#2d3436"),
                                           colorscale=[[0, "#f3f0ff"], [1, warna]], showscale=False))
                fig.update_yaxes(autorange="reversed", title="Aktual")
                fig.update_xaxes(title="Prediksi")
                tampilkan_grafik(rapikan_grafik(fig, 210, "Confusion Matrix " + nama))
                m1, m2, m3 = st.columns(3)
                with m1:
                    kotak_angka("Accuracy", tiga_desimal(hasil["Accuracy"]), UNGU)
                    kotak_angka("Specificity", tiga_desimal(hasil["Specificity"]), HIJAU)
                with m2:
                    kotak_angka("Precision", tiga_desimal(hasil["Precision"]), BIRU)
                    kotak_angka("F1_Score", tiga_desimal(hasil["F1_Score"]), JINGGA)
                with m3:
                    kotak_angka("Recall", tiga_desimal(hasil["Recall"]), MERAH)
                    kotak_angka("AUC", tiga_desimal(hasil["AUC"]), ABU)


# ---------------- TAB 7: SATURASI OKSIGEN ----------------
with tab7:
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kotak_angka("Jumlah Data", len(s), UNGU)
    with k2:
        kotak_angka("Rata-rata", round(s.mean(), 2), MERAH)
    with k3:
        kotak_angka("Median", round(s.median(), 2), HIJAU)
    with k4:
        kotak_angka("Standar Deviasi", round(s.std(), 2), JINGGA)

    c1, c2, c3, c4 = st.columns([0.8, 1.6, 0.8, 0.6])
    with c1:
        st.dataframe(summary_spo2.style.format({"Nilai": "{:.3f}"}), hide_index=True, width="stretch")
    with c2:
        a, b = st.columns([1.3, 1])
        with a:
            jumlah_kelas = st.slider("Jumlah kelas histogram", 5, 40, 20)
        with b:
            st.write("")
            garis_rata = st.checkbox("Tampilkan garis rata-rata", value=True)
        fig = go.Figure(go.Histogram(x=s, nbinsx=jumlah_kelas, marker_color=UNGU, opacity=0.85))
        if garis_rata:
            fig.add_vline(x=s.mean(), line_dash="dash", line_color=MERAH, line_width=2)
        fig.update_layout(xaxis_title="Saturasi Oksigen (%)", yaxis_title="Frekuensi")
        tampilkan_grafik(rapikan_grafik(fig, 250, "Distribusi Saturasi Oksigen"))
    with c3:
        fig = go.Figure(go.Box(y=s, name="", marker_color=UNGU, fillcolor="#a29bfe"))
        fig.update_layout(yaxis_title="Saturasi Oksigen (%)")
        tampilkan_grafik(rapikan_grafik(fig, 325, "Boxplot SpO₂"))
    with c4:
        data_spo2 = spo2.copy()
        data_spo2.index = range(1, len(data_spo2) + 1)
        st.dataframe(data_spo2, height=325, width="stretch")


# ---------------- TAB 8: PREDIKSI ----------------
with tab8:
    kiri, kanan = st.columns([1.2, 1])
    with kiri:
        judul("Input karakteristik")
        a, b, c = st.columns(3)
        with a:
            age = st.number_input("Usia (tahun)", 1, 100, 54)
            thalachh = st.number_input("Denyut jantung maks.", 60, 220, 150)
            cp = st.selectbox("Tipe nyeri dada", [0, 1, 2, 3], format_func=PILIHAN["cp"].get)
            exng = st.selectbox("Angina akibat olahraga", [0, 1], format_func=PILIHAN["exng"].get)
            thall = st.selectbox("Hasil uji thalium", [1, 2, 3], format_func=PILIHAN["thall"].get)
        with b:
            trtbps = st.number_input("Tekanan darah (mm Hg)", 50, 250, 130)
            oldpeak = st.number_input("Oldpeak (mm)", 0.0, 7.0, 1.0, 0.1)
            fbs = st.selectbox("Gula darah puasa", [0, 1], format_func=PILIHAN["fbs"].get)
            slp = st.selectbox("Kemiringan segmen ST", [0, 1, 2], format_func=PILIHAN["slp"].get)
            pilihan_model = st.selectbox("Pilih model", ["Regresi Logistik", "Random Forest"])
        with c:
            chol = st.number_input("Kolesterol (mg/dl)", 100, 600, 240)
            sex = st.selectbox("Jenis kelamin", [0, 1], format_func=PILIHAN["sex"].get)
            restecg = st.selectbox("Hasil EKG istirahat", [0, 1, 2], format_func=PILIHAN["restecg"].get)
            caa = st.selectbox("Jumlah pembuluh darah", [0, 1, 2, 3], format_func=PILIHAN["caa"].get)
            st.write("")
            tombol = st.button("Lakukan Prediksi", type="primary", width="stretch")

    if tombol:
        data_baru = pd.DataFrame({
            "age": [age], "sex": [sex], "cp": [cp], "trtbps": [trtbps], "chol": [chol], "fbs": [fbs],
            "restecg": [restecg], "thalachh": [thalachh], "exng": [exng], "oldpeak": [oldpeak],
            "slp": [slp], "caa": [caa], "thall": [thall]})
        if pilihan_model == "Regresi Logistik":
            peluang = float(model_lr.predict(data_baru).iloc[0])
        else:
            peluang = float(model_rf.predict_proba(data_baru[variabel_terpilih])[0, 1])
        st.session_state["peluang"] = peluang
        st.session_state["model"] = pilihan_model

    with kanan:
        judul("Hasil prediksi")
        if "peluang" in st.session_state:
            peluang = st.session_state["peluang"]
            h1, h2 = st.columns(2)
            with h1:
                if peluang >= 0.5:
                    kotak_angka("Kategori Hasil", "⚠️ Risiko tinggi", MERAH)
                else:
                    kotak_angka("Kategori Hasil", "✅ Risiko rendah", HIJAU)
            with h2:
                kotak_angka("Probabilitas · " + st.session_state["model"], str(round(peluang * 100, 2)) + "%", UNGU)

            if peluang >= 0.5:
                warna_jarum = MERAH
            else:
                warna_jarum = HIJAU
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=peluang * 100, number={"suffix": "%", "font": {"size": 34}},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": warna_jarum},
                       "steps": [{"range": [0, 50], "color": "#d1f2eb"}, {"range": [50, 100], "color": "#ffe0e6"}],
                       "threshold": {"line": {"color": UNGU, "width": 4}, "value": 50}}))
            fig.update_layout(height=230, margin=dict(l=30, r=30, t=20, b=10), paper_bgcolor="rgba(0,0,0,0)")
            tampilkan_grafik(fig)
        else:
            kotak_angka("Kategori Hasil", "Klik tombol Lakukan Prediksi", "#b2bec3")
        st.markdown('<p class="catatan">Hasil klasifikasi merupakan keluaran model penelitian dan bukan diagnosis medis.</p>',
                    unsafe_allow_html=True)
