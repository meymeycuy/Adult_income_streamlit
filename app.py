"""
UAS Machine Learning - Aplikasi Streamlit: Adult Census Income
EDA standar -> mitigasi 10 masalah kritis EDA -> modeling & metrik -> prediksi.
Versi dengan tampilan yang dipoles (custom CSS + tema grafik).
"""
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   RobustScaler, StandardScaler)
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Adult Census Income", page_icon="📊", layout="wide")

# ------------------------------------------------------------------ TEMA
INK = "#14213D"      # biru tinta (teks, sidebar)
AMBER = "#E09F3E"    # aksen utama (pendapatan >50K)
SLATE = "#5B6C8F"    # kelas <=50K
TEAL = "#1F8A8A"     # aksen sekunder
CORAL = "#D9534F"    # peringatan
PAPER = "#F5F6FA"
PALET = {"<=50K": SLATE, ">50K": AMBER}

sns.set_theme(style="white", rc={
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#D5D9E3", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": "#5A6378", "ytick.color": "#5A6378",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11,
    "grid.color": "#ECEEF4", "axes.grid": True, "axes.axisbelow": True,
    "font.size": 9.5,
})

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=DM+Sans:wght@400;500;600&display=swap');

html, body, [class*="css"], .stApp {{ font-family: 'DM Sans', sans-serif; }}
h1, h2, h3, h4 {{ font-family: 'Sora', sans-serif !important; color: {INK}; letter-spacing: -0.01em; }}
.stApp {{ background: {PAPER}; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }}

/* ---------- HERO ---------- */
.hero {{
  background: linear-gradient(120deg, {INK} 0%, #22386b 55%, #2f4f8f 100%);
  border-radius: 22px; padding: 2.2rem 2.4rem; margin-bottom: 1.4rem;
  position: relative; overflow: hidden; color: #fff;
  box-shadow: 0 14px 40px rgba(20,33,61,.22);
}}
.hero::after {{
  content: ""; position: absolute; right: -60px; top: -80px; width: 320px; height: 320px;
  border-radius: 50%; background: radial-gradient(circle, {AMBER}55 0%, transparent 70%);
}}
.hero h1 {{ color: #fff !important; font-size: 2.1rem; margin: 0 0 .45rem 0; }}
.hero p {{ color: #D6DDF0; font-size: 1.02rem; max-width: 760px; margin: 0 0 1rem 0; line-height: 1.55; }}
.chip {{
  display: inline-block; padding: .28rem .8rem; margin: 0 .4rem .3rem 0;
  border-radius: 999px; font-size: .8rem; font-weight: 500;
  background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22); color: #fff;
}}
.chip.gold {{ background: {AMBER}; border-color: {AMBER}; color: {INK}; font-weight: 600; }}

/* ---------- JUDUL SEKSI ---------- */
.sec {{ display: flex; align-items: center; gap: .7rem; margin: 1.6rem 0 .7rem 0; }}
.sec .bar {{ width: 5px; height: 26px; border-radius: 4px; background: linear-gradient({AMBER}, {TEAL}); }}
.sec h3 {{ margin: 0; font-size: 1.15rem; }}
.sec span {{ color: #6B7488; font-size: .9rem; margin-left: .2rem; }}

/* ---------- METRIC ---------- */
[data-testid="stMetric"] {{
  background: #fff; border-radius: 16px; padding: .95rem 1.1rem;
  border: 1px solid #E6E9F2; border-left: 5px solid {AMBER};
  box-shadow: 0 4px 16px rgba(20,33,61,.05);
}}
[data-testid="stMetricLabel"] p {{ color: #6B7488; font-weight: 500; font-size: .85rem; }}
[data-testid="stMetricValue"] {{ font-family: 'Sora', sans-serif; color: {INK}; font-size: 1.55rem; }}

/* ---------- TABS ---------- */
.stTabs [data-baseweb="tab-list"] {{
  gap: .35rem; background: #fff; padding: .35rem; border-radius: 14px;
  border: 1px solid #E6E9F2; box-shadow: 0 3px 12px rgba(20,33,61,.04);
}}
.stTabs [data-baseweb="tab"] {{
  height: 42px; border-radius: 10px; padding: 0 1.1rem; font-weight: 600; color: #5A6378;
}}
.stTabs [aria-selected="true"] {{ background: {INK}; color: #fff !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 1.1rem; }}

/* ---------- EXPANDER ---------- */
[data-testid="stExpander"] {{
  background: #fff; border: 1px solid #E6E9F2 !important; border-radius: 14px;
  box-shadow: 0 3px 12px rgba(20,33,61,.04); margin-bottom: .7rem;
}}
[data-testid="stExpander"] summary p {{ font-weight: 600; color: {INK}; }}

/* ---------- TOMBOL ---------- */
.stButton > button {{
  border-radius: 12px; font-weight: 600; padding: .55rem 1.3rem;
  border: 1px solid #CBD2E3; transition: all .15s ease;
}}
.stButton > button:hover {{ border-color: {AMBER}; color: {INK}; transform: translateY(-1px); }}
.stButton > button[kind="primary"] {{
  background: linear-gradient(120deg, {AMBER}, #f0b95f); color: {INK}; border: none;
  box-shadow: 0 6px 18px rgba(224,159,62,.38);
}}

/* ---------- TABEL & GRAFIK ---------- */
[data-testid="stDataFrame"] {{ border-radius: 14px; overflow: hidden; border: 1px solid #E6E9F2; }}
[data-testid="stImage"] img, .stPlotlyChart, [data-testid="stPyplot"] {{
  background: #fff; border-radius: 14px; border: 1px solid #E6E9F2; padding: .4rem;
}}
[data-testid="stAlert"] {{ border-radius: 12px; }}

/* ---------- SIDEBAR ---------- */
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {INK} 0%, #1b2d55 100%); }}
[data-testid="stSidebar"] * {{ color: #E8ECF8; }}
[data-testid="stSidebar"] h1 {{ color: #fff !important; font-size: 1.3rem; }}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {{
  background: rgba(255,255,255,.08); border: 1px dashed rgba(255,255,255,.35); border-radius: 12px;
}}
[data-testid="stSidebar"] [data-testid="stFileUploader"] button {{ color: {INK}; }}
[data-testid="stSidebar"] [data-testid="stAlert"] {{ background: rgba(31,138,138,.25); }}
.side-card {{
  background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.16);
  border-radius: 14px; padding: .8rem 1rem; margin-top: .6rem;
}}
.side-card b {{ font-family: 'Sora', sans-serif; font-size: 1.2rem; color: {AMBER}; }}

/* ---------- HASIL PREDIKSI ---------- */
.hasil {{
  border-radius: 18px; padding: 1.3rem 1.6rem; margin-top: 1rem; color: #fff;
  box-shadow: 0 10px 28px rgba(20,33,61,.18);
}}
.hasil.tinggi {{ background: linear-gradient(120deg, {TEAL}, #2bb0a0); }}
.hasil.rendah {{ background: linear-gradient(120deg, {INK}, {SLATE}); }}
.hasil h2 {{ color: #fff !important; margin: 0 0 .2rem 0; font-size: 1.5rem; }}
.hasil p {{ margin: 0; color: #EAF0FF; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def judul(teks: str, sub: str = ""):
    st.markdown(f'<div class="sec"><div class="bar"></div><h3>{teks}</h3>'
                f'<span>{sub}</span></div>', unsafe_allow_html=True)


def tampil(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
LOCAL_PATH = os.path.join(os.path.dirname(__file__), "data", "adult.csv")
UCI_COLS = ["age", "workclass", "fnlwgt", "education", "education-num",
            "marital-status", "occupation", "relationship", "race", "sex",
            "capital-gain", "capital-loss", "hours-per-week",
            "native-country", "income"]
SKEW_COLS = ["capital-gain", "capital-loss"]


# ------------------------------------------------------------------ DATA
def bersihkan(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().replace(".", "-").replace("_", "-") for c in df.columns]
    if "class" in df.columns and "income" not in df.columns:
        df = df.rename(columns={"class": "income"})
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip().replace({"?": np.nan, "nan": np.nan})
    df["income"] = df["income"].astype(str).str.strip().str.replace(".", "", regex=False)
    df = df[df["income"].isin(["<=50K", ">50K"])].reset_index(drop=True)
    df["target"] = (df["income"] == ">50K").astype(int)
    return df


@st.cache_data(show_spinner="Memuat dataset...")
def muat_data(file_bytes=None):
    if file_bytes is not None:
        return bersihkan(pd.read_csv(io.BytesIO(file_bytes))), "Upload pengguna"
    if os.path.exists(LOCAL_PATH):
        return bersihkan(pd.read_csv(LOCAL_PATH)), "data/adult.csv (repo)"
    try:
        raw = pd.read_csv(UCI_URL, header=None, names=UCI_COLS,
                          skipinitialspace=True, na_values="?")
        return bersihkan(raw.dropna(how="all")), "UCI Machine Learning Repository"
    except Exception:
        from sklearn.datasets import fetch_openml
        raw = fetch_openml("adult", version=2, as_frame=True).frame
        raw = raw.rename(columns={"class": "income"})
        return bersihkan(raw), "OpenML (adult v2)"


# ----------------------------------------------------------- PIPELINE
def buat_pipeline(model_name, num_cols, cat_cols, scaler_name, pakai_log,
                  balanced, params):
    scaler = RobustScaler() if scaler_name == "RobustScaler" else StandardScaler()
    skew = [c for c in SKEW_COLS if c in num_cols] if pakai_log else []
    biasa = [c for c in num_cols if c not in skew]
    steps = []
    if biasa:
        steps.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("sc", scaler)]), biasa))
    if skew:
        steps.append(("skew", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("sc", RobustScaler() if scaler_name == "RobustScaler" else StandardScaler()),
        ]), skew))
    if cat_cols:
        steps.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols))
    prep = ColumnTransformer(steps)
    cw = "balanced" if balanced else None
    if model_name == "Logistic Regression":
        model = LogisticRegression(max_iter=1000, class_weight=cw)
    elif model_name == "Decision Tree":
        model = DecisionTreeClassifier(max_depth=params["depth"], min_samples_leaf=20,
                                       class_weight=cw, random_state=42)
    else:
        model = RandomForestClassifier(n_estimators=params["trees"], max_depth=params["depth"],
                                       class_weight=cw, n_jobs=-1, random_state=42)
    return Pipeline([("prep", prep), ("model", model)])


def hitung_vif(data: pd.DataFrame) -> pd.DataFrame:
    hasil = []
    for c in data.columns:
        lain = data.drop(columns=[c])
        r2 = LinearRegression().fit(lain, data[c]).score(lain, data[c])
        hasil.append({"Fitur": c, "VIF": 1 / (1 - r2) if r2 < 1 else np.inf})
    return pd.DataFrame(hasil)


# --------------------------------------------------------------- SIDEBAR
st.sidebar.title("📊 Adult Census")
st.sidebar.caption("UAS Machine Learning · Universitas Pamulang")
upload = st.sidebar.file_uploader("Unggah CSV sendiri (opsional)", type="csv")
df, sumber = muat_data(upload.getvalue() if upload else None)
st.sidebar.success(f"Sumber: {sumber}")
st.sidebar.markdown(
    f'<div class="side-card">Baris data<br><b>{df.shape[0]:,}</b></div>'
    f'<div class="side-card">Jumlah kolom<br><b>{df.shape[1]-1}</b></div>',
    unsafe_allow_html=True)

num_all = [c for c in df.select_dtypes(include=np.number).columns if c != "target"]
cat_all = [c for c in df.select_dtypes(exclude=np.number).columns if c != "income"]

# ------------------------------------------------------------------ HERO
st.markdown(f"""
<div class="hero">
  <h1>Prediksi Pendapatan Tahunan</h1>
  <p>Apakah seseorang berpenghasilan di atas 50K USD? Jelajahi data sensus, uji 10 masalah
  kritis EDA beserta solusinya, bandingkan model, lalu coba prediksi sendiri.</p>
  <span class="chip gold">{len(df):,} responden</span>
  <span class="chip">{len(num_all)} fitur numerik</span>
  <span class="chip">{len(cat_all)} fitur kategorikal</span>
  <span class="chip">Proporsi &gt;50K: {df['target'].mean():.1%}</span>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📁 Data", "🔎 EDA", "🛠️ Mitigasi Masalah EDA", "🤖 Model & Metrik", "🎯 Prediksi"])

# ------------------------------------------------------------------ TAB 1
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", f"{len(df):,}")
    c2.metric("Jumlah fitur", len(df.columns) - 2)
    c3.metric("Proporsi >50K", f"{df['target'].mean():.2%}")
    judul("Cuplikan Data", "50 baris pertama")
    st.dataframe(df.drop(columns="target").head(50), use_container_width=True)
    judul("Statistik Deskriptif")
    st.dataframe(df[num_all].describe().T.round(2), use_container_width=True)
    judul("Missing Value")
    mv = df.drop(columns="target").isna().sum()
    mv = mv[mv > 0].rename("jumlah").to_frame()
    mv["persen"] = (mv["jumlah"] / len(df) * 100).round(2)
    if mv.empty:
        st.info("Tidak ada missing value.")
    else:
        st.dataframe(mv, use_container_width=True)

# ------------------------------------------------------------------ TAB 2
with tab2:
    judul("Distribusi Target", "kelas tidak seimbang")
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.countplot(data=df, x="income", hue="income", palette=PALET, legend=False,
                  order=["<=50K", ">50K"], ax=ax)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height()):,}",
                    (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontweight="bold")
    ax.set_xlabel(""); ax.set_ylabel("Jumlah")
    tampil(fig)
    st.caption("Kelas <=50K jauh lebih banyak, sehingga akurasi saja bisa menyesatkan.")

    a, b = st.columns(2)
    with a:
        judul("Fitur Numerik")
        fn = st.selectbox("Pilih fitur numerik", num_all, key="eda_num")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.histplot(data=df, x=fn, hue="income", palette=PALET, bins=40, stat="density",
                     common_norm=False, element="step", ax=ax)
        tampil(fig)
        st.write(f"Skewness **{fn}**: {df[fn].skew():.3f}")
    with b:
        judul("Fitur Kategorikal")
        fc = st.selectbox("Pilih fitur kategorikal", cat_all, key="eda_cat")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.countplot(data=df, y=fc, hue="income", palette=PALET,
                      order=df[fc].value_counts().index, ax=ax)
        tampil(fig)

    judul("Korelasi Fitur Numerik")
    metode = st.radio("Metode korelasi", ["pearson", "spearman"], horizontal=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.heatmap(df[num_all + ["target"]].corr(method=metode), annot=True, fmt=".2f",
                cmap=sns.diverging_palette(220, 40, as_cmap=True), center=0,
                linewidths=.5, linecolor="white", ax=ax)
    ax.grid(False)
    tampil(fig)

    judul("Boxplot Fitur terhadap Pendapatan")
    fb = st.selectbox("Fitur", num_all, key="box")
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.boxplot(data=df, x="income", y=fb, hue="income", palette=PALET, legend=False,
                order=["<=50K", ">50K"], ax=ax)
    tampil(fig)

# ------------------------------------------------------------------ TAB 3
with tab3:
    st.write("Demonstrasi sebelum vs. sesudah mitigasi dari masalah kritis EDA. "
             "Semua angka dihitung langsung dari dataset yang dimuat.")
    X_all = df.drop(columns=["income", "target"])
    y_all = df["target"]

    with st.expander("1. Data leakage saat preprocessing", expanded=True):
        if st.button("Jalankan perbandingan leakage"):
            Xb = X_all.copy()
            for c in num_all:
                Xb[c] = Xb[c].fillna(Xb[c].median())
            for c in cat_all:
                Xb[c] = Xb[c].fillna(Xb[c].mode().iloc[0])
            Xb = pd.get_dummies(Xb, drop_first=True)
            Xb[num_all] = StandardScaler().fit_transform(Xb[num_all])
            a1, a2, b1, b2 = train_test_split(Xb, y_all, test_size=0.2,
                                              random_state=42, stratify=y_all)
            acc_bad = accuracy_score(b2, LogisticRegression(max_iter=1000)
                                     .fit(a1, b1).predict(a2))
            a1, a2, b1, b2 = train_test_split(X_all, y_all, test_size=0.2,
                                              random_state=42, stratify=y_all)
            pipe = buat_pipeline("Logistic Regression", num_all, cat_all,
                                 "StandardScaler", False, False, {})
            acc_good = accuracy_score(b2, pipe.fit(a1, b1).predict(a2))
            c1, c2 = st.columns(2)
            c1.metric("Sebelum (preprocessing fit seluruh data)", f"{acc_bad:.4f}")
            c2.metric("Sesudah (Pipeline, fit data latih)", f"{acc_good:.4f}",
                      f"{acc_good-acc_bad:+.4f}")
            st.caption("Selisih skor tidak selalu besar; intinya evaluasi menjadi lebih independen.")

    with st.expander("2. Skewness fitur (log1p)"):
        rows = []
        for c in [x for x in SKEW_COLS + ["fnlwgt"] if x in df.columns]:
            rows.append({"Fitur": c, "Skew asli": df[c].skew(),
                         "Skew setelah StandardScaler":
                             pd.Series(StandardScaler().fit_transform(df[[c]]).ravel()).skew(),
                         "Skew setelah log1p": np.log1p(df[c].clip(lower=0)).skew()})
        st.dataframe(pd.DataFrame(rows).round(3), use_container_width=True)
        fig, ax = plt.subplots(1, 2, figsize=(9, 3))
        sns.histplot(df["capital-gain"], bins=50, color=SLATE, ax=ax[0]).set_title("capital-gain asli")
        sns.histplot(np.log1p(df["capital-gain"]), bins=50, color=AMBER,
                     ax=ax[1]).set_title("log1p(capital-gain)")
        tampil(fig)

    with st.expander("3. Listwise deletion (dropna)"):
        d = df.dropna()
        st.dataframe(pd.DataFrame({
            "Kondisi": ["Data asli", "Setelah dropna()"],
            "Jumlah baris": [len(df), len(d)],
            "Proporsi >50K": [df["target"].mean(), d["target"].mean()]}).round(4),
            use_container_width=True)
        st.caption(f"Baris terbuang: {len(df)-len(d):,}. Solusi: imputasi di dalam Pipeline.")

    with st.expander("4. Multikolinearitas (VIF)"):
        vif_cols = [c for c in num_all if c in df.columns]
        st.dataframe(hitung_vif(df[vif_cols].dropna().astype(float)).round(3),
                     use_container_width=True)
        st.caption("VIF > 5-10 mengindikasikan redundansi. Scaling tidak menurunkan VIF; "
                   "mitigasinya memilih/menggabungkan fitur (mis. pilih salah satu "
                   "antara education dan education-num).")

    with st.expander("5. Paradoks akurasi (class imbalance)"):
        a1, a2, b1, b2 = train_test_split(X_all, y_all, test_size=0.2,
                                          random_state=42, stratify=y_all)
        dummy = np.full(len(b2), b1.value_counts().idxmax())
        pipe = buat_pipeline("Logistic Regression", num_all, cat_all,
                             "StandardScaler", False, True, {}).fit(a1, b1)
        p = pipe.predict(a2)
        st.dataframe(pd.DataFrame({
            "Model": ["Dummy (tebak mayoritas)", "LogReg class_weight=balanced"],
            "Accuracy": [accuracy_score(b2, dummy), accuracy_score(b2, p)],
            "Recall >50K": [recall_score(b2, dummy), recall_score(b2, p)],
            "Macro F1": [f1_score(b2, dummy, average="macro"), f1_score(b2, p, average="macro")],
        }).round(4), use_container_width=True)

    with st.expander("6. Pearson vs Spearman vs Mutual Information"):
        from sklearn.feature_selection import mutual_info_classif
        Xn = df[num_all].fillna(df[num_all].median())
        hasil = pd.DataFrame({
            "Point-biserial": Xn.apply(lambda c: abs(stats.pointbiserialr(y_all, c)[0])),
            "Spearman": Xn.apply(lambda c: abs(stats.spearmanr(c, y_all)[0])),
            "Mutual Information": pd.Series(
                mutual_info_classif(Xn, y_all, random_state=42), index=Xn.columns)})
        st.dataframe(hasil.sort_values("Mutual Information", ascending=False).round(4),
                     use_container_width=True)

    with st.expander("7. ID / fitur berkardinalitas tinggi"):
        tmp = df[["age", "hours-per-week", "education-num", "target"]].copy()
        tmp["row_id_sintetis"] = np.arange(len(tmp))
        st.write(f"Uniqueness ratio row_id_sintetis: "
                 f"{tmp['row_id_sintetis'].nunique()/len(tmp):.3f}")
        f_bad = ["row_id_sintetis", "age", "hours-per-week", "education-num"]
        f_good = ["age", "hours-per-week", "education-num"]
        res = []
        for nama, fs in [("Dengan ID buatan", f_bad), ("Tanpa ID", f_good)]:
            a1, a2, b1, b2 = train_test_split(tmp[fs], tmp["target"], test_size=0.2,
                                              random_state=42, stratify=tmp["target"])
            t = DecisionTreeClassifier(random_state=42).fit(a1, b1)
            res.append({"Skenario": nama, "Akurasi latih": t.score(a1, b1),
                        "Akurasi uji": t.score(a2, b2)})
        st.dataframe(pd.DataFrame(res).round(4), use_container_width=True)
        st.caption("ID buatan membuat pohon menghafal data latih (overfitting).")

    with st.expander("8. Masking effect: Z-score vs Modified Z-score"):
        v = pd.concat([df["capital-gain"].astype(float), pd.Series([1_000_000.0])],
                      ignore_index=True)
        z = np.abs(stats.zscore(v))
        pos = v[v > 0]
        med = np.median(pos)
        mad = np.median(np.abs(pos - med))
        mz = 0.6745 * np.abs(pos - med) / mad if mad else pd.Series(dtype=float)
        k1, k2 = st.columns(2)
        k1.metric("Outlier Z-score klasik (|z|>3)", f"{(z>3).sum()}")
        k2.metric("Outlier Modified Z-score (>3.5)", f"{(mz>3.5).sum()}")
        st.caption(f"Modified Z-score dihitung pada nilai positif saja (MAD seluruh data = "
                   f"{np.median(np.abs(v-np.median(v))):.1f}, sehingga nilai nol dipisah).")

    with st.expander("9. Subpopulasi tersembunyi"):
        st.write(f"Mean global hours-per-week: **{df['hours-per-week'].mean():.2f}**")
        g = st.selectbox("Kelompokkan berdasarkan", ["sex", "education", "marital-status",
                                                    "workclass", "race"], key="grp")
        st.dataframe(df.groupby(g)["hours-per-week"].agg(["count", "mean", "median"])
                     .sort_values("mean").round(2), use_container_width=True)
        fig, ax = plt.subplots(figsize=(8, 3))
        sns.histplot(data=df, x="hours-per-week", hue="income", palette=PALET,
                     stat="density", common_norm=False, element="step", ax=ax)
        tampil(fig)

    with st.expander("10. Outlier valid (IQR)"):
        col = "hours-per-week"
        q1, q3 = df[col].quantile([.25, .75])
        iqr = q3 - q1
        m = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
        st.dataframe(pd.DataFrame({
            "Kelompok": ["Populasi", "Outlier hours-per-week"],
            "Jumlah": [len(df), int(m.sum())],
            "Proporsi >50K": [df["target"].mean(), df.loc[m, "target"].mean()]}).round(4),
            use_container_width=True)
        st.caption(f"Menghapus outlier membuang {m.sum():,} responden yang sah. "
                   "Lebih baik pertahankan dan gunakan RobustScaler/log1p.")

# ------------------------------------------------------------------ TAB 4
with tab4:
    judul("Konfigurasi Model", "atur lalu latih")
    c1, c2, c3 = st.columns(3)
    model_name = c1.selectbox("Algoritma", ["Logistic Regression", "Decision Tree",
                                            "Random Forest"])
    test_size = c2.slider("Ukuran data uji", 0.1, 0.4, 0.2, 0.05)
    scaler_name = c3.selectbox("Scaler", ["StandardScaler", "RobustScaler"])
    d1, d2, d3 = st.columns(3)
    pakai_log = d1.checkbox("log1p pada capital-gain/loss", True)
    balanced = d2.checkbox("class_weight = balanced", True)
    buang_fnlwgt = d3.checkbox("Buang fnlwgt (bobot survei)", True)
    buang_edu = st.checkbox("Buang 'education' (redundan dengan education-num)", True)
    params = {}
    if model_name == "Decision Tree":
        params["depth"] = st.slider("max_depth", 2, 20, 8)
    elif model_name == "Random Forest":
        params["trees"] = st.slider("n_estimators", 50, 300, 150, 50)
        params["depth"] = st.slider("max_depth", 4, 30, 14)

    drop = ["income", "target"]
    if buang_fnlwgt: drop.append("fnlwgt")
    if buang_edu: drop.append("education")
    X = df.drop(columns=[c for c in drop if c in df.columns])
    y = df["target"]
    nc = [c for c in num_all if c in X.columns]
    cc = [c for c in cat_all if c in X.columns]

    if st.button("🚀 Latih & Evaluasi", type="primary"):
        with st.spinner("Melatih model..."):
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size,
                                                  random_state=42, stratify=y)
            pipe = buat_pipeline(model_name, nc, cc, scaler_name, pakai_log,
                                 balanced, params).fit(Xtr, ytr)
            pred = pipe.predict(Xte)
            prob = pipe.predict_proba(Xte)[:, 1]
            cv = cross_val_score(buat_pipeline(model_name, nc, cc, scaler_name,
                                               pakai_log, balanced, params),
                                 X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                                 scoring="f1_macro", n_jobs=1)
        st.session_state.update(pipe=pipe, fitur=list(X.columns), nc=nc, cc=cc)
        st.session_state["hasil"] = dict(
            yte=yte, pred=pred, prob=prob, cv=cv,
            tr_acc=pipe.score(Xtr, ytr), model=model_name)

    h = st.session_state.get("hasil")
    if h:
        yte, pred, prob = h["yte"], h["pred"], h["prob"]
        judul(f"Hasil Evaluasi: {h['model']}")
        m = st.columns(6)
        m[0].metric("Accuracy", f"{accuracy_score(yte, pred):.4f}")
        m[1].metric("Precision >50K", f"{precision_score(yte, pred):.4f}")
        m[2].metric("Recall >50K", f"{recall_score(yte, pred):.4f}")
        m[3].metric("F1 >50K", f"{f1_score(yte, pred):.4f}")
        m[4].metric("Macro F1", f"{f1_score(yte, pred, average='macro'):.4f}")
        m[5].metric("ROC-AUC", f"{roc_auc_score(yte, prob):.4f}")
        st.write(f"Akurasi latih: **{h['tr_acc']:.4f}** | "
                 f"CV 5-fold Macro F1: **{h['cv'].mean():.4f} ± {h['cv'].std():.4f}**")

        l, r = st.columns(2)
        with l:
            fig, ax = plt.subplots(figsize=(4.5, 3.6))
            sns.heatmap(confusion_matrix(yte, pred), annot=True, fmt="d",
                        cmap=sns.light_palette(INK, as_cmap=True), cbar=False,
                        linewidths=2, linecolor="white",
                        xticklabels=["<=50K", ">50K"], yticklabels=["<=50K", ">50K"], ax=ax)
            ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
            ax.set_title("Confusion Matrix"); ax.grid(False)
            tampil(fig)
        with r:
            fpr, tpr, _ = roc_curve(yte, prob)
            fig, ax = plt.subplots(figsize=(4.5, 3.6))
            ax.plot(fpr, tpr, color=AMBER, lw=2.5, label=f"AUC = {roc_auc_score(yte, prob):.3f}")
            ax.fill_between(fpr, tpr, alpha=.15, color=AMBER)
            ax.plot([0, 1], [0, 1], "--", color="#9AA3B8")
            ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
            ax.set_title("Kurva ROC"); ax.legend(frameon=False)
            tampil(fig)
        judul("Classification Report")
        st.code(classification_report(yte, pred, target_names=["<=50K", ">50K"]),
                language=None)
    else:
        st.info("Atur konfigurasi lalu klik **Latih & Evaluasi**.")

# ------------------------------------------------------------------ TAB 5
with tab5:
    judul("Prediksi Pendapatan Individu", "isi profil lalu klik Prediksi")
    if "pipe" not in st.session_state:
        st.info("Latih model terlebih dahulu di tab **Model & Metrik**.")
    else:
        inp = {}
        cols = st.columns(3)
        for i, f in enumerate(st.session_state["fitur"]):
            with cols[i % 3]:
                if f in st.session_state["nc"]:
                    lo, hi = float(df[f].min()), float(df[f].max())
                    inp[f] = st.number_input(f, lo, hi, float(df[f].median()))
                else:
                    opsi = sorted(df[f].dropna().unique())
                    inp[f] = st.selectbox(f, opsi, index=opsi.index(df[f].mode()[0]))
        if st.button("Prediksi", type="primary"):
            row = pd.DataFrame([inp])
            p = st.session_state["pipe"].predict_proba(row)[0, 1]
            if p >= 0.5:
                st.markdown(f'<div class="hasil tinggi"><h2>Pendapatan &gt; 50K</h2>'
                            f'<p>Probabilitas &gt;50K: {p:.1%}</p></div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="hasil rendah"><h2>Pendapatan &le; 50K</h2>'
                            f'<p>Probabilitas &gt;50K: {p:.1%}</p></div>',
                            unsafe_allow_html=True)
            st.progress(float(p))
        st.caption("Catatan: atribut sensitif (sex, race) berpotensi menimbulkan isu "
                   "fairness; model ini hanya untuk tujuan pembelajaran.")