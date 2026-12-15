"""
UAS Machine Learning - Aplikasi Streamlit: Adult Census Income
EDA standar -> mitigasi 10 masalah kritis EDA -> modeling & metrik -> prediksi.
"""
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
sns.set_theme(style="whitegrid")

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
        import io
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
st.sidebar.title("📊 Adult Census Income")
st.sidebar.caption("UAS Machine Learning - Universitas Pamulang")
upload = st.sidebar.file_uploader("Opsional: unggah CSV sendiri", type="csv")
df, sumber = muat_data(upload.getvalue() if upload else None)
st.sidebar.success(f"Sumber data: {sumber}")
st.sidebar.write(f"**{df.shape[0]:,}** baris | **{df.shape[1]-1}** kolom")

num_all = [c for c in df.select_dtypes(include=np.number).columns if c != "target"]
cat_all = [c for c in df.select_dtypes(exclude=np.number).columns if c != "income"]

st.title("Prediksi Pendapatan: Adult Census Income")
st.write("Aplikasi ini memprediksi apakah pendapatan tahunan seseorang **> 50K USD** "
         "berdasarkan atribut demografis dan pekerjaan, mulai dari EDA, mitigasi "
         "10 masalah kritis EDA, evaluasi model, hingga prediksi interaktif.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📁 Data", "🔎 EDA", "🛠️ Mitigasi Masalah EDA", "🤖 Model & Metrik", "🎯 Prediksi"])

# ------------------------------------------------------------------ TAB 1
with tab1:
    st.subheader("Cuplikan Data")
    st.dataframe(df.drop(columns="target").head(50), use_container_width=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", f"{len(df):,}")
    c2.metric("Jumlah fitur", len(df.columns) - 2)
    c3.metric("Proporsi >50K", f"{df['target'].mean():.2%}")
    st.subheader("Statistik Deskriptif")
    st.dataframe(df[num_all].describe().T.round(2), use_container_width=True)
    st.subheader("Missing Value")
    mv = df.drop(columns="target").isna().sum()
    mv = mv[mv > 0].rename("jumlah").to_frame()
    mv["persen"] = (mv["jumlah"] / len(df) * 100).round(2)
    if mv.empty:
        st.info("Tidak ada missing value.")
    else:
        st.dataframe(mv, use_container_width=True)

# ------------------------------------------------------------------ TAB 2
with tab2:
    st.subheader("Distribusi Target")
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.countplot(data=df, x="income", ax=ax)
    for p in ax.patches:
        ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    st.pyplot(fig)
    st.caption("Kelas tidak seimbang: kelas <=50K jauh lebih banyak.")

    a, b = st.columns(2)
    with a:
        st.subheader("Fitur Numerik")
        fn = st.selectbox("Pilih fitur numerik", num_all, key="eda_num")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.histplot(data=df, x=fn, hue="income", bins=40, stat="density",
                     common_norm=False, element="step", ax=ax)
        st.pyplot(fig)
        st.write(f"Skewness **{fn}**: {df[fn].skew():.3f}")
    with b:
        st.subheader("Fitur Kategorikal")
        fc = st.selectbox("Pilih fitur kategorikal", cat_all, key="eda_cat")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.countplot(data=df, y=fc, hue="income",
                      order=df[fc].value_counts().index, ax=ax)
        st.pyplot(fig)

    st.subheader("Korelasi Fitur Numerik")
    metode = st.radio("Metode korelasi", ["pearson", "spearman"], horizontal=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.heatmap(df[num_all + ["target"]].corr(method=metode), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax)
    st.pyplot(fig)

    st.subheader("Boxplot Fitur terhadap Pendapatan")
    fb = st.selectbox("Fitur", num_all, key="box")
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.boxplot(data=df, x="income", y=fb, ax=ax)
    st.pyplot(fig)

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
        sns.histplot(df["capital-gain"], bins=50, ax=ax[0]).set_title("capital-gain asli")
        sns.histplot(np.log1p(df["capital-gain"]), bins=50, ax=ax[1]).set_title("log1p(capital-gain)")
        plt.tight_layout()
        st.pyplot(fig)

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
        st.write(f"Outlier Z-score klasik (|z|>3) pada seluruh data: **{(z>3).sum()}**")
        st.write(f"Outlier Modified Z-score (>3.5) pada nilai positif saja: "
                 f"**{(mz>3.5).sum()}** (MAD seluruh data = "
                 f"{np.median(np.abs(v-np.median(v))):.1f}, sehingga nilai nol dipisah).")

    with st.expander("9. Subpopulasi tersembunyi"):
        st.write(f"Mean global hours-per-week: **{df['hours-per-week'].mean():.2f}**")
        g = st.selectbox("Kelompokkan berdasarkan", ["sex", "education", "marital-status",
                                                    "workclass", "race"], key="grp")
        st.dataframe(df.groupby(g)["hours-per-week"].agg(["count", "mean", "median"])
                     .sort_values("mean").round(2), use_container_width=True)
        fig, ax = plt.subplots(figsize=(8, 3))
        sns.histplot(data=df, x="hours-per-week", hue="income", stat="density",
                     common_norm=False, element="step", ax=ax)
        st.pyplot(fig)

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
    st.subheader("Konfigurasi Model")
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
        st.subheader(f"Hasil Evaluasi: {h['model']}")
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
            sns.heatmap(confusion_matrix(yte, pred), annot=True, fmt="d", cmap="Blues",
                        xticklabels=["<=50K", ">50K"], yticklabels=["<=50K", ">50K"], ax=ax)
            ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
            ax.set_title("Confusion Matrix")
            st.pyplot(fig)
        with r:
            fpr, tpr, _ = roc_curve(yte, prob)
            fig, ax = plt.subplots(figsize=(4.5, 3.6))
            ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(yte, prob):.3f}")
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
            ax.set_title("Kurva ROC"); ax.legend()
            st.pyplot(fig)
        st.text(classification_report(yte, pred, target_names=["<=50K", ">50K"]))
    else:
        st.info("Atur konfigurasi lalu klik **Latih & Evaluasi**.")

# ------------------------------------------------------------------ TAB 5
with tab5:
    st.subheader("Prediksi Pendapatan Individu")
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
        if st.button("Prediksi"):
            row = pd.DataFrame([inp])
            p = st.session_state["pipe"].predict_proba(row)[0, 1]
            if p >= 0.5:
                st.success(f"Prediksi: pendapatan **> 50K** (probabilitas {p:.1%})")
            else:
                st.warning(f"Prediksi: pendapatan **<= 50K** (probabilitas >50K = {p:.1%})")
        st.caption("Catatan: atribut sensitif (sex, race) berpotensi menimbulkan isu "
                   "fairness; model ini hanya untuk tujuan pembelajaran.")