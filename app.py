import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report)
from sklearn.feature_selection import mutual_info_classif

st.set_page_config(page_title="Adult Income EDA & ML", page_icon="📊", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.6rem}
[data-testid="stMetric"]{background:#fff;border:1px solid #e8edf5;padding:12px;border-radius:12px}
.hero{padding:1.3rem 1.5rem;border-radius:16px;background:linear-gradient(120deg,#102a43,#176b87);color:white}
.hero p{color:#e4f2f7}
</style>
<div class="hero"><h1>Adult Census Income · EDA & ML Studio</h1>
<p>Eksplorasi data · Audit 10 masalah EDA · Klasifikasi · Evaluasi metrik · Fairness</p></div>
""", unsafe_allow_html=True)

COLS=["age","workclass","fnlwgt","education","education-num","marital-status","occupation",
"relationship","race","sex","capital-gain","capital-loss","hours-per-week","native-country","income"]
URL="https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

@st.cache_data
def load_uci():
    return pd.read_csv(URL,header=None,names=COLS,skipinitialspace=True,na_values="?",comment="|").dropna(how="all")

def prep_data(raw):
    d=raw.copy()
    d.columns=[str(c).strip().lower().replace("_","-") for c in d.columns]
    if "income" not in d and d.shape[1]==15: d.columns=COLS
    if "income" not in d:
        t=next((c for c in d.columns if c in ["target","label","class"]),None)
        if t is None: raise ValueError("Kolom target 'income' atau 'target' tidak ditemukan.")
        d=d.rename(columns={t:"income"})
    lab=d.income.astype(str).str.strip().str.replace(".","",regex=False)
    if set(lab.dropna().unique()).issubset({"0","1"}):
        d["target"]=pd.to_numeric(lab,errors="coerce")
        d["income"]=d.target.map({0:"<=50K",1:">50K"})
    else:
        d["income"]=lab
        d["target"]=lab.isin([">50K",">50k","1","yes","high"]).astype(int)
    d=d.dropna(subset=["target"]).copy()
    d["target"]=d.target.astype(int)
    for c in d.select_dtypes(include="object"):
        d[c]=d[c].astype(str).str.strip().replace({"?":np.nan,"":np.nan,"nan":np.nan})
    return d

def vif_table(d):
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    x=d.select_dtypes(include=np.number).dropna()
    x=x.loc[:,x.nunique()>1]
    if len(x)>2500: x=x.sample(2500,random_state=42)
    if x.shape[1]<2: return pd.DataFrame()
    out=[]
    for i,c in enumerate(x.columns):
        try: out.append({"Fitur":c,"VIF":variance_inflation_factor(x.values,i)})
        except Exception: out.append({"Fitur":c,"VIF":np.nan})
    return pd.DataFrame(out).sort_values("VIF",ascending=False)

with st.sidebar:
    st.header("Pengaturan")
    source=st.radio("Sumber data",["Dataset UCI (online)","Upload CSV"])
    up=st.file_uploader("Pilih CSV",type=["csv"]) if source=="Upload CSV" else None
    st.divider()
    page=st.radio("Menu",["Ringkasan","EDA Standard","Audit 10 Masalah EDA","Model & Evaluasi","Prediksi Individu","Deployment"])

try:
    if source=="Dataset UCI (online)":
        with st.spinner("Memuat dataset dari UCI..."): raw=load_uci()
    else:
        if up is None: st.info("Unggah file CSV di sidebar."); st.stop()
        raw=pd.read_csv(io.BytesIO(up.getvalue()),skipinitialspace=True)
    df=prep_data(raw)
except Exception as e:
    st.error(f"Gagal memuat data: {e}")
    st.info("Gunakan CSV dengan kolom income (<=50K/>50K) atau target (0/1), atau file UCI mentah 15 kolom.")
    st.stop()

features=[c for c in df.columns if c not in ["income","target"]]
nums=df[features].select_dtypes(include=np.number).columns.tolist()
cats=df[features].select_dtypes(exclude=np.number).columns.tolist()
missing=int(df[features].isna().sum().sum())

def pipeline_for(X,model,scale):
    n=X.select_dtypes(include=np.number).columns.tolist()
    c=X.select_dtypes(exclude=np.number).columns.tolist()
    trans=[]
    if n: trans.append(("num",Pipeline([("imp",SimpleImputer(strategy="median")),
        ("scale",RobustScaler() if scale=="RobustScaler" else StandardScaler())]),n))
    if c: trans.append(("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),
        ("oh",OneHotEncoder(handle_unknown="ignore",min_frequency=2))]),c))
    return Pipeline([("prep",ColumnTransformer(trans)),("model",model)])

if page=="Ringkasan":
    st.header("Ringkasan dataset")
    a,b,c,d=st.columns(4)
    a.metric("Jumlah baris",f"{len(df):,}")
    b.metric("Fitur",len(features))
    c.metric("Missing values",f"{missing:,}")
    d.metric("Proporsi >50K",f"{df.target.mean():.1%}")
    l,r=st.columns(2)
    with l: st.plotly_chart(px.histogram(df,x="income",color="income",title="Distribusi target"),use_container_width=True)
    with r: st.plotly_chart(px.pie(names=["Numerik","Kategorikal"],values=[len(nums),len(cats)],hole=.5,title="Jenis fitur"),use_container_width=True)
    st.subheader("Preview data"); st.dataframe(df.head(25),use_container_width=True)
    st.subheader("Kualitas data")
    st.dataframe(pd.DataFrame({"Tipe":df.dtypes.astype(str),"Missing":df.isna().sum(),"Unique":df.nunique()}),use_container_width=True)
    st.download_button("Unduh data",df.to_csv(index=False).encode(), "adult_income_clean.csv","text/csv")

elif page=="EDA Standard":
    st.header("EDA Standard")
    t1,t2,t3,t4,t5=st.tabs(["Data quality","Univariat","Bivariat","Korelasi","Subpopulasi"])
    with t1:
        st.subheader("Missing values")
        m=df.isna().sum().sort_values(ascending=False); m=m[m>0]
        if len(m): st.plotly_chart(px.bar(x=m.index,y=m.values,labels={"x":"Kolom","y":"Missing"}),use_container_width=True)
        else: st.success("Tidak ada missing value.")
        st.dataframe(df[features].describe(include="all").T,use_container_width=True)
    with t2:
        col=st.selectbox("Pilih fitur",features)
        if col in nums: fig=px.histogram(df,x=col,marginal="box",nbins=40)
        else:
            vc=df[col].fillna("Missing").value_counts().head(20)
            fig=px.bar(x=vc.index,y=vc.values,labels={"x":col,"y":"Jumlah"})
        st.plotly_chart(fig,use_container_width=True)
    with t3:
        if nums:
            col=st.selectbox("Fitur numerik",nums)
            st.plotly_chart(px.box(df,x="income",y=col,color="income"),use_container_width=True)
        col=st.selectbox("Fitur kategori",cats,key="cat_biv")
        q=df.groupby([col,"income"],dropna=False).size().reset_index(name="Jumlah")
        st.plotly_chart(px.bar(q,x=col,y="Jumlah",color="income",barmode="group"),use_container_width=True)
    with t4:
        if len(nums)>1: st.plotly_chart(px.imshow(df[nums].corr(),text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1),use_container_width=True)
        else: st.info("Minimal dua fitur numerik diperlukan.")
    with t5:
        g=st.selectbox("Kelompok",cats)
        q=df.groupby(g,dropna=False).agg(jumlah=("target","size"),proporsi_gt50k=("target","mean")).reset_index()
        st.dataframe(q.sort_values("jumlah",ascending=False),use_container_width=True)
        st.plotly_chart(px.bar(q,x=g,y="proporsi_gt50k",hover_data=["jumlah"]),use_container_width=True)

elif page=="Audit 10 Masalah EDA":
    st.header("Audit 10 Masalah Kritis EDA")
    st.caption("Mengikuti praktikum Adult Census Income; seluruh statistik dihitung dari data aktif.")
    descriptions=[
    ("1. Data leakage","Fit imputasi, encoding, scaling, dan seleksi hanya pada data latih melalui Pipeline."),
    ("2. Skewness fitur","Bandingkan skewness sebelum/sesudah log1p dan RobustScaler untuk fitur menceng non-negatif."),
    ("3. Listwise deletion","Bandingkan jumlah baris dan proporsi target setelah dropna dengan data awal."),
    ("4. Multikolinearitas","Periksa korelasi dan VIF; scaling saja tidak menghilangkan redundansi."),
    ("5. Class imbalance","Bandingkan baseline mayoritas dengan class weighting dan macro metrics."),
    ("6. Bias Pearson","Bandingkan point-biserial/Pearson, Spearman, dan Mutual Information."),
    ("7. ID berkardinalitas tinggi","Periksa rasio unik; ID sintetis berisiko overfit. fnlwgt adalah bobot survei, bukan ID."),
    ("8. Masking outlier","Bandingkan Z-score dan Modified Z-score; periksa kasus MAD=0."),
    ("9. Multimodalitas/subpopulasi","Gunakan groupby dan distribusi per kelompok, bukan hanya rata-rata global."),
    ("10. Outlier valid","Inspeksi nilai ekstrem; jangan menghapus otomatis observasi yang mungkin sah.")]
    for title,desc in descriptions:
        with st.expander(title):
            st.write(desc)
            if title.startswith("1"): st.success("Mitigasi diterapkan pada menu Model: preprocessing berada di dalam Pipeline setelah split.")
            elif title.startswith("2"):
                opts=[c for c in ["capital-gain","capital-loss","fnlwgt"] if c in df]
                if opts:
                    col=st.selectbox("Fitur",opts,key="skewcol")
                    x=pd.to_numeric(df[col],errors="coerce").dropna()
                    y=np.log1p(x.clip(lower=0))
                    a,b=st.columns(2); a.metric("Skewness awal",f"{x.skew():.3f}"); b.metric("Skewness log1p",f"{y.skew():.3f}")
                    a.plotly_chart(px.histogram(x=x,title="Sebelum"),use_container_width=True)
                    b.plotly_chart(px.histogram(x=y,title="Sesudah log1p"),use_container_width=True)
            elif title.startswith("3"):
                drop=df.dropna(); a,b,c=st.columns(3)
                a.metric("Baris awal",f"{len(df):,}"); b.metric("Setelah dropna",f"{len(drop):,}")
                c.metric("Dihapus",f"{len(df)-len(drop):,}")
                st.write("Proporsi >50K awal:",round(df.target.mean(),4)," | sesudah:",round(drop.target.mean(),4) if len(drop) else "N/A")
            elif title.startswith("4"): st.dataframe(vif_table(df[features]),use_container_width=True)
            elif title.startswith("5"):
                st.metric("Accuracy baseline mayoritas",f"{df.target.value_counts(normalize=True).max():.3f}")
                st.write(df.target.value_counts().rename(index={0:"<=50K",1:">50K"}))
            elif title.startswith("6"):
                rows=[]
                for col in nums:
                    x=pd.to_numeric(df[col],errors="coerce").fillna(df[col].median())
                    rows.append({"Fitur":col,"Pearson":abs(stats.pointbiserialr(df.target,x).statistic),
                    "Spearman":abs(stats.spearmanr(x,df.target).statistic),
                    "Mutual information":mutual_info_classif(x.to_frame(),df.target,random_state=42)[0]})
                st.dataframe(pd.DataFrame(rows).sort_values("Mutual information",ascending=False),use_container_width=True)
            elif title.startswith("7"):
                q=pd.DataFrame({"Fitur":features,"Unique":[df[c].nunique() for c in features],
                    "Rasio unik":[df[c].nunique()/len(df) for c in features]})
                st.dataframe(q.sort_values("Rasio unik",ascending=False),use_container_width=True)
            elif title.startswith("8"):
                col=st.selectbox("Fitur numerik",nums,key="outcol")
                x=df[col].dropna().astype(float); z=np.abs(stats.zscore(x)) if x.std() else np.zeros(len(x))
                med=x.median(); mad=np.median(np.abs(x-med))
                a,b=st.columns(2); a.metric("Outlier |Z|>3",int((z>3).sum())); b.metric("MAD",f"{mad:.4g}")
                if mad==0: st.warning("MAD=0; analisis nilai nol dan nilai positif secara terpisah.")
                else: st.metric("Modified Z >3.5",int(((.6745*np.abs(x-med)/mad)>3.5).sum()))
            elif title.startswith("9"):
                col=st.selectbox("Kelompok",cats,key="subcol")
                q=df.groupby(col,dropna=False).agg(jumlah=("target","size"),proporsi_gt50k=("target","mean")).reset_index()
                st.dataframe(q.sort_values("jumlah",ascending=False),use_container_width=True)
            elif title.startswith("10"):
                col=st.selectbox("Fitur IQR",nums,key="iqrcol"); x=df[col]
                q1,q3=x.quantile([.25,.75]); iqr=q3-q1; mask=(x<q1-1.5*iqr)|(x>q3+1.5*iqr); out=df[mask]
                a,b,c=st.columns(3); a.metric("Outlier IQR",int(mask.sum()))
                b.metric("Proporsi >50K outlier",f"{out.target.mean():.3f}" if len(out) else "N/A")
                c.metric("Proporsi populasi",f"{df.target.mean():.3f}")
                st.info("Penanda outlier adalah bahan inspeksi, bukan instruksi penghapusan.")

elif page=="Model & Evaluasi":
    st.header("Model & Evaluasi")
    st.write("Train/test split stratified. Imputasi, encoding, dan scaling dipelajari hanya dari data latih.")
    with st.form("train"):
        algo=st.selectbox("Algoritma",["Logistic Regression","Decision Tree","Random Forest"])
        test=st.slider("Test size",.1,.4,.2,.05)
        scale=st.selectbox("Scaling",["StandardScaler","RobustScaler"])
        balanced=st.checkbox("class_weight balanced",True)
        seed=st.number_input("Random state",0,9999,42)
        go=st.form_submit_button("Latih & Evaluasi",type="primary")
    if go:
        X=df[features]; y=df.target
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test,random_state=int(seed),stratify=y)
        if algo=="Logistic Regression": model=LogisticRegression(max_iter=1500,class_weight="balanced" if balanced else None)
        elif algo=="Decision Tree": model=DecisionTreeClassifier(max_depth=12,min_samples_leaf=5,class_weight="balanced" if balanced else None,random_state=int(seed))
        else: model=RandomForestClassifier(n_estimators=180,min_samples_leaf=2,class_weight="balanced" if balanced else None,n_jobs=-1,random_state=int(seed))
        pipe=pipeline_for(Xtr,model,scale)
        with st.spinner("Training model..."): pipe.fit(Xtr,ytr); pred=pipe.predict(Xte); prob=pipe.predict_proba(Xte)[:,1]
        st.session_state["model"]=pipe; st.session_state["feature_cols"]=features; st.session_state["num_cols"]=nums; st.session_state["cat_cols"]=cats
        auc=roc_auc_score(yte,prob); ap=average_precision_score(yte,prob)
        vals=[("Accuracy",accuracy_score(yte,pred)),("Precision",precision_score(yte,pred,zero_division=0)),
        ("Recall",recall_score(yte,pred,zero_division=0)),("Macro F1",f1_score(yte,pred,average="macro")),("ROC-AUC",auc),("PR-AUC",ap)]
        cols=st.columns(6)
        for c,(name,val) in zip(cols,vals): c.metric(name,f"{val:.3f}")
        l,r=st.columns(2)
        with l: st.plotly_chart(px.imshow(confusion_matrix(yte,pred),text_auto=True,x=["Pred ≤50K","Pred >50K"],y=["Aktual ≤50K","Aktual >50K"],title="Confusion Matrix"),use_container_width=True)
        with r:
            from sklearn.metrics import roc_curve
            fpr,tpr,_=roc_curve(yte,prob)
            st.plotly_chart(px.area(x=fpr,y=tpr,title=f"ROC Curve · AUC {auc:.3f}",labels={"x":"False Positive Rate","y":"True Positive Rate"}),use_container_width=True)
        st.subheader("Classification report")
        st.dataframe(pd.DataFrame(classification_report(yte,pred,output_dict=True,zero_division=0)).T,use_container_width=True)
        sens=[c for c in ["sex","race"] if c in Xte]
        if sens:
            col=st.selectbox("Audit grup sensitif",sens)
            q=Xte[[col]].copy(); q["actual"]=yte; q["pred"]=pred
            rows=[]
            for grp,g in q.groupby(col,dropna=False):
                fp=((g.pred==1)&(g.actual==0)).sum()/max((g.actual==0).sum(),1)
                rows.append({"Kelompok":str(grp),"N":len(g),"Prediksi >50K":g.pred.mean(),
                    "Recall >50K":recall_score(g.actual,g.pred,zero_division=0),"FPR":fp})
            st.dataframe(pd.DataFrame(rows),use_container_width=True)
        st.success("Model tersimpan untuk sesi aplikasi. Lanjutkan ke Prediksi Individu.")
    else: st.info("Metrik dihitung setelah menekan tombol training; tidak ada skor hasil yang dibuat-buat.")

elif page=="Prediksi Individu":
    st.header("Prediksi individu")
    model=st.session_state.get("model")
    if model is None: st.warning("Latih model terlebih dahulu.")
    else:
        vals={}
        with st.form("individual"):
            c1,c2=st.columns(2)
            for i,col in enumerate(st.session_state["feature_cols"]):
                box=c1 if i%2==0 else c2
                if col in st.session_state["num_cols"]:
                    vals[col]=box.number_input(col,value=float(pd.to_numeric(df[col],errors="coerce").median()))
                else:
                    opts=df[col].dropna().astype(str).value_counts().head(50).index.tolist() or ["Unknown"]
                    vals[col]=box.selectbox(col,opts)
            submit=st.form_submit_button("Prediksi",type="primary")
        if submit:
            row=pd.DataFrame([vals]).reindex(columns=st.session_state["feature_cols"])
            pred=int(model.predict(row)[0]); p=float(model.predict_proba(row)[0,1])
            st.success("Prediksi: >50K USD" if pred else "Prediksi: ≤50K USD")
            st.metric("Probabilitas >50K",f"{p:.1%}")
            st.progress(p)

else:
    st.header("Deploy gratis: GitHub + Streamlit Community Cloud")
    st.markdown("""
1. Buat repository baru di **GitHub**.
2. Upload `app.py`, `requirements.txt`, `README.md`, dan `.gitignore`.
3. Login ke [Streamlit Community Cloud](https://share.streamlit.io/) memakai GitHub.
4. Pilih **Create app**, repository, branch `main`, dan Main file path `app.py`.
5. Klik **Deploy**. Setelah proses build selesai, aplikasi memperoleh URL publik.
6. Push perubahan berikutnya ke GitHub untuk memperbarui aplikasi.
""")
    st.info("Hosting gratis memiliki batas resource dan kebijakan yang dapat berubah. Aplikasi memuat data dari UCI atau menerima upload CSV.")
    st.subheader("Jalankan lokal")
    st.code("pip install -r requirements.txt\\nstreamlit run app.py",language="bash")
    st.subheader("Struktur repository")
    st.code("adult_income_streamlit/\\n├── app.py\\n├── requirements.txt\\n├── README.md\\n└── .gitignore",language="text")

st.divider()
st.caption("Proyek pembelajaran. Audit sex/race bersifat deskriptif, bukan sertifikasi fairness atau dasar tunggal keputusan individu.")
