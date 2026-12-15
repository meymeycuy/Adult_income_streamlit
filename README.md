# Adult Census Income — EDA & ML Studio

Aplikasi Streamlit untuk dataset Adult Census Income UCI.

## Fitur
- Memuat dataset UCI online atau upload CSV.
- Ringkasan, data quality, statistik deskriptif, dan EDA univariat/bivariat/korelasi/subpopulasi.
- Audit 10 masalah kritis EDA sesuai praktikum: data leakage, skewness, listwise deletion, multikolinearitas, class imbalance, bias Pearson, ID berkardinalitas tinggi, masking outlier, subpopulasi, dan outlier valid.
- Logistic Regression, Decision Tree, Random Forest.
- Pipeline preprocessing setelah stratified train/test split.
- Accuracy, Precision, Recall, Macro-F1, ROC-AUC, PR-AUC, confusion matrix, classification report, audit grup sex/race.
- Prediksi individu setelah model dilatih.

## Jalankan lokal
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy gratis
1. Buat repository GitHub.
2. Upload `app.py`, `requirements.txt`, `README.md`, `.gitignore`.
3. Login ke https://share.streamlit.io/ memakai GitHub.
4. Create app → pilih repository → branch `main` → file `app.py`.
5. Klik Deploy. URL publik akan diberikan setelah build berhasil.
6. Commit/push untuk memperbarui aplikasi.

## Dataset
Default: UCI Adult training data. Jika UCI tidak dapat diakses, unggah CSV dengan kolom `income` (<=50K/>50K) atau `target` (0/1). Format UCI mentah 15 kolom tanpa header didukung.

## Catatan
Semua metrik dihitung saat training, bukan angka statis. `fnlwgt` merupakan sampling weight, bukan ID. `sex` dan `race` adalah atribut sensitif; audit grup bersifat deskriptif. Outlier ditandai untuk inspeksi dan tidak otomatis dihapus.
