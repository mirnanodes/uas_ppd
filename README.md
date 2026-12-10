# CardioPPD

Dashboard Streamlit untuk model Random Forest (OpenCV, 300 pohon) yang mengklasifikasikan penyakit jantung
dari Heart Failure Prediction Dataset (Kaggle). Proyek akademik, bukan alat diagnosis.

## Halaman
- Overview: ringkasan proyek dan metrik utama
- Prediksi Tunggal: isi satu profil, lihat label, suara pohon, persentil, dan faktor teratas
- Prediksi Batch: unggah CSV (contoh: contoh_batch.csv), hasil diurutkan dari skor tertinggi
- Model: metrik, confusion matrix, kurva ROC, sebaran skor data uji
- Data: ringkasan dataset dan eksplorasi heart.csv
- Riwayat: log prediksi selama sesi

## Menjalankan lokal
    pip install -r requirements.txt
    streamlit run app.py

## Deploy ke Streamlit Community Cloud
1. Upload seluruh isi folder ini ke repo GitHub publik (termasuk folder artifacts/ dan .streamlit/).
2. Buka https://share.streamlit.io dan login dengan GitHub.
3. Create app, pilih repo, branch main, main file app.py, lalu atur App URL (misalnya cardioppd).
4. Deploy. Setiap git push ke main akan memperbarui aplikasi secara otomatis.

## Melatih ulang model
    python train.py            # unduh dataset dari Kaggle
    python train.py --zip archive.zip
