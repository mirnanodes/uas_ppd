"""CardioPPD: dashboard Streamlit untuk model Random Forest penyakit jantung."""
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from heart import CATEGORIES, KAGGLE, NUMERIC, encode, load, scores

st.set_page_config(page_title="CardioPPD", page_icon="♥", layout="wide")

model, evaluation = st.cache_resource(load)()
FEATURES = NUMERIC + list(CATEGORIES)
MAX_BATCH = 5000

LABELS = {
    "Age": "Usia (tahun)", "RestingBP": "Tekanan darah istirahat (mmHg)",
    "Cholesterol": "Kolesterol (mg/dL)", "FastingBS": "Gula darah puasa > 120 mg/dL",
    "MaxHR": "Denyut maksimum (kali/menit)", "Oldpeak": "Oldpeak (depresi segmen ST)",
    "Sex": "Jenis kelamin", "ChestPainType": "Tipe nyeri dada",
    "RestingECG": "EKG saat istirahat", "ExerciseAngina": "Angina saat latihan",
    "ST_Slope": "Kemiringan segmen ST",
}
NAMES = {
    "F": "Perempuan", "M": "Laki-laki", "ASY": "Tanpa gejala", "ATA": "Angina atipikal",
    "NAP": "Nyeri non-angina", "TA": "Angina tipikal", "LVH": "Hipertrofi ventrikel kiri",
    "Normal": "Normal", "ST": "Kelainan ST-T", "N": "Tidak", "Y": "Ya",
    "Down": "Menurun", "Flat": "Datar", "Up": "Menanjak",
}
# Profil acuan untuk analisis faktor: nilai tipikal pada dataset.
REFERENCE = {
    "Age": 54, "RestingBP": evaluation["medians"]["RestingBP"],
    "Cholesterol": evaluation["medians"]["Cholesterol"], "FastingBS": 0,
    "MaxHR": 138, "Oldpeak": 0.6, "Sex": "M", "ChestPainType": "ASY",
    "RestingECG": "Normal", "ExerciseAngina": "N", "ST_Slope": "Flat",
}
EXAMPLE = {
    "Age": 54, "RestingBP": 130, "Cholesterol": 238, "FastingBS": 0, "MaxHR": 145,
    "Oldpeak": 1.0, "Sex": "M", "ChestPainType": "ASY", "RestingECG": "Normal",
    "ExerciseAngina": "Y", "ST_Slope": "Flat",
}

if "history" not in st.session_state:
    st.session_state.history = []


def score_rows(rows):
    return scores(model, encode(rows, evaluation["medians"])).astype(float)


def factors(row, base):
    """Occlusion: ganti satu fitur dengan nilai profil acuan, lihat perubahan skor."""
    variants = [{**row, key: REFERENCE[key]} for key in FEATURES]
    shifted = score_rows(variants)
    table = pd.DataFrame({
        "Fitur": [LABELS[k] for k in FEATURES],
        "Nilai": [str(NAMES.get(row[k], row[k])) if k in CATEGORIES else f"{row[k]:g}"
                  for k in FEATURES],
        "Pengaruh": base - shifted,
    })
    return table.reindex(table["Pengaruh"].abs().sort_values(ascending=False).index)


def log(kind, n, mean_score, positives):
    st.session_state.history.append({
        "Waktu": datetime.now().strftime("%H:%M:%S"), "Jenis": kind, "Jumlah profil": n,
        "Rata-rata suara kelas 1": round(mean_score, 4), "Prediksi kelas 1": positives,
    })


def holdout():
    return pd.read_csv("artifacts/holdout.csv")


def roc(frame):
    y, s = frame["actual"].to_numpy(), frame["vote_share_1"].to_numpy()
    points = []
    for t in np.r_[np.inf, np.unique(s)[::-1]]:
        pred = s >= t
        points.append({"FPR": float(np.mean(pred[y == 0])), "TPR": float(np.mean(pred[y == 1]))})
    return pd.DataFrame(points)


# ---------------------------------------------------------------- halaman
def overview():
    m = evaluation["metrics"]
    st.title("CardioPPD")
    st.caption("Simulasi klasifikasi penyakit jantung untuk pembelajaran, bukan alat diagnosis.")
    st.write(
        "Model Random Forest (300 pohon, OpenCV) membaca 11 fitur pemeriksaan dan "
        "menghitung berapa persen pohon yang memilih kelas 1 (HeartDisease = 1)."
    )
    cols = st.columns(5)
    for col, (title, value) in zip(cols, [
        ("Data", f'{evaluation["rows"]} catatan'), ("Akurasi", f'{m["accuracy"]:.2%}'),
        ("Recall", f'{m["recall"]:.2%}'), ("F1", f'{m["f1"]:.2%}'), ("AUC", f'{m["auc"]:.3f}'),
    ]):
        col.metric(title, value)
    st.subheader("Menu")
    left, right = st.columns(2)
    left.markdown(
        "- **Prediksi Tunggal**: isi satu profil, lihat skor dan faktor teratas\n"
        "- **Prediksi Batch**: unggah CSV, hasil diurutkan dari skor tertinggi\n"
        "- **Riwayat**: log prediksi dan statistik selama sesi"
    )
    right.markdown(
        "- **Model**: akurasi, presisi, recall, confusion matrix, kurva ROC\n"
        "- **Data**: ringkasan dataset dan eksplorasi CSV Kaggle"
    )
    st.caption(f'Model dilatih ulang dengan train.py (seed {evaluation["seed"]}, '
               f'OpenCV {evaluation["opencv"]}). Dataset: {KAGGLE}')


def single():
    st.title("Prediksi Tunggal")
    with st.form("prediction"):
        row = {}
        left, right = st.columns(2)
        with left:
            for key in ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]:
                default = EXAMPLE[key]
                lo, hi = map(type(default), evaluation["bounds"][key])
                row[key] = st.number_input(LABELS[key], lo, hi, default)
            row["FastingBS"] = st.selectbox(LABELS["FastingBS"], [0, 1],
                                            format_func=lambda v: ["Tidak", "Ya"][v])
        with right:
            for key, levels in CATEGORIES.items():
                row[key] = st.selectbox(LABELS[key], levels, index=levels.index(EXAMPLE[key]),
                                        format_func=NAMES.get)
        submitted = st.form_submit_button("Jalankan prediksi", type="primary")
    if not submitted:
        st.info("Isi profil lalu tekan **Jalankan prediksi**. Nilai awal adalah profil contoh.")
        return
    score = float(score_rows([row])[0])
    label = int(score > 0.5)
    log("Tunggal", 1, score, label)
    a, b, c = st.columns(3)
    a.metric("Prediksi label HeartDisease", str(label))
    b.metric("Suara pohon kelas 1", f"{score:.1%}")
    reference = holdout()["vote_share_1"]
    c.metric("Persentil terhadap data uji", f"{np.mean(reference <= score):.0%}")
    st.caption("Persentase adalah kesepakatan antar-pohon, bukan probabilitas klinis.")

    st.subheader("Faktor teratas")
    st.caption("Perubahan skor jika satu fitur diganti dengan nilai profil acuan (occlusion). "
               "Positif berarti fitur ini mendorong ke kelas 1.")
    table = factors(row, score).head(5)
    chart = alt.Chart(table).mark_bar().encode(
        x=alt.X("Pengaruh:Q", title="Perubahan suara kelas 1"),
        y=alt.Y("Fitur:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.condition("datum.Pengaruh > 0", alt.value("#2F5D3A"), alt.value("#A3B59A")),
        tooltip=["Fitur", "Nilai", alt.Tooltip("Pengaruh:Q", format="+.3f")],
    ).properties(height=220)
    st.altair_chart(chart, use_container_width=True)


def template():
    rows = [EXAMPLE, {**EXAMPLE, "Age": 40, "ExerciseAngina": "N", "ST_Slope": "Up",
                      "ChestPainType": "ATA", "Oldpeak": 0.0, "MaxHR": 170, "Sex": "F"},
            {**EXAMPLE, "Age": 63, "Oldpeak": 2.5, "FastingBS": 1, "MaxHR": 110}]
    return pd.DataFrame(rows)[FEATURES].to_csv(index=False).encode()


def batch():
    st.title("Prediksi Batch")
    st.write(f"Unggah CSV dengan 11 kolom fitur (maks {MAX_BATCH:,} baris). "
             "Kolom tambahan seperti ID atau HeartDisease ikut ditampilkan.".replace(",", "."))
    st.download_button("Unduh template CSV", template(), "template_cardioppd.csv", "text/csv")
    upload = st.file_uploader("File CSV", type="csv")
    if upload is None:
        return
    frame = pd.read_csv(upload)
    missing = [key for key in FEATURES if key not in frame.columns]
    if missing:
        st.error(f"Kolom tidak ditemukan: {', '.join(missing)}")
        return
    if len(frame) > MAX_BATCH:
        st.error(f"File berisi {len(frame)} baris, batasnya {MAX_BATCH}.")
        return
    try:
        result = score_rows(frame[FEATURES].astype({k: str for k in CATEGORIES}).to_dict("records"))
    except ValueError as error:
        st.error(f"Data tidak valid: {error}")
        return
    frame.insert(0, "skor_kelas_1", result.round(4))
    frame.insert(1, "prediksi", (result > 0.5).astype(int))
    frame = frame.sort_values("skor_kelas_1", ascending=False).reset_index(drop=True)
    frame.insert(0, "peringkat", frame.index + 1)
    log("Batch", len(frame), float(result.mean()), int((result > 0.5).sum()))
    a, b, c = st.columns(3)
    a.metric("Jumlah profil", len(frame))
    b.metric("Prediksi kelas 1", int(frame["prediksi"].sum()))
    c.metric("Rata-rata suara kelas 1", f"{result.mean():.1%}")
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.download_button("Unduh hasil", frame.to_csv(index=False).encode(),
                       "hasil_cardioppd.csv", "text/csv")


def model_page():
    m = evaluation["metrics"]
    st.title("Performa Model")
    st.caption(f'Data uji: {evaluation["test"]} catatan yang tidak dipakai saat pelatihan.')
    for col, key, title in zip(st.columns(5), ["accuracy", "precision", "recall", "f1", "auc"],
                               ["Akurasi", "Presisi", "Recall", "F1", "AUC"]):
        col.metric(title, f"{m[key]:.3f}" if key == "auc" else f"{m[key]:.2%}")
    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        cm = pd.DataFrame([("Asli 0", "Prediksi 0", m["tn"]), ("Asli 0", "Prediksi 1", m["fp"]),
                           ("Asli 1", "Prediksi 0", m["fn"]), ("Asli 1", "Prediksi 1", m["tp"])],
                          columns=["Asli", "Prediksi", "Jumlah"])
        base = alt.Chart(cm).encode(x=alt.X("Prediksi:N", title=None, axis=alt.Axis(labelAngle=0, orient="top")), y=alt.Y("Asli:N", title=None))
        st.altair_chart(
            (base.mark_rect().encode(color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="greens"),
                                                     legend=None))
             + base.mark_text(fontSize=22).encode(
                 text="Jumlah:Q",
                 color=alt.condition("datum.Jumlah > 50", alt.value("white"), alt.value("black"))))
            .properties(height=280), use_container_width=True)
    with right:
        st.subheader("Kurva ROC")
        curve = roc(holdout())
        line = alt.Chart(curve).mark_line(color="#2F5D3A", interpolate="step-after").encode(
            x=alt.X("FPR:Q", title="False positive rate"), y=alt.Y("TPR:Q", title="True positive rate"))
        diag = alt.Chart(pd.DataFrame({"FPR": [0, 1], "TPR": [0, 1]})).mark_line(
            strokeDash=[4, 4], color="#999").encode(x="FPR:Q", y="TPR:Q")
        st.altair_chart((line + diag).properties(height=280), use_container_width=True)
    st.subheader("Sebaran suara pohon pada data uji")
    frame = holdout().assign(Label=lambda d: d["actual"].map({0: "Asli 0", 1: "Asli 1"}))
    st.altair_chart(alt.Chart(frame).mark_bar(opacity=0.75).encode(
        x=alt.X("vote_share_1:Q", bin=alt.Bin(maxbins=20), title="Suara kelas 1"),
        y=alt.Y("count():Q", stack=None, title="Jumlah"),
        color=alt.Color("Label:N", scale=alt.Scale(range=["#A3B59A", "#2F5D3A"])),
    ).properties(height=240), use_container_width=True)


def data_page():
    st.title("Data")
    neg, pos = evaluation["distribution"]
    a, b, c, d = st.columns(4)
    a.metric("Total catatan", evaluation["rows"])
    b.metric("Data latih / uji", f'{evaluation["train"]} / {evaluation["test"]}')
    c.metric("HeartDisease = 1", f"{pos} ({pos / (pos + neg):.1%})")
    d.metric("Kolesterol tercatat 0", evaluation["zeros"]["Cholesterol"])
    st.subheader("Rentang fitur numerik")
    st.dataframe(pd.DataFrame([{"Fitur": LABELS[k], "Minimum": lo, "Maksimum": hi}
                               for k, (lo, hi) in evaluation["bounds"].items()]),
                 hide_index=True, use_container_width=True)
    st.subheader("Eksplorasi heart.csv")
    st.caption(f"Unggah heart.csv dari Kaggle ({KAGGLE}) untuk melihat sebaran per kelas.")
    upload = st.file_uploader("heart.csv", type="csv", key="eda")
    if upload is None:
        return
    frame = pd.read_csv(upload)
    if "HeartDisease" not in frame.columns:
        st.error("Kolom HeartDisease tidak ditemukan.")
        return
    frame["Kelas"] = frame["HeartDisease"].map({0: "0", 1: "1"})
    feature = st.selectbox("Fitur", FEATURES, format_func=LABELS.get)
    if feature in CATEGORIES:
        chart = alt.Chart(frame).mark_bar().encode(
            x=alt.X(f"{feature}:N", title=LABELS[feature]), y=alt.Y("count():Q", title="Jumlah"),
            color=alt.Color("Kelas:N", scale=alt.Scale(range=["#A3B59A", "#2F5D3A"])),
            xOffset="Kelas:N")
    else:
        chart = alt.Chart(frame).mark_bar(opacity=0.75).encode(
            x=alt.X(f"{feature}:Q", bin=alt.Bin(maxbins=30), title=LABELS[feature]),
            y=alt.Y("count():Q", stack=None, title="Jumlah"),
            color=alt.Color("Kelas:N", scale=alt.Scale(range=["#A3B59A", "#2F5D3A"])))
    st.altair_chart(chart.properties(height=320), use_container_width=True)


def history():
    st.title("Riwayat dan Statistik")
    log_rows = st.session_state.history
    if not log_rows:
        st.info("Belum ada prediksi pada sesi ini.")
        return
    frame = pd.DataFrame(log_rows)
    a, b, c = st.columns(3)
    a.metric("Jumlah prediksi", len(frame))
    b.metric("Total profil dinilai", int(frame["Jumlah profil"].sum()))
    c.metric("Total prediksi kelas 1", int(frame["Prediksi kelas 1"].sum()))
    st.dataframe(frame, hide_index=True, use_container_width=True)
    st.download_button("Unduh riwayat", frame.to_csv(index=False).encode(),
                       "riwayat_cardioppd.csv", "text/csv")
    st.caption("Riwayat disimpan per sesi browser dan hilang saat halaman dimuat ulang.")


pages = st.navigation([
    st.Page(overview, title="Overview", icon="🏠", default=True),
    st.Page(single, title="Prediksi Tunggal", icon="🩺", url_path="prediksi"),
    st.Page(batch, title="Prediksi Batch", icon="📄", url_path="batch"),
    st.Page(model_page, title="Model", icon="📈", url_path="model"),
    st.Page(data_page, title="Data", icon="🗂️", url_path="data"),
    st.Page(history, title="Riwayat", icon="🕘", url_path="riwayat"),
])
pages.run()
