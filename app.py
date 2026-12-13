"""
Aplikasi Prediksi Keterlambatan Pengiriman Paket E-Commerce
Tugas Besar Machine Learning - Part 3
Dani Anggana Ramadhan (202343501610) - R7U - Universitas Indraprasta PGRI

Model : Random Forest (pipeline scikit-learn) hasil Tugas Besar Part 2,
        disimpan dari Google Colab dengan joblib sebagai model_machine_learning.pth
Jalankan: streamlit run app.py
"""

from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Keterlambatan Paket",
    page_icon="📦",
    layout="wide",
)

MODEL_PATH = Path(__file__).parent / "model_machine_learning.pth"

# Urutan kolom sama dengan data latih (X tanpa ID dan target)
KOLOM_INPUT = [
    "Warehouse_block", "Mode_of_Shipment", "Customer_care_calls",
    "Customer_rating", "Cost_of_the_Product", "Prior_purchases",
    "Product_importance", "Gender", "Discount_offered", "Weight_in_gms",
]

# Hasil evaluasi data uji dari Tugas Besar Part 2 (setelah tuning)
METRIK_UJI = pd.DataFrame(
    {
        "Accuracy": [0.6495, 0.6777, 0.6795],
        "Precision": [0.8633, 0.9748, 0.9735],
        "Recall": [0.4905, 0.4722, 0.4760],
        "F1-score": [0.6255, 0.6362, 0.6394],
        "F1-macro": [0.6481, 0.6735, 0.6755],
        "ROC-AUC": [0.7306, 0.7371, 0.7427],
        "Gap latih-uji": [0.0093, 0.0128, 0.0110],
        "Status": ["Goodfit", "Goodfit", "Goodfit"],
    },
    index=["Logistic Regression", "Decision Tree", "Random Forest (dipakai)"],
)

NAMA_FITUR = {
    "Discount_offered": "Diskon",
    "Weight_in_gms": "Berat paket",
    "Cost_of_the_Product": "Harga produk",
    "Prior_purchases": "Pembelian sebelumnya",
    "Customer_care_calls": "Panggilan customer care",
    "Customer_rating": "Rating customer",
    "Product_importance": "Kepentingan produk",
    "Gender": "Gender",
    "Warehouse_block": "Blok gudang",
    "Mode_of_Shipment": "Moda pengiriman",
}


# ---------------------------------------------------------------------------
# Memuat model (sekali saja, lalu disimpan di cache)
# ---------------------------------------------------------------------------
@st.cache_resource
def muat_model():
    return joblib.load(MODEL_PATH)


def prediksi(model, data: pd.DataFrame, threshold: float) -> pd.DataFrame:
    proba = model.predict_proba(data[KOLOM_INPUT])[:, 1]
    hasil = data.copy()
    hasil["Probabilitas_terlambat"] = proba.round(4)
    hasil["Prediksi"] = ["Terlambat" if p >= threshold else "Tepat Waktu" for p in proba]
    return hasil


def feature_importance(model) -> pd.Series:
    rf = model.named_steps["model"]
    nama = model.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.feature_importances_, index=nama)
    # gabungkan kolom one-hot ke fitur aslinya
    asli = [n.split("__", 1)[1] for n in imp.index]
    asli = [next((k for k in NAMA_FITUR if a.startswith(k)), a) for a in asli]
    imp.index = [NAMA_FITUR[a] for a in asli]
    return imp.groupby(level=0).sum().sort_values(ascending=False)


try:
    model = muat_model()
except FileNotFoundError:
    st.error("File model_machine_learning.pth tidak ditemukan. Taruh file model satu folder dengan app.py.")
    st.stop()
except Exception as e:  # biasanya karena versi scikit-learn berbeda
    st.error(
        "Model gagal dimuat. Pastikan memakai scikit-learn==1.6.1 "
        f"(pip install -r requirements.txt).\n\nDetail: {e}"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📦 Prediksi Paket")
    halaman = st.radio(
        "Menu",
        ["Prediksi Satu Paket", "Prediksi Banyak Paket (CSV)", "Tentang Model"],
    )
    st.divider()
    threshold = st.slider(
        "Threshold prediksi terlambat",
        min_value=0.10, max_value=0.90, value=0.50, step=0.05,
        help="Paket diprediksi terlambat jika probabilitasnya ≥ threshold. "
             "Menurunkan threshold membuat lebih banyak paket terlambat terdeteksi (recall naik).",
    )
    st.caption("Model: Random Forest · Dataset: E-Commerce Shipping Data (Kaggle)")
    st.caption("Dani Anggana Ramadhan · 202343501610 · R7U")

# ---------------------------------------------------------------------------
# Halaman 1: Prediksi satu paket
# ---------------------------------------------------------------------------
if halaman == "Prediksi Satu Paket":
    st.title("Prediksi Keterlambatan Pengiriman Paket")
    st.write(
        "Masukkan data pengiriman, lalu model Random Forest akan memprediksi "
        "apakah paket **tiba tepat waktu** atau **berisiko terlambat**."
    )

    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Pengiriman")
            warehouse = st.selectbox("Blok gudang", ["A", "B", "C", "D", "F"])
            mode = st.selectbox("Moda pengiriman", ["Ship", "Flight", "Road"])
            weight = st.number_input("Berat paket (gram)", 1000, 8000, 1500, step=50)
        with c2:
            st.subheader("Produk")
            cost = st.number_input("Harga produk (USD)", 90, 320, 200, step=1)
            discount = st.number_input("Diskon (%)", 0, 70, 10, step=1)
            importance = st.selectbox("Kepentingan produk", ["low", "medium", "high"], index=1)
        with c3:
            st.subheader("Customer")
            gender = st.selectbox("Gender", ["F", "M"], format_func=lambda g: "Perempuan (F)" if g == "F" else "Laki-laki (M)")
            calls = st.slider("Panggilan ke customer care", 2, 7, 4)
            rating = st.slider("Rating customer", 1, 5, 3)
            prior = st.slider("Jumlah pembelian sebelumnya", 2, 10, 3)

        kirim = st.form_submit_button("🔍 Prediksi", type="primary", use_container_width=True)

    if kirim:
        data = pd.DataFrame([{
            "Warehouse_block": warehouse, "Mode_of_Shipment": mode,
            "Customer_care_calls": calls, "Customer_rating": rating,
            "Cost_of_the_Product": cost, "Prior_purchases": prior,
            "Product_importance": importance, "Gender": gender,
            "Discount_offered": discount, "Weight_in_gms": weight,
        }])
        hasil = prediksi(model, data, threshold).iloc[0]
        p = hasil["Probabilitas_terlambat"]

        st.divider()
        k1, k2 = st.columns([1, 2])
        with k1:
            if hasil["Prediksi"] == "Terlambat":
                st.error("### ⚠️ Berisiko Terlambat")
            else:
                st.success("### ✅ Tepat Waktu")
            st.metric("Probabilitas terlambat", f"{p:.1%}")
            st.progress(float(p))
            st.caption(f"Threshold: {threshold:.2f}")
        with k2:
            st.markdown("**Catatan:**")
            st.write(
                f"- Diskon ({discount}%) dan berat paket ({weight} g) adalah dua faktor "
                "paling berpengaruh pada model ini (lihat menu Tentang Model)."
            )
            if hasil["Prediksi"] == "Terlambat":
                st.write("- Saran: prioritaskan pesanan ini di gudang dan beri estimasi pengiriman yang realistis ke customer.")
            else:
                st.write("- Pengiriman diperkirakan aman, tetap pantau statusnya.")

# ---------------------------------------------------------------------------
# Halaman 2: Prediksi banyak paket dari CSV
# ---------------------------------------------------------------------------
elif halaman == "Prediksi Banyak Paket (CSV)":
    st.title("Prediksi Banyak Paket dari File CSV")
    st.write("Upload file CSV dengan kolom berikut (kolom lain, misalnya ID, akan dibiarkan):")
    st.code(", ".join(KOLOM_INPUT))

    contoh = pd.DataFrame([
        ["F", "Ship", 4, 3, 200, 3, "medium", "M", 10, 4000],
        ["A", "Flight", 3, 4, 180, 2, "high", "F", 40, 1500],
        ["D", "Road", 5, 2, 250, 4, "low", "F", 5, 5200],
    ], columns=KOLOM_INPUT)
    st.download_button(
        "⬇️ Download contoh CSV", contoh.to_csv(index=False).encode("utf-8"),
        file_name="contoh_input.csv", mime="text/csv",
    )

    file = st.file_uploader("Upload CSV", type="csv")
    if file is not None:
        df = pd.read_csv(file)
        kurang = [k for k in KOLOM_INPUT if k not in df.columns]
        if kurang:
            st.error(f"Kolom berikut tidak ada di file: {', '.join(kurang)}")
        else:
            hasil = prediksi(model, df, threshold)
            depan = ["Prediksi", "Probabilitas_terlambat"]
            hasil = hasil[depan + [k for k in hasil.columns if k not in depan]]
            n_telat = (hasil["Prediksi"] == "Terlambat").sum()
            m1, m2, m3 = st.columns(3)
            m1.metric("Jumlah paket", len(hasil))
            m2.metric("Diprediksi terlambat", n_telat)
            m3.metric("Diprediksi tepat waktu", len(hasil) - n_telat)
            st.dataframe(hasil, use_container_width=True)
            st.download_button(
                "⬇️ Download hasil prediksi", hasil.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi.csv", mime="text/csv",
            )

# ---------------------------------------------------------------------------
# Halaman 3: Tentang model
# ---------------------------------------------------------------------------
else:
    st.title("Tentang Model")
    st.write(
        "Model dibangun dengan metodologi **CRISP-DM** di Google Colab (Tugas Besar Part 2). "
        "Tiga algoritma dibandingkan setelah tuning, dan **Random Forest** dipilih sebagai "
        "model *goodfit* terbaik karena gap akurasi latih-uji kecil (≤ 0,05) dan akurasi uji tertinggi."
    )

    st.subheader("Hasil evaluasi pada data uji")
    st.dataframe(
        METRIK_UJI.style.format("{:.4f}", subset=METRIK_UJI.columns[:-1]),
        use_container_width=True,
    )
    st.caption("Baseline tebakan kelas mayoritas: akurasi 0,5968. Semua model berada di atas baseline (tidak underfit).")

    st.subheader("Faktor paling berpengaruh (feature importance)")
    imp = feature_importance(model)
    df_imp = imp.rename_axis("Fitur").reset_index(name="Importance")
    grafik = (
        alt.Chart(df_imp)
        .mark_bar(color="#4C72B0")
        .encode(
            x=alt.X("Importance:Q", axis=alt.Axis(format="%")),
            y=alt.Y("Fitur:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            tooltip=["Fitur", alt.Tooltip("Importance:Q", format=".2%")],
        )
        .properties(height=320)
    )
    st.altair_chart(grafik, use_container_width=True)
    st.write(
        f"Diskon ({imp.iloc[0]:.1%}) dan berat paket ({imp.iloc[1]:.1%}) adalah faktor paling dominan. "
        "Pesanan dengan diskon besar perlu diprioritaskan oleh pihak gudang."
    )

    st.subheader("Parameter model")
    rf = model.named_steps["model"]
    st.json({
        "algoritma": "RandomForestClassifier",
        "n_estimators": rf.n_estimators,
        "max_depth": rf.max_depth,
        "min_samples_split": rf.min_samples_split,
        "min_samples_leaf": rf.min_samples_leaf,
        "max_features": rf.max_features,
        "class_weight": rf.class_weight,
        "random_state": rf.random_state,
    })
    st.caption("Preprocessing: OrdinalEncoder (Product_importance, Gender), OneHotEncoder (Warehouse_block, Mode_of_Shipment), fitur angka tanpa scaling.")
