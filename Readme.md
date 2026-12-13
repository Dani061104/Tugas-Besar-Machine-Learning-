<h1 align="center">📦 Prediksi Keterlambatan Pengiriman Paket</h1>

<p align="center">
  Aplikasi berbasis web untuk memprediksi apakah paket e-commerce akan tiba
  tepat waktu atau terlambat secara cepat, akurat, dan mudah digunakan.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white">
  <img src="https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white">
  <img src="https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white">
</p>

## Di susun oleh :

Dani Anggana Ramadhan (202343501610) – Kelas R7U  
Program Studi Teknik Informatika, Fakultas Teknik dan Ilmu Komputer  
Universitas Indraprasta PGRI (UNINDRA)

## Tentang Proyek

Proyek ini merupakan Tugas Besar mata kuliah Machine Learning yang dikembangkan untuk membantu perusahaan e-commerce dan logistik memprediksi keterlambatan pengiriman paket. Model dilatih di Google Colab menggunakan dataset E-Commerce Shipping Data dari Kaggle dengan metodologi CRISP-DM. Pengguna cukup memasukkan data pengiriman, lalu sistem menampilkan prediksi apakah paket akan tiba tepat waktu atau terlambat beserta probabilitasnya.

## Target Aplikasi

Sesuai catatan Tugas Besar Part 3, aplikasi minimal memiliki **User Interface** dan **model sudah masuk ke dalam source code**.

| Target | Status | Bukti |
|---|:---:|---|
| Aplikasi memiliki User Interface | ✅ | Aplikasi web Streamlit dengan form input, hasil prediksi, upload CSV, dan halaman informasi model (lihat gambar di bawah) |
| Model sudah masuk ke dalam source code | ✅ | File `model_machine_learning.pth` berada di repositori ini dan dimuat langsung oleh `app.py` |

Potongan kode di `app.py` yang memuat model:

```python
MODEL_PATH = Path(__file__).parent / "model_machine_learning.pth"

@st.cache_resource
def muat_model():
    return joblib.load(MODEL_PATH)
```

## Tampilan Aplikasi

### 1. Prediksi Satu Paket – hasil Berisiko Terlambat

Input diskon 10% dan berat 1.500 g menghasilkan prediksi **Berisiko Terlambat**.

<p align="center">
  <img src="screenshots/prediksi-terlambat.png" alt="Prediksi berisiko terlambat" width="850">
</p>

### 2. Prediksi Satu Paket – hasil Tepat Waktu

Dengan diskon 5% dan berat 4.500 g, model memprediksi paket **Tepat Waktu** (probabilitas terlambat 32,0%).

<p align="center">
  <img src="screenshots/prediksi-tepat-waktu.png" alt="Prediksi tepat waktu" width="850">
</p>

### 3. Prediksi Banyak Paket dari File CSV

<p align="center">
  <img src="screenshots/prediksi-csv.png" alt="Prediksi banyak paket dari CSV" width="850">
</p>

### 4. Tentang Model

Menampilkan hasil evaluasi ketiga model, grafik feature importance, dan parameter Random Forest.

<p align="center">
  <img src="screenshots/tentang-model.png" alt="Halaman tentang model" width="850">
</p>

## Fitur Aplikasi

### Prediksi Satu Paket

- Memasukkan data pengiriman: blok gudang, moda pengiriman, berat paket, harga produk, diskon, kepentingan produk, gender, panggilan customer care, rating customer, dan jumlah pembelian sebelumnya
- Menampilkan hasil prediksi: **Tepat Waktu** atau **Berisiko Terlambat**
- Menampilkan probabilitas keterlambatan dan saran tindak lanjut

### Prediksi Banyak Paket (CSV)

- Upload file CSV berisi banyak data pengiriman sekaligus
- Menampilkan ringkasan jumlah paket terlambat dan tepat waktu
- Download hasil prediksi dalam bentuk CSV

### Tentang Model

- Tabel hasil evaluasi tiga model (Logistic Regression, Decision Tree, Random Forest)
- Grafik feature importance (faktor paling berpengaruh)
- Parameter model Random Forest hasil tuning

### Pengaturan Threshold

- Slider threshold untuk mengatur batas probabilitas terlambat. Menurunkan threshold membuat lebih banyak paket terlambat terdeteksi (recall naik)

## Model

Model yang digunakan adalah **Random Forest** dalam bentuk pipeline scikit-learn (preprocessing + model), disimpan dari Google Colab sebagai `model_machine_learning.pth` menggunakan `joblib`.

> Catatan: walaupun berekstensi `.pth`, file ini bukan model PyTorch. File dibuka dengan `joblib.load()`, bukan `torch.load()`.

| Model               | Accuracy | Precision | Recall | F1-macro | ROC-AUC | Gap latih-uji | Status  |
|---------------------|:--------:|:---------:|:------:|:--------:|:-------:|:-------------:|:-------:|
| Logistic Regression | 0,6495   | 0,8633    | 0,4905 | 0,6481   | 0,7306  | 0,0093        | Goodfit |
| Decision Tree       | 0,6777   | 0,9748    | 0,4722 | 0,6735   | 0,7371  | 0,0128        | Goodfit |
| **Random Forest**   | **0,6795** | 0,9735  | 0,4760 | **0,6755** | **0,7427** | 0,0110   | Goodfit |

Random Forest dipilih karena gap akurasi latih-uji kecil (≤ 0,05) dan akurasi ujinya tertinggi. Faktor paling berpengaruh adalah **besar diskon (0,5368)** dan **berat paket (0,2996)**.

## Dataset

- **Sumber:** [E-Commerce Shipping Data – Kaggle](https://www.kaggle.com/datasets/prachi13/customer-analytics)
- **Jumlah data:** 10.999 baris
- **Target:** `Reached.on.Time_Y.N` (1 = terlambat, 0 = tepat waktu)

## Struktur Folder

```
├── app.py                        # aplikasi Streamlit (user interface)
├── model_machine_learning.pth    # model Random Forest hasil training di Google Colab
├── requirements.txt              # daftar library
├── screenshots/                  # gambar tampilan aplikasi untuk README
└── Readme.md
```

## Cara Menjalankan

1. Clone repositori
   ```bash
   git clone https://github.com/Dani061104/Tugas-Besar-Machine-Learning-.git
   cd Tugas-Besar-Machine-Learning-
   ```
2. Install library
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi
   ```bash
   streamlit run app.py
   ```
4. Buka `http://localhost:8501` di browser.

## Teknologi yang Digunakan

- **Bahasa:** Python
- **Library:** Pandas, NumPy, Scikit-learn, Joblib
- **Framework Web:** Streamlit
- **Lingkungan Training:** Google Colab
