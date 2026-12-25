# StayRate AI — Prediksi Tarif Penginapan Airbnb per Malam Menggunakan MLP dan TabNet Berbasis Web

Proyek Ujian Akhir Praktikum (UAP) Machine Learning — Informatics Laboratory, University of Muhammadiyah Malang.

- **Nama:** Ilham Akbar Jamil
- **NIM:** 202310370311085
- **Kelas:** 7B (Tema: Travel)
- **Dataset:** [Kaggle — Airbnb Price Prediction (`stevezhenghp/airbnb-price-prediction`)](https://www.kaggle.com/datasets/stevezhenghp/airbnb-price-prediction)
- **Repositori GitHub:** https://github.com/ilhamakbarjamil/uap-machine-learning.git

---

## 1. Project Description

Penetapan tarif sewa harian (*nightly rate*) penginapan Airbnb dipengaruhi secara kompleks oleh lokasi geografis, tipe properti dan kamar, kapasitas tamu, fasilitas (*amenities*), kebijakan pembatalan, hingga reputasi tuan rumah (*host*). **StayRate AI** adalah aplikasi web interaktif berbasis **Flask** dan custom **HTML/CSS/JS** (dilengkapi peta interaktif **Leaflet.js**, grafik **Chart.js**, serta **Explainable AI** real-time) yang memprediksi tarif penginapan Airbnb per malam menggunakan dua arsitektur Deep Learning khusus data tabular: **Multilayer Perceptron (MLP)** dan **TabNet**.

### Ringkasan Dataset & Preprocessing
- **Dataset mentah:** `74.111` baris $\times$ `29` kolom.
- **Dataset bersih setelah validasi target:** `74.110` baris dan `34` fitur hasil *feature engineering* (memenuhi ketentuan minimal Tabular UAP $\ge 50.000$ baris dan $\ge 12$ kolom).
- **Feature Engineering:** Ekstraksi `amenities_count` + 10 indikator fasilitas utama (`has_wifi`, `has_ac`, `has_kitchen`, `has_parking`, `has_tv`, `has_washer`, `has_dryer`, `has_pool`, `has_elevator`, `has_gym`), `host_tenure_years`, `host_response_rate_num`, `guests_per_bedroom`, `beds_per_bedroom`, dan pengelompokan kategori `property_type` top-12.
- **Split Data:** Stratified 70% Train / 15% Validation / 15% Test berdasarkan kuantil `log_price`.

---

## 2. Installation Steps

### Menjalankan Secara Lokal dengan PDM
```bash
git clone https://github.com/ilhamakbarjamil/uap-machine-learning.git
cd uap-machine-learning
pdm install
```

Jalankan server Web App:
```bash
# Windows PowerShell
$env:PYTHONPATH="."; pdm run python -m app.main

# Linux / macOS
PYTHONPATH=. pdm run python -m app.main
```
Lalu buka **http://127.0.0.1:5000** di browser.

### Menjalankan via Docker (Opsional / Deployment)
```bash
docker build -t stayrate-ai .
docker run -p 7860:7860 stayrate-ai
```

---

## 3. Model Description

1. **MLP (Multilayer Perceptron / Feedforward Neural Network)** — PyTorch
   - Preprocessing: Imputasi median + `StandardScaler` (numerik) dan `OneHotEncoder` (kategorikal) menghasilkan 60 dimensi input.
   - Konfigurasi terbaik dari tuning 3 arsitektur: `MLP-Deep [256, 128, 64, 32]` (`BatchNorm1d`, `SiLU`, `Dropout=0.2`, `HuberLoss`, `AdamW`, `Val RMSE = 0.43163`).
   - XAI: Global **SHAP GradientExplainer** + Local **Gradient × Input** real-time di Web App.

2. **TabNet (`TabNetRegressor`)** — `pytorch-tabnet`
   - Preprocessing: `StandardScaler` (numerik) + *built-in categorical embeddings* (`cat_idxs`, `cat_dims`).
   - Konfigurasi terbaik dari tuning 2 arsitektur: `TabNet-Rich (n_d=32, n_a=32, n_steps=5, gamma=1.5, entmax)` (`Val RMSE = 0.43748`).
   - XAI: Global Feature Importance + Local **Sequential Attention Mask** (`tabnet.explain`) real-time di Web App.

---

## 4. Results and Analysis

Evaluasi pada **Held-out Test Set (15%)** pada skala `log_price` maupun skala harga asli `USD` ($\exp(\text{log\_price})$):

| Model | RMSE (log) | MAE (log) | R² (log) | RMSE (USD) | MAE (USD) | MAPE (%) | R² (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP (FNN)** | **0.4304** | **0.3205** | **0.6407** | $116.27 | $54.82 | **33.32%** | 0.5191 |
| **TabNet** | 0.4385 | 0.3285 | 0.6271 | $116.11 | $55.63 | 35.30% | 0.5204 |
| **Ensemble (MLP + TabNet)** | 0.4310 | 0.3217 | 0.6398 | **$115.74** | **$54.81** | 33.97% | **0.5235** |

### Analisis Singkat
- **MLP** unggul tipis pada skala `log_price` (`RMSE = 0.4304`, `R² = 0.6407`, `MAPE = 33.32%`).
- **TabNet** sedikit lebih baik pada `RMSE (USD)` dan `R² (USD)` serta menyediakan interpretabilitas *attention mask* langsung tanpa aproksimasi eksternal.
- **Ensemble (rata-rata 50:50)** menggabungkan stabilitas keduanya dan menghasilkan error harga USD terendah (`RMSE = $115.74`, `MAE = $54.81`, `R² = 0.5235`).
- Grafik hasil training & XAI tersedia di [`artifacts/plots/`](artifacts/plots):
  - `eda_target_distribution.png`
  - `mlp_loss_curve.png` & `tabnet_loss_curve.png`
  - `actual_vs_predicted.png`
  - `tabnet_feature_importance.png` & `shap_summary_mlp.png`

---

## 5. Live Demo Link

> *(Tambahkan link Live Demo setelah deploy ke Hugging Face Spaces / Render, misalnya `https://huggingface.co/spaces/ilhamakbarjamil/stayrate-ai`)*
