# 🧠 Tweet Emotion & Sarcasm Detection

Aplikasi web berbasis machine learning multi-layer yang mendeteksi **sarkasme** dan mengklasifikasikan **emosi** pada tweet berbahasa Indonesia, dibangun dengan Python dan di-deploy menggunakan Streamlit.

🔗 **Demo Live:** [twitter-sarcasm-emotion-detection.streamlit.app](https://twitter-sarcasm-emotion-detection-nrcpfk75cskfmcyvecp4bh.streamlit.app/)

---

## 📌 Tentang Project

Sarkasme adalah salah satu tantangan terbesar dalam analisis sentimen/emosi pada suatu kalimat yang secara tata bahasa terdengar positif, tapi maknanya negatif. Project ini menjawab tantangan tersebut dengan **pipeline klasifikasi dua tahap (two-layer)**:

1. **Layer 1 — Deteksi Sarkasme**
   Teks input pertama-tama diproses oleh model deteksi sarkasme. Jika confidence score sarkasme melebihi threshold yang ditentukan, proses klasifikasi berhenti di sini dan teks diberi label `Sarcasm 🎭`.

2. **Layer 2 — Klasifikasi Emosi**
   Jika teks tidak terdeteksi sebagai sarkasme, teks akan diproses lebih lanjut oleh model klasifikasi emosi yang memprediksi salah satu dari enam kategori emosi:
   `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`

Desain berurutan ini mencegah teks sarkastik salah diklasifikasikan sebagai emosi secara harfiah.

---

## ✨ Fitur

- 🔍 Pipeline ML dua tahap: deteksi sarkasme → klasifikasi emosi
- 🧹 Pipeline preprocessing teks bahasa Indonesia khusus (normalisasi kata gaul/singkatan, penghapusan stopword, stemming)
- 📊 Chart probabilitas interaktif untuk hasil prediksi emosi
- 🖥️ Tampilan web sederhana dan responsif menggunakan Streamlit
- ⚡ Caching model untuk proses inferensi yang lebih cepat

---

## 🛠️ Tech Stack

| Komponen                  | Library / Tools                    |
|-----------------------------|--------------------------------------|
| Framework web app           | [Streamlit](https://streamlit.io/) |
| Model ML                      | scikit-learn (`joblib`)            |
| Ekstraksi fitur                | TF-IDF Vectorizer                  |
| Normalisasi teks               | Kamus singkatan custom (`kamus_singkatan.csv`) |
| Penghapusan stopword          | NLTK (stopwords bahasa Indonesia)  |
| Visualisasi                      | Matplotlib                         |

---


## 🚀 Cara Menjalankan

### Prasyarat
- Python 3.9+
- pip

### Menjalankan aplikasi secara lokal

```bash
streamlit run app.py
```

Aplikasi akan berjalan di lokal seperti contoh domain : `http://localhost:8501`.

---

## 🧪 Training Model

Kalau ingin melatih ulang model dari awal:

```bash
python train_sarcasm.py   # menghasilkan sarcasm_model.pkl + tfidf_sarcasm_vectorizer.pkl
python train_model.py     # menghasilkan emotion_model.pkl + tfidf_vectorizer.pkl
```

Pastikan file `.pkl` yang dihasilkan diletakkan di direktori yang sama dengan `app.py` sebelum menjalankan aplikasi Streamlit.

---

## 👥 Tim

Project ini dikerjakan sebagai final project bersama tim.
1. Salma Hani Nazhifah
2. Fachria Zulfa
3. Muhammad Ghalib Rafiqi

---
