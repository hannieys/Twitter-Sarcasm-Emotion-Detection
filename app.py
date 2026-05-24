import streamlit as st
import joblib
import re
import nltk
import pandas as pd
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# =========================
# DOWNLOAD NLTK DATA (UNTUK CLOUD)
# =========================
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Klasifikasi Emosi & Sarkasme Tweet",
    page_icon="🧠",
    layout="wide"
)
# =========================
# CUSTOM CSS
# =========================
st.markdown("""
<style>
.main {
    background: linear-gradient(to bottom right, #020617, #0f172a);
    color: white;
}
h1, h2, h3 {
    color: white;
}
.stTextArea textarea {
    background-color: #1e293b;
    color: white;
    border-radius: 15px;
    border: 2px solid #334155;
    padding: 15px;
    font-size: 16px;
}
.stButton>button {
    width: 100%;
    background: linear-gradient(to right, #3b82f6, #8b5cf6);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px;
    font-weight: bold;
    font-size: 16px;
    transition: 0.3s;
}
.stButton>button:hover {
    background: linear-gradient(to right, #2563eb, #7c3aed);
    transform: scale(1.02);
}
.result-box {
    background-color: #1e1b4b;
    border: 2px solid #4338ca;
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL & VECTORIZER (Dua Model Sekaligus)
# =========================
@st.cache_resource
def load_models():
    # Layer 1: Sarkasme (Nama sudah disamakan dengan hasil train_sarcasm.py)
    model_sarcasm = joblib.load('sarcasm_model.pkl')
    vectorizer_sarcasm = joblib.load('tfidf_sarcasm_vectorizer.pkl')
    
    # Layer 2: Emosi (Nama sudah disamakan dengan hasil train_model.py)
    model_emotion = joblib.load('emotion_model.pkl')
    vectorizer_emotion = joblib.load('tfidf_vectorizer.pkl')
    
    return model_sarcasm, vectorizer_sarcasm, model_emotion, vectorizer_emotion

try:
    model_sarcasm, vectorizer_sarcasm, model_emotion, vectorizer_emotion = load_models()
except FileNotFoundError:
    st.error("❌ File model (.pkl) belum lengkap! Pastikan kamu sudah menjalankan 'train_model.py' DAN 'train_sarcasm.py' terlebih dahulu.")
    st.stop()

# =========================
# LOAD KAMUS SINGKATAN
# =========================
@st.cache_data
def load_kamus():
    kamus_df = pd.read_csv('kamus_singkatan.csv', header=None)
    kamus_dict = {}
    for row in kamus_df[0]:
        if ';' in row:
            key, value = row.split(';')
            kamus_dict[key.strip()] = value.strip()
    return kamus_dict

kamus_dict = load_kamus()
stop_words = set(stopwords.words('indonesian'))
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# =========================
# PREPROCESSING FUNCTION
# =========================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"<username>|<hashtag>|<link>", "", text)  # Hapus placeholder twitter
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    words = text.split()
    normalized_words = [kamus_dict[word] if word in kamus_dict else word for word in words]
    filtered_words = [word for word in normalized_words if word not in stop_words]
    stemmed_words = [stemmer.stem(word) for word in filtered_words]

    return " ".join(stemmed_words)

# =========================
# EMOTION LABEL MAP
# =========================
emotion_map = {
    "sadness": "Sadness 😢",
    "joy": "Joy 😄",
    "love": "Love ❤️",
    "anger": "Anger 😡",
    "fear": "Fear 😨",
    "surprise": "Surprise 😲"
}

# =========================
# UI HEADER
# =========================
st.markdown("<h1 style='text-align: center;'>🧠 Klasifikasi Emosi & Sarkasme Twitter</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #94a3b8;'>Analisis teks Multi-Layer untuk mendeteksi Sarkasme dan Emosi Standard</p>", unsafe_allow_html=True)
st.markdown("---")

# =========================
# INPUT USER
# =========================
user_input = st.text_area(
    "Masukkan Teks Tweet:",
    placeholder="Contoh: Bagus banget pelayanannya, pesan jam 7 pagi datang jam 10 malam..."
)

if st.button("Analisis Teks"):
    if user_input.strip() == "":
        st.warning("⚠️ Tolong masukkan teks terlebih dahulu!")
    else:
        # 1. Preprocessing
        cleaned = clean_text(user_input)

        # ==========================================
        # LAYER 1: CEK SARKASME
        # ==========================================
# ==========================================
        # LAYER 1: CEK SARKASME
        # ==========================================
        vec_sarcasm = vectorizer_sarcasm.transform([cleaned])
        
        # Alih-alih pakai .predict(), kita murni pakai probabilitasnya
        prob_sarcasm = model_sarcasm.predict_proba(vec_sarcasm)[0]

        # prob_sarcasm[1] adalah persentase keyakinan model bahwa teks itu Sarkas
        # prob_sarcasm[0] adalah persentase keyakinan model bahwa teks itu Bukan Sarkas
        confidence_sarcasm = prob_sarcasm[1] * 100 

        # KITA UBAH THRESHOLDNYA JADI LEBIH SENSITIF (Misal: 35%)
        # Normalnya sistem pakai 50%
        if confidence_sarcasm >= 35.0:
            # Jika Sarkas, Alur Selesai di sini
            result = "Sarcasm 🎭"
            
            st.markdown(
                f"""
                <div class="result-box" style="background-color: #2e1065; border-color: #6b21a8;">
                    Hasil Deteksi Layer 1: Sarkasme Terdeteksi!<br><br>
                    {result}<br><br>
                    Confidence Score: {confidence_sarcasm:.2f}%
                </div>
                """,
                unsafe_allow_html=True
            )
            st.info("💡 Karena teks terdeteksi sebagai Sarkasme, alur dihentikan untuk menghindari kesalahan deteksi emosi harfiah.")
            
        else:
            # ==========================================
            # LAYER 2: KLASIFIKASI EMOSI STANDARD (Jika tidak sarkas)
            # ==========================================
            vec_emotion = vectorizer_emotion.transform([cleaned])
            prediction_emotion = model_emotion.predict(vec_emotion)[0]
            probabilities_emotion = model_emotion.predict_proba(vec_emotion)[0]

            # Dapatkan label emosi dengan aman
            pred_key = str(prediction_emotion).lower()
            result_emotion = emotion_map.get(pred_key, str(prediction_emotion).capitalize())
            confidence_emotion = max(probabilities_emotion) * 100

            st.markdown(
                f"""
                <div class="result-box">
                    Hasil Deteksi Layer 2: Emosi Standard<br><br>
                    {result_emotion}<br><br>
                    Confidence Score: {confidence_emotion:.2f}%
                </div>
                """,
                unsafe_allow_html=True
            )

            # Tampilkan Chart Probabilitas Emosi jika masuk ke Layer 2
            st.markdown("## 📊 Probabilitas Prediksi Emosi")
            model_classes = model_emotion.classes_
            chart_labels = [emotion_map.get(str(cls).lower(), str(cls).capitalize()) for cls in model_classes]

            prob_df = pd.DataFrame({
                'Emotion': chart_labels,
                'Probability': probabilities_emotion
            })

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(prob_df['Emotion'], prob_df['Probability'], color='#3b82f6')
            st.pyplot(fig)

        # =========================
        # PREPROCESSING VIEW
        # =========================
        with st.expander("🧹 Lihat Hasil Preprocessing"):
            st.write(f"**Teks Asli:** {user_input}")
            st.write(f"**Hasil Bersih:** {cleaned}")
