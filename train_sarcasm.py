# train_sarcasm.py
import pandas as pd
import re
import nltk
import joblib

from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# =========================
# DOWNLOAD NLTK
# =========================
nltk.download('stopwords')

# =========================
# LOAD DATASET SARKASME
# =========================
# Pastikan file CSV ini sudah ada di folder yang sama
df = pd.read_csv('Twitter_Sarcasm_Dataset.csv')

# =========================
# LOAD KAMUS SINGKATAN
# =========================
kamus_df = pd.read_csv('kamus_singkatan.csv', header=None)
kamus_dict = {}
for row in kamus_df[0]:
    if ';' in row:
        key, value = row.split(';')
        kamus_dict[key.strip()] = value.strip()

# =========================
# STOPWORDS & STEMMER
# =========================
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
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    words = text.split()
    normalized_words = [kamus_dict[word] if word in kamus_dict else word for word in words]
    filtered_words = [word for word in normalized_words if word not in stop_words]
    stemmed_words = [stemmer.stem(word) for word in filtered_words]

    return " ".join(stemmed_words)

# =========================
# CLEAN DATA
# =========================
print("Sedang memproses teks dataset sarkasme...")
df['clean_text'] = df['tweet'].apply(clean_text)

# =========================
# FEATURES & LABEL
# =========================
X = df['clean_text']
y = df['label']  # 1 = Sarkas, 0 = Bukan Sarkas

# =========================
# TF-IDF
# =========================
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)

# =========================
# SPLIT DATA
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

# =========================
# TRAIN MODEL SARKASME
# =========================
print("Sedang melatih model sarkasme...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test)
print("\n--- HASIL EVALUASI MODEL SARKASME ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# =========================
# SAVE MODEL SARKASME
# =========================
print("Menyimpan model dan vectorizer sarkasme...")
joblib.dump(model, 'sarcasm_model.pkl')
joblib.dump(vectorizer, 'tfidf_sarcasm_vectorizer.pkl') 
print("Selesai!")