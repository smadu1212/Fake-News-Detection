import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords

st.set_page_config(page_title="Fake News Detection System", page_icon="📰", layout="centered")

@st.cache_resource
def load_assets():
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))
    with open('models/tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('models/logistic_regression.pkl', 'rb') as f:
        model = pickle.load(f)
    return vectorizer, model, stop_words

vectorizer, model, stop_words = load_assets()

def clean_input(text):
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = [w for w in text.split() if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

st.title("📰 Fake News Detection System")
st.caption("NLP Project - Group 33 (Word Play)")
st.success("Model & Vectorizer Loaded Successfully!")

user_text = st.text_area("News Text / Headline Input:", height=160, placeholder="Paste news headline or full text article here...")

if st.button("🔍 Analyze Authenticity"):
    if not user_text.strip():
        st.warning("Please enter some text to analyze.")
    else:
        cleaned = clean_input(user_text)
        vec = vectorizer.transform([cleaned])
        
        # Binary class mapping: Index 0 = REAL, Index 1 = FAKE
        probs = model.predict_proba(vec)[0]
        prob_real = probs[0]
        prob_fake = probs[1]

        st.markdown("### 📊 Analysis Results")
        
        if prob_real >= prob_fake:
            st.success("🟢 Prediction: REAL NEWS")
            st.metric(label="Confidence Score", value=f"{prob_real * 100:.2f}%")
        else:
            st.error("🔴 Prediction: FAKE NEWS")
            st.metric(label="Confidence Score", value=f"{prob_fake * 100:.2f}%")

        st.markdown("**Prediction Probabilities:**")
        st.progress(float(prob_real), text=f"Real News Probability: {prob_real * 100:.2f}%")
        st.progress(float(prob_fake), text=f"Fake News Probability: {prob_fake * 100:.2f}%")

st.markdown("---")
st.caption("⚠️ **Disclaimer:** This AI model predicts news authenticity based on linguistic patterns. It does not perform real-time fact-checking.")