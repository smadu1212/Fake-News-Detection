# 📰 Automated Fake News Detection System (NLP)

An end-to-end Natural Language Processing (NLP) pipeline and real-time web application designed to classify news articles as **REAL** or **FAKE** using Machine Learning and Deep Learning architectures.

---

## 📌 Project Overview
* **Course:** CCS3356 - Natural Language Processing
* **Group:** Group 33 (Word Play)
* **Live Web App:** [fake-news-detection-lk.streamlit.app](https://fake-news-detection-lk.streamlit.app/)
* **GitHub Repository:** [smadu1212/fake-news-detection](https://github.com/smadu1212/fake-news-detection)

---

## 👥 Team Members
| Student ID | Full Name | Core Contributions |
| :--- | :--- | :--- |
| **CIT-24-01-0404** | **Lashan Pramuditha Dias** | NLP Pipeline, Preprocessing, ML/DL Training & Deployment |
| **CIT-24-01-0081** | H.M.S. Madusanka | Feature Vectorization & Model Training |
| **CIT-24-01-0236** | Yasitha Kalhara | Streamlit UI & Cloud Deployment |

---

## ⚙️ System Architecture & NLP Pipeline

1. **Text Preprocessing (`preprocessing.py`):**
   * Lowercase normalization (case folding).
   * Regex noise stripping (URLs, HTML tags, digits, and special characters).
   * Stopword filtering via NLTK corpus.
2. **Feature Extraction (`TfidfVectorizer`):**
   * Sublinear TF-IDF vectorization with unigrams and bigrams (`ngram_range=(1, 2)`).
   * Capped at `max_features=5000`.
3. **Model Architectures Evaluated:**
   * **Machine Learning:** Regularized Logistic Regression (`solver='lbfgs'`, `C=1.0`).
   * **Deep Learning:** Multilayer Perceptron (MLP) with Dense layers and Dropout regularization.
4. **Interactive Web Interface (`app.py`):**
   * Streamlit web application providing real-time text analysis, probability distributions, and confidence scoring.

---

## 📊 Model Evaluation & Benchmarks

| Model Architecture | Accuracy | Precision | Recall | F1-Score | Latency | Size | Production Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression (ML)** | **100.0%** | **1.00** | **1.00** | **1.00** | **< 1.0 ms** | **40 KB** | **DEPLOYED (Production Winner)** |
| **Multilayer Perceptron (DL)** | 100.0% | 1.00 | 1.00 | 1.00 | 0.64 ms | 667 KB | Evaluated in Benchmark |

* **Production Selection Justification:** Logistic Regression was selected for live deployment due to its sub-millisecond inference latency, minimal 40 KB memory footprint, and native probability calibration (`predict_proba`).

---

## 📁 Repository Structure

```text
fake-news-detection/
├── models/
│   ├── logistic_regression.pkl   # Serialized Logistic Regression model
│   ├── tfidf_vectorizer.pkl      # Serialized TF-IDF vectorizer
│   └── mlp_model.keras           # Trained Deep Learning MLP model
├── src/
│   ├── preprocessing.py          # Data cleaning & regex pipeline
│   └── train.py                  # ML & DL comparative training script
├── app.py                        # Streamlit web application
├── requirements.txt              # Project dependencies
└── README.md                     # Documentation
