###############################################################################
#  Real‑Time Sentiment Analyzer – Enhanced UI + Positive Quotes 💡
#  Author : Raveena
###############################################################################

import streamlit as st
import joblib, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random

# ─────────────────────────────────────────────────────────────────────────────
# 1. Utility Functions
# ─────────────────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.lower().strip()

@st.cache_resource(show_spinner="Loading model…")
def load_artifacts():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

def predict(texts, model, vec):
    cleaned = [clean_text(t) for t in texts]
    X = vec.transform(cleaned)
    probs = model.predict_proba(X)
    preds = np.argmax(probs, axis=1)
    return probs, preds

# Motivational quotes for negative predictions
POSITIVE_QUOTES = [
    "Every storm runs out of rain. 🌈",
    "Believe in yourself and all that you are. 💪",
    "Tough times never last, but tough people do. 🌟",
    "Keep going. Everything you need will come to you. 🚀",
    "You are stronger than you think. 💖",
    "This too shall pass. 🌤️",
    "Keep your face always toward the sunshine—and shadows will fall behind you. ☀️",
    "You're doing your best, and that's enough. ❤️"
]

# ─────────────────────────────────────────────────────────────────────────────
# 2. Page Config & Style
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬", layout="centered")

st.markdown("""
    <style>
        html, body, [class*="css"]  {
            font-family: 'Segoe UI', sans-serif;
        }
        .main {
            background-color: #f4f6fa;
        }
        .stButton > button {
            background-color: #4B8BBE;
            color: white;
            padding: 0.6em 1.2em;
            border-radius: 10px;
            font-weight: bold;
        }
        .stButton > button:hover {
            background-color: #2b6ca3;
        }
        .stTextArea textarea {
            background-color: #ffffff;
            border: 1px solid #dcdcdc;
            border-radius: 8px;
        }
        .quote-box {
            background-color: #fff6f6;
            border-left: 5px solid #f44336;
            padding: 10px 15px;
            margin-top: 10px;
            border-radius: 5px;
            font-style: italic;
        }
    </style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# 3. Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("ℹ️ About")
    st.markdown("""
    **🧠 Real‑Time Sentiment Analyzer**  
    - **Model**: Multinomial Naive Bayes  
    - **Vectorizer**: TF‑IDF (unigrams + bigrams)  
    - **Training data**: Sentiment140 (1.6M tweets)  
    - **Classes**: 😠 Negative (0), 😊 Positive (1)

    **Pipeline**  
    1. Clean text  
    2. TF-IDF vectorize  
    3. Predict sentiment  
    4. Display output 📊 + 📢 motivation
    """)
    st.markdown("---")
    st.caption("✨ Built with ❤️ by **Raveena**")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Main UI
# ─────────────────────────────────────────────────────────────────────────────
st.title("💬 Real‑Time Tweet Sentiment Analyzer")
st.markdown(
    "Type one or more sentences below. Each line will be analyzed individually. "
    "Click **Analyze** to get instant sentiment insights!"
)

user_input = st.text_area(
    "✍️ Input your text:",
    placeholder="I love this movie!\nI hate traffic jams.\nIt is cloudy today.",
    height=150,
)

col_pred, col_chart = st.columns([1.1, 1])

if st.button("🔍 Analyze"):
    texts = [line.strip() for line in user_input.splitlines() if line.strip()]
    if not texts:
        st.warning("⚠️ Please enter at least one sentence.")
        st.stop()

    model, vectorizer = load_artifacts()
    probs, preds = predict(texts, model, vectorizer)

    # LEFT COLUMN: Prediction Table
    with col_pred:
        st.subheader("📋 Prediction Results")

        for i, (txt, pred, prob) in enumerate(zip(texts, preds, probs)):
            with st.container():
                st.markdown(f"**🔹 Sentence {i+1}:** {txt}")
                label = "😊 Positive" if pred == 1 else "😠 Negative"
                color = "#4CAF50" if pred == 1 else "#F44336"
                st.markdown(f"<b>Prediction:</b> <span style='color:{color}'>{label}</span> &nbsp;&nbsp;&nbsp; <b>Confidence:</b> {np.max(prob):.2f}", unsafe_allow_html=True)

                # Show a motivational quote for negative sentiment
                if pred == 0:
                    quote = random.choice(POSITIVE_QUOTES)
                    st.markdown(f"<div class='quote-box'>{quote}</div>", unsafe_allow_html=True)

                st.markdown("---")

    # RIGHT COLUMN: Bar Chart
    with col_chart:
        st.subheader("📊 Sentiment Distribution")
        pos_cnt = int((preds == 1).sum())
        neg_cnt = int((preds == 0).sum())
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.barh(["Positive 😊", "Negative 😠"], [pos_cnt, neg_cnt], color=["#4CAF50", "#F44336"])
        ax.set_xlabel("Number of Sentences")
        ax.set_xlim(0, max(pos_cnt, neg_cnt) + 1)
        for i, v in enumerate([pos_cnt, neg_cnt]):
            ax.text(v + 0.1, i, str(v), va='center')
        st.pyplot(fig, clear_figure=True)

    st.success("✅ Sentiment analysis complete!")

else:
    st.info("ℹ️ Enter text above and click **Analyze** to begin.")
