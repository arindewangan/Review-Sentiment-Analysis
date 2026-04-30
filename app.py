# =============================================================================
# Amazon Reviews Sentiment Analysis - Data Mining Project
# Algorithm: Logistic Regression (Supervised Classification)
# Dataset: Amazon Reviews Dataset
# Dataset URL: https://www.kaggle.com/datasets/walimuhammadahmad/amazone-reviews
#
# Dependencies (install via: pip install -r requirements.txt):
#   pandas, numpy, scikit-learn, streamlit, matplotlib
# =============================================================================

import streamlit as st
import pickle
import json
import pandas as pd

# --- SET UP ---
st.set_page_config(page_title="Review Sentiment Analysis", page_icon="😊", layout="centered")

# Custom CSS for better aesthetics
st.markdown("""
<style>
    .main-title {

        text-align: center;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0px;
    }
    .sub-title {
        opacity: 0.7;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 30px;
    }
    .prediction-box-positive {
        background-color: #dcfce7;
        color: #166534;
        padding: 20px;
        border-radius: 12px;
        border-left: 6px solid #22c55e;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 700;
        margin-top: 20px;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);
    }
    .prediction-box-negative {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 20px;
        border-radius: 12px;
        border-left: 6px solid #ef4444;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 700;
        margin-top: 20px;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);
    }
    .stButton>button {
        width: 100%;
        background-color: #3b82f6;
        color: white;
        border-radius: 8px;
        height: 50px;
        font-size: 1.2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        border: none;
    }
    .stButton>button:hover {
        background-color: #2563eb;
        transform: scale(1.02);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    try:
        with open("sentiment_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        with open("metrics.json", "r") as f:
            metrics = json.load(f)
        return model, vectorizer, metrics
    except FileNotFoundError:
        return None, None, None

model, vectorizer, metrics = load_models()

st.markdown('<div class="main-title">Review Sentiment Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Powered by Logistic Regression & TF-IDF</div>', unsafe_allow_html=True)

if model is None or vectorizer is None:
    st.error("⚠️ Model files not found. Please run the training script (`train.py`) first to generate `sentiment_model.pkl`, `vectorizer.pkl` and `metrics.json`.")
else:
    tab1, tab2 = st.tabs(["💬 Sentiment Analyzer", "📊 Model Metrics"])
    
    with tab1:
        with st.container():
            st.write("### 📝 Enter a review to analyze:")
            user_input = st.text_area("Review Text", placeholder="e.g., This product is absolutely amazing and worth the price!", height=150, label_visibility="collapsed")
            
            if st.button("Analyze Sentiment"):
                if user_input.strip() == "":
                    st.warning("Please enter some text to analyze.")
                else:
                    with st.spinner("Analyzing sentiment..."):
                        vec = vectorizer.transform([user_input])
                        prediction = model.predict(vec)[0]
                        
                        if prediction == 1:
                            st.markdown('<div class="prediction-box-positive">😊 Positive Sentiment</div>', unsafe_allow_html=True)
                            st.balloons()
                        else:
                            st.markdown('<div class="prediction-box-negative">😠 Negative Sentiment</div>', unsafe_allow_html=True)
                            
    with tab2:
        st.write("### Model Evaluation Overview")
        if metrics:
            # Layout the metrics in columns
            col1, col2, col3 = st.columns(3)
            col1.metric("Overall Accuracy", f"{metrics['test_accuracy']:.2%}")
            col2.metric("Train Accuracy", f"{metrics['train_accuracy']:.2%}")
            col3.metric("Training Samples", f"{metrics['train_size']:,}")
            
            st.divider()
            
            # Classification Report
            st.write("#### Classification Report")
            report_df = pd.DataFrame(metrics['classification_report']).transpose()
            # Styler objects cannot be directly passed to st.dataframe sometimes depending on version,
            # but st.dataframe(report_df) is fine. We'll format the columns.
            st.dataframe(report_df.style.format("{:.3f}"), width="stretch")
            
            st.divider()
            
            # Confusion Matrix
            st.write("#### Confusion Matrix")
            cm = metrics['confusion_matrix']
            cm_df = pd.DataFrame(
                cm, 
                columns=["Predicted: Negative (0)", "Predicted: Positive (1)"], 
                index=["Actual: Negative (0)", "Actual: Positive (1)"]
            )
            st.dataframe(cm_df, width="stretch")
        else:
            st.info("Metrics not found. Please train the model again.")
