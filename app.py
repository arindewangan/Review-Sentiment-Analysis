# =============================================================================
# Amazon Reviews Sentiment Analysis
# Run: streamlit run app.py
# =============================================================================

import streamlit as st
import pandas as pd
from model import train, predict, predict_batch

st.set_page_config(page_title="Review Sentiment Analysis", layout="centered")

st.markdown("""
<style>
    .main-title { text-align:center; font-size:3rem; font-weight:800; margin-bottom:0 }
    .sub-title  { opacity:.7; text-align:center; font-size:1.2rem; margin-bottom:30px }
    .pos { background:#dcfce7; color:#166534; padding:20px; border-radius:12px;
           border-left:6px solid #22c55e; text-align:center; font-size:1.5rem;
           font-weight:700; margin-top:20px }
    .neg { background:#fee2e2; color:#991b1b; padding:20px; border-radius:12px;
           border-left:6px solid #ef4444; text-align:center; font-size:1.5rem;
           font-weight:700; margin-top:20px }
    .stButton>button { width:100%; background:#3b82f6; color:white; border-radius:8px;
                       height:50px; font-size:1.2rem; font-weight:600; border:none }
    .stButton>button:hover { background:#2563eb }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Training model on Amazon Reviews...")
def load_model():
    return train()


st.markdown('<div class="main-title">Review Sentiment Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Powered by Logistic Regression & TF-IDF</div>', unsafe_allow_html=True)

model, vectorizer, metrics, dataset_info = load_model()

tab1, tab2, tab3, tab4 = st.tabs([
    "Sentiment Analyzer",
    "Batch Analysis",
    "Model Metrics",
    "Dataset Overview",
])

# --- Tab 1: Single Review ---
with tab1:
    st.write("### Enter a review to analyze:")
    user_input = st.text_area("Review Text", placeholder="e.g., This product is absolutely amazing!", height=150, label_visibility="collapsed")

    if st.button("Analyze Sentiment"):
        if not user_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            sentiment, confidence = predict(model, vectorizer, user_input)

            if sentiment == "Positive":
                st.markdown('<div class="pos">Positive Sentiment</div>', unsafe_allow_html=True)
                st.balloons()
            else:
                st.markdown('<div class="neg">Negative Sentiment</div>', unsafe_allow_html=True)

            st.markdown(f"**Confidence:** the model is **{confidence}%** sure about this prediction.")
            st.progress(int(confidence))

# --- Tab 2: Batch Analysis ---
with tab2:
    st.write("### Batch Sentiment Analysis")
    st.caption("Upload a CSV file with a column named **text** (or the first column will be used).")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        text_col = "text" if "text" in batch_df.columns else batch_df.columns[0]
        batch_df = batch_df[[text_col]].dropna()
        batch_df.columns = ["text"]

        results   = predict_batch(model, vectorizer, batch_df["text"])
        result_df = batch_df.copy()
        result_df["Sentiment"]  = [r["Sentiment"]  for r in results]
        result_df["Confidence"] = [r["Confidence"] for r in results]

        pos_count = sum(1 for r in results if r["Sentiment"] == "Positive")
        neg_count = len(results) - pos_count

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Reviews", len(results))
        c2.metric("Positive",      pos_count)
        c3.metric("Negative",      neg_count)

        st.divider()
        st.dataframe(result_df, use_container_width=True)

        csv_out = result_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Results as CSV", csv_out, "sentiment_results.csv", "text/csv")

# --- Tab 3: Model Metrics ---
with tab3:
    st.write("### Model Evaluation Overview")
    report = metrics["classification_report"]

    st.caption(f"Best regularization parameter (C): **{metrics['best_C']}**")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Train Accuracy", f"{metrics['train_accuracy']:.2%}")
    c2.metric("Test Accuracy",  f"{metrics['test_accuracy']:.2%}")
    c3.metric("Precision", f"{report['weighted avg']['precision']:.2%}")
    c4.metric("Recall",    f"{report['weighted avg']['recall']:.2%}")
    c5.metric("F1-Score",  f"{report['weighted avg']['f1-score']:.2%}")

    st.divider()
    st.write("#### Confusion Matrix")
    cm = metrics["confusion_matrix"]
    st.dataframe(pd.DataFrame(
        cm,
        columns=["Predicted: Negative", "Predicted: Positive"],
        index=["Actual: Negative", "Actual: Positive"],
    ), use_container_width=True)

# --- Tab 4: Dataset Overview ---
with tab4:
    st.write("### Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Reviews",       f"{dataset_info['total']:,}")
    c2.metric("Positive Reviews",    f"{dataset_info['positive']:,}")
    c3.metric("Negative Reviews",    f"{dataset_info['negative']:,}")
    c4.metric("Avg Review Length",   f"{dataset_info['avg_review_length']} words")

    st.divider()
    st.write("#### Class Distribution")
    dist_df = pd.DataFrame({
        "Sentiment": ["Positive", "Negative"],
        "Count":     [dataset_info["positive"], dataset_info["negative"]],
    })
    st.bar_chart(dist_df.set_index("Sentiment"))
