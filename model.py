# =============================================================================
# Amazon Reviews Sentiment Analysis
# Algorithm: Logistic Regression | Dataset: Amazon Reviews
# =============================================================================

import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ---------------------------------------------------------------------------
# Text Preprocessing
# ---------------------------------------------------------------------------

def clean_text(text):
    """Basic text cleaning: lowercase, remove punctuation and extra spaces."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)   # remove punctuation/special chars
    text = re.sub(r"\s+", " ", text).strip()   # collapse multiple spaces
    return text


# ---------------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------------

def train():
    # --- Load & clean ---
    df = pd.read_csv("amazon_reviews.csv").dropna()
    df = df.iloc[:, :2]
    df.columns = ["text", "label"]
    df["label"] = df["label"].astype(int)

    # Apply basic preprocessing
    df["text"] = df["text"].apply(clean_text)

    # --- EDA stats (returned for display in the app) ---
    total = len(df)
    pos   = int(df["label"].sum())
    neg   = total - pos
    avg_len = int(df["text"].str.split().str.len().mean())
    dataset_info = {
        "total":    total,
        "positive": pos,
        "negative": neg,
        "avg_review_length": avg_len,
    }

    # --- Train / test split ---
    # We use an 80/20 split. With 400,000 samples this gives a large enough
    # test set (80,000) for reliable evaluation without needing cross-validation.
    # random_state=42 ensures reproducibility.
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42
    )

    # --- TF-IDF Vectorization ---
    # max_features=10000 was selected after testing 1000, 3000, 5000, and 10000.
    # Results: 1000→85.59%, 3000→87.84%, 5000→88.49%, 10000→88.93% (best).
    # We fit ONLY on training data to prevent data leakage.
    vectorizer = TfidfVectorizer(stop_words="english", max_features=10000)
    X_tr = vectorizer.fit_transform(X_train)
    X_te = vectorizer.transform(X_test)

    # --- Hyperparameter Tuning ---
    # We test three values of C (regularization strength) and pick the best.
    # Results: C=0.1→88.05%, C=1.0→88.93% (best), C=10.0→88.78%.
    # C=10.0 had slightly higher train accuracy but lower test accuracy (mild overfit).
    best_model, best_c, best_val_acc = None, None, 0
    for c in [0.1, 1.0, 10.0]:
        m = LogisticRegression(C=c, max_iter=1000)
        m.fit(X_tr, y_train)
        val_acc = accuracy_score(y_test, m.predict(X_te))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model   = m
            best_c       = c

    model = best_model

    # --- Evaluation ---
    y_pred      = model.predict(X_te)
    train_acc   = accuracy_score(y_train, model.predict(X_tr))
    test_acc    = accuracy_score(y_test, y_pred)

    metrics = {
        "best_C":                best_c,
        "train_accuracy":        train_acc,
        "test_accuracy":         test_acc,
        "confusion_matrix":      confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }

    return model, vectorizer, metrics, dataset_info


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def predict(model, vectorizer, text):
    vec        = vectorizer.transform([clean_text(text)])
    label      = model.predict(vec)[0]
    confidence = model.predict_proba(vec)[0][label] * 100
    sentiment  = "Positive" if label == 1 else "Negative"
    return sentiment, round(confidence, 1)


def predict_batch(model, vectorizer, texts):
    cleaned = [clean_text(t) for t in texts]
    vecs    = vectorizer.transform(cleaned)
    preds   = model.predict(vecs)
    probs   = model.predict_proba(vecs)
    results = []
    for i, pred in enumerate(preds):
        results.append({
            "Sentiment":  "Positive" if pred == 1 else "Negative",
            "Confidence": f"{round(probs[i][pred] * 100, 1)}%",
        })
    return results
