# =============================================================================
# Amazon Reviews Sentiment Analysis - Data Mining Project
# Algorithm: Logistic Regression (Supervised Classification)
# Dataset: Amazon Reviews Dataset
# Dataset URL: https://www.kaggle.com/datasets/walimuhammadahmad/amazone-reviews
#
# Dependencies (install via: pip install -r requirements.txt):
#   pandas, numpy, scikit-learn, streamlit, matplotlib
# =============================================================================

import pandas as pd
import numpy as np
import pickle
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def main():
    print("Loading dataset...")
    df = pd.read_csv('amazon_reviews.csv')
    df = df.dropna()

    text_column = df.columns[0]
    label_column = df.columns[1]

    df = df[[text_column, label_column]]
    df.columns = ['text', 'label']
    df['label'] = df['label'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['label'], test_size=0.2, random_state=42
    )

    print(f"Training Data Size: {X_train.shape}")
    print(f"Testing Data Size: {X_test.shape}")

    print("Vectorizing text (TF-IDF)...")
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    test_accuracy = accuracy_score(y_test, y_pred)
    
    y_train_pred = model.predict(X_train_vec)
    train_accuracy = accuracy_score(y_train, y_train_pred)
    
    conf_matrix = confusion_matrix(y_test, y_pred).tolist()
    class_report = classification_report(y_test, y_pred, output_dict=True)
    
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Testing Accuracy: {test_accuracy:.4f}")

    print("Saving model, vectorizer, and metrics...")
    with open("sentiment_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
        
    metrics = {
        "train_size": len(X_train),
        "test_size": len(X_test),
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "confusion_matrix": conf_matrix,
        "classification_report": class_report
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("Training complete! Run `streamlit run app.py` to start the web app.")

if __name__ == "__main__":
    main()
