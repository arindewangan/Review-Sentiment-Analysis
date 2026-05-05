# Review Sentiment Analysis

An end-to-end Machine Learning project that classifies Amazon reviews as Positive or Negative. Built with Logistic Regression and TF-IDF, with an interactive web app powered by Streamlit.

**Data Scientist / Coder:** Arin Dewangan

---

## Dataset

The model is trained on Amazon product reviews from Kaggle.

- **Source:** [Amazon Reviews Dataset](https://www.kaggle.com/datasets/walimuhammadahmad/amazone-reviews)

> Download `amazon_reviews.csv` from the link above and place it in the root of the project before running the app.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.x | Core language |
| Pandas | Data loading and cleaning |
| Scikit-learn | TF-IDF vectorization, Logistic Regression, evaluation |
| Streamlit | Interactive web application |

---

## Project Structure

```
├── amazon_reviews.csv                              # Raw dataset (download from Kaggle)
├── model.py                                        # ML logic: training and prediction functions
├── app.py                                          # Streamlit web application
├── Sentiment_Analysis_using_Logistic_Regression.ipynb  # Main notebook
├── explainer.ipynb                                 # Line-by-line code explanation notebook
└── requirements.txt                                # Python dependencies
```

---

## How it Works

### model.py — Machine Learning Pipeline

1. **Data Loading:** Reads `amazon_reviews.csv`, drops missing values, uses the first two columns as text and label.
2. **Text Preprocessing:** Lowercases text, removes punctuation and special characters, collapses extra spaces.
3. **EDA:** Computes dataset stats — total reviews, class counts, average review length.
4. **Train/Test Split:** 80% training, 20% testing (`random_state=42` for reproducibility). A single split is used instead of cross-validation because 400,000 samples already gives a reliable estimate.
5. **TF-IDF Vectorization:** Converts text to numerical features. Uses top 10,000 words — chosen after testing 1000 (85.59%), 3000 (87.84%), 5000 (88.49%), 10000 (88.93%) in the notebook.
6. **Hyperparameter Tuning:** Tests C values 0.1 (88.05%), 1.0 (88.93%), 10.0 (88.78%) in the notebook. C=1.0 selected as best.
7. **Evaluation:** Reports both train and test accuracy (to check for overfitting), plus Precision, Recall, F1-Score, and Confusion Matrix.

### app.py — Web Application

The app trains the model once on startup (cached, so it only runs once per session) and provides four tabs:

- **Sentiment Analyzer:** Enter any review text and get a Positive/Negative prediction with a confidence score.
- **Batch Analysis:** Upload a CSV of reviews and get predictions for all rows at once, with a download option.
- **Model Metrics:** Displays Train Accuracy, Test Accuracy, Precision, Recall, F1-Score, best C value, and the Confusion Matrix.
- **Dataset Overview:** Shows total, positive, negative review counts, average review length, and a class distribution chart.

---

## How to Run

**Step 1: Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 2: Download the dataset**

Download `amazon_reviews.csv` from [Kaggle](https://www.kaggle.com/datasets/walimuhammadahmad/amazone-reviews) and place it in the project folder.

**Step 3: Launch the app**
```bash
streamlit run app.py
```

The app will open in your browser. The model trains automatically on first load — this may take a moment since it processes 400,000 reviews and runs hyperparameter tuning.
