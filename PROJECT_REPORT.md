# CHAPTER-1: INTRODUCTION

## 1.1 INTRODUCTION
In the contemporary digital landscape, e-commerce platforms like Amazon generate an immense volume of customer feedback every single day. These product reviews contain valuable sentiments, opinions, and critiques that directly reflect customer satisfaction. However, the sheer scale of this text data makes manual reading and classification entirely unfeasible. Natural Language Processing (NLP) and Machine Learning (ML) techniques are required to extract meaningful information from this unstructured text data. 

This project develops an automated Sentiment Analysis system capable of interpreting Amazon product reviews and classifying them as either positive or negative. By utilizing modern machine learning pipelines and deploying the model through a real-time Streamlit web application, this project bridges the gap between raw textual data and actionable business intelligence.

---

# CHAPTER-2: PROBLEM STATEMENT

## 2.1 Problem Statement
E-commerce businesses and product managers face a critical challenge in monitoring brand reputation and customer satisfaction due to the exponential growth of user-generated reviews. When a new product is launched, hundreds or thousands of reviews can be posted within days. Without an automated way to process this feedback, companies risk missing critical insights regarding defective products, poor delivery experiences, or highly successful features.

The primary business problem this project attempts to solve is the **automation of sentiment classification** for customer feedback. The objective is to design a machine learning model that can instantly ingest a textual review and accurately categorize it into binary sentiments (Positive or Negative). By providing these automated insights, businesses can proactively address negative trends, enhance customer service, and make data-driven decisions to improve product quality without the need for exhaustive manual human review.

---

# CHAPTER-3: METHODOLOGY

## 3.1 Data Overview
The dataset utilized for this analysis consists of 400,000 Amazon product reviews sourced from Kaggle. The dataset is strictly labeled, providing a clear ground truth for supervised machine learning algorithms. The data features two primary columns: the raw text of the user's review and the corresponding sentiment label, where **0 represents a Negative review** and **1 represents a Positive review**.

To ensure robust model training and evaluation, the data was scrubbed of missing values and split into two subsets: 320,000 records (80%) were allocated for training the model, and an unseen holdout set of 80,000 records (20%) was reserved exclusively for testing. The testing dataset is perfectly balanced with 39,896 negative instances and 40,104 positive instances.

**Figure 3.1: Sample of Amazon Reviews Dataset**
| Review Text (Sample) | Label | Sentiment |
| :--- | :---: | :---: |
| "Batteries died within a year... I bought this product and it stopped working." | 0 | Negative |
| "Great CD: My lovely Pat has one of the GREAT voices." | 1 | Positive |


## 3.2 Key metrics and KPIs
To transform the raw unstructured text into a mathematical format suitable for machine learning, the **Term Frequency-Inverse Document Frequency (TF-IDF)** vectorization technique was employed. This technique calculates the statistical importance of a word to a document within the entire corpus, effectively minimizing the weight of overly frequent words (like "the" or "and") while highlighting meaningful keywords. The feature space was capped at a maximum of 5,000 features to optimize computational efficiency and reduce noise.

The predictive algorithm selected was **Logistic Regression**. This algorithm was chosen for its high interpretability and strong performance on linearly separable text classification tasks.

The Key Performance Indicators (KPIs) utilized to evaluate the model include:
- **Accuracy:** The ratio of correctly predicted observations to the total observations.
- **Precision:** The ratio of correctly predicted positive observations to the total predicted positives.
- **Recall:** The ratio of correctly predicted positive observations to all observations in actual class.
- **F1-Score:** The weighted average of Precision and Recall.

*[Insert Image of Confusion Matrix Here]*
**Figure 3.2: Confusion Matrix of the Logistic Regression Model**

---

# CHAPTER-4: INSIGHTS AND ANALYSIS

## 4.1 INSIGHTS
The execution of the machine learning pipeline yielded highly promising results. The Logistic Regression model achieved an overall **Testing Accuracy of 88.63%** and a **Training Accuracy of 89.13%**. The proximity of these two scores indicates that the model has successfully learned the generalized patterns of customer sentiment without suffering from overfitting or underfitting. The F1-scores for both the negative and positive classes stand at 0.89, confirming that the model performs equally well across both sentiment polarities without bias.

From a business perspective, the analysis demonstrates that basic keyword occurrences, when weighted properly using TF-IDF, are highly indicative of user satisfaction. By deploying this model via the interactive Streamlit dashboard, stakeholders can now input bulk reviews or single comments and receive immediate analytical feedback. This drastically reduces the time-to-insight for product managers.

*[Insert Image of Streamlit Dashboard Here]*
**Figure 4.1: Streamlit Real-Time Sentiment Analysis Dashboard**

---

# CONCLUSION
In conclusion, this project successfully addressed the business challenge of manual review processing by developing a highly accurate, automated sentiment classification system. By utilizing an Amazon reviews dataset, implementing TF-IDF vectorization, and training a Logistic Regression classifier, the system achieved a robust accuracy of nearly 89%. The insights derived from the evaluation metrics confirm the model's reliability and unbiased nature.

Furthermore, the integration of this machine learning model into a localized Streamlit web application guarantees that the predictive capabilities are accessible and practical for real-world business applications. This end-to-end pipeline not only serves as a powerful analytical tool for gauging customer satisfaction but also establishes a scalable foundation for more advanced natural language processing features in the future.
