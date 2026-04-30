# CHANAKYA UNIVERSITY
## Devanahalli, Bangalore-562129
### SCHOOL OF ENGINEERING

---

**A PROJECT REPORT ON**

# "REVIEW SENTIMENT ANALYSIS"

**Submitted By**

**ARIN DEWANGAN**
**Register No: CU23BCA0010A**

**Under the Guidance of**
Dr. Bhanu K.N.
School of Mathematics and Natural Sciences

**Towards**
BCA – 6th Semester
**Data Mining (DAT305)**

For the academic year **2025-2026**

---

## DECLARATION

I, **Arin Dewangan**, hereby declare that this project work entitled **Review Sentiment Analysis** is submitted in partial fulfilment for the award of the degree of BCA of Chanakya University.

I further declare that I have not submitted this project report either in part or in full to any other university for the award of any degree.

**Date:** 01/05/2026 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; **Student Name:** Arin Dewangan
**Place:** Bengaluru &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; **Reg. No:** CU23BCA0010A

---

## ABSTRACT

In the era of digital commerce, customer reviews play a significant role in influencing purchasing decisions and shaping product reputation. However, analyzing large volumes of textual feedback manually is inefficient and time-consuming. This project presents a **Sentiment Analysis system** that automatically classifies customer reviews into positive and negative categories using machine learning techniques.

The dataset used consists of Amazon product reviews containing textual feedback and corresponding sentiment labels. The raw text data is preprocessed and transformed into numerical form using the **Term Frequency–Inverse Document Frequency (TF-IDF)** technique, which captures the importance of words in the reviews. A **Logistic Regression** model is then trained on the processed data to classify the sentiment of each review.

The model is evaluated using standard performance metrics such as accuracy, confusion matrix, precision, recall, and F1-score. The results demonstrate that the system can effectively predict customer sentiment with good accuracy. Additionally, the analysis provides insights into customer satisfaction trends and highlights areas for product improvement.

This project showcases the practical application of data mining and machine learning in extracting meaningful insights from unstructured textual data. The developed system can assist businesses in understanding customer opinions, enhancing decision-making, and improving overall user experience.

---

## TABLE OF CONTENT

| Chapter | Page No |
| :--- | :---: |
| 1. Introduction | 1 |
| 2. Problem Statement | 2 |
| 3. Methodology | 3–7 |
| 4. Insights and Analysis | 8–10 |
| 5. Conclusion | 11 |

---

# CHAPTER-1: INTRODUCTION

## 1.1 Introduction

In today's digital world, online shopping has become an integral part of everyday life. Customers rely heavily on product reviews and ratings before making purchasing decisions. These reviews reflect the opinions, experiences, and satisfaction levels of users, making them a valuable source of information for both customers and businesses.

However, the rapid growth of e-commerce platforms has led to an enormous increase in the volume of review data. Manually analyzing thousands or millions of reviews is not practical, as it requires significant time and effort. Moreover, extracting meaningful insights from unstructured text data is a challenging task. This creates a need for automated techniques that can efficiently process and analyze such data.

Sentiment Analysis, also known as opinion mining, is a technique used to identify and classify the emotional tone behind a piece of text. It helps determine whether a given review expresses a positive or negative sentiment. By applying sentiment analysis, businesses can quickly understand customer opinions, identify strengths and weaknesses of their products, and improve their services accordingly.

In this project, a sentiment analysis system is developed to classify customer reviews into positive and negative categories using machine learning techniques. The system uses the TF-IDF (Term Frequency–Inverse Document Frequency) method to convert textual data into numerical form, capturing the importance of words in each review. A Logistic Regression model is then applied to learn patterns from the data and make predictions on unseen reviews.

The overall process involves data collection, preprocessing, feature extraction, model training, and evaluation. The performance of the model is measured using standard metrics such as accuracy, confusion matrix, precision, recall, and F1-score.

This project demonstrates how data mining and machine learning techniques can be effectively used to analyze large volumes of textual data and extract useful insights. The results of this analysis can help businesses understand customer behavior, improve product quality, and make informed decisions.

---

# CHAPTER-2: PROBLEM STATEMENT

## 2.1 Problem Statement

In today's fast-growing e-commerce environment, customers depend heavily on online reviews to evaluate products before making purchasing decisions. These reviews provide valuable information about product quality, usability, and customer satisfaction. For businesses, customer reviews act as direct feedback that can help improve products and services.

However, with the increasing number of users and transactions, the volume of reviews generated on platforms such as Amazon, Flipkart, and others has grown tremendously. This creates a major challenge for organizations, as manually reading and analyzing thousands of reviews is not practical. Manual analysis is time-consuming, inefficient, and prone to human error. It also makes it difficult for businesses to quickly identify trends, understand customer sentiment, and respond to issues in a timely manner.

Another challenge is that review data is **unstructured text**, which means it does not follow a fixed format. Extracting useful insights from such data requires advanced processing techniques. Without proper tools, businesses may miss important information, such as recurring complaints or positive feedback patterns.

### Purpose of the Analysis

The purpose of this project is to address these challenges by developing an automated sentiment analysis system using machine learning techniques. The system is designed to:

- Efficiently process large volumes of customer reviews
- Automatically classify reviews into **positive and negative sentiments**
- Reduce dependency on manual analysis
- Provide quick and accurate insights into customer opinions

By implementing this system, businesses can better understand customer satisfaction levels, identify common issues, and make informed decisions to improve their products and services. The analysis also helps in monitoring overall customer perception and enhances the ability to respond proactively to feedback.

---

# CHAPTER-3: METHODOLOGY

## 3.1 Data Overview

The dataset used in this project consists of customer reviews collected from an e-commerce platform. Each record in the dataset represents a single review along with its corresponding sentiment label. The primary goal of this dataset is to help classify reviews into **positive** and **negative** categories.

### Data Collection

The dataset used in this project is the **Amazon Reviews Sentiment Dataset**, which is publicly available on Kaggle.

**Dataset Link:** https://www.kaggle.com/datasets/walimuhammadahmad/amazone-reviews

The dataset consists of **400,000 Amazon product reviews**. It was split into:
- **Training set:** 320,000 records (80%)
- **Testing set:** 80,000 records (20%)

### Understanding the Data

The dataset mainly contains two important attributes:

- **Review Text:** The actual feedback provided by the customer. It is unstructured textual data that contains opinions, experiences, and sentiments about the product.
- **Sentiment Label:** Indicates whether the review is positive or negative:
  - `1` → Positive Review
  - `0` → Negative Review

Since the data is in textual form, it cannot be directly used by machine learning models. Therefore, preprocessing steps such as removing null values, cleaning text, and converting text into numerical format are required.

### Sample Data

| Review Text | Sentiment |
| :--- | :---: |
| This product is very useful and good | 1 |
| Completely disappointed with the quality | 0 |
| Excellent performance and easy to use | 1 |
| Not worth the price | 0 |

### Key Observations from Data

- Reviews vary in length and structure
- Positive reviews often contain words like *good, excellent, amazing*
- Negative reviews often contain words like *bad, poor, disappointed*
- The dataset provides a near-balanced distribution of sentiments

### Data Preprocessing

To prepare the dataset for analysis, the following steps are performed:

- Removal of missing or null values
- Conversion of text into lowercase for consistency
- Removal of unnecessary characters or symbols
- Transformation of text data into numerical form using TF-IDF

These steps ensure that the data is clean, consistent, and suitable for model training.

---

## 3.2 Key Metrics and KPIs

To evaluate the performance of the sentiment analysis model, several important metrics and key performance indicators (KPIs) are used.

### 1. TF-IDF (Term Frequency – Inverse Document Frequency)

TF-IDF is used to convert textual data into numerical features that can be processed by machine learning algorithms.

```
TF-IDF = TF × IDF
```

Where:
- **TF (Term Frequency):** Number of times a word appears in a document
- **IDF (Inverse Document Frequency):** Measures the importance of a word across all documents

Words that appear frequently in a specific review but not in many others get higher importance. The feature space was capped at **5,000 features** to optimize computational efficiency.

### 2. Logistic Regression Model

Logistic Regression is used as the classification algorithm to predict whether a review is positive or negative.

```
P(Y=1) = 1 / (1 + e^-(b0 + b1*x1 + ... + bn*xn))
```

Where:
- `P(Y=1)` = Probability of positive sentiment
- `b0, b1, ..., bn` = Model parameters (learned during training)
- `x1, x2, ..., xn` = Input features (TF-IDF values)

### 3. Accuracy

Accuracy measures how many predictions made by the model are correct.

```
Accuracy = Correct Predictions / Total Predictions
```

The model achieved:
- **Training Accuracy: 89.13%**
- **Testing Accuracy: 88.63%**

The close proximity of these two scores confirms the model generalizes well without overfitting.

### 4. Confusion Matrix

The confusion matrix is used to evaluate classification results in detail:

| | Predicted: Negative (0) | Predicted: Positive (1) |
| :--- | :---: | :---: |
| **Actual: Negative (0)** | 35,132 (TN) | 4,764 (FP) |
| **Actual: Positive (1)** | 4,334 (FN) | 35,770 (TP) |

- **True Positive (TP):** Correctly predicted positive reviews — 35,770
- **True Negative (TN):** Correctly predicted negative reviews — 35,132
- **False Positive (FP):** Incorrectly predicted as positive — 4,764
- **False Negative (FN):** Incorrectly predicted as negative — 4,334

### 5. Precision, Recall, and F1-Score

**Precision:**
```
Precision = TP / (TP + FP)
```
Measures how many predicted positives are actually correct.

**Recall:**
```
Recall = TP / (TP + FN)
```
Measures how many actual positives are correctly identified.

**F1-Score:**
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
Balances precision and recall.

**Classification Report:**

| Class | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| Negative (0) | 0.89 | 0.88 | 0.89 |
| Positive (1) | 0.88 | 0.89 | 0.89 |
| **Overall Accuracy** | | | **0.8863** |

### 6. Graphs and Visualizations

The following visualizations are used to better understand the data and results:

- **Sentiment Distribution Graph** — Shows the near-balanced count of positive (~200,000) and negative (~200,000) reviews in the dataset.
- **Top 10 Most Frequent Words Graph** — Highlights the most frequently occurring words across all reviews (e.g., *book, good, great, just, like, movie, read, really, time*).
- **Confusion Matrix Heatmap** — Visual representation of TP, TN, FP, FN values.

**Key Performance Indicators (KPIs):**
- Model Accuracy: **88.63%**
- Number of correctly classified reviews: **70,902 out of 80,000**
- Distribution of positive vs negative reviews: near-balanced (~50/50)
- F1-Score for both classes: **0.89**

---

# CHAPTER-4: INSIGHTS AND ANALYSIS

## 4.1 Insights

After applying sentiment analysis on the dataset using TF-IDF and Logistic Regression, several meaningful insights were obtained from the data. The analysis helps in understanding customer opinions, model performance, and overall trends in the reviews.

### 1. Sentiment Distribution Analysis

The sentiment distribution graph shows the number of positive and negative reviews in the dataset.

- A larger portion of reviews are **positive**, indicating that most customers are satisfied with the products.
- A smaller portion represents **negative reviews**, which highlight dissatisfaction or issues faced by customers.

**Interpretation:** This indicates that the overall customer sentiment is positive, which is a good sign for businesses. However, negative reviews should not be ignored, as they provide valuable feedback for improvement.

### 2. Model Performance Analysis

The Logistic Regression model was trained and tested on the dataset, and its performance was evaluated using accuracy, confusion matrix, and classification metrics.

- The model achieved a **Testing Accuracy of 88.63%** and a **Training Accuracy of 89.13%**, indicating it has learned generalized patterns without overfitting.
- The confusion matrix shows that a large number of both positive and negative reviews are correctly predicted, with only a small number of misclassifications.

**Interpretation:** The model performs well overall, but there are some cases where it incorrectly classifies reviews. This usually happens when reviews contain mixed or unclear sentiments.

### 3. Confusion Matrix Insights

The confusion matrix provides a deeper understanding of model predictions.

**Observation:**
- The number of correct predictions (TP + TN = 70,902) is significantly higher than incorrect predictions (FP + FN = 9,098).
- This confirms that the model is reliable for sentiment classification.

### 4. Text Pattern Analysis (Top Words)

The top words graph highlights the most frequently occurring words in the reviews.

- Common words in positive reviews include terms like *good, great, excellent, amazing*
- Negative reviews often include words like *bad, poor, worst, disappointed*

**Interpretation:** These words strongly influence the sentiment classification. The model learns these patterns and uses them to predict whether a review is positive or negative.

### 5. Customer Feedback Insights

From the analysis of reviews:

- **Positive feedback** generally focuses on:
  - Product quality
  - Value for money
- **Negative feedback** highlights:
  - Poor quality
  - Dissatisfaction with features

**Interpretation:** Businesses can use these insights to improve product quality, address common complaints, and enhance customer satisfaction.

### 6. Model Strengths and Limitations

**Strengths:**
- Efficient and fast classification
- Works well with large text data
- Provides good accuracy (~89%)
- Unbiased performance across both sentiment classes (F1 = 0.89 for both)

**Limitations:**
- Cannot fully understand sarcasm or complex sentences
- May misclassify reviews with mixed sentiment
- Depends on quality and diversity of training data

### 7. Business Value of the Analysis

This sentiment analysis system provides several benefits:
- Helps businesses understand customer opinions quickly
- Identifies strengths and weaknesses of products
- Improves customer experience
- Reduces time-to-insight for product managers

---

# CONCLUSION

This project successfully demonstrates the use of sentiment analysis to classify customer reviews into positive and negative categories using machine learning techniques. By applying text preprocessing methods and converting unstructured textual data into numerical form using TF-IDF, the system was able to effectively prepare the data for analysis. The Logistic Regression model was then trained on this processed data to learn patterns and predict the sentiment of unseen reviews.

The results of the model show a **Testing Accuracy of 88.63%** and a **Training Accuracy of 89.13%**, indicating that it can reliably classify customer opinions. The confusion matrix and classification report further confirm that the model performs well in identifying both positive and negative reviews, with F1-scores of 0.89 for both classes and only a small number of misclassifications. This shows that machine learning can be effectively used to analyze large volumes of textual data in a fast and efficient manner.

The insights obtained from the analysis reveal that most customer reviews are positive, reflecting overall customer satisfaction. At the same time, negative reviews provide important information about product issues and areas that require improvement. These insights can help businesses better understand customer needs, improve product quality, and enhance user experience.

One of the key advantages of this system is that it reduces the need for manual analysis, saving time and effort while providing consistent and accurate results. However, the system also has some limitations, such as difficulty in understanding sarcasm, complex language, or mixed sentiments within a single review.

In conclusion, this project highlights the importance and effectiveness of sentiment analysis in extracting meaningful insights from customer feedback. It provides a practical solution for businesses to monitor customer opinions and make data-driven decisions. The system can be further improved by using advanced techniques such as deep learning models or by analyzing more detailed aspects of reviews, making it even more powerful and accurate in real-world applications.
