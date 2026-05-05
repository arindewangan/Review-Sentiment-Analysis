# Viva Preparation — Sentiment Analysis using Logistic Regression

---

## Project Summary

A complete end-to-end Machine Learning project that classifies Amazon product reviews as **Positive** or **Negative** using **Logistic Regression** and **TF-IDF** text vectorization. The project includes a live interactive web application built with **Streamlit**.

- **Dataset:** 400,000 Amazon product reviews (Kaggle)
- **Algorithm:** Logistic Regression (Binary Classification) with hyperparameter tuning
- **Accuracy:** 88.93% (Test) | 89.66% (Train)
- **Web App:** 4 tabs — Sentiment Analyzer, Batch Analysis, Model Metrics, Dataset Overview
- **Pipeline:** Load → Preprocess → EDA → Split → Vectorize → Tune → Train → Evaluate

---

## Team Roles

Both members are ML students and contributed to the machine learning pipeline together. For presentation purposes, here is a natural split:

### Person 1 — Data & Model
- Dataset selection, loading, and cleaning
- Text preprocessing (lowercasing, removing punctuation)
- Exploratory data analysis (class distribution, review length distribution)
- Train/test split strategy and why 80/20 was chosen over cross-validation
- TF-IDF vectorization — understanding, implementation, and why max_features=10000
- Hyperparameter tuning — testing C values (0.1, 1.0, 10.0) and selecting the best
- Logistic Regression training and the reasoning behind choosing it
- Jupyter Notebook

### Person 2 — Evaluation & Application
- Model evaluation — understanding and explaining accuracy, precision, recall, F1-score, confusion matrix
- Interpreting the results (why all metrics are ~88.93%, what the confusion matrix tells us)
- Confidence score using `predict_proba`
- Batch prediction logic in `model.py`
- Streamlit web application (all 4 tabs)
- Splitting code into `model.py` and `app.py`
- README documentation

---

## How to Pitch the Project

### Opening (30 seconds)
> "We built a sentiment analysis system that reads Amazon product reviews and automatically tells you whether the review is positive or negative. We trained a machine learning model on 400,000 real reviews and built a web app where anyone can type a review or upload a file and get instant predictions."

### Walk Through the App (demo order)
1. Open the app — point out the title and the 4 tabs
2. **Tab 1 — Sentiment Analyzer:** Type a review, show the prediction and confidence score
3. **Tab 2 — Batch Analysis:** Upload a CSV, show the summary and download button
4. **Tab 4 — Dataset Overview:** Show the 400K dataset and class distribution chart
5. **Tab 3 — Model Metrics:** Explain the 88.93% accuracy, train vs test accuracy, and confusion matrix

### Closing (15 seconds)
> "The model is trained automatically when the app starts — no separate training step needed. The code is split into two files: model.py handles all the machine learning, and app.py handles the user interface."

---

## Project Motivation

- Online platforms like Amazon receive millions of reviews daily — manually reading them is impossible
- Businesses need to know quickly whether customer feedback is positive or negative
- Automating this with ML saves time and scales to any volume of reviews
- This project demonstrates a real-world NLP use case that is simple enough to understand but powerful enough to be useful

---

## Real-World Use Cases

| Use Case | Description |
|---|---|
| E-commerce | Automatically tag product reviews as positive/negative |
| Customer Support | Prioritize negative feedback for faster response |
| Brand Monitoring | Track public sentiment about a product or brand |
| Market Research | Analyze bulk survey or feedback data |
| App Stores | Classify app reviews to identify issues quickly |

---

## Project Results (from notebook output)

| Metric | Value |
|---|---|
| Total Dataset Size | 400,000 reviews |
| Training Set | 320,000 (80%) |
| Test Set | 80,000 (20%) |
| Positive Reviews | 200,000 |
| Negative Reviews | 200,000 |
| Average Review Length | 78 words |
| Best max_features | 10,000 |
| Best C | 1.0 |
| Train Accuracy | **89.66%** |
| Test Accuracy | **88.93%** |
| Precision (weighted) | **88.93%** |
| Recall (weighted) | **88.93%** |
| F1-Score (weighted) | **88.93%** |

### Confusion Matrix

|  | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | 35,132 (correct) | 4,764 (wrong) |
| **Actual Positive** | 4,334 (wrong) | 35,770 (correct) |

The model correctly classified ~70,900 out of 80,000 test reviews.

---

## Possible Questions and Answers

### About the Dataset

**Q: Where did you get the dataset?**
A: From Kaggle — it is the Amazon Reviews dataset with 400,000 reviews, each labeled as 1 (Positive) or 0 (Negative).

**Q: Is the dataset balanced?**
A: Yes, it is almost perfectly balanced — approximately 200,000 positive and 200,000 negative reviews. This is important because an imbalanced dataset can make the model biased toward the majority class.

**Q: Did you do any data preprocessing?**
A: Yes. We applied several preprocessing steps: dropped rows with missing values, selected only the text and label columns, converted labels to integers, and cleaned the text by lowercasing, removing punctuation and special characters, and collapsing extra spaces. The TF-IDF vectorizer also handles stop word removal internally.

---

### About TF-IDF

**Q: What is TF-IDF?**
A: TF-IDF stands for Term Frequency-Inverse Document Frequency. It converts text into numbers. TF measures how often a word appears in a review. IDF reduces the weight of words that appear in almost every review (like "the", "is") because they carry little meaning. The result is a numerical vector for each review.

**Q: Why did you use TF-IDF instead of just counting words?**
A: Simple word counts (Bag of Words) treat all words equally. TF-IDF gives more weight to words that are important in a specific review but rare across the whole dataset — which makes it better at capturing meaningful words.

**Q: Why max_features=10000?**
A: We actually tested four values in the notebook — 1000, 3000, 5000, and 10000. The results were: 1000→85.59%, 3000→87.84%, 5000→88.49%, 10000→88.93%. 10000 gave the best accuracy so we chose it.

**Q: Did you do any EDA?**
A: Yes. We checked the class distribution (200,000 positive and 200,000 negative — perfectly balanced) and the review length distribution. The average review is 78 words, shortest is 6 words, longest is 230 words. This helped us confirm the dataset is balanced and understand the data before training.

**Q: Why do you fit the vectorizer only on training data?**
A: To prevent data leakage. If we fit on the full dataset, the model would indirectly "see" the test data during training, which would give artificially better results. We fit only on training data and transform both sets using that same vocabulary.

---

### About Logistic Regression

**Q: What is Logistic Regression?**
A: Despite the name, it is a classification algorithm. It calculates the probability that a review belongs to the Positive class. If the probability is above 0.5, it predicts Positive; otherwise Negative.

**Q: Why did you choose Logistic Regression?**
A: It is simple, fast, interpretable, and works very well for text classification tasks. It is a strong baseline model that performs well with TF-IDF features. More complex models like BERT would give higher accuracy but require GPU, are much harder to train, and are harder to explain.

**Q: Did you do any hyperparameter tuning?**
A: Yes. We tuned the regularization parameter C by testing three values: 0.1, 1.0, and 10.0. The results were: C=0.1→88.05%, C=1.0→88.93%, C=10.0→88.78%. C=1.0 gave the best test accuracy. Interestingly, C=10.0 had slightly higher train accuracy (89.98%) but lower test accuracy — a sign of mild overfitting. So C=1.0 was the right choice.

**Q: What does max_iter=1000 mean?**
A: It sets the maximum number of iterations the optimizer runs to find the best model parameters. With 320,000 training samples, we need more iterations than the default (100) to fully converge.

**Q: Is Logistic Regression a supervised or unsupervised algorithm?**
A: Supervised. We train it on labeled data — each review already has a correct label (0 or 1).

---

### About Model Evaluation

**Q: What is accuracy?**
A: The percentage of total predictions that were correct. Our model gets 88.93% test accuracy — meaning it correctly classifies about 71,144 out of 80,000 test reviews.

**Q: Do you report train accuracy?**
A: Yes. Train accuracy is 89.66% and test accuracy is 88.93%. The gap is only 0.73%, which is very small and shows the model is not overfitting — it generalizes well to unseen data.

**Q: What is precision?**
A: Of all reviews the model predicted as Positive, what percentage were actually Positive. Our precision is ~88.93%.

**Q: What is recall?**
A: Of all reviews that were actually Positive, what percentage did the model correctly identify. Our recall is ~88.93%.

**Q: What is F1-Score?**
A: The harmonic mean of Precision and Recall. It is useful when you want a single number that balances both. Our F1 is ~88.93%.

**Q: Why are accuracy, precision, recall, and F1 all the same (88.93%)?**
A: Because the dataset is almost perfectly balanced (equal positive and negative reviews). When classes are balanced, weighted averages of these metrics converge to the same value as accuracy. It is mathematically expected, not a bug.

**Q: What does the confusion matrix tell you?**
A: It shows exactly where the model makes mistakes:
- 35,132 negative reviews correctly predicted as negative
- 35,770 positive reviews correctly predicted as positive
- 4,764 negative reviews wrongly predicted as positive (false positives)
- 4,334 positive reviews wrongly predicted as negative (false negatives)

**Q: Is 88.93% a good accuracy?**
A: Yes, for a simple baseline model like Logistic Regression on raw text, 88.93% on 80,000 test samples is strong. More complex models like BERT could push this higher, but they are much harder to train and explain.

---

### About the Web Application

**Q: What is Streamlit?**
A: Streamlit is a Python library that lets you build interactive web applications with just Python code — no HTML, CSS, or JavaScript needed. It is widely used for ML demos and dashboards.

**Q: Why does the app train the model on startup instead of loading a saved file?**
A: We deliberately chose not to save the model to disk (.pkl files). Instead, the model trains in memory when the app starts and is cached using `@st.cache_resource`, so it only trains once per session. This keeps the project clean — no extra files to manage.

**Q: What is @st.cache_resource?**
A: A Streamlit decorator that caches the result of a function. The first time `load_model()` is called, it trains the model and stores it in memory. Every subsequent call returns the cached version instantly, so the model does not retrain on every page interaction.

**Q: What does the confidence score mean?**
A: Logistic Regression outputs a probability for each class. The confidence score is the probability assigned to the predicted class, shown as a percentage. For example, 91% confidence means the model is 91% sure the review is Positive.

**Q: How does the batch analysis work?**
A: The user uploads a CSV file. The app reads it, runs all reviews through the vectorizer and model at once, and returns a new table with Sentiment and Confidence columns for every row. The user can then download the results as a CSV.

**Q: Why did you split the code into model.py and app.py?**
A: Separation of concerns. `model.py` contains only ML logic — training, prediction. `app.py` contains only UI logic — Streamlit layout and user interaction. This makes the code cleaner, easier to maintain, and easier to explain.

---

### About the Project Overall

**Q: What is NLP?**
A: Natural Language Processing — a branch of AI that deals with understanding and processing human language. Sentiment analysis is one of the most common NLP tasks.

**Q: What is sentiment analysis?**
A: The task of automatically identifying whether a piece of text expresses a positive, negative, or neutral opinion.

**Q: What is binary classification?**
A: A type of machine learning task where the output is one of exactly two classes. In our case: Positive (1) or Negative (0).

**Q: What is the difference between training and testing data?**
A: Training data is used to teach the model — it learns patterns from this data. Testing data is kept separate and used only to evaluate how well the model performs on data it has never seen before.

**Q: What is random_state=42?**
A: A seed for the random number generator used in the train/test split. Setting it to a fixed value ensures the split is the same every time you run the code, making results reproducible.

**Q: What would happen if you trained on the full dataset without a test split?**
A: The model would appear to perform perfectly because it has already seen all the data. But it would likely perform poorly on new, unseen reviews — this is called overfitting.

---

### About Machine Learning Concepts

**Q: What is machine learning?**
A: Machine learning is a method where a computer learns patterns from data automatically, without being explicitly programmed with rules. Instead of writing "if the review contains 'amazing' then it is positive", we feed thousands of examples and let the algorithm figure out the patterns itself.

**Q: What is the difference between ML and traditional programming?**
A: In traditional programming, you write rules and the computer follows them. In ML, you give the computer data and expected outputs, and it learns the rules on its own.

**Q: What is a feature in machine learning?**
A: A feature is an individual measurable input to the model. In our project, each of the 10,000 TF-IDF word scores is a feature. So each review is represented as a vector of 10,000 numbers.

**Q: What is a label?**
A: The label is the correct answer we want the model to predict. In our case, 1 = Positive and 0 = Negative. Labels are provided in the training data so the model can learn from them.

**Q: What is overfitting?**
A: When a model learns the training data too well — including its noise and exceptions — and performs poorly on new data. Our training accuracy (89.66%) is slightly higher than test accuracy (88.93%), a gap of only 0.73%, which is normal and shows the model is not significantly overfitting.

**Q: What is underfitting?**
A: When a model is too simple to capture the patterns in the data, resulting in poor performance on both training and test data. Logistic Regression can underfit on very complex tasks, but it works well here.

**Q: What is a hyperparameter?**
A: A setting you choose before training that controls how the model learns. Examples in our project: `max_features=10000` in TF-IDF, `test_size=0.2` in the split, `max_iter=1000` and `C=1.0` in Logistic Regression. These are not learned from data — we set them manually.

**Q: What is the sigmoid function?**
A: Logistic Regression uses the sigmoid function to convert any number into a probability between 0 and 1. The formula is: σ(x) = 1 / (1 + e^(-x)). If the output is above 0.5, the model predicts Positive; below 0.5, it predicts Negative.

**Q: What is a decision boundary?**
A: The threshold that separates one class from another. In Logistic Regression, the default decision boundary is 0.5 — if the predicted probability is above 0.5, it is Positive; otherwise Negative.

**Q: What is the cost/loss function in Logistic Regression?**
A: Logistic Regression uses **log loss** (also called binary cross-entropy). It penalizes the model more when it is confidently wrong. The optimizer minimizes this loss during training to find the best model weights.

**Q: What is gradient descent?**
A: The optimization algorithm used to minimize the loss function. It iteratively adjusts the model's weights in the direction that reduces the loss. `max_iter=1000` controls how many steps it takes.

---

### About Text Processing

**Q: What is a stop word?**
A: Common words like "the", "is", "and", "a" that appear in almost every sentence but carry no useful meaning for classification. We remove them using `stop_words="english"` in TF-IDF to reduce noise.

**Q: What is tokenization?**
A: The process of splitting text into individual words or tokens. TF-IDF does this internally before computing word frequencies.

**Q: What is a vocabulary in NLP?**
A: The set of all unique words the model knows about. Our vocabulary is limited to the top 5,000 words by TF-IDF. Any word not in this vocabulary is ignored during prediction.

**Q: What happens if a review contains words not in the vocabulary?**
A: Those words are simply ignored. The model still makes a prediction based on the words it does recognize. If none of the words are in the vocabulary, the review gets a zero vector and the model will predict based on its default bias.

**Q: What is a sparse matrix?**
A: A matrix where most values are zero. Our TF-IDF matrix has shape (320,000 × 5,000) but most entries are 0 because each review only contains a small fraction of the 5,000 vocabulary words. Scikit-learn stores this efficiently to save memory.

**Q: What is Bag of Words?**
A: A simpler text representation where each word is counted but order is ignored. TF-IDF is an improvement over Bag of Words because it also weighs words by how unique they are across documents.

**Q: Does TF-IDF consider word order?**
A: No. TF-IDF treats each review as a "bag" of words — it only cares about which words appear and how often, not their order. This means "good, not bad" and "not good, bad" would produce similar vectors.

---

### About the Project Design

**Q: Why did you use 80/20 split and not 70/30 or 90/10?**
A: 80/20 is the most common standard split. It gives the model enough data to learn (320,000 samples) while keeping a large enough test set (80,000 samples) for reliable evaluation.

**Q: Why not use cross-validation?**
A: Cross-validation trains the model multiple times (e.g., 5-fold = 5 training runs). With 400,000 samples, a single 80/20 split already gives a very reliable estimate of performance — the test set alone has 80,000 samples. Cross-validation would be much slower and is more important for small datasets where a single split might not be representative.

**Q: Could you use a different algorithm instead of Logistic Regression?**
A: Yes. Alternatives include Naive Bayes (faster, slightly less accurate), SVM (often better for text but slower), Random Forest (handles non-linear patterns), or deep learning models like BERT (much more accurate but requires GPU and is complex). We chose Logistic Regression for its simplicity and strong performance on TF-IDF features.

**Q: What is Naive Bayes and how does it compare?**
A: Naive Bayes is another popular algorithm for text classification. It is faster to train but assumes all features (words) are independent of each other, which is rarely true. Logistic Regression generally achieves better accuracy.

**Q: What is SVM?**
A: Support Vector Machine — an algorithm that finds the best boundary (hyperplane) to separate two classes. It often performs well on text data but is slower to train than Logistic Regression on large datasets.

**Q: Why not use a neural network?**
A: Neural networks (especially transformers like BERT) would likely give higher accuracy, but they require significantly more computational resources, are harder to train, and are much harder to explain. For a beginner ML project, Logistic Regression is the right choice.

**Q: What is the difference between model.py and app.py in your project?**
A: `model.py` contains all machine learning logic — data loading, training, and prediction functions. `app.py` contains the Streamlit web interface. This separation means the ML code can be tested and used independently of the UI.

**Q: How long does the model take to train?**
A: On a standard laptop, training on 320,000 reviews with TF-IDF and Logistic Regression takes roughly 30–60 seconds. The `@st.cache_resource` decorator ensures it only trains once per app session.

**Q: What would you do differently if you had more time?**
A: We would try BERT or a similar transformer model for higher accuracy, add a neutral sentiment class, save the trained model to disk so the app loads faster, test on reviews from other domains to check generalization, and try more C values or other hyperparameters like different solvers.

---

### Tricky / Deep Questions

**Q: Can the model handle sarcasm?**
A: No. Sarcasm like "Oh great, it broke on day one" would likely be misclassified as Positive because TF-IDF sees the word "great" without understanding context. This is a known limitation of bag-of-words approaches.

**Q: What if someone writes a review in a different language?**
A: The model would likely perform poorly because it was trained only on English reviews. The TF-IDF vocabulary is built from English words, so non-English words would mostly be out-of-vocabulary and ignored.

**Q: What is the difference between predict() and predict_proba()?**
A: `predict()` returns the final class label (0 or 1). `predict_proba()` returns the probability for each class — for example, [0.12, 0.88] means 12% chance Negative, 88% chance Positive. We use `predict_proba()` to show the confidence score.

**Q: What does it mean when the confidence score is close to 50%?**
A: It means the model is uncertain — the review could go either way. This often happens with neutral or ambiguous reviews like "It is okay, nothing special."

**Q: Is your model biased?**
A: The dataset is balanced, so the model is not biased toward predicting one class more than the other. However, it may be biased toward the language style of Amazon reviews and may not generalize well to other types of text.

**Q: What is the difference between macro average and weighted average in the classification report?**
A: Macro average treats all classes equally regardless of how many samples each has. Weighted average accounts for class size — classes with more samples have more influence. Since our dataset is balanced, both give nearly identical values.

**Q: What is support in the classification report?**
A: Support is the number of actual samples in each class in the test set. For our project: 39,896 negative and 40,104 positive reviews in the test set.

**Q: What would happen if the dataset was imbalanced — say 90% positive and 10% negative?**
A: The model would likely predict Positive most of the time and achieve 90% accuracy without actually learning anything useful. In that case, accuracy alone would be misleading, and we would rely more on precision, recall, and F1-score to evaluate performance.

---

## Limitations and Improvements

### Current Limitations
- The model only classifies reviews as Positive or Negative — no neutral category
- TF-IDF does not understand word order or context (e.g., "not good" and "good" are treated similarly)
- The model is trained only on Amazon reviews — it may not generalize well to other domains (e.g., movie reviews, tweets)
- Training on 400,000 reviews takes time on startup

### Possible Improvements

| Improvement | Description |
|---|---|
| Add Neutral class | Extend to 3-class classification (Positive, Neutral, Negative) |
| Use BERT / Transformers | Deep learning models that understand context and word order — significantly higher accuracy |
| Add neutral detection | Handle reviews that are neither clearly positive nor negative |
| Domain adaptation | Fine-tune on domain-specific data (e.g., restaurant reviews, movie reviews) |
| Save model to disk | Cache the trained model as a file so the app loads instantly on restart |
| Add more languages | Extend to non-English reviews |
| Star rating prediction | Instead of binary, predict the star rating (1–5) |
| Explainability | Show which specific words most influenced the prediction |
