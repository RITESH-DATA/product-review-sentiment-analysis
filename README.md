🤖 Product Review Sentiment Analysis

An NLP (Natural Language Processing) project that classifies IMDb movie reviews as positive or negative using machine learning techniques.

🎯 Project Objective

The goal of this project is to analyze movie review text and predict whether a review expresses a positive or negative sentiment.

This project demonstrates a complete NLP workflow including:

Text Cleaning
Stopword Removal
TF-IDF Vectorization
Sentiment Classification
Model Evaluation
Data Visualization

📂 Dataset

IMDb Movie Reviews Dataset
50,000 movie reviews
Balanced dataset:
25,000 Positive Reviews
25,000 Negative Reviews

📊 Exploratory Data Analysis

Review Length Distribution

![Review Length Distribution](images/review_length_distribution.png)


Positive Review Word Cloud

![Positive Word Cloud](images/positive_wordcloud.png)


Negative Review Word Cloud

![Negative Word Cloud](images/negative_wordcloud.png)


Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)


Model Comparison

![Model Comparison](images/model_comparison.png)





🧹 Text Preprocessing

The following preprocessing steps were applied:

Convert text to lowercase
Remove HTML tags
Remove punctuation and special characters
Remove stopwords

Example

Original Review

This movie was absolutely amazing!!! <br /><br />

Cleaned Review

This movie was absolutely amazing

🧠 Feature Engineering

TF-IDF (Term Frequency–Inverse Document Frequency) was used to convert text data into numerical features suitable for machine learning models.

TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

🤖 Models Trained

Model	               Accuracy
Logistic Regression	  88.3%
Naive Bayes	          84.8%

🏆 Best Model: Logistic Regression

📈 Model Performance Comparison

Model Comparison

📉 Confusion Matrix

Confusion Matrix

The Logistic Regression model correctly classified the vast majority of reviews while maintaining balanced precision and recall across both sentiment classes.

🔍 Sample Predictions

Review 1

This movie was absolutely amazing with fantastic acting.

Prediction:

Positive

Review 2

Worst movie I have ever watched. Completely boring.

Prediction:

Negative

🛠 Technologies Used

Python
Pandas
Scikit-Learn
Matplotlib
Seaborn
WordCloud
VS Code
Git
GitHub

📁 Project Structure
product-review-sentiment-analysis/
│
├── data/
├── images/
├── src/
├── README.md
└── requirements.txt

🚀 Key Results

✅ Built a complete NLP pipeline

✅ Compared multiple sentiment classification models

✅ Achieved 88.3% accuracy using Logistic Regression

✅ Generated meaningful NLP visualizations

✅ Created a reusable sentiment prediction system

✅ Demonstrated end-to-end oy the model using Streamlit

Add real-time sentiment prediction through a web application
Experiment with deep learning approaches (LSTM, BERT)
