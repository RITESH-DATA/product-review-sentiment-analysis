import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load data
df = pd.read_csv("data/IMDB Dataset.csv")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

df["clean_review"] = df["review"].apply(clean_text)

X = df["clean_review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Test Reviews
reviews = [
    "This movie was absolutely amazing with fantastic acting.",
    "Worst movie I have ever watched. Completely boring."
]

for review in reviews:
    review_clean = clean_text(review)

    review_vector = vectorizer.transform([review_clean])

    prediction = model.predict(review_vector)[0]

    print("\nReview:")
    print(review)

    print("Prediction:")
    print(prediction)