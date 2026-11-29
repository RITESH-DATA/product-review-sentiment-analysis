import pandas as pd
import re
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Load dataset
df = pd.read_csv("data/IMDB Dataset.csv")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

df["clean_review"] = df["review"].apply(clean_text)

positive_reviews = " ".join(
    df[df["sentiment"] == "positive"]["clean_review"]
)

words = positive_reviews.split()

# Remove stopwords
words = [
    word
    for word in words
    if word not in ENGLISH_STOP_WORDS
]

word_counts = Counter(words)

print("\nTop 20 Meaningful Words:\n")

for word, count in word_counts.most_common(20):
    print(f"{word}: {count}")