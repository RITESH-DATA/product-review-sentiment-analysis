import pandas as pd
import re
from collections import Counter

# Load dataset
df = pd.read_csv("data/IMDB Dataset.csv")

# Cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

df["clean_review"] = df["review"].apply(clean_text)

# Positive reviews only
positive_reviews = " ".join(
    df[df["sentiment"] == "positive"]["clean_review"]
)

# Count words
words = positive_reviews.split()

word_counts = Counter(words)

print("\nTop 20 Most Common Words in Positive Reviews:\n")

for word, count in word_counts.most_common(20):
    print(f"{word}: {count}")