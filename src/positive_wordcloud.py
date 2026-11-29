import pandas as pd
import re
from wordcloud import WordCloud
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/IMDB Dataset.csv")

# Cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

df["clean_review"] = df["review"].apply(clean_text)

# Positive reviews
positive_reviews = " ".join(
    df[df["sentiment"] == "positive"]["clean_review"]
)

# Remove stopwords
words = [
    word
    for word in positive_reviews.split()
    if word not in ENGLISH_STOP_WORDS
]

text = " ".join(words)

# Generate word cloud
wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate(text)

# Plot
plt.figure(figsize=(12,6))

plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")

plt.title("Positive Review Word Cloud")

plt.savefig(
    "images/positive_wordcloud.png",
    bbox_inches="tight"
)

plt.show()