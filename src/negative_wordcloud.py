import pandas as pd
import re
from wordcloud import WordCloud
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import matplotlib.pyplot as plt

df = pd.read_csv("data/IMDB Dataset.csv")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

df["clean_review"] = df["review"].apply(clean_text)

negative_reviews = " ".join(
    df[df["sentiment"] == "negative"]["clean_review"]
)

words = [
    word
    for word in negative_reviews.split()
    if word not in ENGLISH_STOP_WORDS
]

text = " ".join(words)

wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate(text)

plt.figure(figsize=(12,6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")

plt.title("Negative Review Word Cloud")

plt.savefig(
    "images/negative_wordcloud.png",
    bbox_inches="tight"
)

plt.show()