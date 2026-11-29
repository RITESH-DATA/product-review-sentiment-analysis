import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/IMDB Dataset.csv")

# review length
df["review_length"] = df["review"].apply(len)

print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())

print("\nAverage Review Length:")
print(df.groupby("sentiment")["review_length"].mean())

# visualization
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="review_length",
    hue="sentiment",
    bins=50
)

plt.title("Review Length Distribution by Sentiment")

plt.savefig(
    "images/review_length_distribution.png",
    bbox_inches="tight"
)

plt.show()
