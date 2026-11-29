import pandas as pd
import re

# Load dataset
df = pd.read_csv("data/IMDB Dataset.csv")

# Text cleaning function
def clean_text(text):
    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove punctuation, numbers, special characters
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    return text

# Create cleaned review column
df["clean_review"] = df["review"].apply(clean_text)

# Show sample review
print("\n" + "="*50)
print("ORIGINAL REVIEW")
print("="*50)
print(df["review"][0][:500])

print("\n" + "="*50)
print("CLEANED REVIEW")
print("="*50)
print(df["clean_review"][0][:500])

print("\n" + "="*50)
print("TEXT CLEANING COMPLETE")
print("="*50)
