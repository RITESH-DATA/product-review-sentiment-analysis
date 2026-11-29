import matplotlib.pyplot as plt

models = [
    "Naive Bayes",
    "Logistic Regression"
]

accuracy = [
    0.848,
    0.883
]

plt.figure(figsize=(8, 5))

bars = plt.bar(
    models,
    accuracy
)

plt.ylim(0.8, 0.9)

plt.ylabel("Accuracy")
plt.title("Model Performance Comparison")

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.3f}",
        ha="center",
        va="bottom"
    )

plt.savefig(
    "images/model_comparison.png",
    bbox_inches="tight"
)

plt.show()