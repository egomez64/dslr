import pandas as pd
import matplotlib.pyplot as plt
import math


df = pd.read_csv("datasets/dataset_train.csv")
num_features = df.select_dtypes(include=["number"]).columns.tolist()
if "Index" in num_features:
    num_features.remove("Index")
houses = df["Hogwarts House"].unique()
colors = ["red", "yellow", "blue", "green"]  # correspond à chaque maison
n_features = len(num_features)
cols = 3
rows = math.ceil(n_features / cols)
fig, axes = plt.subplots(rows, cols, figsize=(18, 5 * rows))
axes = axes.flatten()
for i, feature in enumerate(num_features):
    ax = axes[i]
    for house, color in zip(houses, colors):
        data = df[df["Hogwarts House"] == house][feature].dropna()
        ax.hist(data, bins=15, alpha=0.5, label=house, color=color)
    ax.set_title(feature)
    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right")
plt.tight_layout()
plt.show()