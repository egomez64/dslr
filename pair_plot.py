import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


df = pd.read_csv("datasets/dataset_train.csv")
num_df = df.select_dtypes(include=["number"])
if "Index" in num_df.columns:
    num_df = num_df.drop(columns="Index")
features = num_df.columns
houses = df["Hogwarts House"].unique()
colors = ["red", "yellow", "blue", "green"]
n = len(features)
fig, axes = plt.subplots(n, n, figsize=(15, 15))
for i in range(n):
    for j in range(n):
        ax = axes[i, j]
        if i == j:
            # Histogramme sur la diagonale
            ax.hist(num_df[features[i]].dropna(), bins=20, alpha=0.7)
        else:
            # Scatter plot hors diagonale
            for house, color in zip(houses, colors):
                subset = df[df["Hogwarts House"] == house]
                ax.scatter(
                    subset[features[j]],
                    subset[features[i]],
                    alpha=0.5,
                    color=color,
                    s=10
                )
        if i == n - 1:
            ax.set_xlabel(features[j])
        else:
            ax.set_xticks([])
        if j == 0:
            ax.set_ylabel(features[i])
        else:
            ax.set_yticks([])
plt.tight_layout()
plt.show()