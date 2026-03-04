import matplotlib
matplotlib.use("TkAgg")
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("datasets/dataset_train.csv")
num_df = df.select_dtypes(include=["number"])
if "Index" in num_df.columns:
    num_df = num_df.drop(columns="Index")
# Calcul matrice de corrélation
corr_matrix = num_df.corr()
# Trouver la paire avec corrélation max (hors diagonale)
corr_matrix_values = corr_matrix.abs().values
np.fill_diagonal(corr_matrix_values, 0)
max_corr_index = np.unravel_index(
    corr_matrix_values.argmax(),
    corr_matrix_values.shape
)
feature1 = corr_matrix.columns[max_corr_index[0]]
feature2 = corr_matrix.columns[max_corr_index[1]]
print(f"Most similar features: {feature1} and {feature2}")
# Scatter plot
plt.figure(figsize=(8, 6))
houses = df["Hogwarts House"].unique()
colors = ["red", "yellow", "blue", "green"]
for house, color in zip(houses, colors):
    subset = df[df["Hogwarts House"] == house]
    plt.scatter(
        subset[feature1],
        subset[feature2],
        alpha=0.5,
        label=house,
        color=color
    )
plt.xlabel(feature1)
plt.ylabel(feature2)
plt.title(f"Scatter plot: {feature1} vs {feature2}")
plt.legend()
plt.tight_layout()
plt.show()