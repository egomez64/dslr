import pandas as pd
import numpy as np
import sys
import json


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def predict_proba(X, theta):
    return sigmoid(np.dot(X, theta))


def denormalizer(X, means, stds):
    X_norm = X.copy()

    for i in range(X.shape[1]):
        mu = means[i]
        sigma = stds[i]

        if sigma != 0:
            X_norm[:, i] = (X[:, i] - mu) / sigma
        else:
            X_norm[:, i] = X[:, i]

    return X_norm


def main():

    if len(sys.argv) != 3:
        print("Error: you must give a dataset to predict and a weight file to this program!")
        sys.exit(1)

    dataset_path = sys.argv[1]
    weights_path = sys.argv[2]

    # Load dataset
    df = pd.read_csv(dataset_path)

    if "Index" not in df.columns:
        print("Dataset must contain Index column.")
        sys.exit(1)

    indices = df["Index"].values

    # Remove Index and Hogwarts House if present
    df = df.drop(columns=["Index"], errors="ignore")
    df = df.drop(columns=["Hogwarts House"], errors="ignore")

    # Keep only numeric features
    df = df.select_dtypes(include=["number"])

    # Drop NaN rows (important: same rows must align)
    df = df.fillna(0)

    X = df.values

    # Load weights
    with open(weights_path, "r") as f:
        model_data = json.load(f)

    thetas = model_data["thetas"]
    means = model_data["means"]
    stds = model_data["stds"]

    # Normalize
    X = denormalizer(X, means, stds)

    # Add bias
    bias = np.ones((X.shape[0], 1))
    X = np.hstack((bias, X))

    predictions = []

    for x in X:
        probs = {}

        for house, theta in thetas.items():
            theta = np.array(theta)
            probs[house] = sigmoid(np.dot(x, theta))

        predicted_house = max(probs, key=probs.get)
        predictions.append(predicted_house)

    # Create output file
    output_df = pd.DataFrame({
        "Index": indices,
        "Hogwarts House": predictions
    })

    output_df.to_csv("houses.csv", index=False)

    print("Prediction complete. Results saved to houses.csv")


if __name__ == "__main__":
    main()