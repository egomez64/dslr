import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json
import describe as des
import sys


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def predict_proba(X, theta):
    return sigmoid(np.dot(X, theta))


def cost_func(X, y, theta):
    m = len(y)
    h = predict_proba(X, theta)
    eps = 1e-15
    h = np.clip(h, eps, 1 - eps)
    return (-1/m) * np.sum(
        y * np.log(h) + (1 - y) * np.log(1 - h)
    )


def gradient_descent(X, y, theta, alpha, iterations):
    m = len(y)

    for _ in range(iterations):
        h = predict_proba(X, theta)
        gradient = (1/m) * np.dot(X.T, (h - y))
        theta -= alpha * gradient

    return theta


def normalize(X):
    means = []
    stds = []

    X_norm = X.copy()

    for i in range(X.shape[1]):
        col = X[:, i]

        mu = des.mean(col)
        sigma = des.std(col)

        means.append(mu)
        stds.append(sigma)

        if sigma != 0:
            X_norm[:, i] = (col - mu) / sigma
        else:
            X_norm[:, i] = col

    return X_norm, means, stds


def main():

    if len(sys.argv) != 2:
        print("Error: you must give a dataset to train the model!")
        sys.exit(1)

    filepath = sys.argv[1]

    df = pd.read_csv(filepath)

    # Save Index for later consistency
    if "Index" in df.columns:
        df = df.drop(columns=["Index"])

    y_labels = df["Hogwarts House"]
    X_df = df.drop(columns=["Hogwarts House"])

    # Keep only numeric features
    X_df = X_df.select_dtypes(include=["number"])

    # Drop NaN rows
    df_clean = pd.concat([X_df, y_labels], axis=1).dropna()
    y_labels = df_clean["Hogwarts House"]
    X_df = df_clean.drop(columns=["Hogwarts House"])

    X = X_df.values
    y_labels = y_labels.values

    # Normalize
    X, means, stds = normalize(X)

    # Add bias column
    bias = np.ones((X.shape[0], 1))
    X = np.hstack((bias, X))

    houses = np.unique(y_labels)

    alpha = 0.1
    iterations = 1000

    thetas = {}

    for house in houses:
        y_binary = np.array([1 if label == house else 0 for label in y_labels])
        theta = np.zeros(X.shape[1])

        theta = gradient_descent(X, y_binary, theta, alpha, iterations)

        thetas[house] = theta.tolist()

        print(f"Trained model for {house}")

    # Save weights
    model_data = {
        "thetas": thetas,
        "means": means,
        "stds": stds
    }

    with open("weights.json", "w") as f:
        json.dump(model_data, f)

    print("Training complete. Weights saved to weights.json")


if __name__ == "__main__":
    main()