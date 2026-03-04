import pandas as pd
import numpy as np


def mean(col) :
    return sum(col) / len(col)

def variance(col) :
    m = mean(col)
    return sum((x - m) ** 2 for x in col) / len(col)

def std(col) :
    return variance(col) ** 0.5

def median(col) :
    data = sorted(col)
    n = len(col)
    mid = n // 2
    if n % 2 == 0 :
        return (data[mid - 1] + data[mid]) / 2
    else :
        return data[mid]
    
def quartiles(col) :
    data = sorted(col)
    n = len(col)
    mid = n // 2
    if n % 2 == 0 :
        lower = data[:mid]
        upper = data[mid:]
    else :
        lower = data[:mid]
        upper = data[mid + 1:]
    q1 = median(lower)
    q2 = median(data)
    q3 = median(upper)
    return q1, q2, q3

def main() :
    df = pd.read_csv("datasets/dataset_train.csv")
    num_df = df.select_dtypes(include=["number"])
    if "Index" in num_df.columns :
        num_df = num_df.drop(columns="Index")
    stats = {}
    for col in num_df.columns :
        values = num_df[col].dropna().tolist()
        if len(values) == 0 :
            continue
        q1, q2, q3 = quartiles(values)
        stats[col] = {
            "Count": len(values),
            "Mean": mean(values),
            "Std": std(values),
            "Min": min(values),
            "25%": q1,
            "50%": q2,
            "75%": q3,
            "Max": max(values),
        }
    header = list(stats.keys())
    print("".ljust(12), end="")
    for col in header :
        print(f"{col:<15}", end="")
    print()
    for stat_name in ["Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"] :
        print(f"{stat_name:<12}", end="")
        for col in header :
            value = stats[col][stat_name]
            print(f"{value:<15.6f}", end="")
        print()

    print("\n" + "=" * 60)
    print("PANDAS DESCRIBE() POUR COMPARAISON")
    print("=" * 60)
    print(num_df.describe())


if __name__ == "__main__":
    main()