"""Iris flower classifier — k-nearest neighbours, written from scratch.

A small starter project for learning machine learning basics in pure
Python: no libraries to install, just `python3 main.py`.

What it does
------------
1. Loads the classic Iris dataset from `data/iris.csv` (150 flowers,
   4 measurements each, 3 species).
2. Splits it into a training set (80%) and a test set (20%).
3. Trains a k-nearest neighbours classifier (k=5) — a new flower is
   classified by looking at the 5 most similar flowers it has seen.
4. Prints the accuracy on flowers it has never seen before.

Run it:
    python3 main.py
"""

import csv
import math
import random
from collections import Counter

DATA_FILE = "data/iris.csv"
K = 5  # number of neighbours to vote


def load_data(path=DATA_FILE):
    """Read the CSV into a list of (features, species) pairs."""
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            features = (
                float(row["sepal_length"]),
                float(row["sepal_width"]),
                float(row["petal_length"]),
                float(row["petal_width"]),
            )
            rows.append((features, row["species"]))
    return rows


def distance(a, b):
    """Straight-line (Euclidean) distance between two flowers."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def predict(train, flower, k=K):
    """Classify one flower by majority vote of its k nearest neighbours."""
    nearest = sorted(train, key=lambda item: distance(item[0], flower))[:k]
    votes = Counter(species for _, species in nearest)
    return votes.most_common(1)[0][0]


def main():
    rows = load_data()
    random.seed(42)  # same split every run, so results are reproducible
    random.shuffle(rows)

    split = int(len(rows) * 0.8)
    train, test = rows[:split], rows[split:]

    correct = sum(1 for features, species in test
                  if predict(train, features) == species)

    print(f"Trained on {len(train)} flowers, tested on {len(test)} unseen ones.")
    print(f"Accuracy: {correct}/{len(test)} = {correct / len(test):.1%}")
    print()
    print("Try it yourself — change K at the top of main.py, or try a")
    print("different train/test split, and see how the accuracy moves.")


if __name__ == "__main__":
    main()
