# Iris Classifier 🌸

A beginner machine learning project: classify Iris flowers by species
using k-nearest neighbours, written from scratch in pure Python.

## What it does

Given a flower's measurements — sepal length/width and petal
length/width — it predicts the species: setosa, versicolor or
virginica. A new flower is classified by looking at the 5 most similar
flowers it has already seen and taking a majority vote.

## Run it

No libraries to install, just Python 3:

```bash
python3 main.py
```

You should see something like:

```
Trained on 120 flowers, tested on 30 unseen ones.
Accuracy: 29/30 = 96.7%
```

## The data

`data/iris.csv` — the classic Iris dataset: 150 flowers, 4 measurements
each, 3 species. Source: the seaborn-data mirror of the UCI dataset.

## Try next

- Change `K` in `main.py` and see how accuracy moves
- Try a different train/test split
- Add a confusion matrix: which species get mixed up most?
- Swap k-NN for another simple model and compare

## Learning

Built while learning Python and machine learning — AI student at
Shah & Anchor Kutchhi Engineering College (SAKEC), Mumbai.
