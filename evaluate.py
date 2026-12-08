"""Confusion matrices and per-class precision/recall for the baseline models.

Usage: uv run python evaluate.py   (saves results/confusion_baselines.png)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier

from baselines import load_split, to_xy

LABELS = ["peace", "fist", "thumbs_up", "open_palm", "other"]


def precision_recall(cm, i):
    """(precision, recall) for class i. Rows of cm are true labels, columns are predictions."""
    recall = cm[i, i] / cm[i, :].sum()
    precision = cm[i, i] / cm[:, i].sum()
    return precision, recall


def plot_cm(ax, cm, title):
    # shade by row fraction so classes of different sizes are comparable
    frac = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for r in range(len(LABELS)):
        for c in range(len(LABELS)):
            if cm[r, c]:
                ax.text(c, r, cm[r, c], ha="center", va="center", fontsize=10,
                        color="white" if frac[r, c] > 0.5 else "#1f2937")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=35, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    acc = np.trace(cm) / cm.sum()
    ax.set_title(f"{title}  ({acc:.1%})", fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    train, test = load_split()
    X_train, y_train = to_xy(train)
    X_test, y_test = to_xy(test)

    models = {
        "kNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "logistic regression": LogisticRegression(max_iter=2000),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.fit(X_train, y_train).predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=LABELS)
        plot_cm(ax, cm, name)

        print(f"=== {name} ===")
        print(f"{'class':10s} {'precision':>9s} {'recall':>7s}")
        for i, label in enumerate(LABELS):
            p, r = precision_recall(cm, i)
            print(f"{label:10s} {p:9.2f} {r:7.2f}")
        print("\nsklearn classification report (cross-check):")
        print(classification_report(y_test, y_pred, labels=LABELS, digits=2, zero_division=0))

    os.makedirs("results", exist_ok=True)
    fig.savefig("results/confusion_baselines.png", dpi=150)
    print("saved results/confusion_baselines.png")


if __name__ == "__main__":
    main()
