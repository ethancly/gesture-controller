"""Train the PyTorch MLP on normalized landmarks and compare it with kNN.

Usage: uv run python train.py
Saves models/gesture_mlp.pt, results/training_curves.png, results/confusion_mlp.png
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from baselines import load_split, to_xy
from evaluate import LABELS, plot_cm, precision_recall

EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MODEL_PATH = "models/gesture_mlp.pt"


def build_model():
    """MLP: 63 features -> 5 class logits. Dropout regularizes the small dataset."""
    return nn.Sequential(
        nn.Linear(63, 64), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, len(LABELS)),
    )


def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    for X_batch, y_batch in loader:
        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()


@torch.no_grad()
def measure(model, X, y, loss_fn):
    """Return (loss, accuracy) on a whole dataset."""
    model.eval()  # disable dropout
    logits = model(X)
    loss = loss_fn(logits, y).item()
    acc = (logits.argmax(dim=1) == y).float().mean().item()
    return loss, acc


def to_tensors(part):
    X, y_text = to_xy(part)
    y = np.array([LABELS.index(label) for label in y_text])
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def main():
    torch.manual_seed(0)
    train, test = load_split()
    X_train, y_train = to_tensors(train)
    X_test, y_test = to_tensors(test)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)

    model = build_model()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    print(f"model has {sum(p.numel() for p in model.parameters()):,} parameters\n")

    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    for epoch in range(1, EPOCHS + 1):
        train_one_epoch(model, loader, loss_fn, optimizer)
        tr_loss, tr_acc = measure(model, X_train, y_train, loss_fn)
        te_loss, te_acc = measure(model, X_test, y_test, loss_fn)
        for k, v in zip(history, (tr_loss, te_loss, tr_acc, te_acc)):
            history[k].append(v)
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:3d}  train loss {tr_loss:.3f} acc {tr_acc:.1%}   test loss {te_loss:.3f} acc {te_acc:.1%}")

    # --- curves ---
    os.makedirs("results", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    epochs = range(1, EPOCHS + 1)
    for ax, key, title in [(ax1, "loss", "loss (lower is better)"), (ax2, "acc", "accuracy")]:
        ax.plot(epochs, history[f"train_{key}"], color="#2563eb", lw=2, label="train")
        ax.plot(epochs, history[f"test_{key}"], color="#ea580c", lw=2, label="test (held-out sessions)")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    knn_acc = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train).score(X_test, y_test)
    ax2.axhline(knn_acc, color="#6b7280", ls="--", lw=1)
    ax2.text(EPOCHS * 0.3, knn_acc - 0.01, f"kNN baseline {knn_acc:.1%}", va="top", ha="left", color="#374151", fontsize=9)
    ax1.legend(frameon=False)
    fig.savefig("results/training_curves.png", dpi=150)

    # --- final evaluation ---
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test).argmax(dim=1).numpy()
    cm = confusion_matrix(y_test.numpy(), y_pred, labels=range(len(LABELS)))
    fig, ax = plt.subplots(figsize=(5.5, 4.8), layout="constrained")
    plot_cm(ax, cm, "PyTorch MLP")
    fig.savefig("results/confusion_mlp.png", dpi=150)
    print(f"\n{'class':10s} {'precision':>9s} {'recall':>7s}")
    for i, label in enumerate(LABELS):
        p, r = precision_recall(cm, i)
        print(f"{label:10s} {p:9.2f} {r:7.2f}")

    torch.save({"state_dict": model.state_dict(), "labels": LABELS}, MODEL_PATH)
    print(f"\nsaved {MODEL_PATH}, results/training_curves.png, results/confusion_mlp.png")


if __name__ == "__main__":
    main()
