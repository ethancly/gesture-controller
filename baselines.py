"""Session-based train/test split, plus baseline models to compare the neural net against.

Usage: uv run python baselines.py
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from features import normalize

DATA_PATH = "data/samples.csv"
FEATURE_COLS = [f"f{i}" for i in range(63)]


def sessions_by_label(df):
    """{label: [(session, n_rows), ...]} with each label's sessions in recording order."""
    out = {}
    for (label, session), n in df.groupby(["label", "session"]).size().items():
        out.setdefault(label, []).append((session, n))
    return out


def choose_test_sessions(sessions):
    """Hold out each label's most recent session with more than 50 rows.

    Tiny sessions come from accidental key presses mid-recording; too small to test on.
    """
    test = set()
    for label, session_list in sessions.items():
        for session_id, n_rows in reversed(session_list):
            if n_rows > 50:
                test.add(session_id)
                break
    return test


def load_split():
    """Load the CSV and split it by session. Returns (train_df, test_df)."""
    df = pd.read_csv(DATA_PATH, dtype={"session": str})
    is_test = df["session"].isin(choose_test_sessions(sessions_by_label(df)))
    return df[~is_test], df[is_test]


def to_xy(part):
    """DataFrame -> (normalized feature matrix, label array)."""
    X = np.array([normalize(r) for r in part[FEATURE_COLS].to_numpy()])
    return X, part["label"].to_numpy()


def main():
    train, test = load_split()
    df = pd.concat([train, test])

    print(f"train: {len(train)} rows   test: {len(test)} rows ({len(test) / len(df):.0%})")
    print(pd.DataFrame({"train": train.label.value_counts(), "test": test.label.value_counts()}).fillna(0).astype(int), "\n")
    if test.empty or set(test.label) != set(df.label):
        raise SystemExit("Every label needs at least one test session.")

    # compare raw vs. normalized features
    X_train_raw, X_test_raw = train[FEATURE_COLS].to_numpy(), test[FEATURE_COLS].to_numpy()
    X_train = np.array([normalize(r) for r in X_train_raw])
    X_test = np.array([normalize(r) for r in X_test_raw])
    y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()

    models = {
        "majority class": DummyClassifier(strategy="most_frequent"),
        "kNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "logistic regression": LogisticRegression(max_iter=2000),
    }
    print(f"{'model':22s} {'raw':>6s} {'normalized':>11s}")
    for name, model in models.items():
        raw_acc = model.fit(X_train_raw, y_train).score(X_test_raw, y_test)
        norm_acc = model.fit(X_train, y_train).score(X_test, y_test)
        print(f"{name:22s} {raw_acc:6.1%} {norm_acc:11.1%}")


if __name__ == "__main__":
    main()
