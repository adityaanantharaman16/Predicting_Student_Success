"""Run the three Phase 1 baselines on the complete student dataset."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

from student_project import RandomForest, load_data, train_gb_pipeline
from student_project.student_project import _make_preprocessor


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "student-mat.csv"
RESULTS = ROOT / "results" / "baseline"
MODELS = ("Dummy", "Gradient Boosting", "Random Forest")
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
N_FOLDS = 5
N_REPEATS = 5
SEED = 42


def load_full_data():
    # Phase 1 defaults to the mini CSV, so supply the full path explicitly.
    df = load_data(DATA)
    y = (df["G3"] < 10).astype(int)
    X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")
    return X, y


def make_folds(y):
    """Record each row's validation fold once per repeat, shared by all models."""
    cv = RepeatedStratifiedKFold(
        n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED
    )
    assignments = np.zeros((len(y), N_REPEATS), dtype=int)
    for i, (_, valid) in enumerate(cv.split(np.zeros(len(y)), y)):
        repeat, fold = divmod(i, N_FOLDS)
        assignments[valid, repeat] = fold + 1

    columns = [f"repeat_{i + 1}" for i in range(N_REPEATS)]
    return pd.DataFrame(assignments, columns=columns).rename_axis("row_index")


def evaluate_fold(name, X_train, y_train, X_valid):
    """Fit on the training rows and return labels, positive scores and timings."""
    start = perf_counter()
    if name == "Dummy":
        model = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    elif name == "Gradient Boosting":
        # The Phase 1 pipeline already fits its own preprocessor.
        model = train_gb_pipeline(X_train, y_train)
    elif name == "Random Forest":
        preprocessor = _make_preprocessor()
        train = preprocessor.fit_transform(X_train)
        model = RandomForest().fit(train, y_train)
    else:
        raise ValueError(f"Unknown model: {name}")
    fitted = perf_counter()

    if name == "Random Forest":
        X_valid = preprocessor.transform(X_valid)
    labels = model.predict(X_valid)
    predicted = perf_counter()

    # Time one label prediction per batch. ROC-AUC needs a separate score call.
    scores = model.predict_proba(X_valid)[:, 1]
    return labels, scores, (fitted - start) * 1000, (predicted - fitted) * 1000


def compute_metrics(y, labels, scores):
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, labels),
        "precision": precision_score(y, labels, zero_division=0),
        "recall": recall_score(y, labels, zero_division=0),
        "f1": f1_score(y, labels, zero_division=0),
        "roc_auc": roc_auc_score(y, scores),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def run_baselines(output_dir=RESULTS):
    X, y = load_full_data()
    assignments = make_folds(y)
    results = []
    timings = []

    for repeat, column in enumerate(assignments, start=1):
        fold_ids = assignments[column].to_numpy()
        for name in MODELS:
            # Pool held-out predictions in original row order before scoring.
            labels = np.empty(len(y), dtype=int)
            scores = np.empty(len(y))
            for fold in range(1, N_FOLDS + 1):
                valid = fold_ids == fold
                pred, prob, fit_ms, predict_ms = evaluate_fold(
                    name, X.iloc[~valid], y.iloc[~valid], X.iloc[valid]
                )
                labels[valid] = pred
                scores[valid] = prob
                timings.append({
                    "model": name, "repeat": repeat, "fold": fold,
                    "fit_ms": fit_ms, "predict_ms": predict_ms,
                })
            results.append({
                "model": name, "repeat": repeat, **compute_metrics(y, labels, scores)
            })

    repeats = pd.DataFrame(results)
    by_model = repeats.groupby("model", sort=False)[METRICS]
    summary = by_model.mean().join(by_model.std().add_suffix("_sd"))
    times = pd.DataFrame(timings)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "summary.csv", float_format="%.8f")
    repeats.to_csv(output_dir / "repeats.csv", index=False, float_format="%.8f")
    assignments.to_csv(output_dir / "fold_assignments.csv")
    times.to_csv(output_dir / "timings.csv", index=False, float_format="%.6f")

    print(f"{len(y)} students, {y.sum()} at risk. {N_REPEATS} repeats of {N_FOLDS}-fold CV.")
    print("\nMean validation scores")
    print(summary[METRICS].round(4).to_string())
    print("\nMedian milliseconds per fold")
    print(times.groupby("model", sort=False)[["fit_ms", "predict_ms"]].median().round(3))


if __name__ == "__main__":
    run_baselines()
