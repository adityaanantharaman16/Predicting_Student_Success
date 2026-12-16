"""Simulate student arrivals with python -m phase2.online_learning."""

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import OneHotEncoder

from phase2 import baseline_experiments as baseline
from student_project import train_gb_pipeline


RESULTS = baseline.RESULTS.parent / "online"


def make_streams(size):
    """Randomize without labels. Each student starts in the base once per repeat."""
    rng = np.random.default_rng(baseline.SEED)
    for _ in range(baseline.N_REPEATS):
        order = rng.permutation(size)
        for base in np.array_split(order, baseline.N_FOLDS):
            yield base, rng.permutation(np.setdiff1d(order, base))


def simulate(X, y, base, arrivals):
    """Keep Phase 1 boosting fixed and update only the logistic part of a soft vote."""
    initial = X.iloc[base]
    labels = y.iloc[base].to_numpy()
    # As in stacking, use a separate indicator for each observed attribute level.
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train = encoder.fit_transform(initial)
    weights = len(labels) / (2 * np.bincount(labels))
    learner = SGDClassifier(
        loss="log_loss", learning_rate="constant", eta0=0.02,
        average=True, shuffle=False, random_state=baseline.SEED,
    )
    learner.partial_fit(train, labels, classes=[0, 1], sample_weight=weights[labels])

    # These models and the encoder only use the base. Save their scores before any updates.
    future = X.iloc[arrivals]
    inputs = encoder.transform(future)
    frozen = learner.predict_proba(inputs)[:, 1]
    boosting = train_gb_pipeline(initial, labels).predict_proba(future)[:, 1]

    online = np.empty(len(arrivals))
    for step, row in enumerate(arrivals):
        x = inputs[step:step + 1]
        online[step] = learner.predict_proba(x)[0, 1]
        # Reveal this outcome only after recording its prediction.
        label = y.iloc[row]
        learner.partial_fit(x, [label], sample_weight=[weights[label]])

    return pd.DataFrame({
        "Gradient Boosting": boosting,
        "Frozen logistic": frozen,
        "Online logistic": online,
        "Frozen ensemble": (boosting + frozen) / 2,
        "Online ensemble": (boosting + online) / 2,
    }, index=arrivals)


def run_online(output_dir=RESULTS):
    X, y = baseline.load_full_data()
    curves, predictions = [], []
    for stream, (base, arrivals) in enumerate(make_streams(len(X)), start=1):
        scores = simulate(X, y, base, arrivals)
        actual = y.iloc[arrivals].to_numpy()
        predictions.append(scores.assign(
            stream=stream, step=np.arange(1, len(scores) + 1), actual=actual
        ))

        # Use cumulative scores at eight checkpoints, excluding the base students.
        for count in np.linspace(0, len(scores), 9, dtype=int)[1:]:
            for model, values in scores.iloc[:count].items():
                metrics = baseline.compute_metrics(actual[:count], values > 0.5, values)
                curves.append({"stream": stream, "seen": count, "model": model, **metrics})

    curves = pd.DataFrame(curves)
    final = curves.groupby(["stream", "model"]).tail(1)
    grouped = final.groupby("model", sort=False)[baseline.METRICS]
    summary = grouped.mean().join(grouped.std().add_suffix("_sd"))
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "summary.csv", float_format="%.8f")
    curves.to_csv(output_dir / "learning_curve.csv", index=False, float_format="%.8f")
    pd.concat(predictions).rename_axis("row_index").to_csv(output_dir / "predictions.csv")

    print(f"{len(X)} students, {len(predictions)} simulated streams")
    print("Mean scores on new arrivals")
    print(summary[baseline.METRICS].round(4).to_string())
    print("\nMean cumulative ROC-AUC by number of arrivals")
    print(curves.pivot_table(index="seen", columns="model", values="roc_auc").round(4).to_string())


if __name__ == "__main__":
    run_online()
