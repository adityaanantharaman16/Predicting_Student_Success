"""Reconstruct the report comparisons from the three experiment runs."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from phase2 import baseline_experiments as baseline
from phase2 import extensions, online_learning
from student_project.student_project import _make_preprocessor


def compare(frame, unit, reference, candidate):
    """Compute paired changes before rounding, using the original predictions."""
    rows = []
    for _, group in frame.groupby(unit):
        pair = []
        for name in (reference, candidate):
            scores = group[name]
            pair.append(baseline.compute_metrics(group.actual, scores > 0.5, scores))
        rows.append({metric: pair[1][metric] - pair[0][metric] for metric in baseline.METRICS})
    delta = pd.DataFrame(rows)
    print(f"\nTable 9: {candidate} minus {reference} ({len(rows)} {unit}s)")
    print(pd.DataFrame({"mean": delta.mean(), "wins": (delta > 0).sum(),
                        "ties": (delta == 0).sum()}).round(4).to_string())
    return delta


def selection(X):
    folder = extensions.RESULTS
    data = pd.read_csv(folder / "predictions.csv")
    features = pd.read_csv(folder / "features.csv")
    sets = features[features.selected].groupby(["repeat", "fold"]).feature.agg(tuple)
    print("\nFigure 2: distinct sets of attributes:", sets.nunique())
    print(features.groupby("feature").selected.sum().nlargest(10).to_string())

    # The forest samples up to floor(sqrt(p)) candidates after encoding.
    limits = set()
    for (repeat, fold), columns in sets.items():
        train = data[(data["repeat"] == repeat) & (data.fold != fold)].row_index
        for keys in (X.columns, list(columns)):
            encoded = _make_preprocessor().fit_transform(X.loc[train, keys])
            limits.add((len(keys), int(np.sqrt(encoded.shape[1]))))
    print("Forest (original attributes, split candidates):", sorted(limits))
    for name in extensions.TREES:
        delta = compare(data, "repeat", name, name + " selected")
        print("Figure 3: F1 changes by repeat", delta.f1.round(8).tolist())

    return data


def recorded_timings():
    print("\nTable 3: recorded median milliseconds per fold")
    times = pd.read_csv(Path(__file__).with_name("report_timings.csv"))
    columns = ["selection_ms", "fit_ms", "total_fit_ms", "predict_ms"]
    print(times.groupby("model", sort=False)[columns].median().round(2).to_string())
    per_fold = times.pivot(index=["repeat", "fold"], columns="model", values="predict_ms")
    for name in extensions.TREES:
        ratio = per_fold[name + " selected"].median() / per_fold[name].median()
        faster = (per_fold[name + " selected"] < per_fold[name]).sum()
        print(f"{name}: {1 - ratio:.1%} less prediction time, {faster} folds with shorter prediction times")


def stacking(data):
    boost, forest = extensions.TREES
    flags = data[[boost, forest, "Stack"]] > 0.5
    print(f"\nBoosting/forest disagreement: {(flags[boost] != flags[forest]).mean():.1%}")
    compare(data, "repeat", boost, "Stack")
    print("\nFigure 1, Tables 5 and 6: mean counts and failures among the top 130")
    repeats = data["repeat"].nunique()
    positives = flags[data.actual == 1]
    for name in (boost, "Stack"):
        tp = positives[name].sum() / repeats
        fp = flags.loc[data.actual == 0, name].sum() / repeats
        ranks = []
        for _, group in data.groupby("repeat"):
            ranked = group.sort_values(name, ascending=False)
            if ranked[name].iloc[129] == ranked[name].iloc[130]:
                raise ValueError(f"{name} has a tie across the 130-student cutoff")
            ranks.append(int(ranked.actual.head(130).sum()))
        print(f"{name}: TP {tp:.1f}, FP {fp:.1f}, flags {tp+fp:.1f}, "
              f"top 130 {ranks}, mean {np.mean(ranks):.1f}")

    gain = (positives.Stack & ~positives[boost]).sum() / repeats
    loss = (~positives.Stack & positives[boost]).sum() / repeats
    extra_fp = (flags.loc[data.actual == 0, "Stack"].sum()
                - flags.loc[data.actual == 0, boost].sum()) / repeats
    print(f"Stacking gained {gain:.1f} true positives and lost {loss:.1f} per repeat.")
    print(f"Net change: {gain-loss:+.1f} true positives, {extra_fp:+.1f} false positives")
    if gain > loss:
        print(f"Break-even cost ratio: {extra_fp / (gain - loss):.2f}")


def online_comparisons(X, y):
    data = pd.read_csv(online_learning.RESULTS / "predictions.csv")
    frozen, online = "Frozen ensemble", "Online ensemble"
    compare(data, "stream", "Frozen logistic", "Online logistic")
    changes = compare(data, "stream", frozen, online)
    print(f"AUC gain range: {changes.roc_auc.min():.4f} to {changes.roc_auc.max():.4f}")
    before = (data[frozen] > 0.5) == data.actual
    after = (data[online] > 0.5) == data.actual
    print("Corrected errors:", (~before & after).sum(), "New errors:", (before & ~after).sum())

    # Figure 6 is cumulative. Table 8 evaluates disjoint blocks within each stream.
    rows = []
    for (_, block), group in data.groupby(["stream", (data.step - 1) // 79]):
        a, b = (roc_auc_score(group.actual, group[m]) for m in (frozen, online))
        rows.append({"block": block + 1, frozen: a, online: b, "change": b - a})
    print("\nTable 8: ROC-AUC in successive blocks of 79 arrivals")
    print(pd.DataFrame(rows).groupby("block").mean().round(4).to_string())

    check_feedback(X, y, frozen, online)


def check_feedback(X, y, frozen, online):
    # The first altered outcome is unavailable until prediction 101 has been recorded.
    base, arrivals = next(online_learning.make_streams(len(y)))
    changed = y.copy()
    changed.iloc[arrivals[100:]] = 1 - changed.iloc[arrivals[100:]]
    original = online_learning.simulate(X, y, base, arrivals)
    altered = online_learning.simulate(X, changed, base, arrivals)
    np.testing.assert_allclose(original.iloc[:101], altered.iloc[:101])
    np.testing.assert_allclose(original[frozen], altered[frozen])
    if np.allclose(original[online].iloc[101:], altered[online].iloc[101:]):
        raise AssertionError("Later predictions did not respond to a change in labels")
    print("Verified that changing labels from arrival 101 affects only later predictions.")


if __name__ == "__main__":
    X, y = baseline.load_full_data()
    for folder in (extensions.RESULTS, online_learning.RESULTS):
        if not (folder / "predictions.csv").is_file():
            raise SystemExit("Run the three experiment commands in README.md first.")
    print("Prior failures vs. actual outcome")
    print(pd.crosstab(X.failures > 0, y))
    predictions = selection(X)
    recorded_timings()
    stacking(predictions)
    online_comparisons(X, y)
