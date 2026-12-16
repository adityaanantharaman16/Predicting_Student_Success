"""Run feature selection and stacking on the M6 splits with python -m phase2.extensions."""

from time import perf_counter

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from phase2 import baseline_experiments as baseline


TREES = ("Gradient Boosting", "Random Forest")
BASES = (*TREES, "Logistic Regression")
N_SELECTED = 10
RESULTS = baseline.RESULTS.parent / "extensions"


def select_features(X, y):
    """Rank discrete attributes by mutual information with the label, adjusted for chance."""
    scores = X.apply(lambda col: adjusted_mutual_info_score(col, y))
    # Fix the budget at a third of the original inputs and preserve their column order.
    keep = scores.index.isin(scores.nlargest(N_SELECTED).index)
    return pd.DataFrame({"ami": scores, "selected": keep})


def evaluate_trees(X_train, y_train, X_valid):
    return {
        name: baseline.evaluate_fold(name, X_train, y_train, X_valid)
        for name in TREES
    }


def base_scores(X_train, y_train, X_valid):
    """Fit all three base models on the same rows and keep their positive scores."""
    trees = evaluate_trees(X_train, y_train, X_valid)
    # Encode integer levels too so the linear model can learn non-monotone effects.
    logistic = make_pipeline(
        OneHotEncoder(handle_unknown="ignore"),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    logistic.fit(X_train, y_train)
    scores = {name: trees[name][1] for name in TREES}
    scores["Logistic Regression"] = logistic.predict_proba(X_valid)[:, 1]
    return pd.DataFrame(scores, index=X_valid.index), trees


def fit_stack(X, y):
    """Train the combiner only on out-of-fold scores within the outer training set."""
    inner = StratifiedKFold(baseline.N_FOLDS, shuffle=True, random_state=baseline.SEED)
    predictions = []
    for train, valid in inner.split(X, y):
        scores, _ = base_scores(X.iloc[train], y.iloc[train], X.iloc[valid])
        predictions.append(scores)
    # The inner folds arrive in a different order from the training labels.
    out_of_fold = pd.concat(predictions).loc[X.index]
    return LogisticRegression(class_weight="balanced", max_iter=1000).fit(out_of_fold, y)


def evaluate_fold(X_train, y_train, X_valid):
    # Refit the bases on the whole training fold. These are also the M6 comparisons.
    meta = fit_stack(X_train, y_train)
    scores, full = base_scores(X_train, y_train, X_valid)
    scores["Stack"] = meta.predict_proba(scores)[:, 1]

    start = perf_counter()
    ranking = select_features(X_train, y_train)
    keep = ranking.index[ranking["selected"]]
    selection_ms = (perf_counter() - start) * 1000
    reduced = evaluate_trees(X_train[keep], y_train, X_valid[keep])

    timings = []
    for name in TREES:
        scores[name + " selected"] = reduced[name][1]
        # Charge each reduced model the full selection cost if run on its own.
        for label, run, cost in [
            (name, full[name], 0.0),
            (name + " selected", reduced[name], selection_ms),
        ]:
            _, _, fit_ms, predict_ms = run
            timings.append({
                "model": label, "selection_ms": cost, "fit_ms": fit_ms,
                "total_fit_ms": cost + fit_ms, "predict_ms": predict_ms,
            })
    return scores, ranking, timings


def run_extensions(output_dir=RESULTS):
    X, y = baseline.load_full_data()
    folds = baseline.make_folds(y)
    results, selections, timings, predictions = [], [], [], []

    for repeat, column in enumerate(folds, start=1):
        parts = []
        for fold in range(1, baseline.N_FOLDS + 1):
            valid = folds[column].to_numpy() == fold
            scores, ranking, times = evaluate_fold(X.iloc[~valid], y.iloc[~valid], X.iloc[valid])
            parts.append(scores)
            split = {"repeat": repeat, "fold": fold}
            selections.append(ranking.rename_axis("feature").reset_index().assign(**split))
            timings.extend({**split, **row} for row in times)

        held_out = pd.concat(parts).loc[X.index]
        # Use one cutoff for every model, including the Phase 1 forest's class-0 ties.
        for model, scores in held_out.items():
            metrics = baseline.compute_metrics(y, (scores > 0.5).astype(int), scores)
            results.append({"repeat": repeat, "model": model, **metrics})
        predictions.append(held_out.assign(repeat=repeat, fold=folds[column], actual=y))

    repeats = pd.DataFrame(results)
    times = pd.DataFrame(timings)
    features = pd.concat(selections)
    scores = pd.concat(predictions).rename_axis("row_index")
    grouped = repeats.groupby("model", sort=False)[baseline.METRICS]
    summary = grouped.mean().join(grouped.std().add_suffix("_sd"))

    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "summary.csv", float_format="%.8f")
    repeats.to_csv(output_dir / "repeats.csv", index=False, float_format="%.8f")
    features.to_csv(output_dir / "features.csv", index=False)
    times.to_csv(output_dir / "timings.csv", index=False, float_format="%.6f")
    scores.to_csv(output_dir / "predictions.csv")

    print_comparison(summary, times, features, scores)


def print_comparison(summary, times, features, scores):
    print("Mean held-out scores")
    print(summary[baseline.METRICS].round(4).to_string())
    print("\nMedian milliseconds per fold (total fit includes feature selection)")
    columns = ["selection_ms", "fit_ms", "total_fit_ms", "predict_ms"]
    print(times.groupby("model", sort=False)[columns].median().round(2).to_string())
    print("\nTraining folds selecting each feature")
    counts = features.groupby("feature")["selected"].sum().sort_values(ascending=False)
    for feature, count in counts.items():
        print(f"{feature:12} {count:2}  {'#' * count}")

    print("\nAverage students per repeat, comparing the stack with each base")
    positive = scores[list(BASES)].gt(0.5)
    correct = positive.eq(scores["actual"], axis=0)
    # Count where just one base was right, and how the stack changes screening outcomes.
    stack = (scores["Stack"] > 0.5).astype(int)
    change = positive.astype(int).rsub(stack, axis=0)
    at_risk = scores["actual"] == 1
    counts = pd.DataFrame({
        "only base correct": correct[correct.sum(axis=1) == 1].sum(),
        "extra true positives": change[at_risk].sum(),
        "extra false positives": change[~at_risk].sum(),
    })
    print((counts / baseline.N_REPEATS).to_string())


if __name__ == "__main__":
    run_extensions()
