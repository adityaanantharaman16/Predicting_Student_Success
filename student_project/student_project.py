# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    if path is None:
        root = Path(__file__).resolve().parents[1]
        for name in (
            "student-mat-mini.csv",
            "datasets/student-mat-mini.csv",
            "datasets/student-mat.csv",
            "student-mat.csv",
        ):
            if (root / name).is_file():
                path = root / name
                break
        else:
            raise FileNotFoundError(f"No student dataset found in {root} or its datasets folder")

    # The mini CSV uses commas and the full UCI file uses semicolons.
    return pd.read_csv(path, sep=None, engine="python")


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    return {
        "mean_G3": df["G3"].mean(),
        "median_absences": df["absences"].median(),
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    return load_data().corr(numeric_only=True)


def _make_preprocessor():
    """Build an unfitted transformer so validation rows can use the training fit."""
    numeric = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        MinMaxScaler(clip=True),
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent", missing_values=pd.NA, keep_empty_features=True),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, make_column_selector(dtype_include=np.number)),
            ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    at_risk = (df["G3"] < 10).astype(int)
    # The mini CSV already includes a label. Never use it as a feature.
    features = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")
    processed = _make_preprocessor().fit_transform(features)
    processed["at_risk"] = at_risk
    return processed


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    if X_train is None or y_train is None:
        raise ValueError("Both X_train and y_train are required.")
    X_train = pd.DataFrame(X_train).drop(
        columns=["G1", "G2", "G3", "at_risk"], errors="ignore"
    )

    # Intentionally bare-bones pipeline (not fitted) so students must build preprocessor + fit
    # The correct implementation should construct and include a named "preprocessor"
    # and call model.fit(X_train, y_train) before returning.
    classifier = GradientBoostingClassifier(
        n_estimators=30, max_depth=2, min_samples_leaf=3, random_state=42
    )
    model = Pipeline([
        ("preprocessor", _make_preprocessor()),
        ("classifier", classifier),
    ])
    y_train = np.asarray(y_train).reshape(-1)
    return model.fit(X_train, y_train, classifier__sample_weight=_class_weights(y_train))


def _class_weights(y):
    """Give each class the same total weight using only the training labels."""
    _, groups, counts = np.unique(y, return_inverse=True, return_counts=True)
    return 1.0 / counts[groups]


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
def _training_arrays(X, y):
    """Use positional row indices for both NumPy arrays and pandas inputs."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).reshape(-1)
    if X.ndim != 2 or not len(X) or len(X) != len(y):
        raise ValueError("Expected a nonempty feature matrix with one label per row.")
    if not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected finite numeric features and binary labels.")
    return X, y.astype(int)


def _entropy(labels):
    """Binary entropy in bits, with no uncertainty at a pure node."""
    p = labels.mean()
    if p == 0 or p == 1:
        return 0.0
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None
        self.feature_rng = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        X, y = _training_arrays(X, y)
        self.n_features_in_ = X.shape[1]
        self.tree = self._build_tree(X, y, depth=0)
        return self

    def _build_tree(self, X, y, depth):
        if np.all(y == y[0]):
            return int(y[0])
        features = np.flatnonzero(X.min(axis=0) < X.max(axis=0))
        if len(features) == 0 or (self.max_depth is not None and depth >= self.max_depth):
            return int(y.mean() > 0.5)

        # A standalone tree checks all features. Forest trees sample at each node.
        if self.feature_rng is not None:
            count = min(len(features), int(np.sqrt(X.shape[1])))
            features = self.feature_rng.choice(features, size=count, replace=False)

        # The parent entropy is fixed, so the lowest child entropy gives the most gain.
        best_score = np.inf
        for feature in features:
            column = X[:, feature]
            values = np.unique(column)
            for low, high in zip(values[:-1], values[1:]):
                threshold = low / 2 + high / 2
                if not low <= threshold < high:  # Adjacent floats can round to the upper value.
                    threshold = low
                left = column <= threshold
                weight = left.mean()
                score = weight * _entropy(y[left]) + (1 - weight) * _entropy(y[~left])
                if score < best_score:
                    best_score = score
                    best_feature, best_threshold, best_left = feature, threshold, left

        left_tree = self._build_tree(X[best_left], y[best_left], depth + 1)
        right_tree = self._build_tree(X[~best_left], y[~best_left], depth + 1)
        return best_feature, best_threshold, left_tree, right_tree

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        if self.tree is None:
            raise ValueError("Fit the decision tree before predicting.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Expected the same number of features used during training.")

        predictions = []
        for row in X:
            node = self.tree
            while isinstance(node, tuple):
                feature, threshold, left, right = node
                node = left if row[feature] <= threshold else right
            predictions.append(node)
        return np.asarray(predictions, dtype=int)


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        X, y = _training_arrays(X, y)
        size = len(X) if self.sample_size is None else self.sample_size
        if self.n_estimators < 1 or size < 1:
            raise ValueError("n_estimators and sample_size must be positive.")

        rng = np.random.default_rng(self.random_state)
        weights = _class_weights(y)
        weights /= weights.sum()
        self.trees = []
        for _ in range(self.n_estimators):
            rows = rng.choice(len(X), size=size, replace=True, p=weights)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.feature_rng = rng
            tree.fit(X[rows], y[rows])
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        """Return the fraction of trees voting for each class, ordered as [0, 1]."""
        if not self.trees:
            raise ValueError("Fit the random forest before predicting.")
        votes = np.array([tree.predict(X) for tree in self.trees])
        positive = votes.mean(axis=0)
        return np.column_stack([1 - positive, positive])

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        return self.predict_proba(X).argmax(axis=1)
