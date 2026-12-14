"""Train the bank term-deposit model.

Usage: python src/train.py
Expects data/bank-additional-full.csv (see README).
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bank-additional-full.csv"
MODELS = ROOT / "models"


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_yes": precision_score(y_true, y_pred, pos_label="yes", zero_division=0),
        "recall_yes": recall_score(y_true, y_pred, pos_label="yes", zero_division=0),
        "f1_yes": f1_score(y_true, y_pred, pos_label="yes", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def main():
    df = pd.read_csv(DATA, sep=";").drop_duplicates()
    y = df["y"]
    # `duration` is only known after the call ends, so using it would be target leakage.
    X = df.drop(columns=["y", "duration"])

    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    preprocessing = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

    print(f"Always answering 'no' gives accuracy: {(y_test == 'no').mean():.3f}\n")

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=12, class_weight="balanced",
            random_state=42, n_jobs=-1),
    }
    rows = {}
    for name, model in candidates.items():
        pipe = Pipeline([("preprocessing", preprocessing), ("model", model)])
        pipe.fit(X_train, y_train)
        rows[name] = scores(y_test, pipe.predict(X_test))
    print(pd.DataFrame(rows).T.round(3), "\n")

    search = GridSearchCV(
        Pipeline([("preprocessing", preprocessing),
                  ("model", RandomForestClassifier(class_weight="balanced",
                                                   random_state=42, n_jobs=1))]),
        {"model__n_estimators": [100, 200],
         "model__max_depth": [8, 12, None],
         "model__min_samples_split": [2, 5]},
        cv=5, scoring="f1_macro", n_jobs=-1)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    pred = best.predict(X_test)

    print("Best parameters:", search.best_params_)
    print({k: round(v, 3) for k, v in scores(y_test, pred).items()})
    print(classification_report(y_test, pred, zero_division=0))
    print(confusion_matrix(y_test, pred, labels=["no", "yes"]))

    MODELS.mkdir(exist_ok=True)
    joblib.dump(best, MODELS / "bank_marketing_model.pkl")
    joblib.dump({"feature_columns": X.columns.tolist(), "categorical_columns": cat_cols},
                MODELS / "bank_marketing_metadata.pkl")


if __name__ == "__main__":
    main()
