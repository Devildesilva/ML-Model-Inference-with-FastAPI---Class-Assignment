"""
Train an Iris classifier and save it as model.pkl.

Usage:
    python train_model.py

Files created:
    - model.pkl (contains both the trained Pipeline and metadata)
"""
from __future__ import annotations

import joblib
import numpy as np
from datetime import datetime
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

MODEL_PATH = "model.pkl"

def main() -> None:
    # 1) Load dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    class_names = iris.target_names.tolist()
    feature_names = iris.feature_names  # ['sepal length (cm)', ...]

    # 2) Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3) Build a simple, strong baseline model
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )

    pipe.fit(X_train, y_train)

    # 4) Evaluate
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Optional: detailed report printed to console
    print("Test accuracy:", round(acc, 4))
    print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=class_names))

    # 5) Save model + metadata together
    payload = {
        "model": pipe,
        "metadata": {
            "model_type": "Pipeline(StandardScaler -> LogisticRegression)",
            "problem_type": "classification",
            "dataset": "sklearn.datasets.load_iris",
            "features": feature_names,
            "classes": class_names,
            "test_accuracy": float(acc),
            "trained_on": datetime.utcnow().isoformat() + "Z",
        },
    }
    joblib.dump(payload, MODEL_PATH)
    print(f"\nSaved trained model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
