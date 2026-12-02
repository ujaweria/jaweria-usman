import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from password_features import FEATURE_NAMES, extract_features

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data_processed.csv"
MODEL_PATH = BASE_DIR / "password_model.joblib"
META_PATH = BASE_DIR / "model_meta.json"
CLASS_NAMES = {0: "Weak", 1: "Medium", 2: "Strong"}


def load_data():
    features = []
    labels = []
    with DATA_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader, start=1):
            features.append(extract_features(row["password"]))
            labels.append(int(row["strength"]))
            if index % 100000 == 0:
                print(f"  read {index:,} rows", flush=True)
    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int8)


def main():
    print(f"Loading {DATA_PATH.name} ...", flush=True)
    X, y = load_data()
    print(f"Loaded {len(X):,} rows and {X.shape[1]} features", flush=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(
        f"Training on {len(X_train):,} rows, testing on {len(X_test):,} rows",
        flush=True,
    )

    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.1,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.0,
        class_weight="balanced",
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
    )
    print("Training model ...", flush=True)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=model.classes_)

    print("\n=== TEST RESULTS ===", flush=True)
    print(f"Accuracy: {accuracy:.4f}", flush=True)
    print(
        classification_report(
            y_test,
            predictions,
            target_names=[CLASS_NAMES.get(int(c), str(c)) for c in model.classes_],
            zero_division=0,
        ),
        flush=True,
    )
    print("Confusion matrix (rows=true, cols=predicted):", flush=True)
    print(matrix, flush=True)

    joblib.dump(
        {
            "model": model,
            "feature_names": FEATURE_NAMES,
            "class_names": CLASS_NAMES,
            "classes": [int(c) for c in model.classes_],
        },
        MODEL_PATH,
    )

    meta = {
        "dataset": DATA_PATH.name,
        "rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": FEATURE_NAMES,
        "classes": {str(k): v for k, v in CLASS_NAMES.items()},
        "label_counts": {
            str(int(label)): int(count)
            for label, count in zip(*np.unique(y, return_counts=True))
        },
        "accuracy": float(accuracy),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "model_file": MODEL_PATH.name,
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved {MODEL_PATH.name} and {META_PATH.name}", flush=True)


if __name__ == "__main__":
    main()
