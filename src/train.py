import json
from pathlib import Path

import pandas as pd
from joblib import dump

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score


def main():
    # ---------------------------
    # Load data
    # ---------------------------
    df = pd.read_csv("data/mock_cohort.csv")

    # ---------------------------
    # Features and target
    # ---------------------------
    cat_cols = ["sex"]

    num_cols = [
        "age_years",
        "maternal_bmi",
        "family_history_obesity",
        "sleep_hours",
        "activity_min_day",
        "screen_time_hours",
        "diet_quality_score",
        "food_insecurity",
        "BMI",
        "BMI_percentile",
        "bmi_slope",
    ]

    features = cat_cols + num_cols

    X = df[features]
    y = df["target_obesity_2yr"]

    # ---------------------------
    # Patient-level train/test split
    # ---------------------------
    patient_ids = df["patient_id"].unique()
    train_ids, test_ids = train_test_split(
        patient_ids, test_size=0.2, random_state=42
    )

    train_mask = df["patient_id"].isin(train_ids)
    test_mask = df["patient_id"].isin(test_ids)

    X_train = X[train_mask]
    y_train = y[train_mask]
    X_test = X[test_mask]
    y_test = y[test_mask]

    # ---------------------------
    # Preprocessing
    # ---------------------------
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    # ---------------------------
    # Model
    # ---------------------------
    model = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.08,
        max_iter=300,
        random_state=42,
    )

    # ---------------------------
    # Pipeline
    # ---------------------------
    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    # ---------------------------
    # Train
    # ---------------------------
    pipeline.fit(X_train, y_train)

    # ---------------------------
    # Evaluate
    # ---------------------------
    probs = pipeline.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, probs)
    pr = average_precision_score(y_test, probs)

    # ---------------------------
    # Save model
    # ---------------------------
    model_dir = Path(__file__).resolve().parent.parent / "models"
    model_dir.mkdir(exist_ok=True)

    model_path = model_dir / "obesity_model.joblib"
    dump(pipeline, model_path)

    # ---------------------------
    # Save metrics
    # ---------------------------
    reports_dir = Path(__file__).resolve().parent.parent / "reports"
    reports_dir.mkdir(exist_ok=True)

    metrics = {
        "roc_auc": roc,
        "average_precision": pr,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    with open(reports_dir / "train_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"✅ Model saved at: {model_path}")
    print("📊 Training metrics:", metrics)


if __name__ == "__main__":
    main()

