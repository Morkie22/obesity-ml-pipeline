import json
import pandas as pd
import matplotlib.pyplot as plt
from joblib import load
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve, classification_report

def main():
    df = pd.read_csv("data/mock_cohort.csv")
    model = load("models/obesity_model.joblib")

    features = model.named_steps["preprocess"].feature_names_in_
    X = df[list(features)]
    y = df["target_obesity_2yr"]

    probs = model.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, probs)

    fpr, tpr, _ = roc_curve(y, probs)

    Path("reports").mkdir(exist_ok=True)

    with open("reports/eval_metrics.json", "w") as f:
        json.dump({"roc_auc": auc}, f, indent=2)

    plt.figure()
    plt.plot(fpr, tpr)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.savefig("reports/roc_curve.png", dpi=150)
    plt.close()

    preds = (probs >= 0.5).astype(int)
    report = classification_report(y, preds, output_dict=True)

    with open("reports/classification_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("Evaluation complete.")

if __name__ == "__main__":
    main()
