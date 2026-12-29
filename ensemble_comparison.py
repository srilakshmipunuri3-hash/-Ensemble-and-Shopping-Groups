"""Compare four ensemble/classification estimators using stratified development folds."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
REPORTS = ROOT / "reports"
OUT.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

def main():
    iris = load_iris()
    X, y = iris.data, iris.target
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=3, random_state=RANDOM_STATE),
        "AdaBoost": AdaBoostClassifier(n_estimators=50, learning_rate=0.8, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=2, random_state=RANDOM_STATE),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=scoring)
        rows.append({
            "Model": name,
            **{metric: float(np.mean(scores[f"test_{metric}"])) for metric in scoring}
        })
    result = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    result.to_csv(REPORTS / "classification_metrics.csv", index=False)

    ax = result.set_index("Model")[["accuracy", "precision_macro", "recall_macro", "f1_macro"]].plot(
        kind="bar", figsize=(10, 5), ylim=(0, 1.05), rot=15
    )
    ax.set_title("Iris classification: 5-fold development comparison")
    ax.set_ylabel("Mean score")
    ax.set_xlabel("")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUT / "classification_metrics.png", dpi=160)
    plt.close()

    best = result.iloc[0]
    lines = [
        "CLASSIFICATION METRICS REPORT",
        "Dataset: built-in Iris dataset (150 samples, 4 features, 3 classes).",
        "Evaluation: 5-fold StratifiedKFold; shuffle=True; random_state=42.",
        "Models: Decision Tree(max_depth=3), Random Forest(100 trees, max_depth=3),",
        "AdaBoost(50 estimators, learning_rate=0.8), Gradient Boosting(100 estimators,",
        "learning_rate=0.1, max_depth=2).",
        "",
        result.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        f"Observation: {best['Model']} had the highest mean accuracy in this run ({best['accuracy']:.4f}).",
        "Fold scores are estimates on the supplied dataset; small differences should not be treated as proof of universal superiority."
    ]
    (REPORTS / "classification_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
