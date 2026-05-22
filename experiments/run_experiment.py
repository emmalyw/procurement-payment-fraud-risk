"""Run the full reproducible research prototype experiment.

Execute from the repository root:

    python experiments/run_experiment.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import baseline_score
from src.data_generator import generate_synthetic_payments
from src.evaluation import evaluate_predictions, print_metrics
from src.model import build_improved_model
from src.preprocessing import build_model_matrix, split_data
from src.visualization import save_metric_comparison


def main() -> None:
    """Run data generation, training, evaluation, and output saving."""
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    print("Generating synthetic procurement payment data...")
    data = generate_synthetic_payments(n_records=5000, random_state=42)
    data.to_csv(output_dir / "synthetic_payments.csv", index=False)

    X, y, feature_names = build_model_matrix(data)
    X_train, X_test, y_train, y_test = split_data(X, y, random_state=42)

    print("Training baseline and improved model...")
    baseline_scores = baseline_score(X_test)
    baseline_metrics = evaluate_predictions(y_test, baseline_scores, threshold=0.50)

    model = build_improved_model(random_state=42)
    model.fit(X_train, y_train)
    improved_scores = model.predict_proba(X_test)[:, 1]
    improved_metrics = evaluate_predictions(y_test, improved_scores, threshold=0.50)

    print_metrics("Baseline metrics", baseline_metrics)
    print_metrics("Improved model metrics", improved_metrics)

    metrics = {
        "baseline": baseline_metrics,
        "improved_model": improved_metrics,
        "n_records": int(len(data)),
        "n_features": int(len(feature_names)),
        "positive_label_rate": float(y.mean()),
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_metric_comparison(baseline_metrics, improved_metrics, output_dir / "metric_comparison.png")

    print("\nSaved outputs to outputs/")
    print("  - outputs/synthetic_payments.csv")
    print("  - outputs/metrics.json")
    print("  - outputs/metric_comparison.png")


if __name__ == "__main__":
    main()
