"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd


def save_metric_comparison(baseline_metrics: Dict[str, float], improved_metrics: Dict[str, float], output_path: str | Path) -> None:
    """Save a bar chart comparing baseline and improved model metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    selected = ["roc_auc", "average_precision", "precision", "recall", "f1"]
    plot_df = pd.DataFrame(
        {
            "metric": selected,
            "baseline": [baseline_metrics[m] for m in selected],
            "improved_model": [improved_metrics[m] for m in selected],
        }
    )

    ax = plot_df.set_index("metric").plot(kind="bar", figsize=(9, 5))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Baseline vs. Improved Model")
    ax.legend(loc="lower right")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
