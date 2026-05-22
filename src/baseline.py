"""Transparent rule-based baseline for suspicious payment scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd


def baseline_score(X: pd.DataFrame) -> np.ndarray:
    """Compute a simple risk score from transparent audit-style rules."""
    weights = {
        "near_threshold_flag": 1.2,
        "fast_payment_flag": 1.1,
        "high_change_ratio_flag": 1.2,
        "many_recent_invoices_flag": 0.8,
        "high_supplier_agency_share_flag": 0.9,
        "shared_bank_account_flag": 1.0,
        "single_bid_flag": 0.6,
        "emergency_purchase_flag": 0.6,
    }

    score = np.zeros(len(X), dtype=float)
    for feature, weight in weights.items():
        if feature in X.columns:
            score += weight * X[feature].to_numpy()

    if "supplier_prior_warnings" in X.columns:
        score += 0.25 * np.clip(X["supplier_prior_warnings"].to_numpy(), 0, 4)
    if "contract_change_ratio" in X.columns:
        score += 0.8 * X["contract_change_ratio"].to_numpy()

    return 1 / (1 + np.exp(-(score - 2.4)))


def baseline_predict(X: pd.DataFrame, threshold: float = 0.50) -> np.ndarray:
    """Convert baseline scores into binary predictions."""
    return (baseline_score(X) >= threshold).astype(int)
