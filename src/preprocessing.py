"""Preprocessing utilities for procurement payment records."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COLUMN = "suspicious_label"
ID_COLUMNS = ["payment_id", "agency_id", "supplier_id"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lightweight, interpretable features."""
    data = df.copy()
    data["invoice_to_contract_ratio"] = data["invoice_amount"] / data["contract_value"]
    data["fast_payment_flag"] = (data["payment_delay_days"] <= 3).astype(int)
    data["high_change_ratio_flag"] = (data["contract_change_ratio"] > 0.35).astype(int)
    data["many_recent_invoices_flag"] = (data["invoice_count_last_30d"] >= 6).astype(int)
    data["high_supplier_agency_share_flag"] = (data["supplier_agency_share"] > 0.55).astype(int)
    data["log_contract_value"] = np.log1p(data["contract_value"])
    data["log_invoice_amount"] = np.log1p(data["invoice_amount"])
    return data


def build_model_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Convert records into a numeric modeling matrix."""
    data = add_features(df)
    y = data[TARGET_COLUMN].astype(int)
    X = data.drop(columns=ID_COLUMNS + [TARGET_COLUMN])
    X = pd.get_dummies(X, columns=["category"], drop_first=False)
    return X, y, list(X.columns)


def split_data(X: pd.DataFrame, y: pd.Series, random_state: int = 42, test_size: float = 0.30):
    """Create a stratified train-test split."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
