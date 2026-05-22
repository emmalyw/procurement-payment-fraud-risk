"""Synthetic procurement payment data generator."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_payments(n_records: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """Generate synthetic procurement payment records."""
    rng = np.random.default_rng(random_state)

    agencies = [f"agency_{i:02d}" for i in range(1, 13)]
    suppliers = [f"supplier_{i:04d}" for i in range(1, 501)]
    categories = [
        "office_supplies",
        "it_services",
        "facility_maintenance",
        "transport",
        "medical_supplies",
        "consulting",
        "construction_minor",
    ]

    agency_id = rng.choice(agencies, size=n_records)
    supplier_id = rng.choice(suppliers, size=n_records)
    category = rng.choice(categories, size=n_records, p=[0.18, 0.16, 0.18, 0.12, 0.12, 0.14, 0.10])

    contract_value = np.clip(rng.lognormal(mean=10.1, sigma=0.75, size=n_records), 5_000, 1_000_000)

    near_threshold = rng.binomial(1, 0.16, size=n_records)
    regular_invoice = contract_value * rng.uniform(0.03, 0.35, size=n_records)
    threshold_invoice = rng.normal(9_600, 650, size=n_records)
    invoice_amount = np.where(near_threshold == 1, threshold_invoice, regular_invoice)
    invoice_amount = np.clip(invoice_amount, 500, contract_value * 0.95)

    payment_delay_days = rng.gamma(shape=3.0, scale=9.0, size=n_records).astype(int)
    fast_payment = rng.binomial(1, 0.09, size=n_records)
    payment_delay_days = np.where(fast_payment == 1, rng.integers(0, 4, size=n_records), payment_delay_days)
    payment_delay_days = np.clip(payment_delay_days, 0, 120)

    contract_change_ratio = rng.beta(1.4, 12.0, size=n_records)
    high_change = rng.binomial(1, 0.10, size=n_records)
    contract_change_ratio = np.where(high_change == 1, rng.beta(4.0, 6.0, size=n_records), contract_change_ratio)

    supplier_prior_warnings = rng.poisson(0.25, size=n_records)
    shared_bank_account_flag = rng.binomial(1, 0.06, size=n_records)
    single_bid_flag = rng.binomial(1, 0.22, size=n_records)
    emergency_purchase_flag = rng.binomial(1, 0.12, size=n_records)

    invoice_count_last_30d = rng.poisson(2.5, size=n_records)
    invoice_count_last_30d = np.where(
        near_threshold == 1,
        invoice_count_last_30d + rng.poisson(2.0, size=n_records),
        invoice_count_last_30d,
    )

    supplier_agency_share = rng.beta(2.0, 8.0, size=n_records)
    concentrated = rng.binomial(1, 0.12, size=n_records)
    supplier_agency_share = np.where(concentrated == 1, rng.beta(6.0, 4.0, size=n_records), supplier_agency_share)

    latent_score = (
        1.15 * near_threshold
        + 1.10 * (payment_delay_days <= 3)
        + 1.25 * (contract_change_ratio > 0.35)
        + 0.75 * single_bid_flag
        + 0.85 * emergency_purchase_flag
        + 0.95 * shared_bank_account_flag
        + 0.55 * (supplier_prior_warnings >= 1)
        + 0.75 * (invoice_count_last_30d >= 6)
        + 0.85 * (supplier_agency_share > 0.55)
        + rng.normal(0, 0.7, size=n_records)
    )

    probability = 1 / (1 + np.exp(-(latent_score - 3.6)))
    suspicious_label = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "payment_id": [f"pay_{i:06d}" for i in range(n_records)],
            "agency_id": agency_id,
            "supplier_id": supplier_id,
            "category": category,
            "contract_value": contract_value.round(2),
            "invoice_amount": invoice_amount.round(2),
            "payment_delay_days": payment_delay_days,
            "contract_change_ratio": contract_change_ratio.round(4),
            "supplier_prior_warnings": supplier_prior_warnings,
            "shared_bank_account_flag": shared_bank_account_flag,
            "single_bid_flag": single_bid_flag,
            "emergency_purchase_flag": emergency_purchase_flag,
            "invoice_count_last_30d": invoice_count_last_30d,
            "supplier_agency_share": supplier_agency_share.round(4),
            "near_threshold_flag": near_threshold,
            "suspicious_label": suspicious_label,
        }
    )
