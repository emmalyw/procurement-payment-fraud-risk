# Limitations

## Synthetic data

The data is synthetic. It does not represent real suppliers, agencies, contracts, invoices, or payments. The simulated labels are generated from assumed risk patterns and should not be interpreted as real fraud outcomes.

## Simplified label structure

The suspicious label is created by a latent rule-based probability process. Real procurement-payment risk is more complex and may involve missing documentation, contract amendments, collusion networks, delivery failures, and policy-specific rules that are not modeled here.

## No enforcement use

This prototype is for research demonstration and audit-prioritization methodology only. It should not be used to accuse suppliers, agencies, or individuals of misconduct.

## Limited feature set

The model uses structured payment-level features only. It does not analyze contract text, bid documents, supplier ownership networks, or delivery records.

## Limited model comparison

The repository compares one transparent baseline and one improved machine-learning model. A full study would compare additional interpretable models, calibration strategies, temporal validation methods, and robustness tests.

## Generalization

Performance on synthetic data does not imply performance on real public procurement data. Real deployment would require governance review, data-quality assessment, domain expert validation, legal review, and continuous monitoring.
