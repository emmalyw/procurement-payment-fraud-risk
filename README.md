# Procurement Payment Fraud Risk

A small research prototype for detecting suspicious financial-risk patterns in public procurement payment records using synthetic data.

## Project overview

This repository implements a focused AI + financial fraud detection prototype customized to a background in **digital government, government procurement, and supply-chain governance**.

The project studies one narrow technical problem: identifying procurement payment records that may deserve audit attention because they show patterns associated with invoice splitting, abnormal payment timing, supplier concentration, contract-change irregularity, or repeated low-value claims.

The repository is intentionally small, reproducible, and runnable on a normal laptop. It uses synthetic data only and does not claim deployment readiness.

## Research problem

Public-sector procurement payment data often contains many routine transactions and a small number of transactions that require closer review. Manual screening can miss subtle combinations of weak signals.

This prototype asks:

> Can a lightweight machine-learning model improve suspicious payment detection over a transparent rule-based baseline when using structured procurement and supplier-risk features?

The task is a binary classification problem:

- `0`: normal payment record
- `1`: suspicious payment record for audit-prioritization research

## Why the topic matters

Government procurement connects public budgets, suppliers, contracts, invoices, delivery schedules, and payment approvals. Even small irregularities can matter when they repeat across suppliers or agencies.

This prototype focuses on audit prioritization rather than accusation. It demonstrates how structured procurement-payment data can be transformed into reproducible analytical features and evaluated with standard metrics.

## Repository structure

```text
procurement-payment-fraud-risk/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install requirements:

```bash
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment from the repository root:

```bash
python experiments/run_experiment.py
```

This will generate synthetic data, train the baseline and improved model, evaluate both approaches, and save outputs to `outputs/`.

## Methodology summary

The prototype compares two methods.

The **baseline method** is a transparent rule-based risk score using fixed indicators such as high contract-change ratio, repeated near-threshold invoices, fast payment, supplier concentration, shared bank-account flag, and prior supplier warnings.

The **improved method** is a lightweight `RandomForestClassifier` trained on engineered procurement-payment features. It is used because it performs well on tabular data, runs quickly, and avoids heavy deep-learning frameworks.

Evaluation metrics include ROC AUC, average precision, precision, recall, F1 score, and confusion matrix.

## Example output

After running:

```bash
python experiments/run_experiment.py
```

you should see output similar to:

```text
Generating synthetic procurement payment data...
Training baseline and improved model...

Baseline metrics:
  roc_auc: 0.73
  average_precision: 0.26
  precision: 0.34
  recall: 0.24
  f1: 0.28

Improved model metrics:
  roc_auc: 0.72
  average_precision: 0.27
  precision: 0.26
  recall: 0.35
  f1: 0.30

Saved outputs to outputs/
```

Exact values may vary slightly depending on Python and library versions, but the experiment uses a fixed random seed.

## Limitations

This repository uses synthetic data and simplified assumptions. It does not prove that any real supplier, agency, invoice, or payment is fraudulent. The labels are generated from simulated risk patterns and are only suitable for method demonstration.

See `docs/limitations.md` for more detail.

## Future work

Possible extensions include:

- validating features on public procurement datasets where legally and ethically appropriate;
- adding time-series supplier behavior features;
- comparing additional interpretable models;
- adding fairness and error-analysis checks across agency or supplier categories;
- building a small audit-review dashboard.

## Disclaimer

This is a research prototype for learning, demonstration, and methodological exploration. It is not a production fraud detection system, not legal or financial advice, and not a tool for making automated enforcement decisions.
