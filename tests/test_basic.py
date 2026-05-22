"""Basic smoke tests for the research prototype."""

from src.baseline import baseline_score
from src.data_generator import generate_synthetic_payments
from src.model import build_improved_model
from src.preprocessing import build_model_matrix, split_data


def test_data_generator_has_expected_columns():
    df = generate_synthetic_payments(n_records=100, random_state=7)
    assert "payment_id" in df.columns
    assert "suspicious_label" in df.columns
    assert len(df) == 100
    assert set(df["suspicious_label"].unique()).issubset({0, 1})


def test_model_matrix_and_baseline_work():
    df = generate_synthetic_payments(n_records=200, random_state=11)
    X, y, feature_names = build_model_matrix(df)
    scores = baseline_score(X)
    assert X.shape[0] == 200
    assert len(y) == 200
    assert len(feature_names) == X.shape[1]
    assert len(scores) == 200
    assert scores.min() >= 0
    assert scores.max() <= 1


def test_improved_model_fits_small_sample():
    df = generate_synthetic_payments(n_records=120, random_state=13)
    X, y, _ = build_model_matrix(df)
    X_train, X_test, y_train, y_test = split_data(X, y, random_state=13)
    model = build_improved_model(random_state=13)
    model.fit(X_train, y_train)
    predictions = model.predict_proba(X_test)[:, 1]
    assert len(predictions) == len(y_test)
    assert predictions.min() >= 0
    assert predictions.max() <= 1
