import pandas as pd

from churnops.features import engineer_features


def test_feature_engineering_is_deterministic_and_adds_expected_columns():
    frame = pd.DataFrame({
        "tenure": [1, 30],
        "OnlineSecurity": ["Yes", "No"],
        "OnlineBackup": ["No", "Yes"],
        "DeviceProtection": ["No", "Yes"],
        "TechSupport": ["No", "Yes"],
        "StreamingTV": ["Yes", "No"],
        "StreamingMovies": ["No", "Yes"],
    })
    engineered = engineer_features(frame)
    assert "tenure_bucket" in engineered
    assert "service_count" in engineered
    assert engineered["service_count"].tolist() == [2, 4]
