import pandas as pd
import pytest

from churnops.data.load import load_telco
from churnops.data.validate import validate_telco


def test_blank_total_charges_become_missing(tmp_path):
    path = tmp_path / "telco.csv"
    pd.DataFrame([{
        "customerID": "1", "gender": "Male", "SeniorCitizen": 0, "Partner": "No",
        "Dependents": "No", "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 20,
        "TotalCharges": " ", "Churn": "No",
    }]).to_csv(path, index=False)
    frame = load_telco(path)
    assert pd.isna(frame.loc[0, "TotalCharges"])


def test_validation_rejects_duplicate_customer():
    frame = pd.DataFrame({
        "customerID": ["1", "1"], "gender": ["Male", "Male"], "SeniorCitizen": [0, 0],
        "Partner": ["No", "No"], "Dependents": ["No", "No"], "tenure": [1, 2],
        "PhoneService": ["Yes", "Yes"], "MultipleLines": ["No", "No"],
        "InternetService": ["DSL", "DSL"], "OnlineSecurity": ["No", "No"],
        "OnlineBackup": ["No", "No"], "DeviceProtection": ["No", "No"],
        "TechSupport": ["No", "No"], "StreamingTV": ["No", "No"],
        "StreamingMovies": ["No", "No"], "Contract": ["Month-to-month", "Month-to-month"],
        "PaperlessBilling": ["Yes", "Yes"], "PaymentMethod": ["Electronic check"] * 2,
        "MonthlyCharges": [20, 20], "TotalCharges": [20, 40], "Churn": [0, 1],
    })
    with pytest.raises(ValueError, match="unique"):
        validate_telco(frame)
