import pandas as pd

ALLOWED_CATEGORIES = {
    "gender": {"Female", "Male"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
}


def validate_telco(frame: pd.DataFrame) -> pd.DataFrame:
    """Raise a clear error for schema, range or category violations."""
    required = {
        "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges", "Churn",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame["customerID"].duplicated().any():
        raise ValueError("customerID must be unique")
    if not frame["Churn"].dropna().isin([0, 1]).all():
        raise ValueError("Churn must contain 0 or 1")
    if (frame["tenure"] < 0).any() or (frame["MonthlyCharges"] < 0).any():
        raise ValueError("tenure and MonthlyCharges must be non-negative")
    for column, allowed in ALLOWED_CATEGORIES.items():
        invalid = set(frame[column].dropna()) - allowed
        if invalid:
            raise ValueError(f"{column} contains unexpected values: {sorted(invalid)}")
    return frame
