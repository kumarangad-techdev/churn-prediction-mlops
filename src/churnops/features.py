import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "tenure" in result:
        result["tenure_bucket"] = pd.cut(
            result["tenure"], bins=[-1, 12, 24, 48, 72, float("inf")],
            labels=["0-12", "13-24", "25-48", "49-72", "73+"],
        ).astype("object")
    service_columns = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies",
    ]
    present = [column for column in service_columns if column in result]
    if present:
        result["service_count"] = result[present].apply(
            lambda row: sum(value == "Yes" for value in row), axis=1
        )
    return result


def build_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    features = engineer_features(frame)
    numeric = features.select_dtypes(include=["number"]).columns.tolist()
    numeric = [column for column in numeric if column not in {"Churn", "SeniorCitizen"}]
    categorical = [
        column
        for column in features.columns
        if column not in numeric and column not in {"Churn", "customerID"}
    ]
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ])
