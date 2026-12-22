from pathlib import Path

import pandas as pd


def load_telco(path: str | Path) -> pd.DataFrame:
    """Load Telco data; blank TotalCharges are numeric missing values, not zeroes."""
    frame = pd.read_csv(path)
    if "TotalCharges" in frame:
        frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    if "Churn" in frame:
        frame["Churn"] = frame["Churn"].map({"Yes": 1, "No": 0})
    return frame
