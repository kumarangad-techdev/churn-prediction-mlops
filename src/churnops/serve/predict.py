import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from churnops.features import engineer_features


class PredictionResponse(BaseModel):
    probability: float
    risk_band: str
    model_version: str


def predict(model, payload: dict, model_version: str) -> PredictionResponse:
    frame = engineer_features(pd.DataFrame([payload]))
    probability = float(model.predict_proba(frame)[:, 1][0])
    risk_band = "high" if probability >= 0.7 else "medium" if probability >= 0.4 else "low"
    return PredictionResponse(
        probability=probability,
        risk_band=risk_band,
        model_version=model_version,
    )


def log_prediction(payload: dict, probability: float, model_version: str, path: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "inputs_hash": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
        "probability": probability,
        "model_version": model_version,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
