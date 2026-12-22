from fastapi import FastAPI, HTTPException

from churnops.config import get_settings
from churnops.genai import explain
from churnops.schemas import PredictionRequest
from churnops.serve.predict import log_prediction, predict

try:
    import mlflow.sklearn
except ImportError as exc:
    raise RuntimeError("mlflow is required to serve the model") from exc

settings = get_settings()
MODEL_URI = settings.model_uri or f"models:/churn-model@{settings.model_stage_alias}"
MODEL = None
MODEL_VERSION = "unloaded"


def get_model():
    global MODEL, MODEL_VERSION
    if MODEL is None:
        try:
            MODEL = mlflow.sklearn.load_model(MODEL_URI)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Could not load model {MODEL_URI}. verify MLflow model alias: {exc}",
            ) from exc
        MODEL_VERSION = "unknown"
    return MODEL

app = FastAPI(title="ChurnOps API")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/model-info")
def model_info() -> dict:
    return {"model_uri": MODEL_URI, "model_version": MODEL_VERSION}


@app.post("/predict")
def predict_one(request: PredictionRequest) -> dict:
    model = get_model()
    response = predict(model, request.model_dump(), MODEL_VERSION)
    log_prediction(request.model_dump(), response.probability, MODEL_VERSION, settings.prediction_log_path)
    return response.model_dump()


@app.post("/predict/batch")
def predict_batch(requests: list[PredictionRequest]) -> list[dict]:
    model = get_model()
    return [predict(model, request.model_dump(), MODEL_VERSION).model_dump() for request in requests]


@app.post("/explain")
def explain_prediction(request: PredictionRequest) -> dict:
    model = get_model()
    prediction = predict(model, request.model_dump(), MODEL_VERSION)
    factors = [{"feature": "model", "value": "n/a", "direction": "unknown"}]
    return {
        **prediction.model_dump(),
        "factors": factors,
        "explanation": explain(prediction.probability, prediction.risk_band, factors),
    }
