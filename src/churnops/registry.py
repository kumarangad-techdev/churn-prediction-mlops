import mlflow


def resolve_model(model_uri: str, tracking_uri: str, alias: str):
    mlflow.set_tracking_uri(tracking_uri)
    uri = model_uri or f"models:/churn-model@{alias}"
    return mlflow.pyfunc.load_model(uri)
