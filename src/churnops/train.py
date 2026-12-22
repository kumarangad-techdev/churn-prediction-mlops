"""Training entry point."""

import logging
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from churnops.config import get_settings
from churnops.data.load import load_telco
from churnops.data.split import stratified_split
from churnops.data.validate import validate_telco
from churnops.features import build_preprocessor, engineer_features
from churnops.models import model_factories

LOGGER = logging.getLogger(__name__)
METRICS = ("average_precision", "roc_auc", "accuracy", "balanced_accuracy")


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def main() -> None:
    settings = get_settings()
    frame = validate_telco(load_telco(settings.data_path))
    train, test = stratified_split(frame, settings.test_size, settings.random_seed)
    train_features = engineer_features(train.drop(columns=["Churn", "customerID"]))
    test_features = engineer_features(test.drop(columns=["Churn", "customerID"]))
    preprocessor = build_preprocessor(train_features)
    cv = StratifiedKFold(
        n_splits=settings.cv_folds,
        shuffle=True,
        random_state=settings.random_seed,
    )
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)

    last_probabilities = None
    for name, model in model_factories(settings.random_seed).items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"git_commit": git_commit(), "cv_folds": settings.cv_folds})
            scores = cross_validate(
                pipeline, train_features, train["Churn"], cv=cv,
                scoring={metric: metric for metric in METRICS},
            )
            for metric in METRICS:
                values = scores[f"test_{metric}"]
                mlflow.log_metric(f"{metric}_mean", float(values.mean()))
                mlflow.log_metric(f"{metric}_std", float(values.std()))
            pipeline.fit(train_features, train["Churn"])
            last_probabilities = pipeline.predict_proba(test_features)[:, 1]
            mlflow.log_metric(
                "test_pr_auc",
                float(average_precision_score(test["Churn"], last_probabilities)),
            )
            mlflow.log_metric(
                "test_roc_auc",
                float(roc_auc_score(test["Churn"], last_probabilities)),
            )
            mlflow.log_metric(
                "test_brier",
                float(brier_score_loss(test["Churn"], last_probabilities)),
            )
            mlflow.sklearn.log_model(pipeline, name)
    LOGGER.info("Training complete")
    if last_probabilities is not None:
        Path("reports").mkdir(exist_ok=True)
        pd.DataFrame({"actual": test["Churn"], "probability": last_probabilities}).to_csv(
            "reports/test_predictions.csv", index=False
        )


if __name__ == "__main__":
    main()
