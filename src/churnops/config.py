from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    data_path: str = "data/raw/telco_churn.csv"
    random_seed: int = 42
    test_size: float = Field(default=0.2, gt=0, lt=1)
    cv_folds: int = Field(default=5, ge=2)
    optuna_trials: int = Field(default=40, ge=1)
    cost_false_negative: float = Field(default=500, ge=0)
    cost_false_positive: float = Field(default=50, ge=0)
    retention_success_rate: float = Field(default=0.3, ge=0, le=1)
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment: str = "churn"
    model_name: str = "churn-model"
    model_stage_alias: str = "champion"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    model_uri: str = ""
    prediction_log_path: str = "logs/predictions.jsonl"
    drift_reference_path: str = "data/reference/reference.parquet"
    drift_p_value: float = Field(default=0.05, gt=0, lt=1)
    drift_min_rows: int = Field(default=200, ge=1)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_temperature: float = 0
    gemini_max_output_tokens: int = 400
    gemini_timeout_ms: int = Field(default=30000, gt=0)
    explain_enabled: bool = True

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


def get_settings() -> Settings:
    """Load settings and surface configuration errors clearly."""
    return Settings()
