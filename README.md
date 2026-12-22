# ChurnOps

ChurnOps is an end-to-end, leakage-conscious customer-churn system. It prioritizes honest
validation and interviewable methodology over headline scores.

## Architecture

```mermaid
flowchart LR
  Raw[Public CSV] --> Validate[Validation]
  Validate --> Split[Stratified train/test split]
  Split --> Pipeline[Fit-only-train Pipeline]
  Pipeline --> CV[Cross-validation + tuning]
  CV --> Eval[One-time test evaluation]
  Eval --> Registry[MLflow registry]
  Registry --> API[FastAPI]
  API --> UI[Streamlit]
  API --> Logs[Prediction JSONL]
  Logs --> Drift[Evidently / drift decision]
  API --> SHAP[SHAP factors]
  SHAP --> Gemini[Optional Gemini text]
```

## Dataset and provenance

Use only public data downloaded by you. For IBM Telco Customer Churn, download a CSV from the
official IBM/IBM Community source or an identified public mirror, place it at
`data/raw/telco_churn.csv`, and record the URL, access date and licence in
`scripts/download_data.md`. The source and licence must be verified by you; this repository
does not assert a changing third-party licence.

## Reproducible setup

Python 3.11 is expected.

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
$env:PYTHONPATH="src"
```

Download the data, then run `python -m churnops.train`. The test set is held out and should be
evaluated once only. `make test` runs unit tests.

## Leakage and modelling

The stratified split occurs before preprocessing. Imputation, encoding and scaling are fit inside
the training pipeline. Cross-validation uses training data only. Class weights are preferred;
SMOTE, if added, must occur inside CV training folds rather than before splitting. PR-AUC is the
primary ranking metric for a churn minority class, while ROC-AUC is reported as supporting context.

## Cost assumptions

The defaults are assumptions, not facts: false negative cost = 500, false positive cost = 50,
retention success rate = 30%. The threshold should minimize expected cost. Re-run sensitivity
analysis whenever assumptions change. Savings versus "contact everyone" and "do nothing" must be
reported only after actual test predictions and assumptions are recorded.

## API

```text
GET /health
GET /model-info
POST /predict
POST /predict/batch
POST /explain
```

Run `PYTHONPATH=src uvicorn churnops.serve.app:app --host 0.0.0.0 --port 8000`.

## Gemini

Gemini is optional. Set `GEMINI_API_KEY` and `EXPLAIN_ENABLED=true` to enable it; the API remains
usable without it. The OpenAI-compatible base URL is
`https://generativelanguage.googleapis.com/v1beta/openai/`, and the model ID comes only from
environment configuration.

## Important API/version checks

The pinned stack may change: verify current MLflow registry alias/signature APIs, Evidently
report APIs, SHAP pipeline support and Gemini OpenAI-compatible SDK details against installed
package documentation before production use.

## Results

No model has been trained in this repository, so there are no measured metrics. Populate this
section only from files/scripts run on downloaded data.

## Limitations

- Small public data can have high sampling variance.
- SHAP association is not causation.
- Segment metrics can expose small-group uncertainty.
- Free-tier deployment and third-party APIs may have availability limits.
