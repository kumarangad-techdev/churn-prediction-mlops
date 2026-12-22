# ChurnOps Model Card

## Intended use

Support prioritization of retention outreach. It is not a standalone decision system and must not
be used to deny credit, housing, employment or other consequential services.

## Data

Public IBM Telco Customer Churn data; download and license details must be verified locally.
`customerID` is excluded. Test data is held out.

## Evaluation

Metrics must be populated from a run on real data. Planned measures: PR-AUC, ROC-AUC, precision,
recall, F1, confusion matrix, Brier score and calibration. Report mean ± standard deviation for CV.

## Limitations and ethics

Data and deployment may differ; drift monitoring is needed. Segment gaps should be reported.
SHAP explains model associations, not causes. A false negative can miss a customer; a false positive
can waste outreach. Cost assumptions are editable and must be documented.
