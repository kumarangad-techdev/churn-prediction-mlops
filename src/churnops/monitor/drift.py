from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class DriftDecision:
    should_report: bool
    retraining_triggered: bool
    reason: str


def drift_decision(recent_rows: int, minimum_rows: int, drifted_features: int,
                   drift_key_threshold: int = 2) -> DriftDecision:
    should_report = recent_rows >= minimum_rows
    retraining_triggered = should_report and drifted_features >= drift_key_threshold
    reason = "minimum row count reached" if should_report else "not enough rows"
    return DriftDecision(should_report, retraining_triggered, reason)


def write_drift_summary(reference: pd.DataFrame, recent: pd.DataFrame, output_json: str) -> dict:
    summary = {
        "reference_rows": len(reference),
        "recent_rows": len(recent),
        "columns_compared": sorted(set(reference.columns) & set(recent.columns)),
    }
    pd.DataFrame([summary]).to_json(output_json, orient="records")
    return summary
