"""Create clearly labelled, synthetic drift for a demo."""

import pandas as pd


def simulate_drift(reference: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    simulated = reference.copy()
    rng = __import__("numpy").random.default_rng(seed)
    if "tenure" in simulated:
        simulated["tenure"] = (simulated["tenure"] * 0.5 + 25).clip(lower=0)
    if "MonthlyCharges" in simulated:
        simulated["MonthlyCharges"] = simulated["MonthlyCharges"] + 30
    if "Contract" in simulated:
        simulated["Contract"] = rng.choice(
            ["Month-to-month", "One year", "Two year"], size=len(simulated),
            p=[0.8, 0.1, 0.1],
        )
    return simulated
