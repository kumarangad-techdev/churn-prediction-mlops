"""SHAP helpers. SHAP API should be validated against the installed version."""

import numpy as np
import pandas as pd
import shap


def local_factors(model, transformed: np.ndarray, feature_names: list[str], top_n: int = 5):
    explainer = shap.Explainer(model.predict_proba, transformed)
    values = explainer(transformed)
    positive = values.values[:, :, 1][0] if values.values.ndim == 3 else values.values[0]
    order = np.argsort(np.abs(positive))[::-1][:top_n]
    return [
        {
            "feature": feature_names[index],
            "value": str(transformed[0, index]),
            "direction": "positive" if positive[index] >= 0 else "negative",
            "shap": float(positive[index]),
        }
        for index in order
    ]
