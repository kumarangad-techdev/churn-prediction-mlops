"""Optuna integration helpers.

The search spaces are intentionally small and can be expanded after baseline review.
"""

import optuna
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline


def tune_estimator(estimator, preprocessor, features, target, seed: int, trials: int):
    def objective(trial: optuna.Trial) -> float:
        if estimator.__class__.__name__ == "XGBClassifier":
            estimator.set_params(
                max_depth=trial.suggest_int("max_depth", 2, 8),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                n_estimators=trial.suggest_int("n_estimators", 100, 500),
            )
        else:
            estimator.set_params(
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                n_estimators=trial.suggest_int("n_estimators", 100, 500),
            )
        pipeline = Pipeline([("preprocessor", clone(preprocessor)), ("model", clone(estimator))])
        scores = cross_val_score(pipeline, features, target, cv=5, scoring="average_precision")
        return float(scores.mean())

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study
