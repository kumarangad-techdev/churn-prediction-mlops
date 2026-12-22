from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def model_factories(seed: int = 42) -> dict:
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        "xgboost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, random_state=seed,
            eval_metric="logloss", n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, class_weight="balanced",
            random_state=seed, verbosity=-1, n_jobs=-1,
        ),
    }
