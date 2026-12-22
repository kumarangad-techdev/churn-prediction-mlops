from sklearn.model_selection import train_test_split
import pandas as pd


def stratified_split(
    frame: pd.DataFrame, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(
        frame, test_size=test_size, random_state=seed, stratify=frame["Churn"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)
