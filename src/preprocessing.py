"""Cleaning and feature engineering. Everything learned from data is fitted on the training split only."""
import logging

import pandas as pd

logger = logging.getLogger(__name__)


def time_based_split(df: pd.DataFrame, time_column: str, test_size: float):
    """Split by time: the earliest rows are the training set, the latest rows are the test set."""
    ordered = df.sort_values(time_column).reset_index(drop=True)
    cut = int(len(ordered) * (1 - test_size))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


class Preprocessor:
    """Turns raw readings into model features (fit on train, then transform train and test).

    Steps:
      1. Fill missing temperature with the TRAINING median and add a missing-value flag.
      2. Use the size of vibration (absolute value) because the sign is unreliable.
      3. One-hot encode categorical columns such as machine_status.
      4. Keep only the columns of the chosen feature set (leaky columns are refused).
    """

    def __init__(self, config: dict, extra_columns: list):
        prep = config["preprocessing"]
        self.sensor_columns = list(prep["sensor_columns"])
        self.use_vibration_abs = prep["use_vibration_abs"]
        self.add_missing_flag = prep["add_temperature_missing_flag"]
        self.categories = {k: list(v) for k, v in prep["categorical_columns"].items()}
        self.leaky_columns = set(prep["leaky_columns"])
        self.extra_columns = list(extra_columns)
        self.temperature_median_ = None
        self.feature_names_ = None

        leaked = self.leaky_columns.intersection(self.extra_columns + self.sensor_columns)
        if leaked:
            raise ValueError(f"Leaky columns cannot be used as inputs: {sorted(leaked)}")

    def fit(self, train_df: pd.DataFrame) -> "Preprocessor":
        """Learn the values needed for cleaning (the temperature median) from training rows only."""
        self.temperature_median_ = float(train_df["temperature"].median())
        self.feature_names_ = list(self.transform(train_df.head(5)).columns)
        logger.info("Preprocessor fitted: training temperature median = %.2f", self.temperature_median_)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the feature table for the given rows."""
        if self.temperature_median_ is None:
            raise RuntimeError("Call fit() before transform().")
        out = pd.DataFrame(index=df.index)
        for col in self.sensor_columns:
            out[col] = df[col]
        if self.add_missing_flag:
            out["temperature_missing"] = df["temperature"].isna().astype(int)
        out["temperature"] = out["temperature"].fillna(self.temperature_median_)
        out["vibration_abs" if self.use_vibration_abs else "vibration"] = (
            df["vibration"].abs() if self.use_vibration_abs else df["vibration"]
        )
        for col in self.extra_columns:
            if col in self.categories:
                for value in self.categories[col]:
                    out[f"{col}_{value}"] = (df[col] == value).astype(int)
            else:
                out[col] = df[col]
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df)
