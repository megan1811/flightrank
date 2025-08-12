from tqdm import tqdm
import pandas as pd
from typing import Tuple
import numpy as np

from feature_engineering import (
    duration_to_minutes,
    count_segments,
    compute_cabin_class,
    compute_features_row,
)


class DataLoader:
    """
    A class for processing and structuring flight ranking data.

    This loader processes raw flight data into engineered features for training
    or evaluation in ranking models.

    Attributes:
        test (bool): Whether the loader is running in test mode.
        title (str): Optional title to label the dataset (used in progress bar).
    """

    def __init__(self, title: str = "", test: bool = False):
        """
        Initializes the DataLoader.

        Args:
            title (str): Optional name of the dataset for display during processing.
            test (bool): Flag indicating if the data is test data (skips label typing).
        """
        self.title = title
        self.test = test
        self.row_features = self.define_row_features()
        self.raw_features = [
            "bySelf",
            "nationality",
            "isAccess3D",
            "isVip",
            "sex",
        ]

    def define_row_features(self) -> list:
        """
        Returns a list of additional features to be added to the dataset.

        This method is used to specify which features should be computed
        and included in the final dataset.

        Returns:
            list: List of feature names to be added.
        """
        features = []

        for leg_prefix in ["legs0", "legs1"]:
            features.extend(
                [
                    f"{leg_prefix}_segment_count",
                    f"{leg_prefix}_total_duration",
                    f"{leg_prefix}_flight_duration",
                    f"{leg_prefix}_layover_duration",
                    f"{leg_prefix}_cabin_class",
                ]
            )

        return features

    def create_dataset(
        self, df_data: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
        """
        Structures data and applies feature engineering for input data.

        Args:
            df_data (pd.DataFrame): Input raw flight data.

        Returns:
            Tuple[pd.DataFrame, pd.Series, np.ndarray]:
                - X: Feature DataFrame
                - y: Target labels (0 or 1)
                - group: Array of group sizes (one per ranker_id)
        """
        # Compute row wise features (number of segments / etc.)
        tqdm.pandas(desc="Compute row features")
        df_data[self.row_features] = df_data.progress_apply(
            compute_features_row, axis=1
        )

        # Add vectorized features
        df_data["is_search_round_trip"] = (
            df_data["searchRoute"].str.contains("/", na=False).astype(int)
        )

        y = df_data["selected"].astype(int) if not self.test else None
        group = df_data.groupby("ranker_id").size().values
        X = df_data[self.row_features + self.raw_features + ["is_search_round_trip"]]

        return X, y, group
