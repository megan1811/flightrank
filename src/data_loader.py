from tqdm import tqdm
import pandas as pd
from typing import Tuple
import numpy as np

from feature_engineering import (
    duration_to_minutes,
    compute_flight_duration,
    count_segments,
    compute_cabin_class,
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

    def structure_group(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """
        Structures a single group of data by extracting relevant columns and ccomputing
        engineered features per flight leg.

        Args:
            df_raw (pd.DataFrame): DataFrame for a single ranker_id group.

        Returns:
            pd.DataFrame: Structured DataFrame with computed features for the group.
        """

        df_data = df_raw[
            [
                "ranker_id",
                "bySelf",
                "nationality",
                "isAccess3D",
                "isVip",
                "sex",
                "selected",
            ]
        ].copy()

        for leg_id in range(2):
            # Number of segments
            df_data[f"legs{leg_id}_segment_count"] = df_raw.apply(
                lambda row: max(0, count_segments(row, f"legs{leg_id}")), axis=1
            )

            # Total travel duration
            df_data[f"legs{leg_id}_total_mins"] = df_raw[
                f"legs{leg_id}_duration"
            ].apply(duration_to_minutes)

            # Flight duration (sum of segment durations)
            df_data[f"legs{leg_id}_flight_mins"] = df_raw.apply(
                lambda row: compute_flight_duration(row, f"legs{leg_id}"), axis=1
            )

            df_data[f"legs{leg_id}_layover_mins"] = (
                df_data[f"legs{leg_id}_total_mins"]
                - df_data[f"legs{leg_id}_flight_mins"]
            )

            # Predominant Cabin class (time-weighted)
            df_data[f"legs{leg_id}_cabin_class"] = df_raw.apply(
                lambda row: pd.Series(compute_cabin_class(row, f"legs{leg_id}")),
                axis=1,
            )

        # Round Trip flag
        df_data["is_search_round_trip"] = (
            df_raw["searchRoute"].str.contains("/", na=False).astype(int)
        )

        return df_data

    def structure_data(
        self, df_raw: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
        """
        Structures the entire dataset by processing all groups (by ranker_id)
        and computing features for training or evaluation.

        Args:
            df_raw (pd.DataFrame): Raw flight data containing all ranker_id groups.

        Returns:
            Tuple[pd.DataFrame, pd.Series, np.ndarray]:
                - X: Feature DataFrame
                - y: Target labels (0 or 1)
                - group: Array of group sizes (one per ranker_id)
        """
        grouped = df_raw.groupby("ranker_id", group_keys=False)
        processed_groups = [
            self.structure_group(group)
            for _, group in tqdm(grouped, desc=f"Processing {self.title} dataset")
        ]
        df_data = pd.concat(processed_groups, ignore_index=True)

        assert len(df_data) == len(
            df_raw
        ), f"Data mismatch: {len(df_data)} processed rows vs {len(df_raw)} raw rows"

        X = df_data.drop(columns=["ranker_id", "selected"])
        group = df_data.groupby("ranker_id").size().values

        if self.test:
            return X, None, group

        y = df_data["selected"].astype(int)
        return X, y, group
