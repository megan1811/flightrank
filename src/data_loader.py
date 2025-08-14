from tqdm import tqdm
import pandas as pd
from typing import Tuple
import numpy as np

from feature_engineering import compute_features_row, dow_scalar, tod_scalar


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
            "totalPrice",
        ]
        self.vector_features = []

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
                    f"{leg_prefix}_min_weight_allowance",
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

        # Is round trip flag
        col = "is_search_round_trip"
        df_data[col] = df_data["searchRoute"].str.contains("/", na=False).astype(int)
        self.vector_features.append(col)

        # Time delta between request and departure
        col = "request_departure_delta"
        df_data[col] = (
            pd.to_datetime(df_data["legs0_departureAt"], errors="coerce")
            - pd.to_datetime(df_data["requestDate"], errors="coerce")
        ).dt.total_seconds() / 86400
        self.vector_features.append(col)

        # clean pricingInfo_isAccessTP column
        col = "pricingInfo_isAccessTP"
        df_data[col] = df_data[col].fillna(-1).astype(int)
        self.vector_features.append(col)

        # cancellation
        col = "cancellation_percentage"
        df_data[col] = (
            df_data["miniRules0_monetaryAmount"] / df_data["totalPrice"]
        ).where(df_data["miniRules0_monetaryAmount"].notna(), -1)
        self.vector_features.append(col)

        # maybe not needed --> mean 0.97
        col = "cancellation_statusInfos"
        df_data[col] = df_data["miniRules0_statusInfos"].fillna(-1).astype("int8")
        self.vector_features.append(col)

        # exchange
        col = "exchange_percentage"
        df_data[col] = (
            df_data["miniRules1_monetaryAmount"] / df_data["totalPrice"]
        ).where(df_data["miniRules1_monetaryAmount"].notna(), -1)
        self.vector_features.append(col)

        col = "exchange_statusInfos"
        df_data[col] = df_data["miniRules1_statusInfos"].fillna(-1).astype("int8")
        self.vector_features.append(col)

        for leg_prefix in ["legs0", "legs1"]:
            #  departure and arrival day of week
            # monday - sunday = 1 - 7. error = 0
            col = f"{leg_prefix}_departure_dow"
            df_data[col] = (
                df_data[f"{leg_prefix}_departureAt"].apply(dow_scalar).astype("int8")
            )
            self.vector_features.append(col)

            col = f"{leg_prefix}_arrival_dow"
            df_data[col] = (
                df_data[f"{leg_prefix}_arrivalAt"].apply(dow_scalar).astype("int8")
            )
            self.vector_features.append(col)

            # departure and arrival time of day (between -1 and 1)
            col = f"{leg_prefix}_departure_tod"
            df_data[col] = df_data[f"{leg_prefix}_departureAt"].apply(tod_scalar)
            self.vector_features.append(col)

            col = f"{leg_prefix}_arrival_tod"
            df_data[col] = df_data[f"{leg_prefix}_arrivalAt"].apply(tod_scalar)
            self.vector_features.append(col)

        y = df_data["selected"].astype(int) if not self.test else None
        group = df_data.groupby("ranker_id").size().values
        X = df_data[self.row_features + self.raw_features + self.vector_features]
        return X, y, group
