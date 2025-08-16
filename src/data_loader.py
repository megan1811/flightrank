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
        self.relative_features = [
            "legs0_total_duration",
            "legs1_total_duration",
            "legs0_flight_duration",
            "legs1_flight_duration",
            "legs0_layover_duration",
            "legs1_layover_duration",
            "legs0_min_weight_allowance",
        ]
        self.categorical_features = [
            "nationality",
            "legs0_departure_dow",
            "legs0_arrival_dow",
            "legs1_departure_dow",
            "legs1_arrival_dow",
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
                    f"{leg_prefix}_is_frequent_flyer",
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

        # ----------------------------
        # Add vectorized features
        # ----------------------------

        # Is search round trip flag
        col = "is_search_round_trip"
        df_data[col] = df_data["searchRoute"].str.contains("/", na=False).astype(int)

        # Is option round trip flag
        col = "is_row_round_trip"
        df_data[col] = np.where(
            (df_data["legs1_total_duration"].isna())
            | (df_data["legs1_total_duration"] == 0),
            0,
            1,
        ).astype(int)

        # route mismatch flag -- indicates if the search route matches the row proposition
        col = "route_mismatch"
        df_data[col] = (
            df_data["is_search_round_trip"] != df_data["is_row_round_trip"]
        ).astype(int)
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
        df_data[col] = df_data[col]
        self.vector_features.append(col)

        # cancellation
        col = "cancellation_percentage"
        df_data[col] = df_data["miniRules0_monetaryAmount"] / df_data["totalPrice"]
        self.vector_features.append(col)

        # maybe not needed --> mean 0.97
        col = "cancellation_statusInfos"
        df_data[col] = df_data["miniRules0_statusInfos"]
        self.vector_features.append(col)

        # exchange
        col = "exchange_percentage"
        df_data[col] = df_data["miniRules1_monetaryAmount"] / df_data["totalPrice"]
        self.vector_features.append(col)

        col = "exchange_statusInfos"
        df_data[col] = df_data["miniRules1_statusInfos"]
        self.vector_features.append(col)

        for leg_prefix in ["legs0", "legs1"]:
            #  departure and arrival day of week
            # monday - sunday = 1 - 7. error = 0
            col = f"{leg_prefix}_departure_dow"
            df_data[col] = df_data[f"{leg_prefix}_departureAt"].apply(dow_scalar)
            self.vector_features.append(col)

            col = f"{leg_prefix}_arrival_dow"
            df_data[col] = df_data[f"{leg_prefix}_arrivalAt"].apply(dow_scalar)
            self.vector_features.append(col)

            # departure and arrival time of day (between -1 and 1)
            col = f"{leg_prefix}_departure_tod"
            df_data[col] = df_data[f"{leg_prefix}_departureAt"].apply(tod_scalar)
            self.vector_features.append(col)

            col = f"{leg_prefix}_arrival_tod"
            df_data[col] = df_data[f"{leg_prefix}_arrivalAt"].apply(tod_scalar)
            self.vector_features.append(col)

            col = f"{leg_prefix}_is_direct"
            df_data[col] = (df_data[f"{leg_prefix}_segment_count"] == 1).astype(int)
            self.vector_features.append(col)

        # ----------------------------
        # Add group relative features
        # ----------------------------
        price_col = "totalPrice"
        group = df_data.groupby("ranker_id", sort=False)
        pmin = group[price_col].transform("min")

        # Delta from min (absolute gap)
        col = "price_delta_min"
        df_data[col] = (df_data[price_col] - pmin).astype("float32")
        self.vector_features.append(col)

        # % above min (relative gap) — safe divide; stays NaN if pmin==0 or price is NaN
        col = "price_pct_above_min"
        df_data[col] = (df_data[price_col] - pmin) / pmin.replace(0, np.nan)
        df_data[col] = df_data[col].astype("float32")
        self.vector_features.append(col)

        # 3) Percentile rank within group (0–1)
        col = "price_prank"
        df_data[col] = (
            group[price_col].rank(pct=True, method="average").astype("float32")
        )
        self.vector_features.append(col)

        for col in tqdm(self.relative_features):
            grp = df_data.groupby("ranker_id")[col]
            df_data[f"{col}_delta_min"] = df_data[col] - grp.transform("min")
            df_data[f"{col}_pct_rank"] = grp.rank(pct=True)
            df_data[f"{col}_zscore"] = (
                df_data[col] - grp.transform("mean")
            ) / grp.transform("std")
            self.vector_features.extend(
                [f"{col}_delta_min", f"{col}_pct_rank", f"{col}_zscore"]
            )

        y = df_data["selected"].astype(int) if not self.test else None
        group = df_data.groupby("ranker_id").size().values
        X = df_data[self.row_features + self.raw_features + self.vector_features]
        return X, y, group
