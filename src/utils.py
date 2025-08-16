import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
from typing import Tuple
from lightgbm.callback import CallbackEnv


def subsample_data(
    df: pd.DataFrame, min: int = 8, max: int = 400, sr: float = 0.25
) -> pd.DataFrame:
    """
    Filters and subsamples a ranking dataset by group size.

    Groups with fewer than `min` entries are excluded.
    Among groups larger than `max`, a random subset is retained
    using a sampling rate defined by `sr`.

    Args:
        df (pd.DataFrame): Input DataFrame with a 'ranker_id' column.
        min (int): Minimum group size to retain (inclusive).
        max (int): Threshold above which groups are subsampled.
        sr (float): Sampling rate for large groups (0 < sr ≤ 1).

    Returns:
        pd.DataFrame: Filtered and subsampled DataFrame.
    """
    group_sizes = df["ranker_id"].value_counts()
    valid_ids = group_sizes[group_sizes >= min].index
    large_ids = group_sizes[(group_sizes > max)].index
    sampled_large_ids = large_ids.to_series().sample(frac=sr, random_state=42)
    final_group_ids = pd.Index(set(valid_ids) - set(large_ids)).union(sampled_large_ids)
    return df[df["ranker_id"].isin(final_group_ids)]


def dataset_split(
    df: pd.DataFrame, train_split: float = 0.8, val_split: float = 0.5
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits the dataset into train, validation, and test sets based on unique profile IDs.

    Args:
        df (pd.DataFrame): Input DataFrame with a 'profileId' column.
        train_split (float): Proportion of data to allocate to training (default: 0.8).
        val_split (float): Proportion of remaining data to allocate to validation (default: 0.5).

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: DataFrames for train, val, and test splits.
    """
    unique_profiles = df["profileId"].unique()
    train_ids, temp_ids = train_test_split(
        unique_profiles, test_size=(1 - train_split), random_state=42
    )
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=(1 - val_split), random_state=42
    )

    df_train = df[df["profileId"].isin(train_ids)].copy()
    df_val = df[df["profileId"].isin(val_ids)].copy()
    df_test = df[df["profileId"].isin(test_ids)].copy()

    return df_train, df_val, df_test


def compute_hit_rate(
    y_true: pd.Series, y_pred: np.ndarray, group: np.ndarray, k: int = 3
) -> float:
    """
    Computes HitRate@k for grouped ranking data.

    For each group, checks whether the item with label 1 appears in the top-k
    predicted scores. Hit rate is the fraction of such "hits" across all groups.

    Args:
        y_true (pd.Series): True binary labels (0 or 1) for each item.
        y_pred (np.ndarray): Predicted relevance scores.
        group (np.ndarray): Array of group sizes (e.g., from df.groupby().size()).
        k (int): The cutoff rank threshold (default: 3).

    Returns:
        float: HitRate@k score between 0 and 1.
    """
    y_true = np.asarray(y_true)
    start = 0
    hits = 0
    total = len(group)

    for size in group:
        end = start + size

        # Get the true and predicted values for this group
        true_group = y_true[start:end]
        pred_group = y_pred[start:end]

        # Get indices of top-k predictions
        top_k_indices = np.argsort(pred_group)[::-1][:k]

        # Check if the true label is in top-k
        if any(true_group[i] == 1 for i in top_k_indices):
            hits += 1

        start = end

    if total == 0:
        return 0.0

    return hits / total


def hitrate_logger(X_val, y_val, group_val, k=3, every=10):
    """LightGBM callback that prints HitRate@K on the validation set."""

    def _callback(env: CallbackEnv):
        iteration = env.iteration
        if iteration % every != 0 and (iteration + 1) != env.end_iteration:
            return
        # predict with current model
        y_pred = env.model.predict(X_val, num_iteration=iteration + 1)
        score = compute_hit_rate(y_val, y_pred, group_val, k=k)
        print(f"[{iteration+1}] valid_0's hitrate@{k}: {score:.6f}")

    _callback.order = 10  # after built-in evals
    return _callback
