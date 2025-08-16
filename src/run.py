"""
Script to train a baseline LightGBM LambdaRank model on flight ranking data.

This script performs:
1. Dataset loading and subsampling.
2. Train/val/test split based on profileId.
3. Feature engineering using DataLoader.
4. Training a LightGBM ranker with early stopping and NDCG evaluation.
5. Evaluation using HitRate@3.
6. Model serialization to disk.

Example usage:
    python train_ranker.py --path /path/to/dataset.parquet
"""

import argparse
from pathlib import Path
import pandas as pd
import lightgbm as lgb
import joblib
from data_loader import DataLoader
from utils import subsample_data, dataset_split, compute_hit_rate, hitrate_logger
from lightgbm import early_stopping, log_evaluation


def run(training_path: Path):
    """
    Loads and processes the dataset, trains a LambdaRank LightGBM model,
    evaluates it on a test set, and saves the model to disk.

    Args:
        training_path (Path): Path to the raw input dataset in Parquet format.
    """
    print(f"Reading data from: {training_path.resolve()}")
    df_raw = pd.read_parquet(training_path, engine="pyarrow").head(10000)
    print(f"***DATASET INFO***\n\tinput data: {len(df_raw)} rows")

    # Step 1: Subsample for manageable dataset size
    df_subsampled = subsample_data(df_raw, min=10, max=500, sr=0.25)
    print(
        f"\tsubsampled data: {len(df_subsampled)} rows ({len(df_subsampled)/len(df_raw)*100:.2f}% of original dataset)"
    )

    # Step 2:Split into train/val/test
    df_raw_train, df_raw_val, df_raw_test = dataset_split(
        df_subsampled, train_split=0.8, val_split=0.5
    )
    print(f"\ttrain data: {len(df_raw_train)} rows")

    # Step 3: Feature engineering
    dataloader_train = DataLoader(title="train")
    dataloader_val = DataLoader(title="val")
    dataloader_test = DataLoader(title="test")

    X_train, y_train, group_train = dataloader_train.create_dataset(df_raw_train)
    X_val, y_val, group_val = dataloader_val.create_dataset(df_raw_val)
    X_test, y_test, group_test = dataloader_test.create_dataset(df_raw_test)

    X_train.to_csv("tmp_features_raw.csv")
    X_train.describe().to_csv("tmp_features_stats.csv")
    # Step 4: Train model
    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=100,
        verbose=1,  # Shows training logs every 1 iteration
    )
    callbacks = [
        early_stopping(stopping_rounds=10, verbose=True),
        hitrate_logger(X_val, y_val, group_val, k=3, every=10),
        log_evaluation(period=1),  # print metrics every 1 iteration
    ]

    model.fit(
        X_train,
        y_train,
        group=group_train,
        categorical_feature=dataloader_train.categorical_features,
        eval_set=[(X_val, y_val)],
        eval_group=[group_val],
        eval_at=[3, 5],  # NDCG@5, NDCG@10
        callbacks=callbacks,
    )

    # Step 5: Evaluate model
    y_pred = model.predict(X_test)
    hr_3 = compute_hit_rate(y_test, y_pred, group_test, k=3)
    print(f"HitRate@3 on test set: {hr_3:.4f}")

    # Step 6: Save model
    joblib.dump(model, "models/test/initial_lgbm_ranker_model.pkl")

    imp_split = model.feature_importances_  # default = "split"

    # 2) Gain-based importance (sum of information gain)
    imp_gain = model.booster_.feature_importance(importance_type="gain")

    feat_names = model.booster_.feature_name()

    imp_df = pd.DataFrame(
        {
            "feature": feat_names,
            "importance_split": imp_split,
            "importance_gain": imp_gain,
        }
    ).sort_values("importance_gain", ascending=False)

    imp_df.to_csv("tmp_feature_importances.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run baseline ranker")
    parser.add_argument(
        "--path", type=Path, required=True, help="Path to input CSV file"
    )
    args = parser.parse_args()
    run(args.path)
