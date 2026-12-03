"""Build strategy-specific training/testing partitions from the master table."""
import warnings
import pandas as pd
from sklearn.model_selection import train_test_split
from .model_config import TARGET, FSR_COLUMN, ID_COLUMN, RANDOM_STATE


def create_data_splits(df: pd.DataFrame, random_state: int = RANDOM_STATE):
    needed = {TARGET, FSR_COLUMN}
    missing = needed.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns for splitting: {sorted(missing)}")
    if df[TARGET].isna().any() or df[FSR_COLUMN].isna().any():
        raise ValueError("Target and FSR must be non-null before splitting; do not drop feature NaNs.")
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("Expected binary target with classes 0 and 1.")

    # FSR boundary calculations use the entire input population, exactly as requested.
    class0 = df.loc[df[TARGET] == 0, FSR_COLUMN]
    class1 = df.loc[df[TARGET] == 1, FSR_COLUMN]
    lo = max(class0.min(), class1.min())
    hi = min(class0.max(), class1.max())
    if lo > hi:
        raise ValueError("FSR ranges do not overlap; strategies 2/3 cannot be defined.")
    overlap = df[FSR_COLUMN].between(lo, hi, inclusive="both")
    overlap_df = df.loc[overlap].copy()
    outside_df = df.loc[~overlap].copy()

    if ID_COLUMN in df and df[ID_COLUMN].duplicated().any():
        warnings.warn("Subjects repeat across rows. Random row splitting can leak subjects; consider subject-group splitting.")
    random_train, random_test = train_test_split(
        df, test_size=0.20, random_state=random_state, stratify=df[TARGET]
    )
    splits = {
        "1": (random_train, random_test),
        "2": (overlap_df, outside_df),
        "3": (outside_df, overlap_df),
    }
    summary = {"overlap_min": float(lo), "overlap_max": float(hi), "strategies": {}}
    for strategy, (train, test) in splits.items():
        summary["strategies"][strategy] = {
            "n_train": int(len(train)), "n_test": int(len(test)),
            "train_class_counts": {str(k): int(v) for k, v in train[TARGET].value_counts().items()},
            "test_class_counts": {str(k): int(v) for k, v in test[TARGET].value_counts().items()},
            "valid_train": not train.empty and train[TARGET].nunique() == 2,
            "valid_test": not test.empty,
        }
    return {k: (a.reset_index(drop=True), b.reset_index(drop=True)) for k, (a, b) in splits.items()}, summary
