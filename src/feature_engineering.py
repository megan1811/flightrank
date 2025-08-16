import pandas as pd
import numpy as np


def duration_to_minutes(duration_str: str) -> float:
    """
    Converts a time duration string to minutes.
    Supports durations in the format "HH:MM:SS" or "D.HH:MM:SS", where D is days.

    Args:
        duration_str (str): Duration string (e.g., "1.12:34:56" or "02:15:30").

    Returns:
        float: Total duration in minutes.
    """

    if not duration_str:
        return np.nan

    if "." in duration_str:
        d = int(duration_str.split(".")[0])
        duration_str = duration_str.split(".")[1]
    else:
        d = 0
    h, m, s = map(int, duration_str.split(":"))

    return d * 24 * 60 + h * 60 + m + s / 60


def count_segments(row: pd.Series, leg_prefix: str) -> int:
    """
    Counts the number of flight segments in a given leg.

    Args:
        row (pd.Series): Data row containing segment durations.
        leg_prefix (str): Prefix for the leg columns (e.g., "legs0", "legs1").

    Returns:
        int: Number of segments with valid duration.
    """
    segments = [row[f"{leg_prefix}_segments{i}_duration"] for i in range(4)]
    return sum(1 for seg in segments if pd.notna(seg))


def compute_cabin_class(
    row: pd.Series, leg_prefix: str, flight_durations: list[str]
) -> int:
    """
    Computes the most prevalent (time-weighted) cabin class for a leg.

    Args:
        row (pd.Series): Data row containing segment cabin classes and durations.
        leg_prefix (str): Prefix for the leg columns (e.g., "legs0", "legs1").
        flight_durations (list[str]): List of segment durations for the leg.

    Returns:
        int: Time-weighted most prevalent cabin class, rounded to the nearest int.
             Returns 0 if no valid segments are found.
    """
    cabin_classes = [
        row[f"{leg_prefix}_segments{i}_cabinClass"]
        for i in range(len(flight_durations))
    ]
    valid = [
        (cls, dur)
        for cls, dur in zip(cabin_classes, flight_durations)
        if pd.notna(cls) and dur > 0
    ]

    if not valid:
        return np.nan

    flight_duration = sum(flight_durations)
    return sum(cls * dur for cls, dur in valid) / flight_duration


def compute_min_weight_allowance(
    row: pd.Series, leg_prefix: str, num_segments: int
) -> float:
    """
    Computes the minimum weight allowance for a leg based on cabin class.

    Args:
        row (pd.Series): Data row containing segment cabin classes.
        leg_prefix (str): Prefix for the leg columns (e.g., "legs0", "legs1").
        num_segments (int): Number of segments in the leg.

    Returns:
        float: Minimum weight allowance in kg, or 0 if no valid segments are found.
    """
    weight_allowances = [
        row[f"{leg_prefix}_segments{i}_baggageAllowance_quantity"]
        for i in range(num_segments)
    ]
    weight_allowances = [
        weight if weight > 3 else weight * 23 for weight in weight_allowances
    ]

    return min(weight_allowances) if weight_allowances else np.nan


def flag_frequent_flyer(row: pd.Series, leg_prefix: str, num_segments: int) -> int:
    """
    Determines if any segment in a leg has a frequent flyer program.

    Args:
        row (pd.Series): Data row containing segment frequent flyer program info.
        leg_prefix (str): Prefix for the leg columns (e.g., "legs0", "legs1").
        num_segments (int): Number of segments in the leg.

    Returns:
        int: 1 if any segment has a frequent flyer program, else 0.
    """
    ff_raw = row.get("frequentFlyer")
    if pd.isna(ff_raw) or not str(ff_raw).strip():
        return 0

    # normalize FF programs
    ffs = {s.strip().upper() for s in str(ff_raw).split("/") if s and s.strip()}
    if not ffs:
        return 0

    # collect leg carriers (marketing + operating), normalize, dedup, and drop empties
    programs = {
        str(row.get(f"{leg_prefix}_segments{i}_marketingCarrier_code", ""))
        .strip()
        .upper()
        for i in range(num_segments)
    } | {
        str(row.get(f"{leg_prefix}_segments{i}_operatingCarrier_code", ""))
        .strip()
        .upper()
        for i in range(num_segments)
    }
    programs.discard("")
    programs.discard("NAN")

    return int(bool(ffs & programs))


def dow_scalar(x: object) -> int:
    """
    Converts a date-like value to its day of week number (0=Monday, 6=Sunday).

    Args:
        x (object): A date-like value (string, datetime, or pandas.Timestamp).

    Returns:
        int: Day of week as an integer in the range -1–6. Returns -1 if the value
        is missing or cannot be parsed as a date.
    """
    ts = pd.to_datetime(x, errors="coerce")
    return (ts.dayofweek) if pd.notna(ts) else np.nan


def tod_scalar(x: object) -> float:
    """
    Converts a time-like value to a float in the range 0 to 1.

    Args:
        x (object): A time-like value (string, datetime, or pandas.Timestamp).

    Returns:
        float: Time of day as a float in the range 0 to 1. Returns -1 if the value
        is missing or cannot be parsed as a time.
    """
    ts = pd.to_datetime(x, errors="coerce")
    return ((ts.hour + ts.minute / 60)) / 12 - 1 if ts else np.nan


def compute_features_row(row: pd.Series):
    """
    Computes row-level flight features that are not easily vectorized.

    Args:
        row (pd.Series): Input row with segment durations, leg durations, and cabin classes.

    Returns:
        pd.Series: Computed features for each leg, including segment count, total/flight/layover
            durations, and weighted cabin class.
    """
    leg_prefixes = ["legs0", "legs1"]
    features = {}
    for leg_prefix in leg_prefixes:
        segment_count = count_segments(row, leg_prefix)
        segment_durations = [
            duration_to_minutes(row[f"{leg_prefix}_segments{i}_duration"])
            for i in range(segment_count)
        ]
        total_duration = duration_to_minutes(row[f"{leg_prefix}_duration"])
        flight_duration = sum(segment_durations)
        layover_duration = total_duration - flight_duration
        weighted_cabin_class = compute_cabin_class(row, leg_prefix, segment_durations)
        min_weight_allowance = compute_min_weight_allowance(
            row, leg_prefix, segment_count
        )
        is_frequent_flyer = flag_frequent_flyer(row, leg_prefix, segment_count)

        features.update(
            {
                f"{leg_prefix}_segment_count": segment_count,
                f"{leg_prefix}_total_duration": total_duration,
                f"{leg_prefix}_flight_duration": flight_duration,
                f"{leg_prefix}_layover_duration": layover_duration,
                f"{leg_prefix}_cabin_class": weighted_cabin_class,
                f"{leg_prefix}_min_weight_allowance": min_weight_allowance,
                f"{leg_prefix}_is_frequent_flyer": is_frequent_flyer,
            }
        )

    return pd.Series(features)
