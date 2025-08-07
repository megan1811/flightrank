import pandas as pd


def duration_to_minutes(duration_str: str) -> float:
    """
    Converts a time duration string to minutes.
    Supports durations in the format "HH:MM:SS" or "D.HH:MM:SS", where D is days.

    Args:
        duration_str (str): Duration string (e.g., "1.12:34:56" or "02:15:30").

    Returns:
        float: Total duration in minutes.
    """
    if pd.isna(duration_str):
        return 0
    if "." in duration_str:
        d = int(duration_str.split(".")[0])
        duration_str = duration_str.split(".")[1]
    else:
        d = 0
    h, m, s = map(int, duration_str.split(":"))

    return d * 24 * 60 + h * 60 + m + s / 60


def compute_flight_duration(row: pd.Series, leg_prefix: str) -> float:
    """
    Computes the total duration of all segments in a given flight leg.

    Args:
        row (pd.Series): Data row containing segment durations.
        leg_prefix (str): Prefix for the leg columns (e.g., "legs0", "legs1").

    Returns:
        float: Total duration of the leg in minutes.
    """
    segments = [row[f"{leg_prefix}_segments{i}_duration"] for i in range(4)]
    return sum(duration_to_minutes(seg) for seg in segments)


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


def compute_cabin_class(row: pd.Series, leg_prefix: str) -> int:
    """
    Computes the most prevalent (time-weighted) cabin class for a leg.

    Args:
        row (pd.Series): Data row containing segment cabin classes and durations.
        leg_prefix (str): Prefix for the leg columns (e.g., "legs0", "legs1").

    Returns:
        int: Time-weighted most prevalent cabin class, rounded to the nearest int.
             Returns 0 if no valid segments are found.
    """
    segments = [
        (
            row[f"{leg_prefix}_segments{i}_cabinClass"],
            duration_to_minutes(row[f"{leg_prefix}_segments{i}_duration"]),
        )
        for i in range(4)
    ]
    valid = [(cls, dur) for cls, dur in segments if pd.notna(cls) and dur]

    if not valid:
        return 0

    total_dur = sum(d for _, d in valid)
    weighted_avg = sum(cls * dur for cls, dur in valid) / total_dur
    return round(weighted_avg)
