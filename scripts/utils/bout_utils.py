import math
import numpy as np
import pandas as pd

from scripts.utils.utils import infer_freq


def detect_bouts(
    df,
    activity_col,
    time_col="time",
    activity_label=None,
    epoch_sec=30,
    min_bout_min=30,
    max_break_sec=120,
    min_prop_activity=0.8,
):
    """Detect prolonged bouts of a given activity in a time-series DataFrame."""

    if time_col not in df.columns:
        raise ValueError(f"{time_col} not found in df")
    if activity_col not in df.columns:
        raise ValueError(f"{activity_col} not found in df")

    if len(df) == 0:
        return pd.DataFrame(
            columns=["start_time", "end_time", "duration_min", "prop_activity"]
        )

    if activity_label is not None:
        if activity_label not in df[activity_col].dropna().unique():
            raise ValueError(f"'{activity_label}' not found in column '{activity_col}'")
        act = (df[activity_col] == activity_label).astype(float)
        act[df[activity_col].isna()] = float("nan")
    else:
        act = pd.to_numeric(df[activity_col], errors="coerce")
        if not act.dropna().isin([0, 1]).all():
            bad = act.dropna().unique()
            bad = bad[~np.isin(bad, [0, 1])]
            raise ValueError(f"activity column contains unexpected values: {bad[:10]}")

    act = act.values

    min_bout_rows = math.ceil((min_bout_min * 60) / epoch_sec)
    max_break_rows = math.ceil(max_break_sec / epoch_sec)

    bouts = []

    in_bout = False
    start_idx = None
    ones_count = 0
    zero_run = 0

    n = len(df)
    times = df[time_col].values

    i = 0
    while i < n:
        # NA values immediately end any active bout
        if pd.isna(act[i]):
            if in_bout:
                end_idx = i - 1
                if end_idx >= start_idx:
                    bout_rows = end_idx - start_idx + 1
                    prop_act = ones_count / bout_rows if bout_rows > 0 else 0
                    if bout_rows >= min_bout_rows and prop_act >= min_prop_activity:
                        bouts.append(
                            {
                                "start_time": times[start_idx],
                                "end_time": times[end_idx],
                                "duration_min": bout_rows * epoch_sec / 60,
                                "prop_activity": round(prop_act, 6),
                            }
                        )
                in_bout = False
                start_idx = None
                ones_count = 0
                zero_run = 0
            i += 1
            continue

        if not in_bout:
            # Start a new bout when we encounter the target activity
            if act[i] == 1:
                in_bout = True
                start_idx = i
                ones_count = 1
                zero_run = 0
            i += 1
            continue

        if act[i] == 1:
            ones_count += 1
            zero_run = 0
            i += 1
        else:
            zero_run += 1
            # End bout if the break exceeds the allowed tolerance
            if zero_run >= max_break_rows:
                end_idx = i - zero_run
                if end_idx >= start_idx:
                    bout_rows = end_idx - start_idx + 1
                    prop_act = ones_count / bout_rows if bout_rows > 0 else 0
                    if bout_rows >= min_bout_rows and prop_act >= min_prop_activity:
                        bouts.append(
                            {
                                "start_time": times[start_idx],
                                "end_time": times[end_idx],
                                "duration_min": bout_rows * epoch_sec / 60,
                                "prop_activity": round(prop_act, 6),
                            }
                        )
                in_bout = False
                start_idx = None
                ones_count = 0
                zero_run = 0
                i += 1
            else:
                i += 1

    # Close any bout still open when the signal ends
    if in_bout:
        end_idx = n - 1
        bout_rows = end_idx - start_idx + 1
        prop_act = ones_count / bout_rows if bout_rows > 0 else 0
        if bout_rows >= min_bout_rows and prop_act >= min_prop_activity:
            bouts.append(
                {
                    "start_time": times[start_idx],
                    "end_time": times[end_idx],
                    "duration_min": bout_rows * epoch_sec / 60,
                    "prop_activity": round(prop_act, 6),
                }
            )

    if len(bouts) == 0:
        return pd.DataFrame(
            columns=["start_time", "end_time", "duration_min", "prop_activity"]
        )

    return pd.DataFrame(bouts)


def extract_bout_metrics(
    df,
    activity_col,
    metrics=None,
):
    """Extract specified bout metrics from the time-series DataFrame."""
    results = {}

    if metrics is None: # default metrics to extract
        metrics = ["prop_bouts_duration", "n_daily_bouts"]

    all_bouts = detect_bouts(df.reset_index(), activity_col=activity_col)

    if "mean_bout_duration" in metrics:
        results["mean_bout_duration"] = (
            all_bouts["duration_min"].mean() if len(all_bouts) > 0 else 0
        )

    if "prop_bouts_duration" in metrics:
        freq = infer_freq(df.index)
        total_bout_duration = all_bouts["duration_min"].sum()
        total_duration = df[activity_col].sum() * freq.total_seconds() / 60
        results["prop_bouts_duration"] = (
            100 * total_bout_duration / total_duration if total_duration > 0 else 0
        )

    if "n_daily_bouts" in metrics:
        daily_bouts = all_bouts.groupby(all_bouts["start_time"].dt.date).size()
        results["n_daily_bouts"] = daily_bouts.mean()

    return results


def summarise_bouts_by_day(bouts):
    """Bin bout durations and aggregate per participant per day."""
    bouts = bouts.copy()
    bouts["start_time"] = pd.to_datetime(bouts["start_time"])
    bouts["date"] = bouts["start_time"].dt.date
    bouts["duration_bin"] = pd.cut(
        bouts["duration_min"],
        bins=[30, 60, 90, 120, float("inf")],
        right=False,
        labels=["30-<60", "60-<90", "90-<120", ">=120"],
    )
    return (
        bouts.groupby(["pid", "algorithm", "date", "duration_bin"], observed=True)
        .agg(nbouts=("duration_min", "count"), total_duration=("duration_min", "sum"))
        .reset_index()
    )


def summarise_bouts_by_person(bouts_summary_day):
    """Average daily bout counts and durations across days per participant."""
    return (
        bouts_summary_day.groupby(["pid", "algorithm", "duration_bin"], observed=True)
        .agg(
            avg_daily_bouts=("nbouts", "mean"),
            avg_daily_duration=("total_duration", "mean"),
        )
        .reset_index()
    )
