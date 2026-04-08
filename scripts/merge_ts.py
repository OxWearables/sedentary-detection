import argparse
import os
import pandas as pd
from tqdm import tqdm
import pytz


def is_bst(dt):
    uktz = pytz.timezone("Europe/London")
    localized = uktz.localize(dt)
    return bool(localized.dst())


def load_model_data(file_name, model_name, model_path, check_bst):
    file_path = f"{model_path}/{model_name}/{file_name}.csv.gz"
    df = pd.read_csv(file_path, compression="gzip", parse_dates=True, index_col="time")

    # Check if we need to offset time by 1 hour due to British Summer Time (BST)
    if check_bst and is_bst(df.index[0]):
        df.index = df.index + pd.Timedelta(hours=1)

    return df


def resample_nearest(df, model_name, freq="30s"):
    df = df.copy()
    df_resampled = df.resample(freq).nearest()
    df_resampled = df_resampled.rename(
        columns={
            "sedentary": f"sedentary_{model_name}",
            "activity": f"activity_{model_name}",
        }
    )
    return df_resampled.reset_index()


# Priority hierarchy for majority
# Missing > Sedentary > Non-sedentary
# If >= 50% missing → return NA (missing wins)
# Else if >= 50% of valid values are sedentary → return 1 (sedentary wins ties)
# Else → return 0 (non-sedentary)
def valid_majority(x):
    valid = x.dropna()
    if len(valid) / len(x) < 0.5:
        return pd.NA
    return 1 if (valid == 1).sum() / len(valid) >= 0.5 else 0


def resample_mode(df, model_name, freq="30s"):
    df = df.copy()

    def activity_mode(x):
        valid = x.dropna()
        if len(valid) / len(x) < 0.5:
            return pd.NA
        return valid.mode().iloc[0]

    sedentary_resampled = (
        df.resample(freq)["sedentary"]
        .apply(valid_majority)
        .rename(f"sedentary_{model_name}")
    )

    activity_resampled = (
        df.resample(freq)["activity"]
        .apply(activity_mode)
        .rename(f"activity_{model_name}")
    )

    df_resampled = pd.concat([sedentary_resampled, activity_resampled], axis=1)
    return df_resampled.reset_index()


def resample_threshold(df, model_name, freq="30s"):
    df = df.copy()

    palbatch_activities = {
        "invalid": [
            "Data Errors (s)",
            "Nonwear Time (s)",
        ],
        "sleep": [
            "Primary Lying Time (s)",
        ],
        "sedentary": [
            "Sedentary Time (s)",
        ],
        "lying": [
            "Secondary Lying Time (s)",
        ],
        "vehicle": [
            "Seated Transport Time (s)",
        ],
        "upright": [
            "Upright Time (s)",
        ],
        "walking": [
            "Stepping Time (s)",
        ],
        "bicycling": [
            "Cycling Time (s)",
        ],
    }

    def activity_threshold(x):
        valid_frac = x.notna().any(axis=1).mean()
        if valid_frac < 0.5:
            return pd.NA

        totals = {
            activity: x[cols].sum().sum()
            for activity, cols in palbatch_activities.items()
            if all(col in x for col in cols)
        }

        total_seconds = sum(totals.values())
        if total_seconds == 0:
            return pd.NA

        for activity in palbatch_activities.keys():
            if totals.get(activity, 0) / total_seconds >= 0.5:
                return pd.NA if activity == "invalid" else activity

        return pd.NA

    sedentary_resampled = (
        df.resample(freq)["sedentary"]
        .apply(valid_majority)
        .rename(f"sedentary_{model_name}")
    )

    activity_resampled = (
        df.groupby(df.resample(freq).grouper)
        .apply(activity_threshold)
        .rename(f"activity_{model_name}")
    )

    df_resampled = pd.concat([sedentary_resampled, activity_resampled], axis=1)
    return df_resampled.reset_index()


def merge_all_models(df_list):
    df_merged = df_list[0]

    for df in df_list[1:]:
        df_merged = pd.merge(df_merged, df, on="time", how="outer")

    df_merged = df_merged.sort_values("time").reset_index(drop=True)

    # Filter to start at first midnight (00:00:00)
    first_midnight = df_merged[
        df_merged["time"].dt.time == pd.Timestamp("00:00:00").time()
    ]["time"].min()
    df_merged = df_merged[df_merged["time"] >= first_midnight]

    keep_cols = [
        col
        for col in df_merged.columns
        if col.startswith("sedentary_") or col.startswith("activity_")
    ]

    df_merged = df_merged[["time"] + keep_cols]

    return df_merged.reset_index(drop=True)


def align_and_merge(file_name, file_dir):
    # Processes all models for one participant and merges into single CSV
    resampled_dfs = []

    for model_name in tqdm(MODELS.keys()):
        df = load_model_data(
            file_name, model_name, file_dir, MODELS[model_name]["check_bst"]
        )
        resample_func = MODELS[model_name]["resampler"]
        df_resampled = resample_func(df, model_name)
        resampled_dfs.append(df_resampled)

    df_merged = merge_all_models(resampled_dfs)

    out_dir = file_dir + "/merged"
    os.makedirs(out_dir, exist_ok=True)
    output_path = f"{out_dir}/{file_name}.csv.gz"
    df_merged.to_csv(output_path, compression="gzip", index=False)

    return df_merged


MODELS = {
    "actinet": {
        "resampler": resample_nearest,
        "check_bst": False,
    },
    "accelerometer": {
        "resampler": resample_nearest,
        "check_bst": False,
    },
    "trost": {
        "resampler": resample_mode,
        "check_bst": False,
    },
    "ggir_default": {
        "resampler": resample_mode,
        "check_bst": True,
    },
    "bakrania": {
        "resampler": resample_mode,
        "check_bst": True,
    },
    "fraysse": {
        "resampler": resample_mode,
        "check_bst": True,
    },
    "palbatch": {
        "resampler": resample_threshold,
        "check_bst": False,
    },
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="A tool to merge the classification model outputs",
        add_help=True,
    )

    parser.add_argument("--filedir", "-f", help="Enter file directory to be processed")
    parser.add_argument("--participantid", "-p", help="Enter the participant id")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    args = parser.parse_args()

    try:
        if args.verbose:
            print("Running align and merge...")
        align_and_merge(args.participantid, args.filedir)
    except Exception as e:
        print(f"ERROR: {args.participantid} - {e}")

    if args.verbose:
        print("Processing complete!")
