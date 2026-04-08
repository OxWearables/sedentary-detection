import argparse
import os
import numpy as np
import pandas as pd
from pathlib import Path
from glob import glob

ACC_COLS = ["sleep", "sedentary", "light", "moderate-vigorous"]


def extract_file_name(filepath):
    p = Path(filepath)
    ftype = p.suffix.lower()

    if ftype in (
        ".gz",
        ".xz",
        ".lzma",
        ".bz2",
        ".zip",
    ):  # if file is compressed, check the next extension
        fname = Path(p.stem).stem
    else:
        fname = p.stem

    return fname


def actinet_process(input_file, output_dir):
    df_actinet = pd.read_csv(input_file)
    df_actinet_clean = df_actinet.copy()
    df_actinet_clean["time"] = pd.to_datetime(df_actinet_clean["time"])

    df_actinet_clean["activity"] = (
        df_actinet_clean[ACC_COLS]
        .idxmax(axis=1)
        .where(df_actinet_clean[ACC_COLS].sum(axis=1) > 0)
    )
    df_actinet_clean = df_actinet_clean[["time", "acc", "activity", "sedentary"]]
    filename = extract_file_name(input_file) + ".csv.gz"

    os.makedirs(output_dir, exist_ok=True)
    output_file = Path(output_dir) / filename
    df_actinet_clean.to_csv(output_file, index=False, compression="gzip")


def accelerometer_process(input_file, output_dir):
    df_accelerometer = pd.read_csv(input_file)
    df_accelerometer_clean = df_accelerometer.copy()

    df_accelerometer_clean["time"] = df_accelerometer_clean["time"].str.replace(
        r"\+0000 \[UTC\]$", "", regex=True
    )
    df_accelerometer_clean["time"] = pd.to_datetime(df_accelerometer_clean["time"])

    df_accelerometer_clean["activity"] = (
        df_accelerometer_clean[ACC_COLS]
        .idxmax(axis=1)
        .where(df_accelerometer_clean[ACC_COLS].sum(axis=1) > 0)
    )
    df_accelerometer_clean = df_accelerometer_clean[
        ["time", "acc", "activity", "sedentary"]
    ]
    filename = extract_file_name(input_file) + ".csv.gz"

    os.makedirs(output_dir, exist_ok=True)
    output_file = Path(output_dir) / filename
    df_accelerometer_clean.to_csv(output_file, index=False, compression="gzip")


def ggir_process(input_file, output_dir):
    df_ggir = pd.read_csv(input_file)
    df_ggir_clean = df_ggir.copy()

    df_ggir_clean["time"] = pd.to_datetime(df_ggir_clean["timenum"], unit="s")
    invalid_mask = df_ggir_clean["invalidepoch"] == 100

    conditions = [
        invalid_mask,
        df_ggir_clean["class_id"].isin([0, 1, 2, 3, 4]),  # sleep
        df_ggir_clean["class_id"].isin([5, 12, 13, 14]),  # inactive
        df_ggir_clean["class_id"].isin([6, 15, 16, 17]),  # light
        df_ggir_clean["class_id"].isin([7, 8, 9, 10, 11]),  # moderate-vigorous
    ]
    choices = [np.nan, "sleep", "inactive", "light", "moderate-vigorous"]

    df_ggir_clean["activity"] = np.select(conditions, choices, default=np.nan)
    df_ggir_clean["sedentary"] = np.where(
        df_ggir_clean["activity"].isna(),
        np.nan,
        (df_ggir_clean["activity"] == "inactive").astype(int),
    )

    df_ggir_clean = df_ggir_clean[["time", "ACC", "sedentary", "activity"]]
    filename = extract_file_name(input_file) + ".csv.gz"

    os.makedirs(output_dir, exist_ok=True)
    output_file = Path(output_dir) / filename
    df_ggir_clean.to_csv(output_file, index=False, compression="gzip")


def trost_process(input_file, output_dir):
    df_trost = pd.read_csv(input_file)
    df_trost_clean = df_trost.copy()

    df_trost_clean["time"] = pd.to_datetime(
        df_trost_clean["date"] + " " + df_trost_clean["time"]
    )
    conditions = [
        df_trost_clean["activity"] == "sedentary",
        df_trost_clean["activity"] == "nonwear",
    ]
    choices = [1, np.nan]
    df_trost_clean["sedentary"] = np.select(conditions, choices, default=0)
    df_trost_clean["activity"][df_trost_clean["activity"] == "nonwear"] = np.nan
    df_trost_clean = df_trost_clean[["time", "enmo", "activity", "sedentary"]]
    df_trost_clean.rename(columns={"enmo": "enmo_mg"}, inplace=True)
    filename = extract_file_name(input_file) + ".csv.gz"

    os.makedirs(output_dir, exist_ok=True)
    output_file = Path(output_dir) / filename
    df_trost_clean.to_csv(output_file, index=False, compression="gzip")


def palbatch_process(input_file, output_dir):
    file_id = extract_file_name(input_file).split("_")[0]
    df_palbatch = pd.read_csv(
        glob(str(Path(input_file).parent / f"{file_id}*.csv.gz"))[0], sep=";", header=1
    )

    palbatch_acc_cols = [
        "Sedentary Time (s)",
        "Upright Time (s)",
        "Stepping Time (s)",
        "Cycling Time (s)",
        "Primary Lying Time (s)",
        "Secondary Lying Time (s)",
        "Nonwear Time (s)",
        "Seated Transport Time (s)",
        "Data Errors (s)",
    ]

    df_palbatch_clean = df_palbatch.copy()
    df_palbatch_clean["time"] = pd.to_datetime(df_palbatch_clean["Time(approx)"])
    df_palbatch_clean["sedentary"] = np.where(
        df_palbatch_clean["Nonwear Time (s)"] > 0.5,
        np.nan,
        df_palbatch_clean["Sedentary Time (s)"]
        + df_palbatch_clean["Secondary Lying Time (s)"]
        + df_palbatch_clean["Seated Transport Time (s)"],
    )
    df_palbatch_clean = df_palbatch_clean[
        ["time", "Activity Score (MET.s)", "sedentary"] + palbatch_acc_cols
    ]

    filename = extract_file_name(input_file) + ".csv.gz"

    os.makedirs(output_dir, exist_ok=True)
    output_file = Path(output_dir) / filename
    df_palbatch_clean.to_csv(output_file, index=False, compression="gzip")


def main():
    parser = argparse.ArgumentParser(
        description="A tool to predict clean classification model outputs",
        add_help=True,
    )

    parser.add_argument(
        "filepath", nargs="?", default="", help="Enter file to be processed"
    )
    parser.add_argument(
        "--outdir",
        "-o",
        help="Enter folder location to save output files",
        default="outputs/",
    )
    parser.add_argument(
        "--model", "-m", help="The model use to classify activities", default="actinet"
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    args = parser.parse_args()

    if args.verbose:
        print(f"Processing {args.model} data...")

    if args.model == "actinet":
        actinet_process(args.filepath, args.outdir)

    elif args.model == "accelerometer":
        accelerometer_process(args.filepath, args.outdir)

    elif args.model == "trost":
        trost_process(args.filepath, args.outdir)

    elif args.model == "ggir":
        ggir_process(args.filepath, args.outdir)

    elif args.model == "palbatch":
        palbatch_process(args.filepath, args.outdir)

    else:
        raise ValueError(f"Invalid input model: {args.model}")

    if args.verbose:
        print("Done!")


if __name__ == "__main__":
    main()
