import pandas as pd
import numpy as np
from sklearn import metrics
from pathlib import Path
from tqdm import tqdm
import warnings
from scipy import stats
from glob import glob
from joblib import Parallel, delayed

from scripts.utils.utils import infer_freq
from scripts.utils.bout_utils import extract_bout_metrics

warnings.filterwarnings("ignore")

MODEL_NAMES = {
    "accelerometer": "OxWearables - Accelerometer",
    "actinet": "OxWearables - ActiNet",
    "trost": "Actimetric - Trost",
    "bakrania": "GGIR - Bakrania ENMO (32.6mg)",
    "ggir_default": "GGIR - default ENMO (40mg)",
    "fraysse": "GGIR - Fraysse ENMOabs (62.5mg)",
}

METRIC_NAMES = {
    "accuracy": "Accuracy",
    "f1": "F1",
    "kappa": "Cohen's Kappa",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
}

MODELS = list(MODEL_NAMES.keys())
METRICS = list(METRIC_NAMES.keys())


def filter_time_window(ts, start_hour="08:00", end_hour="22:00"):
    """Filter a time-series DataFrame to a specified time window."""
    return ts.between_time(start_hour, end_hour)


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


def extract_metrics(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    tn, fp, fn, tp = metrics.confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "accuracy": metrics.accuracy_score(y_true, y_pred),
        "f1": metrics.f1_score(y_true, y_pred),
        "kappa": metrics.cohen_kappa_score(y_true, y_pred),
        "precision": metrics.precision_score(y_true, y_pred),
        "recall": metrics.recall_score(y_true, y_pred),
        "sensitivity": metrics.recall_score(y_true, y_pred),
        "specificity": metrics.recall_score(y_true, y_pred, pos_label=0),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def calculate_daily_sedentary(ts):
    freq = infer_freq(ts.index)
    if freq is None:
        raise ValueError("Cannot infer frequency from index.")

    return (ts.resample("D").sum() * freq).mean()


def extract_model_summary(ts, pid, models=MODELS):
    """Calculate per-participant metrics for each model from a time-series DataFrame."""
    if len(ts) == 0:
        return {"pid": pid}

    else:
        return {
            "pid": pid,
            "metrics": {
                model: extract_metrics(
                    ts["sedentary_palbatch"], ts[f"sedentary_{model}"]
                )
                for model in models
            },
            "daily_total": {
                model: calculate_daily_sedentary(ts[f"sedentary_{model}"])
                - calculate_daily_sedentary(ts[f"sedentary_palbatch"])
                for model in models
            },
            "palbatch_daily_total": calculate_daily_sedentary(ts["sedentary_palbatch"]),
            "bout_metrics": {
                model: extract_bout_metrics(ts, f"sedentary_{model}")
                for model in models
            },
            "palbatch_bout_metrics": extract_bout_metrics(ts, "sedentary_palbatch"),
        }


def extract_participant_metrics(
    timeseries_dir, models=MODELS, start_hour=None, end_hour=None, n_jobs=1
):
    """Process all participant files and return a long-format DataFrame of metrics"""

    def worker(file):
        try:
            ts = pd.read_csv(file, parse_dates=True, index_col="time")
            pid = extract_file_name(file)

            if start_hour is not None and end_hour is not None:
                ts = filter_time_window(ts, start_hour, end_hour)

            ts = ts.dropna()
            model_summary = extract_model_summary(ts, pid, models)

            if len(model_summary) == 1:
                return [], model_summary["pid"]

            rows = []
            for model in models:
                rows.append(
                    {
                        "pid": model_summary["pid"],
                        "model": model,
                        "sedentary_avg_diff": model_summary["daily_total"][
                            model
                        ].total_seconds()
                        / 3600,
                        "sedentary_avg_ref": model_summary[
                            "palbatch_daily_total"
                        ].total_seconds()
                        / 3600,
                        **model_summary["metrics"][model],
                        **model_summary["bout_metrics"][model],
                        **{
                            f"{k}_ref": v
                            for k, v in model_summary["palbatch_bout_metrics"].items()
                        },
                    }
                )
            return rows, None

        except Exception as e:
            return [], f"{file.name}: {e}"

    results = Parallel(n_jobs=n_jobs)(
        delayed(worker)(file) for file in tqdm(glob(f"{timeseries_dir}/*.csv.gz"))
    )

    rows = []
    errors = []
    for file_rows, error in results:
        rows.extend(file_rows)
        if error is not None:
            errors.append(error)

    df = pd.DataFrame(rows)

    if not df.empty:
        df.set_index("pid", inplace=True)

    return df, errors


def calculate_overall_summary(df_results, metrics=METRICS, model_names=MODEL_NAMES):
    """Calculate mean and std for each model across all participants"""
    summary = df_results.groupby("model")[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary["model_name"] = summary["model"].map(model_names)

    col_order = ["model", "model_name"]
    for metric in metrics:
        col_order.extend([f"{metric}_mean", f"{metric}_std"])
    summary = summary[col_order]

    return summary


def format_summary_cell(mean, std, summary_type, fmt=".3f"):
    if summary_type == "plusminus":
        return f"{mean:{fmt}} ± {std:{fmt}}"

    elif summary_type == "parentheses":
        return f"{mean:{fmt}} ({std:{fmt}})"

    else:
        raise ValueError("Invalid summary type")


def format_summary_table(
    df_results, summary_type, metric_names=METRIC_NAMES, model_names=MODEL_NAMES
):
    for metric in metric_names.keys():
        df_results[metric] = df_results.apply(
            lambda r: format_summary_cell(
                r[f"{metric}_mean"], r[f"{metric}_std"], summary_type
            ),
            axis=1,
        )

    df_results.set_index("model", inplace=True)
    df_results = df_results.loc[model_names.keys()]
    df_results.rename(index=model_names, columns=metric_names, inplace=True)
    df_results.index.name = "Model"

    return df_results[list(metric_names.values())]


def calculate_stratified_metrics(df_merged, stratify_vars, metrics=METRICS):
    """Calculate mean ± std for each model within demographic subgroups"""
    stratified_results = {}

    for var in stratify_vars:
        grouped = df_merged.groupby([var, "model"])[metrics].agg(["mean", "std"])
        grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
        grouped = grouped.reset_index()
        grouped["model_name"] = grouped["model"].map(MODEL_NAMES)
        stratified_results[var] = grouped

    return stratified_results


def get_crosstab(df, row_name, col_name, row_order, col_order):
    count_table = pd.crosstab(
        df[row_name].values,
        df[col_name].values,
        rownames=[row_name.split("_")[1]],
        colnames=[col_name.split("_")[1]],
    ).reindex(index=row_order, columns=col_order)
    prop_table = count_table.div(count_table.sum(axis=1), axis=0)
    combined_table = (
        prop_table.map(lambda x: f"{x:.2f}")
        + "\n("
        + count_table.map(lambda x: f"{round(x/2):,.0f}")
        + ")"
    )

    return combined_table


def ci90(x):
    """Calculate mean and 90% confidence interval."""
    mean = x.mean()
    h = stats.sem(x) * stats.t.ppf(0.95, df=len(x) - 1)
    return pd.Series({"mean": mean, "LL": mean - h, "UL": mean + h})


def calculate_equivalency(
    df, group_col, value_col, reference_group=None, pid_col="pid"
):
    """Calculate mean difference vs reference with 90% CI per group."""
    if reference_group is not None:
        ref = df[df[group_col] == reference_group].set_index(pid_col)[value_col]
        data = df[df[group_col] != reference_group].copy()
        data["diff"] = data.apply(
            lambda r: r[value_col] - ref.get(r[pid_col], float("nan")), axis=1
        )
        return data.groupby(group_col)["diff"].apply(ci90).unstack().reset_index()
    else:
        return df.groupby(group_col)[value_col].apply(ci90).unstack().reset_index()


def calculate_equivalence_bound(values, proportion=0.1):
    """Calculate equivalence bound as a proportion of the mean."""
    mean = values.mean()
    return mean, mean * proportion


def mean_absolute_error(true, pred):
    return (true - pred).abs().mean()


def rmse(true, pred):
    return metrics.root_mean_squared_error(true, pred)


def pearson_r(arr1, arr2):
    return stats.pearsonr(arr1, arr2)[0]


def extracted_measures_table(
    df_results, ref_col, diff_col, model_names, cell_fmt=".3f"
):
    df_results = df_results.copy()
    df_results["avg_model"] = df_results[ref_col] + df_results[diff_col]

    extracted_measures = df_results.groupby("model").apply(
        lambda g: pd.Series(
            {
                "Mean (SD)": format_summary_cell(
                    g["avg_model"].mean(), g["avg_model"].std(), "parentheses", cell_fmt
                ),
                "RMSE": f"{rmse(g[ref_col], g['avg_model']):{cell_fmt}}",
                "MAE": f"{mean_absolute_error(g[ref_col], g['avg_model']):{cell_fmt}}",
                "Pearson's r": f"{pearson_r(g[ref_col], g['avg_model']):.3f}",
            }
        )
    )
    extracted_measures.index = extracted_measures.index.map(model_names)

    extracted_measures = pd.concat(
        [
            pd.DataFrame(
                {
                    "Mean (SD)": format_summary_cell(
                        df_results.groupby(level="pid")[ref_col].first().mean(),
                        df_results.groupby(level="pid")[ref_col].first().std(),
                        "parentheses",
                        cell_fmt,
                    )
                },
                index=["PALBatch - CREA [ref]"],
            ),
            extracted_measures.loc[model_names.values()],
        ]
    )

    return extracted_measures
