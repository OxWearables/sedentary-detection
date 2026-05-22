import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from glob import glob
import os
from pathlib import Path
from datetime import datetime, timedelta, time
import matplotlib.patches as mpatches
import matplotlib.transforms as mtransforms
from pandas.plotting import register_matplotlib_converters
import warnings

register_matplotlib_converters()
warnings.filterwarnings("ignore")

LABELS_AND_COLORS = {"sedentary": "red", "non-sedentary": "lightblue"}


def plot_boxplots(df, metric_labels, title, filename, model_names, show=False):
    metrics = metric_labels.keys()

    sns.set_theme(style="whitegrid", palette="husl")

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 6))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)

    model_order = list(model_names.keys())

    for ax, metric in zip(axes, metrics):
        sns.boxplot(
            data=df,
            x="model",
            y=metric,
            hue="model",
            order=model_order,
            hue_order=model_order,
            width=0.5,
            dodge=False,
            showfliers=False,
            ax=ax,
        )
        ax.set_title(metric_labels[metric], fontweight="bold")
        ax.set_ylabel(metric_labels[metric])
        ax.set_xlabel("")
        ax.set_xticklabels([])
        ax.legend_ = None
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    palette = sns.color_palette("husl", len(model_order))
    legend_patches = [
        sns.mpl.patches.Patch(facecolor=palette[i], label=model_names[model])
        for i, model in enumerate(model_order)
    ]
    fig.legend(
        handles=legend_patches,
        loc="lower center",
        ncol=6,
        bbox_to_anchor=(0.5, -0.08),
        frameon=False,
        fontsize=12,
    )

    plt.tight_layout()

    if show:
        plt.show()

    fig.savefig(filename, dpi=800, bbox_inches="tight")
    plt.close()


def plot_paired_boxplots(
    groups, metric_labels, title, filename, model_names, palette=None, show=False
):
    """groups: list of (DataFrame, label) tuples — one entry per comparison group."""
    combined = []
    for df, label in groups:
        df = df.copy()
        df["_group"] = label
        combined.append(df)
    df_all = pd.concat(combined, ignore_index=True)
    df_all["model_label"] = df_all["model"].map(model_names)

    metrics = list(metric_labels.keys())
    group_labels = [label for _, label in groups]

    if palette is None:
        non_overall = [l for l in group_labels if l != "Overall"]
        colors = sns.color_palette("Set2", len(non_overall))
        palette = {l: c for l, c in zip(non_overall, colors)}
        if "Overall" in group_labels:
            palette["Overall"] = OVERALL_COLOR

    sns.set_theme(style="whitegrid")

    if len(metrics) == 4:
        nrows, ncols = 2, 2
        figsize = (18, 14)
    else:
        nrows, ncols = 1, len(metrics)
        figsize = (5 * len(metrics), 6)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.array(axes).flatten()

    if title:
        fig.suptitle(title, fontsize=16, fontweight="bold", y=1.02)

    model_order = [model_names[m] for m in model_names]

    for ax, metric in zip(axes, metrics):
        sns.boxplot(
            data=df_all,
            x="model_label",
            y=metric,
            hue="_group",
            order=model_order,
            hue_order=group_labels,
            palette=palette,
            width=0.6,
            showfliers=False,
            ax=ax,
        )
        ax.set_title(metric_labels[metric], fontweight="bold", fontsize=15)
        ax.set_ylabel(metric_labels[metric], fontsize=14)
        ax.set_xlabel("")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=14)
        ax.legend_.remove()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    legend_patches = [
        mpatches.Patch(facecolor=palette[label], label=label) for label in group_labels
    ]
    fig.legend(
        handles=legend_patches,
        loc="lower center",
        ncol=len(group_labels),
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
        fontsize=12,
    )

    plt.tight_layout(rect=[0, 0.06, 1, 1])

    if show:
        plt.show()

    fig.savefig(filename, dpi=800, bbox_inches="tight")
    plt.close()


def plot_confusion_matrices(df, model_names, filename):
    _, axes = plt.subplots(2, 3, figsize=(8, 5), dpi=800)

    axes = axes.flatten()

    for i, model in enumerate(model_names.keys()):
        subset = df[df["model"] == model]

        tp = subset["TP"].sum()
        fp = subset["FP"].sum()
        tn = subset["TN"].sum()
        fn = subset["FN"].sum()

        plot_confusion_matrix_from_counts(
            tp, fp, tn, fn, title=f"{model_names[model]}", ax=axes[i], fontsize=11
        )

    plt.tight_layout()
    plt.savefig(filename)


def plot_confusion_matrix_from_counts(
    tp,
    fp,
    tn,
    fn,
    title="",
    labels=["Not sedentary", "Sedentary"],
    ax=None,
    figsize=(6, 6),
    fontsize=20,
):

    cm = np.array([[tn, fp], [fn, tp]])

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    # Divide by 120 to convert 30-second epoch counts to hours (3600s / 30s = 120)
    annotations = np.array(
        [
            [f"{p:.3f}\n({round(n/120):,d})" for p, n in zip(row_norm, row)]
            for row_norm, row in zip(cm_norm, cm)
        ]
    )

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, dpi=800)

    sns.heatmap(
        cm_norm,
        annot=annotations,
        fmt="",
        cmap="Blues",
        cbar=False,
        annot_kws={"size": fontsize * 0.9},
        ax=ax,
    )

    ax.set_title(title, fontsize=fontsize)
    ax.set_xlabel("Model Label", fontsize=fontsize * 0.9)
    ax.set_ylabel("PALbatch Label", fontsize=fontsize * 0.9, ma="center")

    ax.set_xticks([0.5, 1.5])
    ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels(labels, fontsize=fontsize * 0.8)
    ax.set_yticklabels(labels, fontsize=fontsize * 0.8)

    for label in ax.get_yticklabels():
        label.set_verticalalignment("center")


def plotTimeSeries(
    data,
    title=None,
    showNDay=None,
    figure=None,
    showLegend=False,
    showYLabel=False,
    savePath="",
    labels_and_colors=LABELS_AND_COLORS,
):
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Index must be a DatetimeIndex")

    data = data.copy()

    # use tz-naive local time
    if data.index.tz is not None:
        data.index = (
            # convoluted way to mask the ambiguous DST pushback hour, if any
            data.index.tz_localize(None)
            .tz_localize(data.index.tz, ambiguous="NaT", nonexistent="NaT")
            .tz_localize(None)
        )
        data = data[data.index.notnull()]

    if showNDay is not None:
        if not isinstance(showNDay, int):
            raise ValueError("showNDay must be int")

        first_index = data.index[0].normalize()

        start = first_index + pd.Timedelta(days=showNDay - 1)
        end = start + pd.Timedelta(days=1)
        data = data.loc[(data.index >= start) & (data.index < end)]

    labels = [label for label in labels_and_colors.keys() if label in data.columns]
    colors = [labels_and_colors[label] for label in labels]

    MAXRANGE = 2 * 1000  # 2g (above this is very rare)
    if "acc" in data:
        data["acc"] = data["acc"].rolling("1T").mean()  # minute average
        data["acc"] = data["acc"].clip(0, MAXRANGE)
    data[labels] = data[labels].astype("f4") * MAXRANGE

    groupedDays = data.groupby(data.index.date)
    nrows = len(groupedDays) + 1

    if figure == None:
        fig = plt.figure(None, figsize=(10, nrows), dpi=800)

    else:
        fig = figure

    if title is not None:
        fig.suptitle(title)

    i = 0
    axs = []
    for day, group in groupedDays:

        ax = fig.add_subplot(nrows, 1, i + 1)
        ax.set_axisbelow(False)

        if "acc" in group:
            ax.plot(group.index.to_numpy(), group["acc"].to_numpy(), c="k")

        if len(labels) > 0:
            ax.stackplot(
                group.index.to_numpy(),
                group[labels].to_numpy().T,
                colors=colors,
                edgecolor="none",
            )

        if showYLabel:
            ax.set_ylabel(
                day.strftime("%A\n%d %B"),
                weight="bold",
                horizontalalignment="right",
                verticalalignment="center",
                rotation="horizontal",
                fontsize="medium",
                color="k",
                labelpad=5,
            )

        ax.get_xaxis().grid(True, which="major", color="grey", alpha=0.5, zorder=3)
        ax.get_xaxis().grid(True, which="minor", color="grey", alpha=0.25, zorder=3)

        ax.set_xlim(group.index[0], group.index[-1])
        ax.set_xticks(
            pd.date_range(
                start=datetime.combine(day, time(0, 0, 0, 0)),
                end=datetime.combine(day + timedelta(days=1), time(0, 0, 0, 0)),
                freq="4h",
            )
        )
        ax.set_xticks(
            pd.date_range(
                start=datetime.combine(day, time(0, 0, 0, 0)),
                end=datetime.combine(day + timedelta(days=1), time(0, 0, 0, 0)),
                freq="1h",
            ),
            minor=True,
        )
        ax.set_ylim(0, MAXRANGE)
        ax.get_yaxis().set_ticks([])  # hide y-axis lables
        # make border less harsh between subplots
        ax.spines["top"].set_color("#d3d3d3")
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.set_facecolor("#d3d3d3")

        axs.append(ax)
        i += 1

    if showLegend:
        ax = fig.add_subplot(nrows, 1, i + 1)
        ax.axis("off")
        legend_patches = []
        for label, color in zip(labels, colors):
            legend_patches.append(mpatches.Patch(color=color, label=label))

        fig.legend(
            handles=legend_patches,
            bbox_to_anchor=(0.0, -0.3, 1.0, 1.0),
            loc="center",
            ncol=2,
            mode="best",
            borderaxespad=0,
            framealpha=0.6,
            frameon=True,
            fancybox=True,
        )

    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    axs.append(ax)

    hrLabels = ["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "24:00"]
    axs[0].set_xticklabels(hrLabels)
    axs[0].tick_params(labelbottom=False, labeltop=True, labelleft=False)

    if savePath:
        os.makedirs(Path(savePath).parent, exist_ok=True)
        fig.savefig(savePath, dpi=800, bbox_inches="tight")
    else:
        return fig


def to_df_plot(ds: pd.Series):
    df = pd.DataFrame([])
    df["sedentary"] = ds == 1
    df["non-sedentary"] = ds == 0
    return df


def plot_sedentary(
    pid,
    day,
    models_names,
    dataPath="data/prepared/time_series",
    savePath="outputs/sample_plots",
):
    ts_file = glob(f"{dataPath}/{pid}.csv.gz")[0]
    ts = pd.read_csv(ts_file, parse_dates=True, index_col="time")

    fig = plt.figure(layout="constrained", figsize=(6, 10), dpi=800)
    subfigs = fig.subfigures(7, 1, hspace=0)

    fig.suptitle(f"{pid}, Day {day}", fontsize="x-large")

    plotTimeSeries(
        to_df_plot(ts["sedentary_palbatch"]), "PALBatch - CREA", day, subfigs[0]
    )

    for i, model in enumerate(models_names.keys()):
        showLegend = i == len(models_names) - 1
        plotTimeSeries(
            to_df_plot(ts[[f"sedentary_{model}"]]),
            models_names[model],
            day,
            subfigs[i + 1],
            showLegend,
        )

    if savePath:
        os.makedirs(savePath, exist_ok=True)
    fig.savefig(f"{savePath}/{pid}_day{day}.png")


def plot_equivalency(
    plot_df,
    model_names,
    filename,
    title=None,
    xlabel="Mean Sedentary Time Difference [hrs/day] (90% CI)",
    equivalence_bound=1,
    markersize=2,
    fontscale=0.7,
    label_fontsize=8,
    figsize=(8, 3),
    xticks=None,
    show_values=True,
    value_header="Mean Difference (90% CI)",
    row_header="Algorithm",
):
    def get_color(row):
        if row["LL"] > equivalence_bound or row["UL"] < -equivalence_bound:
            return "red"
        elif row["LL"] < -equivalence_bound or row["UL"] > equivalence_bound:
            return "orange"
        else:
            return "black"

    plot_df = plot_df.reset_index()
    model_order = list(model_names.keys())
    plot_df = plot_df.set_index("model").loc[model_order].reset_index()
    plot_df["color"] = plot_df.apply(get_color, axis=1)

    sns.set_style("white")
    sns.set_context(font_scale=fontscale)
    fig, ax = plt.subplots(figsize=figsize, dpi=800)

    for _, row in plot_df.iterrows():
        ax.errorbar(
            x=row["mean"],
            y=model_names[row["model"]],
            xerr=[[row["mean"] - row["LL"]], [row["UL"] - row["mean"]]],
            fmt="s",
            color=row["color"],
            capsize=2,
            markersize=markersize,
        )

    ax.axvline(0, linestyle="--", color="grey")
    ax.axvline(equivalence_bound, linestyle="--", color="darkgrey")
    ax.axvline(-equivalence_bound, linestyle="--", color="darkgrey")
    ax.invert_yaxis()
    if title is not None:
        ax.set_title(title, fontsize=label_fontsize)
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.tick_params(axis="y", labelsize=label_fontsize)
    ax.tick_params(axis="x", labelsize=label_fontsize, bottom=True, length=3)
    ax.set_ylabel("")
    if xticks is not None:
        ax.set_xticks(xticks)

    sns.despine(fig=fig, ax=ax, left=True)

    if row_header is not None:
        ax.text(
            0,
            1.05,
            row_header,
            transform=ax.transAxes,
            fontsize=label_fontsize,
            fontweight="bold",
            va="bottom",
            ha="right",
            clip_on=False,
        )

    if show_values:
        trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(
            1.08,
            1.05,
            value_header,
            transform=ax.transAxes,
            fontsize=label_fontsize,
            fontweight="bold",
            va="bottom",
            ha="left",
            clip_on=False,
        )
        for y_pos, (_, row) in enumerate(plot_df.iterrows()):
            label = f"{row['mean']:.2f} ({row['LL']:.2f}, {row['UL']:.2f})"
            ax.text(
                1.08,
                y_pos,
                label,
                transform=trans,
                fontsize=label_fontsize,
                va="center",
                ha="left",
                clip_on=False,
            )

    fig.tight_layout()
    fig.subplots_adjust(right=0.72)
    fig.savefig(filename)
    plt.show()


def plot_equivalency_comparison(
    df_main,
    df_sensitivity,
    model_names,
    filename,
    title_main="24-hour analysis",
    title_sensitivity="Waking hours analysis (08:00–22:00)",
    xlabel="Mean Difference (90% CI)",
    equivalence_bound_main=1,
    equivalence_bound_sensitivity=1,
    markersize=2,
    label_fontsize=16,
    figsize=(21, 6),
    xticks_main=None,
    xticks_sensitivity=None,
    value_header="Mean Difference (90% CI)",
    row_header="Algorithm",
):
    def get_color(row, bound):
        if row["LL"] > bound or row["UL"] < -bound:
            return "red"
        elif row["LL"] < -bound or row["UL"] > bound:
            return "orange"
        else:
            return "black"

    def prep(df, bound):
        df = df.reset_index()
        model_order = list(model_names.keys())
        df = df.set_index("model").loc[model_order].reset_index()
        df["color"] = df.apply(lambda r: get_color(r, bound), axis=1)
        return df

    df_main = prep(df_main, equivalence_bound_main)
    df_sensitivity = prep(df_sensitivity, equivalence_bound_sensitivity)

    sns.set_style("white")
    fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True, figsize=figsize, dpi=800)

    panels = [
        (ax1, df_main, equivalence_bound_main, title_main, xticks_main, True),
        (
            ax2,
            df_sensitivity,
            equivalence_bound_sensitivity,
            title_sensitivity,
            xticks_sensitivity,
            False,
        ),
    ]
    for ax, df, bound, title, xticks, show_yticklabels in panels:
        for _, row in df.iterrows():
            ax.errorbar(
                x=row["mean"],
                y=model_names[row["model"]],
                xerr=[[row["mean"] - row["LL"]], [row["UL"] - row["mean"]]],
                fmt="s",
                color=row["color"],
                capsize=2,
                markersize=markersize,
            )
        ax.axvline(0, linestyle="--", color="grey")
        ax.axvline(bound, linestyle="--", color="darkgrey")
        ax.axvline(-bound, linestyle="--", color="darkgrey")
        ax.text(
            0.5,
            1.12,
            title,
            transform=ax.transAxes,
            fontsize=label_fontsize,
            fontweight="bold",
            va="bottom",
            ha="center",
            clip_on=False,
        )
        ax.set_xlabel(xlabel, fontsize=label_fontsize)
        ax.tick_params(axis="x", labelsize=label_fontsize, bottom=True, length=3)
        ax.set_ylabel("")
        if xticks is not None:
            ax.set_xticks(xticks)
        if show_yticklabels:
            ax.tick_params(axis="y", labelsize=label_fontsize, pad=10)
        else:
            ax.tick_params(axis="y", left=False)
        sns.despine(ax=ax, left=True)

        if show_yticklabels and row_header:
            ax.text(
                0,
                1.05,
                row_header,
                transform=ax.transAxes,
                fontsize=label_fontsize,
                fontweight="bold",
                va="bottom",
                ha="right",
                clip_on=False,
            )

        trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(
            1.12,
            1.05,
            value_header,
            transform=ax.transAxes,
            fontsize=label_fontsize,
            fontweight="bold",
            va="bottom",
            ha="left",
            clip_on=False,
        )
        for y_pos, (_, row) in enumerate(df.iterrows()):
            label = f"{row['mean']:.2f} ({row['LL']:.2f}, {row['UL']:.2f})"
            ax.text(
                1.12,
                y_pos,
                label,
                transform=trans,
                fontsize=label_fontsize,
                va="center",
                ha="left",
                clip_on=False,
            )

    ax1.invert_yaxis()
    fig.tight_layout()
    fig.subplots_adjust(right=0.78, wspace=0.8)
    fig.savefig(filename, bbox_inches="tight")
    plt.show()
