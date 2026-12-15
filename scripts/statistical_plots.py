from pathlib import Path
from pyMoove import io as mooveIO
from pyMoove import statistics as mooveStats
from pyMoove import cleaning as mooveClean
from pyMoove import calculations as mooveCalc
import matplotlib.pyplot as plt
import pandas as pd


# Configuration

data_dir = Path("data")

time_before = 45.0
time_after = 45.0

DPI = 300
SHOW_PLOTS = False
COMPUTE_BIN_STATS = False

PLOT_BOXPLOTS = True
PLOT_HISTOGRAMS = True
PLOT_SCATTERPLOTS = True

plt.rcParams.update({
    "figure.titlesize": 18,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 9,
    "legend.title_fontsize": 10,
})


# Output directories

window_name = f"before_{time_before:g}s_after_{time_after:g}s"
window_label = f"Before: {time_before:g} s | After: {time_after:g} s"

output_dir = data_dir / "Replacement_statistics" / window_name

boxplot_dir = output_dir / "boxplots"
histogram_dir = output_dir / "histograms"
scatterplot_dir = output_dir / "scatterplots"

for directory in [boxplot_dir, histogram_dir, scatterplot_dir]:
    directory.mkdir(parents=True, exist_ok=True)


def save_figure(fig, directory, filename):
    fig.tight_layout()
    fig.savefig(
        directory / f"{filename}.png",
        dpi=DPI,
        bbox_inches="tight",
    )

    if not SHOW_PLOTS:
        plt.close(fig)


# Data loading

dataset = mooveIO.load_processed_dataset(data_dir, date="20251010")

bin_stats_path = data_dir / "bin_position_stats.parquet"

if COMPUTE_BIN_STATS:
    df_bin_stats = mooveCalc.calculate_bin_position_statistics(
        dataset, list(range(1, 59))
    )
    mooveIO.save_dataframe_to_parquet(
        df_bin_stats, bin_stats_path
    )

df_bin_stats = mooveIO.load_bin_stats_parquet(bin_stats_path)
df_positions = dataset["positions"]
df_replacements = dataset["replacements"]


# Replacement statistics and cleaning

df_replacements_stats = mooveStats.compute_replacement_event_statistics(
    df_positions,
    df_replacements,
    df_bin_stats,
    time_before=time_before,
    time_after=time_after,
)

mooveStats.summarize_event_coverage(df_replacements_stats)

df_replacements = mooveClean.filter_replacement_events(
    df_replacements,
    df_replacements_stats,
)

df_replacements_stats = df_replacements_stats.loc[
    df_replacements_stats["repl_id"].isin(
        df_replacements["repl_id"]
    )
].copy()

mooveStats.summarize_event_coverage(df_replacements_stats)

print(f"Time window: {window_label}")
print(f"Replacement events: {len(df_replacements_stats)}")
print(f"Output directory: {output_dir}")

# Numerical summary

distance_columns = [
    "actor_bin_min_m",
    "reactor_bin_min_m",
    "cow_min_m",
    "actor_bin_mean_m",
    "reactor_bin_mean_m",
    "cow_mean_m",
    "actor_bin_max_m",
    "reactor_bin_max_m",
    "cow_max_m",
]

summary = df_replacements_stats[distance_columns].describe(
    percentiles=[0.25, 0.5, 0.75, 0.90, 0.95, 0.99]
).T

print("\nDistance statistics:")
print(summary.round(3).to_string())

summary.to_csv(output_dir / "distance_statistics.csv")

# Boxplots

if PLOT_BOXPLOTS:

    boxplot_groups = [
        ("cow", "Cow-to-cow distance", "cow_to_cow_distance"),
        ("actor_bin", "Actor-to-bin distance", "actor_to_bin_distance"),
        ("reactor_bin", "Reactor-to-bin distance", "reactor_to_bin_distance"),
    ]

    for prefix, title, filename in boxplot_groups:

        localTitle = title + f": {time_before}-{time_after}"

        columns = [
            f"{prefix}_min_m",
            f"{prefix}_mean_m",
            f"{prefix}_max_m",
        ]

        fig, ax = plt.subplots()

        df_replacements_stats[columns].plot.box(ax=ax, ylim=(0, 20))

        ax.set_xticklabels(["Minimum", "Mean", "Maximum"])
        ax.set_ylabel("Distance [m]")
        ax.set_title(localTitle)
        

        save_figure(fig, boxplot_dir, filename)


# Histograms

if PLOT_HISTOGRAMS:

    fig, ax = plt.subplots()

    df_replacements_stats["cow_min_m"].plot.hist(
        ax=ax,
        bins=40,
    )

    localTitle = "Minimum cow separation" + f": {time_before}-{time_after}"

    ax.set_xlabel("Minimum cow-to-cow distance [m]")
    ax.set_ylabel("Number of replacements")
    ax.set_title(localTitle)

    save_figure(
        fig, histogram_dir, "cow_to_cow_min_distance"
    )


    fig, ax = plt.subplots()

    df_replacements_stats[
        ["cow_min_m", "cow_mean_m", "cow_max_m"]
    ].rename(columns={
        "cow_min_m": "Minimum",
        "cow_mean_m": "Mean",
        "cow_max_m": "Maximum",
    }).plot.hist(
        ax=ax,
        bins=40,
        alpha=0.7,
    )

    localTitle = "Cow-to-cow distance distribution" + f": {time_before}-{time_after}"

    ax.set_xlabel("Cow-to-cow distance [m]")
    ax.set_ylabel("Number of replacements")
    ax.set_title(localTitle)

    save_figure(
        fig, histogram_dir, "cow_to_cow_all_distances"
    )

    localTitle = "Replacements per feeding bin" + f": {time_before}-{time_after}"

    fig, ax = plt.subplots(figsize=(12, 5))

    df_replacements_stats["bin"].value_counts().reindex(
        sorted(df_bin_stats["bin"].unique()),
        fill_value=0,
    ).plot.bar(ax=ax)

    ax.set_xlabel("Feeding bin")
    ax.set_ylabel("Number of replacements")
    ax.set_title(localTitle)
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig, histogram_dir, "replacements_per_bin"
    )


# Scatterplots

if PLOT_SCATTERPLOTS:

    fig, ax = plt.subplots()

    df_replacements_stats.plot.scatter(
        ax=ax,
        x="bout_interval",
        y="cow_min_m",
        alpha=0.4,
    )

    ax.set_xlabel("Bout interval [s]")
    ax.set_ylabel("Minimum cow-to-cow distance [m]")
    ax.set_title("Cow separation vs bout interval")

    save_figure(
        fig, scatterplot_dir, "bout_interval_vs_min_distance"
    )

    localTitle = "Actor vs reactor bin distance" + f": {time_before}-{time_after}"


    fig, ax = plt.subplots()

    df_replacements_stats.plot.scatter(
        ax=ax,
        x="actor_bin_mean_m",
        y="reactor_bin_mean_m",
        alpha=0.4,
    )

    ax.set_xlabel("Actor mean distance to bin [m]")
    ax.set_ylabel("Reactor mean distance to bin [m]")
    ax.set_title(localTitle)

    save_figure(
        fig, scatterplot_dir, "actor_vs_reactor_bin_distance"
    )


if SHOW_PLOTS:
    plt.show()

stats_by_window = {}

for padding in [0, 30, 45]:

    stats = mooveStats.compute_replacement_event_statistics(
        df_positions,
        dataset["replacements"],
        df_bin_stats,
        time_before=padding,
        time_after=padding,
    )

    retained = mooveClean.filter_replacement_events(
        dataset["replacements"],
        stats,
    )

    stats_by_window[padding] = stats.loc[
        stats["repl_id"].isin(retained["repl_id"])
    ].copy()

    print(
        f"Padding: {padding:2d} s | "
        f"Retained: {len(stats_by_window[padding])}"
    )

common_ids = set.intersection(*[
    set(stats["repl_id"])
    for stats in stats_by_window.values()
])

print(f"\nCommon replacement events: {len(common_ids)}")

columns = [
    "actor_bin_min_m",
    "reactor_bin_min_m",
    "cow_min_m",
]

for padding, stats in stats_by_window.items():

    common_stats = stats.loc[
        stats["repl_id"].isin(common_ids)
    ]

    print(f"\nPadding: {padding} s")

    print(
        common_stats[columns].describe(
            percentiles=[0.25, 0.5, 0.75, 0.95]
        ).T.round(3)
    )

    print("\nEvents with minimum distances above 2 m:")
    print((common_stats[columns] > 2).sum())

stats = stats_by_window[30]

outlier_flags = pd.DataFrame({
    "Actor-to-bin": stats["actor_bin_min_m"] > 1,
    "Reactor-to-bin": stats["reactor_bin_min_m"] > 1.11,
    "Cow-to-cow": stats["cow_min_m"] > 2.136,
})

outliers_mask = outlier_flags.any(axis=1)

print(outlier_flags.sum())
print("Before spatial filtering:", len(stats))
print("Spatial outliers:", outliers_mask.sum())
print("After spatial filtering:", (~outliers_mask).sum())

# ============================================================
# Combined boxplot and numerical statistics for the report
# ============================================================

from matplotlib.cbook import boxplot_stats
from matplotlib.patches import Patch

plt.style.use("plotStyles/report.mplstyle")

comparison_dir = data_dir / "Replacement_statistics" / "comparison"
comparison_dir.mkdir(parents=True, exist_ok=True)

paddings = [0, 30, 45]

distance_groups = [
    ("actor_bin_min_m", "Actor-to-bin"),
    ("reactor_bin_min_m", "Reactor-to-bin"),
    ("cow_min_m", "Cow-to-cow"),
]

colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

fig, ax = plt.subplots(figsize=(9, 5))

rows = []

for i, padding in enumerate(paddings):

    stats = stats_by_window[padding]

    stats = stats.loc[
        stats["repl_id"].isin(common_ids)
    ]

    offset = (i - 1) * 0.24
    color = colors[i % len(colors)]

    for j, (column, label) in enumerate(distance_groups):

        values = stats[column].dropna().to_numpy()

        # Exact Matplotlib boxplot statistics
        bp_stats = boxplot_stats(values, whis=1.5)[0]

        ax.bxp(
            [bp_stats],
            positions=[j + offset],
            widths=0.20,
            manage_ticks=False,
            patch_artist=True,
            showfliers=True,
            boxprops={
                "facecolor": color,
                "edgecolor": color,
                "alpha": 0.5,
            },
            medianprops={"color": "black"},
            whiskerprops={"color": color},
            capprops={"color": color},
            flierprops={
                "marker": "o",
                "markersize": 2.5,
                "markeredgecolor": color,
                "markerfacecolor": "none",
                "alpha": 0.4,
            },
        )

        rows.append({
            "Distance": label,
            "Padding [s]": padding,
            "Count": len(values),
            "Min": values.min(),
            "Lower whisker": bp_stats["whislo"],
            "Q1": bp_stats["q1"],
            "Median": bp_stats["med"],
            "Mean": bp_stats["mean"],
            "Q3": bp_stats["q3"],
            "IQR": bp_stats["iqr"],
            "Upper whisker": bp_stats["whishi"],
            "Max": values.max(),
            "Outliers": len(bp_stats["fliers"]),
            "P95": pd.Series(values).quantile(0.95),
        })

ax.set_xticks(range(len(distance_groups)))
ax.set_xticklabels([
    label for _, label in distance_groups
])

ax.set_ylabel("Minimum distance [m]")
ax.set_ylim(bottom=0)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

ax.legend(
    handles=[
        Patch(
            facecolor=colors[i % len(colors)],
            alpha=0.5,
            label=f"{padding} s",
        )
        for i, padding in enumerate(paddings)
    ],
    title="Temporal padding",
)

fig.tight_layout()

fig.savefig(
    comparison_dir / "minimum_distance_comparison.png",
    dpi=DPI,
    bbox_inches="tight",
)

fig.savefig(
    comparison_dir / "minimum_distance_comparison.pdf",
    bbox_inches="tight",
)

# Additional zoomed figure for inspecting the distributions
ax.set_ylim(0, 4)

fig.savefig(
    comparison_dir / "minimum_distance_comparison_zoomed.png",
    dpi=DPI,
    bbox_inches="tight",
)

if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)


# ============================================================
# Boxplot statistics table
# ============================================================

boxplot_table = pd.DataFrame(rows)

boxplot_table = boxplot_table.sort_values(
    ["Distance", "Padding [s]"]
).reset_index(drop=True)

print("\nExact boxplot statistics:")
print(boxplot_table.round(3).to_string(index=False))

boxplot_table.to_csv(
    comparison_dir / "boxplot_statistics.csv",
    index=False,
)

# Compact table for the report
latex_columns = [
    "Distance",
    "Padding [s]",
    "Lower whisker",
    "Q1",
    "Median",
    "Q3",
    "Upper whisker",
    "Outliers",
]

latex_table = boxplot_table[latex_columns].rename(
    columns={
        "Lower whisker": "LW",
        "Upper whisker": "UW",
    }
)

latex_output = latex_table.to_latex(
    index=False,
    float_format="%.3f",
    escape=True,
    column_format="lrrrrrrr",
    caption=(
        "Boxplot statistics for minimum distances across "
        "different temporal observation windows. "
        "All distances are given in metres."
    ),
    label="tab:minimum_distance_statistics",
)

(comparison_dir / "boxplot_statistics.tex").write_text(
    latex_output,
    encoding="utf-8",
)

print("\nLaTeX table:")
print(latex_output)

print(f"\nReport outputs saved to: {comparison_dir}")
