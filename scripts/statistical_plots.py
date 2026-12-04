from pathlib import Path
from pyMoove import io as mooveIO
from pyMoove import statistics as mooveStats
from pyMoove import cleaning as mooveClean
from pyMoove import calculations as mooveCalc
import matplotlib.pyplot as plt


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