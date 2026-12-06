"""Render reusable figures from the saved Step 4 and Step 5 results."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator
from visual_data import (
    HERE,
    MODELS,
    POLICIES,
    SCHEDULERS,
    STARTUP_CASES,
    periodic,
    report,
    serial_swaps,
    timing_errors,
)

BG = "#0e1420"
GRID = "#2b394d"
INK = "#edf2f9"
MUTED = "#aabbd0"
BLUE = "#78baff"
GOLD = "#ffd581"
GREEN = "#80dec3"
PINK = "#ff9c9c"
POLICY_COLORS = dict(zip(POLICIES, (BLUE, GOLD)))
SERIES_COLORS = {"Linear": BLUE, "Batch-aware": GOLD}

plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "svg.hashsalt": "serving-sim-results",
    }
)


def figure(step, title, subtitle):
    fig = plt.figure(figsize=(12.8, 7.2))
    fig.text(0.055, 0.924, step, color=BLUE, fontsize=12, weight="bold")
    fig.text(0.055, 0.835, title, family="DejaVu Serif", fontsize=31)
    fig.text(0.055, 0.777, subtitle, color=MUTED, fontsize=13)
    return fig


def footer(fig, text, source):
    fig.add_artist(Line2D((0.055, 0.945), (0.135, 0.135), color=GRID, lw=1))
    fig.text(0.055, 0.085, text, fontsize=12)
    fig.text(0.055, 0.046, source, color=MUTED, fontsize=9)


def axis(fig, bounds):
    ax = fig.add_axes(bounds)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=11, pad=9)
    ax.set_axisbelow(True)
    return ax


def x_grid(ax, values, labels):
    ax.set_xticks(values, labels)
    ax.grid(axis="x", color=GRID, linewidth=0.85)


def legend(fig, names, colors, markers):
    handles = [
        Line2D(
            [],
            [],
            marker=marker,
            color=color,
            linestyle="None",
            markersize=8,
            label=name,
        )
        for name, color, marker in zip(names, colors, markers)
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.046, 0.748),
        ncol=len(names),
        frameon=False,
        labelcolor=MUTED,
        fontsize=11,
        handletextpad=0.25,
    )


def preload():
    request, outcomes = periodic()
    arrival, deadline = request.arrival_us, request.deadline_us
    fig = figure(
        "STEP 4  /  PERIODIC FIXTURE",
        "Preloading moves work before the burst",
        f"Second large-model request on one simulated GPU · {deadline - arrival} µs deadline budget",
    )
    legend(fig, ("Model loading", "Request executing"), (GOLD, BLUE), ("s", "s"))
    ax = axis(fig, (0.16, 0.277, 0.75, 0.30))
    end = max(row["completion"] for row in outcomes.values())
    ax.set(xlim=(15, end + 2.4), ylim=(-0.55, 1.6))
    ticks = [15, 17, 19, 21, 23, 25, 27, 29, 31]
    x_grid(ax, ticks, [str(tick) for tick in ticks])
    ax.set_yticks([1, 0], ["Reactive", "Forecast"], color=INK, fontsize=13)
    ax.set_xlabel("Simulated time (µs)", labelpad=9)
    for event_time, label in ((arrival, "Arrival"), (deadline, "Deadline")):
        ax.axvline(event_time, color=MUTED, lw=1.2, ls=(0, (4, 4)))
        ax.text(
            event_time,
            1.43,
            f"{label} · {event_time} µs",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=11,
        )
    for y, policy in zip((1, 0), POLICIES):
        row = outcomes[policy]
        loading, ready, completion = (
            row[key] for key in ("warming", "ready", "completion")
        )
        ax.barh(y, ready - loading, left=loading, height=0.25, color=GOLD)
        start = max(ready, arrival)
        ax.barh(y, completion - start, left=start, height=0.25, color=BLUE)
        ax.scatter(
            completion,
            y,
            color=GREEN if completion <= deadline else PINK,
            s=58,
            zorder=5,
        )
        ax.text(
            completion + 0.15,
            y - 0.20,
            f"{completion} µs · {'on time' if completion <= deadline else 'late'}",
            va="top",
            ha="center",
            color=GREEN if completion <= deadline else PINK,
            fontsize=11,
        )
    footer(
        fig,
        f"Across all four requests, deadline misses fell from {outcomes['reactive']['missed']} to "
        f"{outcomes['forecast']['missed']}.",
        "Source · periodic fixture reproduced with the repository simulator",
    )
    return fig


def baseline():
    saved = report("allocator-short")
    comparisons = saved["cases"]["step4_baseline"]["results"]
    fig = figure(
        "STEP 4  /  CPU SIMULATION",
        "The average hides a model trade-off",
        f"{saved['test_requests']:,} requests in one held-out Azure window · 2 s deadlines · baseline timing",
    )
    legend(fig, ("Reactive", "Forecast"), POLICY_COLORS.values(), ("o", "D"))
    for x, scheduler in zip((0.146, 0.624), SCHEDULERS):
        ax = axis(fig, (x, 0.249, 0.304, 0.344))
        ax.set(xlim=(-5, 105), ylim=(-0.49, 2.50))
        ax.set_yticks([2, 1, 0], ["Overall", "Small", "Large"], color=INK)
        x_grid(ax, [0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(
            SCHEDULERS[scheduler], loc="left", fontsize=15, pad=10, fontweight="bold"
        )
        for y, model in zip((2, 1, 0), (None, "small", "large")):
            for delta, policy in zip((0.12, -0.12), POLICIES):
                run = comparisons[f"{scheduler}/{policy}"]
                metrics = run["overall"] if model is None else run["by_model"][model]
                value = metrics["deadline_miss_rate"] * 100
                color = POLICY_COLORS[policy]
                ax.hlines(y + delta, 0, value, color=color, lw=3, alpha=0.78)
                ax.plot(
                    value,
                    y + delta,
                    marker="o" if policy == "reactive" else "D",
                    color=color,
                    markersize=6,
                )
                ax.text(
                    value + 3.2,
                    y + delta,
                    f"{value:.1f}%",
                    va="center",
                    fontsize=10,
                    color=color,
                )
    fig.text(
        0.50,
        0.176,
        "Requests missing their deadline",
        color=MUTED,
        fontsize=11,
        ha="center",
    )
    load = [comparisons[f"deadline/{p}"]["loading_gpu_seconds"] for p in POLICIES]
    footer(
        fig,
        f"With either scheduler, forecasting cut simulated loading from {load[0]:.1f} to "
        f"{load[1]:.1f} GPU-seconds.",
        "Source · allocator-short.json / step4_baseline",
    )
    return fig


def timing():
    errors = timing_errors()
    fig = figure(
        "STEP 5  /  HELD-OUT TIMING",
        "Batch-aware timing holds up at concurrency four",
        "Median absolute error in group completion time · same held-out GPU measurements for both fits",
    )
    legend(fig, SERIES_COLORS, SERIES_COLORS.values(), ("o", "D"))
    ticks = [1, 2, 5, 10, 25, 50, 100, 250]
    for x, (model, label) in zip((0.115, 0.560), MODELS.items()):
        ax = axis(fig, (x, 0.252, 0.342, 0.34))
        ax.set(xlim=(0.7, 3.36), yscale="log", ylim=(0.93, 405))
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.set_yticklabels([f"{tick}%" for tick in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks((1, 2, 3), ("1", "2", "4"))
        ax.grid(axis="y", color=GRID, linewidth=0.85)
        ax.set_title(
            f"Qwen2.5-{label}", loc="left", fontsize=15, pad=10, fontweight="bold"
        )
        for name, color in SERIES_COLORS.items():
            values = [errors[name][model, load] for load in (1, 2, 4)]
            marker = (
                {"marker": "o", "markersize": 10, "markerfacecolor": BG}
                if name == "Linear"
                else {
                    "marker": "D",
                    "markersize": 5,
                }
            )
            ax.plot((1, 2, 3), values, color=color, lw=2.8, **marker)
            for index, value in enumerate(values, start=1):
                if index == 1 and name == "Linear":
                    continue
                height = 8 if name == "Linear" or index == 1 else -15
                ax.annotate(
                    f"{value:.1f}%",
                    (index, value),
                    xytext=(0, height),
                    textcoords="offset points",
                    ha="center",
                    fontsize=11,
                    color=color,
                )
    fig.text(
        0.508,
        0.171,
        "Offered concurrency (requests) · logarithmic error axis",
        color=MUTED,
        fontsize=11,
        ha="center",
    )
    footer(
        fig,
        "Each point summarizes six prompt/output-length groups for that model and offered concurrency.",
        "Source · timing-batch.json / holdout_groups and linear_baseline_holdout_groups",
    )
    return fig


def startup():
    data = report("timing-batch")
    replay = report("allocator-short")["cases"]["observed_median"]["config"]["data"]
    swaps = serial_swaps()
    fig = figure(
        "STEP 5  /  LIVE GPU MEASUREMENT",
        "Replica startup takes tens of seconds",
        "NVIDIA RTX PRO 4000 Blackwell · worker startup and end-to-end swaps are separate measurements",
    )
    ax = axis(fig, (0.285, 0.249, 0.61, 0.411))
    ax.set(xlim=(0, 45), ylim=(-0.58, 3.68))
    x_grid(ax, range(0, 46, 5), [str(value) for value in range(0, 46, 5)])
    ax.set_yticks(
        [3, 2, 1, 0],
        [
            "1.5B worker startup",
            "7B worker startup",
            "1.5B → 7B swap",
            "7B → 1.5B swap",
        ],
        color=INK,
    )
    ax.set_xlabel("Seconds", labelpad=7)
    for y, (model, values) in zip((3, 2), data["startup_samples_us"].items()):
        points = [value / 1e6 for value in values]
        low, high = min(points), max(points)
        ax.hlines(y, low, high, color=GOLD, lw=6)
        ax.scatter(points, [y] * len(points), color=GOLD, s=24, zorder=4)
        ax.text(
            high + 0.55,
            y,
            f"{low:.1f}–{high:.1f} s",
            va="center",
            color=GOLD,
            fontsize=11,
        )
    for y, pair in zip((1, 0), (("small", "large"), ("large", "small"))):
        original, repeat = (run[pair] for run in swaps.values())
        ax.hlines(y, repeat, original, color=BLUE, lw=1.6)
        ax.scatter(original, y, s=73, facecolors="none", edgecolors=BLUE, zorder=5)
        ax.scatter(repeat, y, s=26, color=BLUE, zorder=6)
        ax.text(
            max(original, repeat) + 0.54,
            y,
            f"{original:.1f} → {repeat:.1f} s",
            va="center",
            color=BLUE,
            fontsize=11,
        )
    for value, label in (
        (replay["deadline_budget_us"] / 1e6, "Deadline budget"),
        (
            (replay["windows"]["test"]["duration_us"] + replay["drain_us"]) / 1e6,
            "Short replay + drain",
        ),
    ):
        ax.axvline(value, color=MUTED, ls=(0, (4, 4)), lw=1.15)
        ax.text(value + 0.45, 3.36, f"{label} · {value:g} s", color=INK, fontsize=10)
    footer(
        fig,
        "Startup ranges span calibration samples. Swap markers show the original serial run → rerun.",
        "Sources · timing-batch.json / startup_samples_us · serial and serial-repeat readiness records",
    )
    return fig


def calibrated():
    saved = report("allocator-extended")
    runs = saved["cases"]["observed_median"]["results"]
    excluded = sum(saved["test_requests_beyond_calibration_context"].values())
    fig = figure(
        "STEP 5  /  CALIBRATED AZURE REPLAY",
        "The two allocators tie in the calibrated replay",
        f"60 s arrival window · {saved['test_requests']:,} requests replayed · {excluded:,} excluded "
        f"by the {saved['calibration_context_limit']:,}-token context limit",
    )
    legend(fig, ("On time", "Missed deadline"), (GREEN, GRID), ("s", "s"))
    for x, (scheduler, label) in zip((0.167, 0.635), SCHEDULERS.items()):
        ax = axis(fig, (x, 0.25, 0.276, 0.34))
        ax.set(xlim=(0, 127), ylim=(-0.46, 2.48))
        ax.set_yticks([2, 1, 0], ["Overall", "1.5B", "7B"], color=INK, fontsize=12)
        x_grid(ax, [0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(label, loc="left", fontsize=15, pad=10, fontweight="bold")
        result = runs[f"{scheduler}/reactive"]
        for y, group in zip(
            (2, 1, 0), (result["overall"], *result["by_model"].values())
        ):
            miss = group["deadline_miss_rate"] * 100
            ax.barh(y, 100, height=0.29, color=GRID)
            ax.barh(y, 100 - miss, height=0.29, color=GREEN)
            ax.text(103, y, f"{miss:.1f}%", va="center", fontsize=12, color=INK)
            ax.text(
                0,
                y - 0.27,
                f"{group['on_time']:,}/{group['arrivals']:,} on time",
                va="top",
                fontsize=10,
                color=MUTED,
            )
    fig.text(
        0.51,
        0.170,
        "Share of requests · labels to the right show miss rates",
        ha="center",
        color=MUTED,
        fontsize=11,
    )
    loading = [
        saved["cases"][name]["results"]["fifo/reactive"]["loading_gpu_seconds"]
        for name in STARTUP_CASES
    ]
    footer(
        fig,
        f"Both policies matched at low, median and high startup timings "
        f"({min(loading):.1f}–{max(loading):.1f} GPU-seconds loading).",
        "Source · allocator-extended.json · 2 s deadlines · each scheduler shown with either allocator",
    )
    return fig


FIGURES = {
    "periodic-preload": preload,
    "baseline-tradeoff": baseline,
    "batch-timing": timing,
    "startup-timescale": startup,
    "calibrated-replay": calibrated,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png-dir", type=Path, help="Also emit PNGs for Manim")
    args = parser.parse_args()
    destination = HERE / "figures"
    destination.mkdir(exist_ok=True)
    if args.png_dir:
        args.png_dir.mkdir(parents=True, exist_ok=True)
    for name, render in FIGURES.items():
        fig = render()
        fig.savefig(destination / f"{name}.svg", metadata={"Date": None})
        if args.png_dir:
            fig.savefig(args.png_dir / f"{name}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
