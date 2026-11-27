"""Static Phase 2B figures from frozen paired orders, training logs and actual bars."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .data import PARQUET
from .paired import NAMES, OUT

FIG = OUT / "figures"
COLORS = ["#596671", "#2774a2", "#1d866d", "#ae6b1c", "#7a57ac", "#b43f66"]
MARKERS = ["o", "s", "^", "v", "D", "X"]


def load(name, dates=None):
    return pd.read_csv(OUT / name, dtype={"model": str, "code": str}, parse_dates=dates, low_memory=False)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def headline(summary):
    base = summary[summary["mode"].eq("base")].set_index("model").reindex(list(NAMES))
    x = np.arange(len(NAMES))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - .18, base.mean_is_bps, .36, color=COLORS, label="Implementation shortfall")
    ax.bar(x + .18, base.mean_score_bps, .36, color=COLORS, alpha=.42, hatch="//",
           label="Completion-adjusted score")
    ax.set(xticks=x, xticklabels=list(NAMES.values()), ylabel="Mean bp per parent",
           title="Implementation shortfall on the paired test orders")
    ax.legend()
    save(fig, "shortfall_comparison")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - .18, base.mean_completion, .36, color=COLORS, label="Parent shares completed")
    ax.bar(x + .18, base.child_fill_rate, .36, color=COLORS, alpha=.42, hatch="//",
           label="Submitted children with fills")
    ax.set(xticks=x, xticklabels=list(NAMES.values()), ylim=(0, 1.09), title="Parent completion and child fill rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower center")
    save(fig, "completion_comparison")


def lines(ax, part, key, metric, ylabel):
    for i, (model, group) in enumerate(part.groupby("model")):
        group = group.sort_values(key)
        ax.plot(group[key], group[metric], label=NAMES[model], color=COLORS[i], marker=MARKERS[i], ms=4)
    ax.set(ylabel=ylabel, xticks=sorted(part[key].unique()))


def conditions(test, grouped):
    grouped = grouped[grouped["mode"].eq("base")]
    size = grouped[grouped.dimension.eq("target_cny")].copy()
    size["amount"] = pd.to_numeric(size.value)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    lines(ax, size, "amount", "mean_execution_cost", "Mean execution cost (CNY)")
    ax.set(xlabel="Nominal size (CNY)", title="Execution cost by parent order size")
    ax.legend(ncol=3)
    save(fig, "cost_by_order_size")

    horizon = grouped[grouped.dimension.eq("minutes")].copy()
    horizon["window"] = pd.to_numeric(horizon.value)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    lines(axes[0], horizon, "window", "mean_score_bps", "Adjusted score (bp)")
    lines(axes[1], horizon, "window", "mean_completion", "Parent completion")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set(xlabel="Trading minutes (240 = full session)")
    axes[0].legend(ncol=3)
    fig.suptitle("Execution cost and completion across horizons")
    save(fig, "cost_completion_by_window")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    box = ax.boxplot([test.loc[test.model.eq(m), "execution_cost"] for m in NAMES],
                     tick_labels=list(NAMES.values()), patch_artist=True,
                     flierprops=dict(marker=".", markersize=3, alpha=.25))
    for color, patch in zip(COLORS, box["boxes"]):
        patch.set_facecolor(color)
        patch.set_alpha(.45)
    ax.set(ylabel="Execution cost (CNY)", title="Per-parent cost distribution, base matching")
    save(fig, "execution_cost_distribution")


def ppo_figures():
    train = load("ppo_training_episodes.csv")
    checkpoints = load("ppo_validation_checkpoints.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for i, (candidate, group) in enumerate(train.groupby("candidate")):
        penalty = checkpoints.query("candidate == @candidate").reward_penalty_bps.iloc[0]
        group = group.sort_values("step")
        label = f"Trial {candidate}, penalty {penalty:.0f} bp"
        axes[0].plot(group.step, group.episode_reward_bps.rolling(150, min_periods=10).mean(),
                     label=label, color=COLORS[i + 1])
        check = checkpoints.query("candidate == @candidate")
        axes[1].plot(check.timesteps, check.validation_score_bps, "o-", label=label, color=COLORS[i + 1])
    axes[0].set(ylabel="Episode reward (bp)", title="PPO sample rewards, trailing 150 training episodes")
    axes[1].set(ylabel="Held-out score (bp)", xlabel="Environment steps", title="September checkpoint selection")
    axes[0].legend()
    save(fig, "ppo_training_rewards")

    splits = load("ppo_split_summary.csv").set_index("split").reindex(["train", "validation", "test"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].bar(splits.index, splits.mean_completion, color=COLORS[1:4])
    axes[0].set(ylabel="Completion", ylim=(0, 1.05))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].bar(splits.index, splits.mean_is_bps, color=COLORS[1:4])
    axes[1].set(ylabel="Implementation shortfall (bp)")
    fig.suptitle("Selected PPO checkpoint on each chronological split")
    save(fig, "ppo_split_comparison")


def assumptions(summary):
    scenarios = ["optimistic", "base", "conservative"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for i, (model, group) in enumerate(summary.groupby("model")):
        ordered = group.set_index("mode").reindex(scenarios)
        axes[0].plot(scenarios, ordered.mean_completion, marker=MARKERS[i], label=NAMES[model], color=COLORS[i])
        axes[1].plot(scenarios, ordered.mean_score_bps, marker=MARKERS[i], label=NAMES[model], color=COLORS[i])
    axes[0].set(ylabel="Parent completion")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set(ylabel="Completion-adjusted score (bp)")
    axes[1].legend(fontsize=8)
    fig.suptitle("The same tasks under three matching assumptions")
    save(fig, "matching_assumptions")


def examples():
    task_ids = json.loads((OUT / "examples.json").read_text(encoding="utf-8"))
    tasks = load("tasks.csv", ["date", "submitted_at", "deadline"]).set_index("task_id").loc[task_ids]
    tape = pd.read_parquet(PARQUET)
    fills = load("fills.csv.gz", ["at"])
    paths = load("example_paths.csv", ["at"])
    selected = fills[fills.task_id.isin(task_ids) & fills["mode"].eq("base")]
    selected.to_csv(OUT / "example_fills.csv", index=False)
    for task_id, t in tasks.iterrows():
        f = selected[selected.task_id.eq(task_id)]
        steps = paths[paths.task_id.eq(task_id)]
        index = sorted(steps["at"].unique())
        positions = {pd.Timestamp(stamp): i for i, stamp in enumerate(index)}
        series = tape[tape.code.eq(t.code) & tape.date.eq(t.date) & tape.end.isin(index)]
        fig, axes = plt.subplots(2, 1, figsize=(11, 6.), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        ax = axes[0]
        for bar in series.itertuples(index=False):
            x = positions[bar.end]
            color = "#008370" if bar.close >= bar.open else "#ba4b4e"
            ax.vlines(x, bar.low, bar.high, color=color, alpha=.65)
            ax.bar(x, max(abs(bar.close - bar.open), .0001), bottom=min(bar.open, bar.close),
                   width=.35, color=color, alpha=.55)
        ax.axhline(t.reference, color="#4e5d6c", ls=":", lw=.9, label="Arrival reference")
        for i, model in enumerate(NAMES):
            shown = f[f.model.eq(model)]
            ax.scatter([positions[stamp] + (i - 2.5) * .075 for stamp in shown["at"]],
                       shown.price, marker=MARKERS[i], s=35, color=COLORS[i], edgecolor="white", linewidth=.3)
            curve = steps[steps.model.eq(model)]
            axes[1].step([-1, *[positions[stamp] for stamp in curve["at"]]], [0, *(curve.filled / t.qty)],
                         where="post", lw=1.6, color=COLORS[i], label=NAMES[model])
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1].set(ylabel="Filled", ylim=(-.05, 1.08), xlabel="Closed bar time (Asia/Shanghai)")
        ax.set(ylabel="Price (CNY)")
        ticks = np.unique(np.linspace(0, len(index) - 1, min(9, len(index)), dtype=int))
        axes[1].set(xticks=ticks, xticklabels=[pd.Timestamp(index[i]).strftime("%H:%M") for i in ticks])
        axes[1].legend(ncol=3, loc="lower right", fontsize=8)
        ax.legend(loc="best", fontsize=8)
        side = "BUY" if t.side == 1 else "SELL"
        fig.suptitle(f"{t.code}  {t.date:%Y-%m-%d}  {side} {t.qty:,.0f} shares | {t.minutes} trading min")
        save(fig, f"case_{task_id}")


def render():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    summary = load("summary.csv")
    test = load("test_results.csv")
    headline(summary)
    conditions(test[test["mode"].eq("base")], load("by_condition.csv"))
    ppo_figures()
    assumptions(summary)
    examples()
