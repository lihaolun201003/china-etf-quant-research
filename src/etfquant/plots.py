"""Portable static research figures generated from the exported result tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram
import numpy as np
import pandas as pd

from .experiments import CLASSIC, FIGURES, TABLES
from .strategies import NAMES


def table(name):
    return pd.read_csv(TABLES / f"{name}.csv", index_col="date", parse_dates=True)


def save(fig, file):
    fig.savefig(FIGURES / f"{file}.png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_plots():
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = list(plt.cm.tab10.colors)
    for name, ylabel in [("nav", "Value / initial capital"), ("drawdown", "Drawdown (%)")]:
        fig, ax = plt.subplots(figsize=(11, 5))
        frame = table(name)
        for i, model in enumerate(CLASSIC):
            ax.plot(frame.index, frame[model] * (1 if name == "nav" else 100),
                    lw=1.5, label=NAMES[model], color=colors[i])
        ax.set(ylabel=ylabel, title=f"Pool C | Out-of-sample {name}")
        ax.legend(loc="upper left", ncol=3, fontsize=8)
        save(fig, name)

    frame = table("annual_returns")[list(CLASSIC)].rename(columns=NAMES).mul(100)
    frame.index = frame.index.year
    ax = frame.plot.bar(figsize=(11, 5), color=colors)
    ax.set(ylabel="Return (%)", title="Calendar-year performance", xlabel="")
    ax.legend(ncol=3, fontsize=8)
    save(ax.figure, "annual_returns")

    frame = table("monthly_returns")[list(CLASSIC)].T.mul(100)
    fig, ax = plt.subplots(figsize=(13, 5))
    limit = max(abs(frame.to_numpy()).max(), .01)
    image = ax.imshow(frame, aspect="auto", cmap="RdBu", vmin=-limit, vmax=limit)
    ax.set_yticks(range(len(frame)), [NAMES[code] for code in frame.index])
    ticks = np.arange(0, len(frame.columns), 4)
    ax.set_xticks(ticks, frame.columns[ticks].strftime("%Y-%m"), rotation=40, ha="right")
    fig.colorbar(image, ax=ax, label="Monthly return (%)")
    ax.set_title("Monthly return by strategy")
    save(fig, "monthly_returns")

    summary = pd.read_csv(TABLES / "primary_summary.csv", dtype={"model": str})
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, row in enumerate(summary[summary.model.isin(CLASSIC)].itertuples()):
        ax.scatter(row.volatility * 100, row.cagr * 100, color=colors[i], s=65,
                   label=row.name, edgecolor="white")
    ax.set(xlabel="Annualized volatility (%)", ylabel="CAGR (%)", title="Return and risk")
    ax.legend(loc="best", fontsize=8)
    save(fig, "return_risk")

    tree_path = TABLES / "hrp_linkage.csv"
    if tree_path.exists():
        tree = pd.read_csv(tree_path).to_numpy()
        labels = pd.read_csv(TABLES / "hrp_labels.csv", dtype=str).code.tolist()
        fig, ax = plt.subplots(figsize=(8, 4))
        dendrogram(tree, labels=labels, ax=ax)
        ax.set(title="Portfolio ETF linkage", ylabel="Correlation distance")
        save(fig, "hrp_tree")

    frontier_path = TABLES / "efficient_frontier.csv"
    if frontier_path.exists():
        frame = pd.read_csv(frontier_path)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(frame.volatility * 100, frame.expected_return * 100, "o-", markersize=3)
        ax.set(title="Estimated long-only efficient frontier", xlabel="Volatility (%)",
               ylabel="Expected return (%)")
        save(fig, "efficient_frontier")
