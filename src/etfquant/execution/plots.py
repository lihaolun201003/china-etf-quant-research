"""Static execution research figures. Raw market candles stay in the local tape."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from ..strategies import NAMES
from .algorithms import NAME
from .data import OUT, PARQUET

FIG = OUT / "figures"
COLORS = ["#2a5d9e", "#bf5b38", "#118276", "#7c5eb3", "#9b720a", "#347a9e", "#b34072"]


def load(name, dates=None):
    return pd.read_csv(OUT / f"{name}.csv", dtype={"strategy": str, "algorithm": str, "code": str},
                       parse_dates=dates)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def matrix_chart(summary, field, name, title, pct=False):
    frame = summary.pivot(index="strategy", columns="algorithm", values=field).reindex(columns=NAME)
    data = frame.to_numpy() * (100 if pct else 1)
    fig, ax = plt.subplots(figsize=(11.5, 6.))
    use_diverging = np.nanmin(data) < 0 < np.nanmax(data)
    spread = np.nanmax(abs(data))
    image = ax.imshow(data, cmap="RdBu_r" if use_diverging else "YlGnBu",
                      vmin=-spread if use_diverging else None, vmax=spread if use_diverging else None,
                      aspect="auto")
    for i, j in np.ndindex(data.shape):
        scale = image.norm(data[i, j])
        color = "white" if (scale < .18 or scale > .78) and use_diverging or scale > .74 else "#202831"
        rendered = f"{data[i, j]:.2f}%" if pct else f"{data[i, j]:,.0f}"
        ax.text(j, i, rendered, ha="center", va="center", color=color, fontsize=9)
    ax.set(xticks=range(len(NAME)), xticklabels=list(NAME.values()),
           yticks=range(len(frame)), yticklabels=[NAMES[i] for i in frame.index], title=title)
    ax.tick_params(axis="x", labelrotation=20)
    fig.colorbar(image, ax=ax, shrink=.85)
    fig.tight_layout()
    save(fig, name)


def choose_case(events):
    e = events[events.algorithm.isin(["01", "06"])].copy()
    e["date"] = e["at"].dt.normalize()
    by = ["strategy", "algorithm", "date", "code"]
    state = e.groupby(by + ["status"]).size().unstack(fill_value=0)
    mixed = state[(state.get("cancelled", 0) > 0) & (state.get("filled", 0) > 0)]
    ranked = mixed if len(mixed) else state
    row = ranked.sum(axis=1).sort_values(ascending=False, kind="stable").index[0]
    strategy, algo, day, code = row
    selected = e[(e.strategy == strategy) & (e.algorithm == algo) & (e.date == day) & (e.code == code)]
    return strategy, algo, day, code, selected


def representative():
    events = load("events", ["at"])
    orders = load("orders", ["submitted_at", "expires_at", "cancelled_at", "fill_at"])
    fills = load("fills", ["at"])
    trajectory = load("intraday_accounts", ["date", "at"])
    strategy, algo, day, code, e = choose_case(events)
    sample = orders[(orders.strategy == strategy) & (orders.algorithm == algo) &
                    orders.order_id.isin(e.order_id)].sort_values("submitted_at")
    f = fills[(fills.strategy == strategy) & (fills.algorithm == algo) & fills.order_id.isin(e.order_id)]
    bars = pd.read_parquet(PARQUET, filters=[("code", "=", code), ("date", "=", day)])
    stop = sample.expires_at.max()
    bars = bars[bars.end.le(stop)]
    m5 = 5 / (24 * 60)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for b in bars.itertuples():
        pos = mdates.date2num(b.end)
        color = "#168171" if b.close >= b.open else "#ba4b4e"
        ax.vlines(pos, b.low, b.high, color=color, linewidth=1.)
        ax.bar(pos, max(abs(b.close - b.open), .00015), bottom=min(b.open, b.close),
               width=m5 * .5, color=color)
    for order in sample.itertuples():
        until = e.loc[e.order_id.eq(order.order_id), "at"].max()
        ax.hlines(order.limit, order.submitted_at, until, color="#2656a0", ls="--", alpha=.72)
    if len(f):
        ax.scatter(f["at"], f.price, marker="D", s=40, color="#edf087", edgecolor="#33435d", zorder=4)
    ax.legend(handles=[Line2D([], [], color="#2656a0", ls="--", label="Working limit"),
                       Line2D([], [], marker="D", ls="", color="#a6a046", label="Simulated fill")])
    ax.set(title=f"{code}  {day:%Y-%m-%d}  {NAMES[strategy]} / {NAME[algo]}", ylabel="CNY")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    save(fig, "limit_and_candles")

    shown = ["submitted", "partial", "filled", "cancelled", "expired", "rejected"]
    styles = dict(zip(shown, ["#3557a2", "#9f7a18", "#198f80", "#b7436a", "#666b77", "#cb582b"]))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    order_ids = list(sample.order_id)
    y = {k: p for p, k in enumerate(order_ids)}
    for status in shown:
        rows = e[e.status.eq(status)]
        if len(rows):
            ax.scatter(rows["at"], [y[k] for k in rows.order_id], s=44, label=status,
                       color=styles[status], zorder=3)
    ax.set(yticks=range(len(order_ids)), yticklabels=[f"#{i}" for i in order_ids],
           title="Order lifecycle", xlabel="Exchange local time", ylabel="Child order")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.legend(loc="best", ncol=3)
    save(fig, "order_timeline")

    t = trajectory[(trajectory.strategy == strategy) & (trajectory.algorithm == algo) & (trajectory.date == day)]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(t["at"], t.cash, label="Cash", color="#2a5d9e")
    ax.plot(t["at"], t.holdings_value, label="Marked holdings", color="#118276")
    ax.plot(t["at"], t.frozen, label="Frozen cash", color="#b34072", ls=":")
    ax.plot(t["at"], t.equity, label="Equity", color="#7e7e87", ls="--")
    ax.set(title="Account during the execution window", ylabel="CNY")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.legend(ncol=4, loc="upper center")
    save(fig, "cash_and_holdings")
    e.to_csv(OUT / "representative_events.csv", index=False)
    sample.to_csv(OUT / "representative_orders.csv", index=False)
    f.to_csv(OUT / "representative_fills.csv", index=False)
    context = {"strategy": strategy, "algorithm": algo, "date": str(day.date()), "code": code,
               "orders": len(sample), "fills": len(f),
               "cancelled": int(e.status.eq("cancelled").sum()),
               "rejected": int(e.status.eq("rejected").sum()),
               "filled_shares": float(f.qty.sum())}
    (OUT / "representative_case.json").write_text(json.dumps(context, indent=2), encoding="utf-8")


def render():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    accounts = load("daily_accounts", ["date"])
    matrix = load("matrix")
    fig, grid = plt.subplots(3, 3, figsize=(14, 9), sharex=True)
    for (model, rows), ax in zip(accounts.groupby("strategy"), grid.flat):
        for i, (algo, group) in enumerate(rows.groupby("algorithm")):
            ax.plot(group.date, group.nav / 100_000, label=NAME[algo], color=COLORS[i], lw=1.2)
        ref = rows[rows.algorithm.eq("00")]
        ax.plot(ref.date, ref.daily_reference / 100_000, color="#59616b", ls="--", lw=1.1, label="Daily next-open")
        ax.set_title(NAMES[model], loc="left", fontsize=10)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    handles, labels = grid.flat[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("ETF strategy NAV across seven execution algorithms", fontsize=15)
    fig.subplots_adjust(bottom=.14, top=.92, hspace=.28)
    save(fig, "strategy_nav")

    matrix_chart(matrix, "cumulative", "result_matrix", "Cumulative net return by strategy and execution", True)
    matrix_chart(matrix, "execution_cost", "execution_cost_heatmap", "Fees + signed displacement from fill-bar open (CNY)")

    fig, ax = plt.subplots(figsize=(9, 5.4))
    for i, (algo, group) in enumerate(matrix.groupby("algorithm")):
        ax.scatter(group.parent_notional_fill * 100, group.cumulative * 100, s=42,
                   alpha=.78, edgecolor="white", linewidth=.6, color=COLORS[i], label=NAME[algo])
    ax.set(xlabel="Parent notional filled (%)", ylabel="Cumulative net return (%)",
           title="Completion versus return across 63 accounts")
    ax.legend(ncol=2)
    save(fig, "fill_vs_return")

    fig, ax = plt.subplots(figsize=(10, 4.4))
    for i, (algo, group) in enumerate(accounts.groupby("algorithm")):
        series = group.groupby("date").deviation.mean() * 100
        ax.plot(series.index, series, color=COLORS[i], label=NAME[algo])
    ax.set(title="Average allocation gap across strategies", ylabel="Half L1, including cash (%)")
    ax.legend(ncol=3)
    save(fig, "target_weight_gap")
    representative()
