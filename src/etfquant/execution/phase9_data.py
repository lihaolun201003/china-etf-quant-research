"""Build Phase 9 tapes and chronological folds from the pinned local inputs."""
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..data import DB
from .matching import Candle, DAILY_OPEN_TO_CLOSE
from .phase4_grid import FIFTEEN, Session
from .phase5_data import ACTIONS, Distribution, LAST
from .phase7_capital_scaling import load_sources
from .phase9_replay import confirmed_states
from .phase9_signals import bar_atr, execution_signals, indicators


HISTORICAL_ACTIONS = Path("configs/phase9_historical_actions.csv")


@dataclass(frozen=True)
class Fold:
    name: str
    train: tuple
    validation: tuple
    test: tuple


def daily_inputs(rule):
    with duckdb.connect(str(DB), read_only=True) as conn:
        raw = conn.execute("""SELECT date,open,high,low,close,volume,amount,reference,dividend,split
                             FROM bars WHERE code='510050' AND date <= ? ORDER BY date""", [LAST]).df()
        dates = pd.DatetimeIndex(conn.execute("SELECT date FROM sessions WHERE date BETWEEN ? AND ? ORDER BY date",
                                             [raw.date.min(), raw.date.max()]).df().date)
    daily = raw.set_index("date")
    if not daily.index.equals(dates) or daily.index.has_duplicates:
        raise ValueError("Daily trading calendar disagreement")
    def actions(path):
        return pd.read_csv(path, dtype={"code": str}, parse_dates=["published", "record", "ex", "payment"])

    action_rows = pd.concat([actions(HISTORICAL_ACTIONS), actions(ACTIONS)]).query("code == '510050'")
    verified = {}
    for item in action_rows.itertuples(index=False):
        action = Distribution(**item._asdict())
        if action.ex > daily.index[-1]:
            continue
        if (action.ex in verified or not action.published < action.record < action.ex <= action.payment
                or not all(date in dates for date in (action.record, action.ex, action.payment))
                or not action.source.startswith("https://")):
            raise ValueError(f"Invalid distribution {action}")
        verified[action.ex] = action
    cash = daily.dividend.fillna(0.)
    splits = daily.split.fillna(1.)
    if set(daily.index[(cash != 0) | (splits != 1)]) != set(verified):
        raise ValueError("Daily tape and disclosure coverage differ")
    for ex, action in verified.items():
        if not np.isclose(cash.at[ex], action.cash) or not np.isclose(splits.at[ex], action.split):
            raise ValueError(f"Daily distribution mismatch on {ex}")
    prev = daily.close.shift()
    expected_reference = (prev - cash) / splits
    if not np.allclose(expected_reference.iloc[1:], daily.reference.iloc[1:], rtol=0, atol=.00051):
        raise ValueError("Daily ex-right reference differs from the published actions")
    daily["reference"] = expected_reference.fillna(daily.reference)
    prices = daily[["open", "high", "low", "close"]]
    if (not np.isfinite(prices).all().all() or prices.min().min() <= 0 or daily.volume.isna().any()
            or daily.volume.lt(0).any() or daily.low.gt(prices.min(axis=1)).any()
            or daily.high.lt(prices.max(axis=1)).any()):
        raise ValueError("Invalid daily candles")
    schedule = {key: {getattr(event, key): event for event in verified.values()}
                for key in ("ex", "record", "payment")}
    sessions = []
    for prior, row in zip(daily.index, daily.iloc[1:].itertuples()):
        date = row.Index
        close_at = date + FIFTEEN
        bar = Candle("510050", close_at, row.open, row.high, row.low, row.close, row.volume,
                     row.amount, DAILY_OPEN_TO_CLOSE)
        sessions.append(Session(date, prior + FIFTEEN, bar.start, close_at, rule, row.reference, (bar,),
                                *(schedule[key].get(date) for key in ("ex", "record", "payment"))))
    return daily, tuple(sessions), action_rows.sort_values("ex")


def folds(label, sessions, config):
    n = len(sessions)
    if label != "daily":
        train = int(n * config["train_fraction"])
        test = int(n * (config["train_fraction"] + config["validation_fraction"]))
        return (Fold("chronological", (0, train), (train, test), (test, n)),)
    dates = pd.DatetimeIndex([s.date for s in sessions])
    start = dates[0]
    output = []
    while True:
        split = start + pd.DateOffset(years=config["daily_train_years"])
        test = split + pd.DateOffset(years=config["daily_validation_years"])
        end = test + pd.DateOffset(years=config["daily_test_years"])
        if test > dates[-1] or (dates[-1] - test).days < 90:
            return tuple(output)
        a, b, c, d = dates.searchsorted([start, split, test, end])
        output.append(Fold(f"walk-{test.year}", (a, b), (b, c), (c, d)))
        start += pd.DateOffset(years=config["daily_step_years"])


def load(config):
    data, execution, collar, pinned = load_sources()
    daily, daily_sessions, actions = daily_inputs(data["half_5m"][0].rule)
    raw_signals = indicators(daily)
    # Identity on prefixes checks that adding future information changes no earlier indicator.
    for cut in (253, 500, 1500, 3000, 4500, len(daily) - 50):
        pd.testing.assert_frame_equal(raw_signals.iloc[:cut], indicators(daily.iloc[:cut]))
    data["daily"] = daily_sessions[config["daily_warmup"] - 1:]
    signals = {}
    for label, sessions in data.items():
        intraday = None
        if label != "daily":
            longer = data.get(label.replace("half", "year"), sessions)
            intraday = bar_atr(longer, raw_signals)
            cutoff = len(longer) // 2
            prefix = bar_atr(longer[:cutoff], raw_signals)
            pd.testing.assert_frame_equal(intraday.iloc[:cutoff], prefix)
        joined = execution_signals(raw_signals, intraday)
        signal = joined.to_dict(orient="index")
        for session in sessions:
            if signal[session.date]["asof"] != session.asof or session.asof >= session.open_at:
                raise ValueError(f"Invalid signal clock for {label} {session.date}")
        signals[label] = signal
    states = {n: confirmed_states(signals["daily"], n) for n in (1, 3, 5)}
    # Only the bar ATR columns vary between the tapes.
    return data, execution, collar, pinned, signals, states, raw_signals, actions
