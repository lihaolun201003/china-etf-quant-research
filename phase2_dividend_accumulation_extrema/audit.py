"""Independently replay detailed fills, transfers and distributions."""

from collections import defaultdict
import math
from pathlib import Path

import pandas as pd

from .engine import ACCOUNT_NAMES, LOT, MAX_ORDER, TICK, PortfolioResult


def audit_portfolio(result, tolerance=1e-5):
    """Rebuild account balances and reconcile each dated closing snapshot."""
    if result.ledger is None:
        raise ValueError("Independent reconciliation requires details=True")
    records = defaultdict(list)
    sources = (("fill", result.trades), ("move", result.transfers), ("event", result.events))
    for name, frame in sources:
        for row in frame.itertuples(index=False):
            records[row.date].append((row.sequence, name, row))
    balances = {name: dict(cash=result.summary[f"{name}_initial_cash"], shares=0, unsettled=0,
                           basis=0., reference_basis=0., receivable=0.) for name in ACCOUNT_NAMES}
    receivables, entitlements = {}, {}
    error = 0.
    invested = previous = result.summary["initial_capital"]
    units = 1.
    contributions = 0.
    payments = accruals = fees = slip = 0.

    def check(actual, expected):
        nonlocal error
        residual = abs(actual - expected)
        if not math.isfinite(residual) or residual > tolerance:
            raise ArithmeticError(f"Independent reconciliation mismatch: {actual} vs {expected}")
        error = max(error, residual)

    def fail_if(condition, message):
        if condition:
            raise ArithmeticError(f"{day.date.date()} {message}")

    def release(account, quantity):
        fail_if(quantity > account["shares"] - account["unsettled"], "T+1 or share limit breached")
        fraction = quantity / account["shares"]
        cost = account["basis"] * fraction
        reference = account["reference_basis"] * fraction
        account["basis"] -= cost
        account["reference_basis"] -= reference
        account["shares"] -= quantity
        return cost, reference

    for day in result.ledger.itertuples(index=False):
        previous_contributions, previous_fees, previous_slip = contributions, fees, slip
        previous_accruals, previous_payments = accruals, payments
        for account in balances.values():
            account["unsettled"] = 0
        for _, name, row in sorted(records.pop(day.date, [])):
            if name == "fill":
                account = balances[row.account]
                fail_if(row.shares <= 0 or row.shares > MAX_ORDER or row.shares % LOT, "invalid order size")
                fail_if(row.price < row.lower - tolerance or row.price > row.upper + tolerance, "invalid exchange price")
                fail_if(row.signal_date is not None and row.signal_date >= row.date, "same-day signal")
                check(row.price / TICK, round(row.price / TICK))
                check(row.gross, row.price * row.shares)
                check(row.slippage, (row.price - row.reference) * row.side * row.shares)
                if row.limit is not None and math.isfinite(row.limit):
                    fail_if((row.price - row.limit) * row.side > tolerance, "limit breached")
                if row.side == 1:
                    account["shares"] += row.shares
                    account["unsettled"] += row.shares
                    account["basis"] += row.gross + row.commission
                    account["reference_basis"] += row.shares * row.reference
                elif row.side == -1:
                    actual, reference = release(account, row.shares)
                    check(row.release_basis, actual)
                    check(row.release_reference_basis, reference)
                    check(row.net_realized, row.gross - row.commission - actual)
                else:
                    fail_if(True, "unknown side")
                account["cash"] -= row.gross * row.side + row.commission
                fees += row.commission
                slip += row.slippage
            elif name == "move":
                source, destination = balances[row.source], balances[row.destination]
                fail_if(row.source == row.destination or row.cash < 0 or row.shares < 0, "invalid transfer")
                source["cash"] -= row.cash
                destination["cash"] += row.cash
                if row.shares:
                    actual, reference = release(source, row.shares)
                    check(row.basis, actual)
                    check(row.reference_basis, reference)
                    destination["shares"] += row.shares
                    destination["basis"] += actual
                    destination["reference_basis"] += reference
            elif row.kind == "contribution":
                account = balances[row.account]
                account["cash"] += row.amount
                contributions += row.amount
            else:
                key = (row.event, row.account)
                account = balances[row.account]
                if row.kind == "record":
                    check(row.shares, account["shares"])
                    entitlements[key] = account["shares"]
                elif row.kind == "ex":
                    amount = entitlements.pop(key, 0) * row.per_share
                    check(row.amount, amount)
                    receivables[key] = amount
                    account["receivable"] += amount
                    accruals += amount
                elif row.kind == "pay":
                    check(row.amount, receivables.pop(key, 0))
                    account["receivable"] -= row.amount
                    account["cash"] += row.amount
                    payments += row.amount
                else:
                    fail_if(True, "unknown corporate action")
            fail_if(any(b["cash"] < -tolerance for b in balances.values()), "negative available cash")
        total = 0.
        for name, account in balances.items():
            for key, value in account.items():
                check(getattr(day, f"{name}_{key}"), value)
            asset = account["cash"] + account["shares"] * day.close + account["receivable"]
            check(getattr(day, f"{name}_asset"), asset)
            total += asset
        check(day.asset, total)
        check(day.invested_capital, invested + contributions)
        check(day.external_flow, contributions - previous_contributions)
        check(day.dividends, accruals)
        check(day.dividends_paid, payments)
        check(day.dividend_accrual, accruals - previous_accruals)
        check(day.dividend_payment, payments - previous_payments)
        check(day.fees, fees - previous_fees)
        check(day.slippage, slip - previous_slip)
        daily = total / (previous + day.external_flow) - 1
        check(day.daily_return, daily)
        units *= 1 + daily
        check(day.twr_index, units)
        previous = total
    if records:
        raise ArithmeticError("Execution records outside the closing ledger")
    check(result.summary["final_asset"], previous)
    check(result.summary["total_return"], units - 1)
    check(result.summary["external_contributions"], contributions)
    check(result.summary["fees"], fees)
    check(result.summary["slippage"], slip)
    return dict(sessions=len(result.ledger), trades=len(result.trades),
                transfers=len(result.transfers), events=len(result.events), max_error=error)


def audit_exports(directory):
    """Reconcile the saved CSVs at currency precision, including CSV rounding."""
    from .market import load_market

    directory = Path(directory)
    filenames = ("daily_account_ledger.csv", "fill_journal.csv.gz", "transfer_journal.csv.gz",
                 "event_journal.csv.gz")
    frames = [pd.read_csv(directory / name, parse_dates=["date", "signal_date"] if i < 2 else ["date"])
              for i, name in enumerate(filenames)]
    summary = pd.read_csv(directory / "strategy_results.csv").set_index("experiment_id")
    closes = {symbol: load_market(str(symbol)).close for symbol in summary.symbol.unique()}
    groups = [dict(tuple(frame.groupby("experiment_id", sort=False))) for frame in frames[1:]]
    audited = []
    for key, ledger in frames[0].groupby("experiment_id", sort=False):
        metadata = summary.loc[key].to_dict()
        ledger = ledger.assign(close=ledger.date.map(closes[metadata["symbol"]]))
        related = [group.pop(key, frame.iloc[:0]) for group, frame in zip(groups, frames[1:])]
        result = PortfolioResult(metadata, ledger, *related)
        audited.append(dict(experiment_id=key, **audit_portfolio(result, tolerance=.01)))
    if any(groups):
        raise ArithmeticError("Journal contains an experiment absent from the closing ledger")
    return pd.DataFrame(audited)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    results = audit_exports(parser.parse_args().directory)
    print(f"{len(results)} archived runs, {results.sessions.sum()} daily snapshots, "
          f"maximum reconciliation residual {results.max_error.max():.8g}")
