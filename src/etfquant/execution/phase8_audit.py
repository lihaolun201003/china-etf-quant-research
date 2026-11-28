"""Independently reconcile deposits, sizing and investment performance."""
import math

import pandas as pd

from .phase4_grid_audit import TOL, audit


def audit_account(sleeve, sessions, daily, monthly, result):
    errors = []

    def check(condition, label):
        if not condition:
            errors.append(label)

    def same(left, right, label):
        check(abs(left - right) <= TOL, label)

    method = sleeve.case.kind
    base = 5000
    grid = method in {"fixed", "contributed", "equity"}
    monthly_dates = {month.iloc[0] for _, month in daily.date.groupby(daily.date.dt.to_period("M"))}
    monthly_dates.remove(sessions[0].date)
    expected_dates = [s.date for s in sessions if s.date in monthly_dates and sleeve.monthly]
    check([f["date"] for f in sleeve.flows] == expected_dates, "deposit_schedule")
    expect_resize = method in {"contributed", "equity"}
    check([r["date"] for r in sleeve.resizes] == (sorted(monthly_dates) if expect_resize else []),
          "resize_schedule")
    deposits = {row["date"]: row for row in sleeve.flows}
    resizes = {row["date"]: row for row in sleeve.resizes}
    contributed = base
    previous_mark = None
    previous_session = None

    def opening(session, prior_cash, prior_shares, old_qty):
        nonlocal contributed, previous_mark, previous_session
        new_month = session.date in monthly_dates
        flow = sleeve.monthly if new_month else 0
        contributed += flow
        allocation = next((b.close for b in reversed(session.bars) if b.volume), session.reference)
        if flow:
            f = deposits.get(session.date, {})
            check(f.get("at") == session.open_at - pd.Timedelta(minutes=1), "invalid_deposit_time")
            same(f.get("amount", math.inf), flow, "invalid_deposit_amount")
            same(f.get("cash_before", math.inf), prior_cash, "deposit_cash_before")
            same(f.get("cash_after", math.inf), prior_cash + flow, "deposit_cash_after")
            same(f.get("contributed_total", math.inf), contributed, "deposit_principal")
        qty = old_qty
        if new_month and expect_resize:
            row = resizes.get(session.date, {})
            post_deposit = prior_cash + flow + previous_mark * prior_shares
            sizing = contributed if method == "contributed" else post_deposit
            qty = (sizing // base) * 100
            check(row.get("at") == session.open_at - pd.Timedelta(minutes=1)
                  and row.get("mark_asof") == previous_session.close_at < session.open_at, "resize_clock")
            same(row.get("mark", math.inf), previous_mark, "resize_known_mark")
            same(row.get("sizing_base", math.inf), sizing, "resize_sizing_base")
            same(row.get("post_flow_valuation", math.inf), post_deposit, "resize_valuation")
            same(row.get("old_qty", math.inf), old_qty, "resize_previous_quantity")
            same(row.get("new_qty", math.inf), qty, "resize_new_quantity")

        allocation_budget = None
        if grid:
            allocation_budget = base * .2
        elif flow or previous_session is None:
            allocation_budget = contributed * {"cash": 0., "etf_dca": 1., "hold_20": .2}[method]
        previous_mark, previous_session = allocation, session
        return flow, qty, allocation_budget

    checked = audit(sleeve, sessions, opening=opening)
    check(len({f["at"] for f in sleeve.book.fills}) == len(sleeve.book.fills), "multiple_fills_per_bar")
    if method in {"cash", "hold_20", "etf_dca"}:
        check(all(f["side"] == 1 for f in sleeve.book.fills), "benchmark_sell")
    if method == "cash":
        check(not sleeve.book.orders and not sleeve.book.fills, "cash_traded")

    # Issue new units at yesterday's unit value, then mark those units at today's close.
    units, unit_value, peak, min_drawdown = float(base), 1., 1., 0.
    prior_asset, injected, monthly_pnl = float(base), 0., {}
    for row, session in zip(daily.itertuples(index=False), sessions, strict=True):
        expected_flow = sleeve.monthly if session.date in monthly_dates else 0
        mark_asset = row.cash + row.shares * row.mark
        units += expected_flow / unit_value
        unit_value = mark_asset / units
        peak = max(peak, unit_value)
        dd = unit_value / peak - 1
        min_drawdown = min(min_drawdown, dd)
        profit = mark_asset - prior_asset - expected_flow
        injected += expected_flow
        same(row.asset, mark_asset, "export_daily_asset")
        same(row.contributed_total, base + injected, "export_running_principal")
        same(row.investment_pnl, profit, "export_daily_pnl")
        same(row.twr_index, unit_value, "export_daily_twr_index")
        same(row.drawdown, dd, "export_daily_drawdown")
        month = f"{session.date:%Y-%m}"
        paid, pnl, *_ = monthly_pnl.get(month, (0, 0.))
        monthly_pnl[month] = (paid + expected_flow, pnl + profit, base + injected, mark_asset,
                              row.grid_qty, unit_value)
        prior_asset = mark_asset

    check(monthly.month.tolist() == list(monthly_pnl), "export_month_schedule")
    prior_unit = 1.
    for row in monthly.itertuples(index=False):
        paid, profit, principal, asset, end_qty, value = monthly_pnl[row.month]
        same(row.new_principal, paid, "export_month_deposit")
        same(row.investment_pnl, profit, "export_month_pnl")
        same(row.total_principal, principal, "export_month_principal")
        same(row.end_asset, asset, "export_month_asset")
        same(row.grid_qty, end_qty, "export_month_grid_qty")
        same(row.cumulative_investment_pnl, asset - principal, "export_month_cumulative_pnl")
        same(row.monthly_twr, value / prior_unit - 1., "export_month_twr")
        prior_unit = value

    same(result["net_profit"], checked["audited_final_asset"] - contributed, "export_net_profit")
    same(result["realized_pnl"] + result["unrealized_pnl"] + result["dividend_income"],
         result["net_profit"], "external_flow_in_pnl")
    same(result["total_principal"], contributed, "export_total_principal")
    same(result["contribution_count"], len(expected_dates), "export_deposit_count")
    same(result["twr"], unit_value - 1, "export_total_twr")
    same(result["max_drawdown"], min_drawdown, "export_max_drawdown")
    same(result["profit_on_contributions"], (prior_asset - contributed) / contributed, "export_profit_ratio")
    first, last = sessions[0].date, sessions[-1].date
    growth = 1 + result["xirr"]
    present_value = prior_asset / growth ** ((last - first).days / 365)
    present_value -= base + sum(sleeve.monthly / growth ** ((date - first).days / 365)
                                for date in expected_dates)
    same(present_value, 0., "xirr_npv_residual")
    details = [checked["details"], *sorted(set(errors))]
    return {**checked, "passed": checked["passed"] and not errors, "errors": checked["errors"] + len(errors),
            "details": "; ".join(d for d in details if d), "audited_contribution_count": len(expected_dates),
            "audited_total_principal": contributed, "audited_twr": unit_value - 1,
            "audited_drawdown": min_drawdown, "xirr_npv_residual": present_value}
