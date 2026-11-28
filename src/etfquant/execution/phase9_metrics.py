"""Cash-flow-adjusted account performance and ex-post regime attribution."""
from itertools import groupby

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp

from ..metrics import ratios


def arrays(sleeve, dates, month_ends):
    asset = np.array([r["cash"] + r["market_value"] for r in sleeve.rows])
    flow = np.array([r["external_flow"] for r in sleeve.rows])
    previous = np.r_[sleeve.capital, asset[:-1]]
    daily_return = asset / (previous + flow) - 1
    nav = np.cumprod(1 + daily_return)
    drawdown = nav / np.maximum.accumulate(np.maximum(1., nav)) - 1
    monthly = nav[month_ends] / np.r_[1., nav[month_ends[:-1]]] - 1
    return asset, asset - previous - flow, daily_return, nav, drawdown, monthly


def money_weighted(sleeve, start, end, final):
    dates = [start, *(f["date"] for f in sleeve.flows)]
    amounts = [sleeve.capital, *(f["amount"] for f in sleeve.flows)]
    years = np.array([(end - day).days / 365 for day in dates])
    if not years[0]:
        return np.nan
    if len(dates) == 1:
        return (final / amounts[0]) ** (1 / years[0]) - 1
    log_amounts = np.log(amounts)
    log_final = np.log(final)
    root = brentq(lambda rate: logsumexp(log_amounts + rate * years) - log_final, -100, 100, xtol=1e-14)
    return float(np.expm1(root))


def performance(sleeve, dates, month_ends):
    asset, investment_pnl, daily, nav, drawdown, monthly = values = arrays(sleeve, dates, month_ends)
    total_principal = sleeve.total_contributed
    commission = sleeve.charged
    net = asset[-1] - total_principal
    gross = net + commission
    annual = nav[-1] ** (252 / len(daily)) - 1
    vol = np.std(daily, ddof=1) * np.sqrt(252) if len(daily) > 1 else np.nan
    downside = np.sqrt(np.mean(np.minimum(daily, 0) ** 2) * 252)
    mean = np.mean(daily) * 252
    dd = min(drawdown)
    last = sleeve.rows[-1]
    row = dict(total_principal=total_principal, cumulative_contribution=total_principal - sleeve.capital,
               contribution_count=len(sleeve.flows), final_asset=asset[-1], net_profit=net,
               gross_profit_before_commission=gross, commission=commission, twr=nav[-1] - 1,
               cumulative_return=net / total_principal, annualized_return=annual, max_drawdown=dd,
               xirr=money_weighted(sleeve, dates[0], dates[-1], asset[-1]),
               sharpe=ratios(mean, vol), sortino=ratios(mean, downside), calmar=ratios(annual, -dd),
               fee_share_of_gross_profit=ratios(commission, gross), fill_count=len(sleeve.book.fills),
               avg_capital_utilization=np.mean([r["market_value"] / a for r, a in zip(sleeve.rows, asset)]),
               minimum_cash=sleeve.cash_floor, cash_shortage_count=sleeve.shortages["insufficient_cash"],
               sellable_shortage_count=sleeve.shortages["insufficient_sellable_or_t1"],
               max_consecutive_loss_months=max((sum(1 for _ in run) for loss, run in groupby(monthly < -1e-12)
                                                if loss), default=0),
               profitable_month_fraction=np.mean(monthly > 1e-12), end_cash=last["cash"], end_shares=last["shares"],
               grid_profit=sleeve.pairs.profit, dividend_income=sleeve.dividend_income)
    return row, values


def exports(sleeve, values, month_ends):
    asset, pnl, returns, nav, drawdown, monthly = values
    frame = pd.DataFrame(sleeve.rows)
    frame["asset"], frame["investment_pnl"], frame["daily_return"] = asset, pnl, returns
    frame["twr_index"], frame["drawdown"] = nav, drawdown
    data = []
    start = 0
    for end, ret in zip(month_ends, monthly):
        current = sleeve.rows[end]
        data.append(dict(month=f"{current['date']:%Y-%m}", sessions=end - start + 1,
                         monthly_twr=ret, total_principal=current["contributed_total"], end_asset=asset[end],
                         investment_pnl=sum(pnl[start:end+1]),
                         external_flow=sum(r["external_flow"] for r in sleeve.rows[start:end+1])))
        start = end + 1
    return frame, data


def regime_metrics(daily, market, config):
    subset = market.loc[daily.date]
    momentum = subset.momentum.to_numpy()
    atr = subset.atr_rate.to_numpy()
    threshold = config["direction_threshold"]
    groups = {"up": momentum >= threshold, "down": momentum <= -threshold,
              "sideways": (momentum < threshold) & (momentum > -threshold),
              "high_vol": atr >= config["atr_threshold"], "low_vol": atr < config["atr_threshold"]}
    cash_shortages = daily.cash_shortages.diff().fillna(daily.cash_shortages)
    rows = []
    for regime, select in groups.items():
        view = daily.loc[select]
        returns = view.daily_return.to_numpy()
        rows.append(dict(regime=regime, sessions=len(view), twr=np.prod(1 + returns) - 1 if len(view) else np.nan,
                         mean_daily_return=np.mean(returns) if len(view) else np.nan,
                         avg_weight=(view.market_value / view.asset).mean(), zero_position_days=int(view.shares.eq(0).sum()),
                         cash_shortages=int(cash_shortages[select].sum()), min_end_of_day_cash=view.cash.min()))
    return rows
