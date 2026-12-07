"""Export the public-event exhibit and coverage diagnostics from frozen market inputs."""

import numpy as np
import pandas as pd

from .market import DIRECTORY, LISTINGS, SAMPLE_END, load_dividends, load_market


def event_prices(quotes, event):
    ex = event.ex_date
    if ex not in quotes.index:
        # Source agreement for the one public event outside the main replay.
        if event.code == "510050" and ex == pd.Timestamp("2026-12-02"):
            return (2.965, 2.906, 2.909, 2.895, "Tencent/Sohu/Sina spot check")
        return (np.nan, np.nan, np.nan, np.nan, "")
    i = quotes.index.get_loc(ex)
    after = quotes.close.iloc[i + 1] if i + 1 < len(quotes) else np.nan
    return (quotes.close.iloc[i - 1], quotes.open.iloc[i], quotes.close.iloc[i],
            after, str(quotes.source.iloc[i]))


def exhibits():
    histories, annual_rows, coverage = [], [], []
    for code in LISTINGS:
        quotes = load_market(code)
        events = load_dividends(code)
        prices = [event_prices(quotes, event) for event in events.itertuples(index=False)]
        event_year = events.pay_date.dt.year
        history = events.assign(year=event_year, cumulative_per_share=events.cash.cumsum(),
                                in_frozen_replay=events.ex_date.le(SAMPLE_END))
        price_columns = ["prior_close", "ex_open", "ex_close", "next_close", "price_evidence"]
        history[price_columns] = pd.DataFrame(prices, columns=price_columns)
        history["distribution_yield_at_prior_close"] = history.cash / history.prior_close
        history["raw_ex_day_return"] = history.ex_close / history.prior_close - 1
        history["total_ex_day_return"] = (history.ex_close + history.cash) / history.prior_close - 1
        for year in range(quotes.index[0].year, SAMPLE_END.year + 1):
            prior = quotes.close.loc[quotes.index.year < year]
            annual_base = prior.iloc[-1] if len(prior) else quotes.open.iloc[0]
            base_day = prior.index[-1] if len(prior) else quotes.index[0]
            year_actions = events.loc[event_year.eq(year)]
            payment = year_actions.cash.sum()
            annual_rows.append(dict(
                code=code, year=year, distributions=len(year_actions),
                annual_cash_per_share=payment, denominator_date=base_day,
                denominator_price=annual_base, observed_market_distribution_yield=payment / annual_base,
                cumulative_cash_per_share=events.loc[event_year.le(year), "cash"].sum(),
                partial_year=year in (quotes.index[0].year, SAMPLE_END.year),
            ))
        histories.append(history)
        coverage.append(dict(
            code=code, frequency_minutes=0, source="Sina unadjusted", start=quotes.index[0],
            end=quotes.index[-1], sessions=len(quotes), bars=len(quotes), use="daily full history",
        ))
    annual = pd.DataFrame(annual_rows)
    history = pd.concat(histories, ignore_index=True).merge(
        annual[["code", "year", "observed_market_distribution_yield"]],
        on=["code", "year"], validate="many_to_one",
    )
    return history, annual, pd.DataFrame(coverage)


def main():
    for name, table in zip(
        ("dividend_history.csv", "dividend_annual.csv", "daily_data_coverage.csv"), exhibits(), strict=True
    ):
        table.to_csv(DIRECTORY / name, index=False, float_format="%.10g", lineterminator="\n")


if __name__ == "__main__":
    main()
