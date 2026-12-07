"""Predetermined strategy families and one-axis sensitivity cohorts."""
from dataclasses import dataclass, replace

from .engine import PortfolioConfig


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    config: PortfolioConfig
    signal: str = "score_70"
    arm: str = "core"
    static_control: str = ""


def strategy_cases(settings):
    initial = settings["research"]["initial"]
    grid, cost, bottom = (settings[key] for key in ("grid", "cost", "bottom"))
    hold = PortfolioConfig(
        capital=initial, grid_step=grid["spacing"], grid_qty=grid["shares_at_100000"],
        grid_weight=grid["initial_etf_weight"], fee_bps=cost["fee_bps"],
        min_fee=cost["minimum_fee"], slippage_ticks=cost["slippage_ticks"],
    )
    fixed_grid = replace(hold, allocation=(1., 0., 0.))
    long_reinvest = replace(hold, dividend_reinvest=1.)
    case_list = [
        Case("cash", "control", replace(hold, long_weight=0.)),
        Case("dca-12", "control", replace(hold, dca_months=12), arm="instalments"),
        Case("A0", "A", hold),
        Case("A1", "A", long_reinvest),
        Case("A2", "A", replace(hold, dividend_reinvest=.5)),
        Case("A3", "A", replace(long_reinvest, dividend_low_only=True)),
        Case("A4", "A", fixed_grid, static_control="static-grid"),
        Case("A5", "A", replace(fixed_grid, grid_reinvest=True), static_control="static-grid"),
        Case("static-grid", "control", replace(hold, long_weight=grid["initial_etf_weight"])),
    ]
    b_allocations = (100, 90, 80, 70, 60, 50, 30, 0)
    fractions = (0, 25, 50, 75, 100)
    frequencies = ("trade", "daily", "weekly", "monthly", "quarterly", "lot")
    for weight in b_allocations:
        control = f"static-B{weight}"
        share = weight / 100
        case_list.append(Case(
            control, "control",
            replace(hold, long_weight=1. - share * (1. - grid["initial_etf_weight"])),
            arm="static",
        ))
        cfg = replace(long_reinvest, allocation=(share, 1. - share, 0.))
        for fraction in fractions:
            name = "B-core" if (weight, fraction) == (80, 50) else f"B{weight}-P{fraction}"
            case_list.append(Case(
                name, "B", replace(cfg, profit_fraction=fraction / 100),
                arm="allocation_ratio", static_control=control,
            ))
        if weight in (80, 60):
            for fraction in (25, 50, 100):
                for frequency in frequencies[1:]:
                    case_list.append(Case(
                        f"B{weight}-P{fraction}-{frequency}", "B",
                        replace(cfg, profit_fraction=fraction / 100, profit_frequency=frequency),
                        arm="frequency", static_control=control,
                    ))
            for fraction in fractions:
                case_list.append(Case(
                    f"B{weight}-P{fraction}-compound", "B",
                    replace(cfg, profit_fraction=fraction / 100, grid_compound=True),
                    arm="compound", static_control=control,
                ))
    # Strategy D gives the timing account 20% and leaves the long sleeve identical
    # in both controls. The all-assets stress case starts from zero ETF exposure.
    cfg = replace(long_reinvest, allocation=(0., .8, .2), bottom_exit="hold")
    case_list.extend([
        Case("static-D", "control", replace(long_reinvest, long_weight=.8), arm="static"),
        Case("D-immediate", "D", replace(cfg, bottom_model="D5"),
             signal="always", arm="cash_opportunity", static_control="static-D"),
        Case("D-all-assets", "D", replace(cfg, allocation=(0., 0., 1.), bottom_model="D5"),
             arm="stress", static_control="cash"),
    ])
    exits = (
        [(f"target{int(x * 100)}", "target", x) for x in bottom["take_profit"]]
        + [(f"time{x}", "time", x) for x in bottom["holding_sessions"]]
        + [("trend", "trend", 0.), ("trailing", "trailing", .10), ("stop", "stop", .10),
           ("profit", "profit_transfer", .15), ("position", "position_transfer", .15)]
    )
    for model in (f"D{i}" for i in range(1, 9)):
        spec = replace(cfg, bottom_model=model)
        case_list.append(Case(model, "D", spec, static_control="static-D"))
        case_list.append(Case(f"{model}-target15", "D", replace(spec, bottom_exit="target", exit_value=.15),
                              arm="target_control", static_control="static-D"))
        if model in ("D3", "D5", "D6"):
            for name, method, value in exits:
                if name != "target15":
                    case_list.append(Case(
                        f"{model}-{name}", "D",
                        replace(spec, bottom_exit=method, exit_value=value,
                                bottom_profit_fraction=float(method == "profit_transfer"),
                                bottom_keep=float(method == "position_transfer")), arm="exit",
                        static_control="static-D",
                    ))
        if model in ("D5", "D6", "D8"):
            triggers = [f"score_{n}" for n in bottom["thresholds"] if n != 70]
            for signal in (*triggers, "low_20", "rsi_14_20", "macd_reversal"):
                case_list.append(Case(f"{model}-{signal}", "D", spec, signal, "signal", "static-D"))
    allocations = ((80, 10, 10), (60, 20, 20), (50, 30, 20), (40, 40, 20),
                   (30, 50, 20), (30, 40, 30), (20, 60, 20), (20, 40, 40),
                   (10, 70, 20), (10, 80, 10))
    for number, (g, h, d) in enumerate(allocations, start=1):
        name = f"E{number}"
        control = f"static-{name}"
        case_list.append(Case(
            control, "control", replace(hold, long_weight=(g * grid["initial_etf_weight"] + h) / 100),
            arm="static",
        ))
        spec = replace(
            long_reinvest, allocation=(g / 100, h / 100, d / 100), profit_fraction=.5,
            profit_frequency="monthly", bottom_model="D6", bottom_exit="target", exit_value=.15,
        )
        case_list.append(Case(name, "E", spec, static_control=control))
        if number in (3, 5):
            routes = {
                "all-profit": {"profit_fraction": 1.},
                "no-profit": {"profit_fraction": 0.},
                "fund-bottom": {"profit_to_bottom": .5},
                "dividend-bottom": {"dividend_to_bottom": 1.},
                "bottom-profit": {"bottom_exit": "profit_transfer", "bottom_profit_fraction": 1.},
                "position": {"bottom_exit": "position_transfer", "bottom_keep": .5},
                "dynamic": {"dynamic": True},
            }
            for key, changes in routes.items():
                case_list.append(Case(f"{name}-{key}", "E", replace(spec, **changes),
                                      arm="mechanism", static_control=control))
    return {case.name: case for case in case_list}
