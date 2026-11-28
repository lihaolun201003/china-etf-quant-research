"""Build tables and verify the archived Phase 9 data checksums."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .phase9 import OUT
from .phase4_grid import digest


REPORT = Path("docs/reports/PHASE_9_SINGLE_ETF_STRATEGIES_REPORT.md")
BEGIN = "<!-- PHASE9_RESULTS_BEGIN -->"
END = "<!-- PHASE9_RESULTS_END -->"
NAMES = dict(S0="固定网格", S1="ATR 网格", S2="百分比网格", S3="海龟突破", S4="再平衡",
             S5="日线趋势", S6="趋势过滤", S7="状态切换")
MONEY = {"net_profit", "commission", "final_asset", "total_principal", "无最低", "最低0.1元", "最低1元", "最低5元"}
PERCENT = {"annualized_return", "max_drawdown", "twr", "train_twr", "validation_twr", "xirr",
           "up", "down", "sideways", "high_vol", "low_vol", "median_twr", "median_drawdown",
           "beat_grid_fraction", "positive_fraction"}
HEAD = {
    "name": "策略", "parameters": "冻结参数", "initial_principal": "本金", "net_profit": "净盈利",
    "annualized_return": "年化收益", "max_drawdown": "最大回撤", "sharpe": "夏普", "commission": "手续费",
    "train_twr": "训练收益", "validation_twr": "验证收益", "twr": "累计 TWR", "stability": "参数稳定性",
    "final_asset": "最终资产", "fill_count": "成交次数", "up": "上涨行情", "down": "下跌行情",
    "sideways": "震荡行情", "high_vol": "高波动", "low_vol": "低波动", "monthly_contribution": "每月追加",
    "total_principal": "累计投入", "xirr": "XIRR", "cash_shortage_count": "现金不足次数", "span": "历史区间",
    "positive_fraction": "正收益占比", "median_twr": "测试收益中位数", "median_drawdown": "测试回撤中位数",
    "beat_grid_fraction": "胜过 S0 占比", "folds": "窗口数",
}


def names(frame):
    def label(row):
        if row.family != "S8":
            return row.family + " " + NAMES[row.family]
        p = json.loads(row.parameters)
        if "allocation" in p:
            return "S8 定投"
        return f"S8 持有{p['target']:.0%}" if p["target"] else "S8 现金"
    return frame.assign(name=[label(row) for row in frame.itertuples()])


def formatted(value, key):
    if pd.isna(value):
        return "—"
    if key in PERCENT:
        return f"{value:.2%}"
    if key in MONEY:
        return f"{value:,.2f}"
    if key in {"sharpe", "stability"}:
        return f"{value:.3f}"
    if key == "parameters":
        p = json.loads(value)
        return "20% / ¥0.01" if not p else "、".join(f"{k}={v}" for k, v in p.items())
    if isinstance(value, (float, int)):
        return f"{value:,.0f}"
    return str(value).replace("|", "\\|")


def table(frame, columns):
    def line(items):
        return "| " + " | ".join(items) + " |"
    return "\n".join([line(HEAD.get(k, k) for k in columns), line(["---"] * len(columns)),
                      *(line(formatted(v, k) for v, k in zip(row, columns, strict=True))
                        for row in frame[columns].itertuples(index=False, name=None))])


def primary(frame):
    stable = frame.roles.str.contains("stable", regex=False)
    return names(frame[stable | frame.family.eq("S8")]).sort_values(["twr", "max_drawdown"], ascending=False)


def tables(out):
    def read(name):
        return pd.read_csv(out / f"{name}.csv")

    full, oos = read("capital_comparison"), read("out_of_sample_results")
    fees, monthly, states = read("fee_sensitivity"), read("monthly_contribution"), read("market_regime_results")
    scope = "dataset == 'year_30m' and initial_principal == 5000"
    focus = primary(full.query(scope))
    ids = focus.parameter_id
    standard = primary(full.query("dataset == 'year_30m' and initial_principal == 100000"))
    regimes = names(states.query(scope + " and stage == 'full'").loc[lambda d: d.parameter_id.isin(ids)]
                    .merge(focus[["parameter_id", "parameters"]], on="parameter_id"))
    regimes = regimes.pivot(index="name", columns="regime", values="twr").reindex(focus.name).reset_index()
    mins = names(fees.query(scope + " and bps == 1.5 and adverse_ticks == 0").loc[lambda d: d.parameter_id.isin(ids)])
    mins = (mins.pivot(index="name", columns="minimum", values="net_profit").reindex(focus.name).reset_index()
            .rename(columns={0.: "无最低", .1: "最低0.1元", 1.: "最低1元", 5.: "最低5元"}))
    adds = names(monthly.query(scope).loc[lambda d: d.parameter_id.isin(ids) | d.parameters.str.contains('"dca"')])
    adds = adds.sort_values(["monthly_contribution", "net_profit"], ascending=[True, False])
    long = primary(full.query("dataset == 'daily' and initial_principal == 5000")).assign(
        span=lambda d: d.start + " 至 " + d.end)
    walks = primary(oos.query("dataset == 'daily' and initial_principal == 5000"))
    walk = walks.groupby("name").agg(
        folds=("twr", "size"), median_twr=("twr", "median"), median_drawdown=("max_drawdown", "median"),
        positive_fraction=("twr", lambda x: x.gt(0).mean()),
        beat_grid_fraction=("excess_twr_vs_grid", lambda x: x.gt(1e-12).mean())).reset_index()
    return [
        ("表 1 一年 30 分钟回放，100,000 元", standard,
         ["name", "parameters", "initial_principal", "net_profit", "annualized_return", "max_drawdown", "sharpe", "commission"]),
        ("表 2 一年 30 分钟的末段样本外，5,000 元", primary(oos.query(scope)),
         ["name", "train_twr", "validation_twr", "twr", "max_drawdown", "stability"]),
        ("表 3 一年 30 分钟，5,000 元", focus,
         ["name", "final_asset", "net_profit", "twr", "max_drawdown", "fill_count"]),
        ("表 4 一年 30 分钟，按市场环境归因，5,000 元", regimes,
         ["name", "up", "down", "sideways", "high_vol", "low_vol"]),
        ("表 5 一年 30 分钟最低佣金敏感性，净盈利（元）", mins,
         ["name", "无最低", "最低0.1元", "最低1元", "最低5元"]),
        ("表 6 一年 30 分钟每月追加", adds,
         ["name", "monthly_contribution", "total_principal", "final_asset", "net_profit", "xirr", "max_drawdown"]),
        ("表 7 一年 30 分钟，固定与改进网格，5,000 元", focus[focus.family.isin(["S0", "S1", "S2", "S6", "S7"])],
         ["name", "net_profit", "twr", "max_drawdown", "commission", "cash_shortage_count"]),
        ("表 8 长期日线回放，5,000 元", long,
         ["name", "span", "twr", "annualized_return", "max_drawdown", "sharpe"]),
        ("日线滚动前向，5,000 元，各窗口独立开账", walk.sort_values("median_twr", ascending=False),
         ["name", "folds", "median_twr", "median_drawdown", "positive_fraction", "beat_grid_fraction"]),
    ]


def generate(out, report):
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["output_files"].items():
        if digest(out / name) != expected:
            raise ValueError(f"Output hash mismatch: {name}")
    audit = pd.read_csv(out / "audit.csv")
    if not audit.passed.all() or len(audit) != manifest["audited_accounts"]:
        raise ValueError("Ledger audit must pass before the report is generated")
    checks = pd.read_csv(out / "baseline_reproduction.csv")
    coverage = manifest["data_coverage"]
    sections = [f"共运行 {manifest['training_accounts']:,} 个训练账户，审计通过 {len(audit):,} 个账户与 "
                f"{manifest['fills']:,} 笔成交。Phase 7 和 Phase 8 固定网格复算共 {len(checks)} 项，"
                f"最大绝对误差 {checks.absolute_error.max():.2g}。",
                "| 行情 | 起止 | 交易日 | K 线 |\n| --- | --- | --- | --- |\n" + "\n".join(
                    f"| {key} | {row['start']} 至 {row['end']} | {row['sessions']:,} | {row['bars']:,} |"
                    for key, row in coverage.items())]
    for title, frame, columns in tables(out):
        sections.extend((f"### {title}", table(frame, columns)))
    source = report.read_text(encoding="utf-8")
    before, _, rest = source.partition(BEGIN)
    _, marker, after = rest.partition(END)
    if not marker:
        raise ValueError("Report is missing the result markers")
    report.write_text(before + BEGIN + "\n\n" + "\n\n".join(sections) + "\n\n" + END + after, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    generate(args.input, args.report)
