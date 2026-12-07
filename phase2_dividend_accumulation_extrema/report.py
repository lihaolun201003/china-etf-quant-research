"""Render the tabular research report and hash the publishable archive."""
from hashlib import file_digest
import json
from pathlib import Path

import pandas as pd

from .rankings import HERE, read


COLUMNS = {
    "symbol": "ETF", "strategy": "策略", "period": "区间", "final_asset": "期末资产",
    "annualized_return": "年化 TWR", "total_return": "累计 TWR", "max_drawdown": "最大回撤",
    "sharpe": "夏普", "final_shares": "期末份额", "dividends": "分红", "reinvest_shares": "分红复投份额",
    "profit_fraction": "转股比例", "median_annual": "中位年化", "minimum_annual": "最差年化",
    "maximum_annual": "最高年化", "median_change_vs_zero": "中位年化增量",
    "worst_annual": "最差年化", "best_annual": "最高年化", "gap_to_best": "距最好中位值",
    "model": "信号", "eligible_signals": "信号数", "true_positives": "命中数", "precision": "准确率",
    "recall": "召回率", "worst_false_entry_loss_20": "误报后最差 20 日跌幅",
    "bottom_active_sessions": "抄底持仓日", "bottom_avg_utilization": "抄底仓平均组合占比",
    "excess_vs_static": "超静态 TWR", "median_return": "中位年度 TWR", "worst_return": "最差年度 TWR",
    "positive_folds": "正收益折", "folds": "总折数", "above_hold_folds": "超 A0 折",
    "count_15pct": "达 15% 折", "monthly": "月供", "invested_capital": "累计投入",
    "net_profit": "净利", "xirr": "XIRR", "trades": "成交", "fees": "佣金",
    "min_fee": "最低佣金", "sample": "分钟窗口", "family": "组", "cases": "配置数",
    "yearly_gap": "A1 年化增量", "asset_gap": "A1 资产增量", "label": "指标", "value": "第一名",
    "years": "年数", "assumed_annual_return": "假设年化", "years_at_target": "达标年度",
    "full_calendar_years": "完整年度",
}
PERCENT = {
    "annualized_return", "total_return", "max_drawdown", "profit_fraction", "median_annual",
    "minimum_annual", "maximum_annual", "median_change_vs_zero", "worst_annual",
    "best_annual", "gap_to_best", "precision", "recall", "worst_false_entry_loss_20",
    "bottom_avg_utilization", "excess_vs_static", "median_return", "worst_return",
    "xirr", "yearly_gap", "assumed_annual_return",
}
MONEY = {"final_asset", "dividends", "monthly", "invested_capital", "net_profit", "fees", "min_fee", "asset_gap"}


def table(data, columns, labels=None):
    panel = data.loc[:, columns].copy()
    for name in panel:
        if name in PERCENT:
            panel[name] = panel[name].map(lambda x: f"{x:.2%}" if pd.notna(x) else "—")
        if name in MONEY:
            panel[name] = panel[name].map(lambda x: f"{x:,.2f}" if pd.notna(x) else "—")
        if name == "sharpe":
            panel[name] = panel[name].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
    return panel.rename(columns={**COLUMNS, **(labels or {})}).to_markdown(index=False, disable_numparse=True)


def choose(data, names):
    matches = data[data.strategy.isin(names)].copy()
    order = {name: i for i, name in enumerate(names)}
    return matches.assign(_order=matches.strategy.map(order)).sort_values(["symbol", "_order"])


def comparisons(results):
    index = ["symbol", "period"]
    columns = ["final_asset", "annualized_return", "final_shares", "dividends"]
    a0 = results[results.strategy.eq("A0")].set_index(index)[columns]
    a1 = results[results.strategy.eq("A1")].set_index(index)[columns]
    delta = (a1 - a0).rename(columns={"final_asset": "asset_gap", "annualized_return": "yearly_gap"})
    order = {p: i for i, p in enumerate(("1y", "3y", "5y", "10y", "common_max", "listed_510050", "listed_510300"))}
    return delta.reset_index().sort_values(index, key=lambda k: k.map(order) if k.name == "period" else k)


def leading(out):
    source = read(out / "leaderboards.csv")
    labels = {
        "final_asset": "期末资产", "annualized": "年化收益", "drawdown": "最大回撤最小",
        "risk_adjusted": "夏普", "units": "期末份额", "dividends": "累计分红",
        "out_of_sample": "固定留出期累计收益", "parameter_stability": "滚动稳定折数",
    }
    formats = {
        "final_asset": ",.2f", "annualized": ".2%", "drawdown": ".2%", "risk_adjusted": ".3f",
        "units": ",.0f", "dividends": ",.2f", "out_of_sample": ".2%", "parameter_stability": ".0f",
    }
    rows = []
    for (code, label), data in source.groupby(["symbol", "leaderboard"]):
        window = {"out_of_sample": "fixed_holdout", "parameter_stability": "2017-2025"}.get(label, "10y")
        best = data[data.period.eq(window) & data["rank"].eq(1)]
        values = ", ".join(f"{x.strategy} ({x.value:{formats[label]}})" for x in best.itertuples())
        rows.append(dict(symbol=code, label=labels[label], value=values))
    return pd.DataFrame(rows)


def render(out):
    def csv(name):
        return read(out / f"{name}.csv")

    data = csv("strategy_results")
    history = data[data.group.eq("history")]
    main = history[history.period.eq("10y")]
    raw_holdout = csv("walk_forward_results")
    held = raw_holdout[raw_holdout.period.eq("fixed_holdout")]
    moment = csv("extrema_detection_results")
    moment = moment[moment.partition.eq("holdout") & moment.label_half_window.eq(20) & moment.match_tolerance.eq(5)]
    bottom = choose(main, ("static-D", "D-immediate", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8",
                           "D5-target15", "D6-target15", "D7-target15", "D-all-assets"))
    minute = csv("minute_benchmark_results")
    minute = minute[minute["mode"].eq("base") & minute.min_fee.eq(0) & minute.slippage_ticks.eq(0)
                    & minute.initial_capital.eq(100000)]
    checks = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
    columns = ["symbol", "strategy", "final_asset", "annualized_return", "max_drawdown", "sharpe"]
    run_range = main.iloc[0]
    key = ("A0", "A1", "A4", "A5", "B-core", "D6", "E1", "E3", "E5")
    descriptions = [
        "# ETF 分红、利润转股与极值账户研究报告",
        f"共同十年窗口为 {run_range.start} 至 {run_range.end}，各 {int(run_range.sessions):,} 个交易日。"
        f"主矩阵记录 {len(data):,} 组，另有 {len(raw_holdout):,} 组固定及滚动留出回放。"
        f"每组起始本金为对应实验设定，主实验为 10 万元。日线与分钟结果各自评估。",
        "## 十年主实验",
        table(choose(main, ("cash", "dca-12", "A0", "A1", "A2", "A3", "A4", "A5", "B-core", "B100-P100",
                            "D6", "E1", "E3", "E5", "static-E3")),
              columns + ["final_shares", "dividends"]),
        "两只 ETF 的十年开盘网格都超过同标的 A0，日线保守区间撮合及分钟结果另见成交口径对照。"
        "最终固定留出期中，A0 和 A1 的累计收益高于这些网格与组合基准，网格的回撤更小。",
        "## A 分红复投的边际贡献",
        table(comparisons(history), ["symbol", "period", "asset_gap", "yearly_gap", "final_shares", "dividends"],
              {"final_shares": "A1 份额增量", "dividends": "A1 分红增量"}),
        "A1 减 A0 衡量现金红利再投资的实际增量，含份额增加后收到的后续红利。"
        "分红率和实付日期见数据审计。上市以来的期限随 ETF 而异。"
        " [A0–A5 完整历史表](dividend_strategy_results.csv) · [年度及累计派现](dividend_annual.csv)",
        "## B 利润转股的范围",
        table(csv("profit_ratio_stability"), ["symbol", "period", "profit_fraction", "worst_annual",
                                              "median_annual", "best_annual", "median_change_vs_zero", "gap_to_best"]),
        "比例表在七种有网格资金的配置中分别取中位。表中同日回放以 0% 转股作对照。"
        "100% 转股的中位年化最高，领先同组 0% 的幅度低于半个百分点。"
        "若按总体收益选择比例，多个档位处于同一稳定范围。按最大回撤或夏普择优可得到不同配置。",
        table(choose(main, ("B80-P0", "B-core", "B80-P100", "B80-P50-compound", "B100-P100")),
              columns + ["grid_realized", "grid_profit_transferred", "grid_profit_shares"],
              {"grid_realized": "网格净已实现", "grid_profit_transferred": "累计转出", "grid_profit_shares": "利润转股份额"}),
        "510050 的 B100-P100 曾在较早盈利时完成转账，之后的网格亏损降低了期末累计净已实现收益。"
        "账本保留原转账与亏损，需要后续累积实现收益弥补差额才再次转出。"
        " [八配置及频率细表](profit_reinvestment_results.csv)",
        "## C 极值识别",
        table(choose(moment.rename(columns={"model": "strategy"}), ("low_20", "rsi_14_20", "score_60", "score_70",
                                                                       "score_80")).rename(columns={"strategy": "model"}),
              ["symbol", "model", "eligible_signals", "true_positives", "precision", "recall",
               "worst_false_entry_loss_20", "bear_eligible_signals", "bear_false_streak"],
              {"bear_eligible_signals": "下跌环境信号数", "bear_false_streak": "下跌环境最长连续误报"}),
        "表中为固定留出集及 ±20 日标签、±5 日配对。分母偏小的高准确率需要结合召回与另一 ETF 解读。"
        "下跌环境按此前 120 日总收益不高于 −10% 定义，连续误报按该环境内连续信号事件计数。"
        "各模型的后续 5/10/20/60/120/250 日收益、确认延迟与标签敏感性在明细表。"
        " [模型与边界](extrema_method.md) · [6,840 行极值明细](extrema_detection_results.csv)",
        "## D 集中仓位、分批与独立资金池",
        table(bottom, columns + ["bottom_active_sessions", "bottom_avg_utilization"]),
        "长期持有退出设定下，510050 的 D5 高于 D6/D7，510300 的 D7 高于 D5。"
        "改为 15% 目标后，D6 在两只 ETF 都高于 D5。本轮还原了等待现金的代价，D-immediate 用相同长期仓在首日投入全部抄底资金。"
        "全资产集中测试在两只标的上均比 A0 少赚，最大回撤约 40%。"
        " [完整仓位、退出及路由](account_allocation_results.csv)",
        "## E 三账户配置与参数分布",
        table(choose(main, tuple(f"E{i}" for i in range(1, 11))), columns + ["excess_vs_static"]),
        "三账户的大多数组合超过初始敞口匹配的静态配置。对全仓持有或单网格的排序会随区间和风险指标变化。"
        "各配置独立从 10 万元开始，分配百分比相加为 100%。",
        table(csv("parameter_ranges").query('family in ["B","D","E"] and arm in ["allocation_ratio","core","exit","mechanism"]'),
              ["symbol", "period", "family", "arm", "cases", "minimum_annual", "median_annual", "maximum_annual"],
              {"arm": "测试轴"}),
        "## 样本外与年化 15% 出现频率",
        table(held[held.strategy.isin(key) | held.frozen_pick],
              ["symbol", "strategy", "total_return", "annualized_return", "max_drawdown", "sharpe", "frozen_pick"],
              {"frozen_pick": "预先冻结"}),
        table(choose(csv("parameter_stability"), (*key, "walk_pick_B", "walk_pick_D", "walk_pick_E")),
              ["symbol", "strategy", "folds", "median_return", "worst_return", "positive_folds",
               "above_hold_folds", "count_15pct"]),
        table(choose(csv("annual_target_frequency"), ("A0", "A1", "A4", "A5", "B-core", "D6", "E3")),
              ["symbol", "strategy", "full_calendar_years", "years_at_target", "walk_folds_at_target"],
              {"walk_folds_at_target": "样本外达标折"}),
        "固定留出期为 2024-01 至 2026-11。滚动频率按 2017–2025 的完整测试年度统计，"
        "每折重置本金并把 510050 的选参结果原样套用到 510300。现金持有基准在任意年度均为 0%。"
        " [冻结记录](parameter_freeze.csv) · [样本外全表](walk_forward_results.csv) · [起始日压力](start_date_results.csv)"
        " · [上涨、下跌与震荡归因](market_regime_results.csv)",
        "## G 小额本金、月供与固定收益率情景",
        table(csv("cost_sensitivity").query('initial_capital==5000 and fee_bps==1.5 and slippage_ticks==0 and min_fee in [0,5] and strategy in ["A1","A4","B-core","E3"]'),
              ["symbol", "strategy", "min_fee", "trades", "fees", "net_profit"]),
        table(csv("monthly_investment_results").query('initial_capital==5000 and strategy in ["A1","B-core","E3"]'),
              ["symbol", "strategy", "monthly", "invested_capital", "final_asset", "net_profit", "total_return", "xirr"]),
        "固定网格的 5,000 元基准步进正好为一手，继续分成两三个账户后通常达不到该步进预算。"
        "A1 仍能成交，红利复投时点受整手约束。最低 ¥5 费用会使两只标的的五年高频网格净利转负。"
        " [八档本金和月供](monthly_investment_results.csv) · [所有佣金及滑点](cost_sensitivity.csv)",
        table(csv("compounding_scenarios").query('initial_capital==5000 and assumed_annual_return==0.05'),
              ["years", "assumed_annual_return", "monthly", "invested_capital", "final_asset", "net_profit"]),
        "上表为固定 5% 年化假设下的月末复利情景，假设收益率的其他档位见情景表。"
        " [5/10/20 年情景矩阵](compounding_scenarios.csv)",
        "## 分钟原始网格与撮合敏感性",
        table(minute, ["symbol", "sample", "strategy", "final_asset", "total_return", "max_drawdown", "trades"]),
        "原始 5 分钟冻结策略在两标的精确复现前序结果。10 年日线也按同一网格参数另测"
        "开盘严格穿越及区间双向跳过，分别列出每个账户的双向歧义次数。"
        "分钟轮转对照只在已验证覆盖日期回放。"
        " [分钟费用及撮合](minute_benchmark_results.csv) · [日线成交敏感性](daily_matching_sensitivity.csv)",
        "## F 权证与期权",
        "定价模型输出 470 行理论情景。保护性认沽的中位夏普下降，部分情景缩小回撤。"
        "ETF 加认购的中位夏普小幅增加，同时中位最大回撤扩大约 12 个百分点。"
        "在 1%–20% 标的名义预算下，备兑账户无法凑足一份完整覆盖，两只 ETF 均无成交。"
        "历史全量合约链、调整参数与同期买卖报价缺失，风险调整后改善仍待真实交易数据检验。"
        " [规则、情景假设与完整结果](options_research.md)",
        "## 八类排行榜首位",
        table(leading(out), ["symbol", "label", "value"]),
        "资产、年化、风险、份额及分红主榜为十年同区间。风险调整榜按夏普排序，"
        "样本外榜按固定留出期累计 TWR，稳定性榜按正收益且最大回撤不超过 20% 的完整测试折数。"
        "第一名同时出现多个配置时并列。 [完整排行榜](leaderboards.csv)",
        "## 对账",
        f"公布 {checks['detail_rows']['daily']:,} 条逐日账本、{checks['detail_rows']['fills']:,} 笔成交、"
        f"{checks['detail_rows']['transfers']:,} 笔内部转移。全期汇总账户实时核对的最大残差为 "
        f"{checks['maximum_audit_error']:.3g} 元。 [验证说明](VALIDATION.md) · [逐题结论](CONCLUSION.md)",
    ]
    (out / "REPORT.md").write_text("\n\n".join(descriptions) + "\n", encoding="utf-8", newline="\n")


def archive_manifest(out):
    def digest(path):
        with path.open("rb") as f:
            return file_digest(f, "sha256").hexdigest()

    files = {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in sorted(out.iterdir())
             if p.is_file() and p.name != "MANIFEST.json"}
    root = Path.cwd()
    references = (
        "uv.lock", "configs/experiment.toml", "configs/phase4_grid.toml", "configs/phase5_actions.csv",
        "results/phase4_grid/fee_sensitivity.csv", "results/phase7_capital_scaling/manifest.json",
    )
    run_info = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
    payload = dict(
        schema=1, experiment="ETF dividend accumulation and extrema", end="2026-11-27",
        symbols=["510050", "510300"], run=run_info,
        repository_inputs={name: digest(root / name) for name in references},
        files=files,
    )
    (out / "MANIFEST.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    render(HERE)
    archive_manifest(HERE)
