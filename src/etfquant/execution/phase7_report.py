"""Write the Phase 7 report from the completed and audited replay exports."""
from pathlib import Path
import json

import pandas as pd

from .phase7_capital_scaling import BASE_FEE, OUT


REPORT = Path("docs/reports/PHASE_7_CAPITAL_SCALING_REPORT.md")
METHOD = {"fixed": "A 固定", "scaled": "B 同比", "hold_100": "全仓持有", "hold_20": "20% 持有", "cash": "现金"}


def money(value):
    return f"{value:,.2f}"


def pct(value):
    return "—" if pd.isna(value) else f"{value:.2%}"


def number(value):
    return f"{value:,.0f}"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def base_table(frame, scaled):
    headers = ["初始本金"]
    if scaled:
        headers.append("每格份额")
    headers += ["最终资产", "净盈利", "收益率", "最大回撤", "成交次数", "手续费"]
    return table(headers, ([number(r.initial_cash)] + ([number(r.qty)] if scaled else []) +
                           [money(r.final_asset), money(r.net_profit), pct(r.cumulative_return),
                            pct(r.max_drawdown), number(r.fill_count), money(r.commission)]
                           for r in frame.itertuples()))


def liquidity_table(frame):
    return table(["初始本金", "方式", "每格份额", "成交量限制", "额外价位", "成交率", "份额成交率",
                  "部分成交比例", "接纳后未成交", "最终收益率", "最大回撤"],
                 ((number(r.initial_cash), METHOD[r.strategy], number(r.qty),
                   pct(r.volume_cap) if pd.notna(r.volume_cap) else "基准", r.adverse_ticks,
                   pct(r.order_fill_rate), pct(r.quantity_fill_rate), pct(r.partial_fill_ratio),
                   number(r.accepted_unfilled_orders), pct(r.cumulative_return), pct(r.max_drawdown))
                  for r in frame.itertuples()))


def generate():
    summary = pd.read_csv(OUT / "summary.csv")
    audit = pd.read_csv(OUT / "audit.csv")
    recorded = pd.read_csv(OUT / "baseline_reproduction.csv")
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    ids = set(summary.experiment_id)
    if (len(ids) != len(summary) or set(audit.experiment_id) != ids or not audit.experiment_id.is_unique
            or not audit.passed.all() or not audit.one_fill_per_bar.all() or audit.volume_cap_violations.any()
            or not recorded.absolute_error.le(1e-6).all()):
        raise ValueError("The report requires complete replay and audit coverage")

    base_bps, base_min = BASE_FEE
    base = summary[summary.volume_cap.isna() & summary.bps.eq(base_bps) & summary.minimum.eq(base_min)]
    grid = base[base.strategy.isin(("fixed", "scaled"))]
    primary = grid[grid.dataset.eq("half_5m")]
    fixed = primary[primary.strategy.eq("fixed")]
    scaled = primary[primary.strategy.eq("scaled")]
    small = summary[(summary.initial_cash <= 10000) & summary.dataset.eq("half_5m") &
                    summary.strategy.isin(("fixed", "scaled"))]
    large = summary[summary.initial_cash.ge(1000000) & summary.strategy.isin(("fixed", "scaled")) &
                    summary.minimum.eq(base_min) & summary.bps.eq(base_bps)]
    year_days = manifest["coverage"]["year_30m"]["days"]
    half_days = manifest["coverage"]["half_5m"]["days"]
    best = (grid.sort_values(["cumulative_return", "minutes", "strategy"], ascending=[False, True, True])
            .drop_duplicates(["window", "initial_cash"]))
    best = best.sort_values(["window", "initial_cash"])
    all_grid = summary[summary.strategy.isin(("fixed", "scaled"))]
    best_any = (all_grid.sort_values(["cumulative_return", "minutes", "strategy"], ascending=[False, True, True])
                .drop_duplicates(["window", "initial_cash"]).sort_values(["window", "initial_cash"]))
    usage = primary.sort_values("average_capital_utilization", ascending=False).iloc[0]
    all_usage = grid.sort_values("average_capital_utilization", ascending=False).iloc[0]
    fixed_lookup = fixed.set_index("initial_cash")
    scaled_lookup = scaled.set_index("initial_cash")
    capped = large[large.dataset.eq("half_5m") & large.strategy.eq("scaled")]
    stress = capped[capped.volume_cap.eq(.01)].set_index(["initial_cash", "adverse_ticks"])
    tight = capped[capped.volume_cap.eq(.001) & capped.adverse_ticks.eq(0)].set_index("initial_cash")

    sections = [
        "# Phase 7 不同本金下的网格交易收益对照实验",
        f"510050 半年样本为 2026-05-28 至 2026-11-27，共 {half_days} 个交易日。"
        f"一年样本为 2025-11-28 至 2026-11-27，共 {year_days} 个交易日。"
        f"共独立回放并核对 {len(summary):,} 个账户和 {manifest['fills']:,} 笔成交。",
        "## 一、策略与账户回放",
        "固定 20% 目标底仓和 0.01 元等差间距。实验 A 每格 2,000 份，实验 B 每格按本金相对 10 万元的比例缩放。"
        "开仓金额受 100 份整手、费用、保护限价和可用数量约束，实际底仓与 20% 可能有差异。"
        "买入当日不可卖出。整个窗口使用同一本金和连续账本。现金或可卖份额不足时，按原策略拒绝整笔网格委托。",
        "5 分钟使用 Phase 4 固定快照，并与本地原生 5 分钟逐根核对。其他周期使用本地腾讯原生未复权 K 线。"
        "用交易日历、完整盘中时段、日收盘和日成交量验证覆盖。半年四周期使用同一组交易日。"
        "沿用 Phase 5 数据口径，部分日期的盘中聚合 OHLC 与独立日线存在差异，撮合采用原始盘中 K 线。"
        "一年内按已披露的 2025 年分红登记日确认份额，在除息日调整网格锚点，在发放日入账。",
        "手续费按委托累计成交额计收，分笔成交只补差额。账户以实际成交价、FIFO 成本和收盘价记账。"
        "网格配对利润按网格边和除息区段汇总，已含对应交易费用。每格平均净利润以配对份额折算的格数为分母，"
        "无配对时留空。已实现盈亏、未实现盈亏与已到账分红加总等于净盈利。",
        "累计收益以初始本金为基数。复合年化按包含首尾日期的自然日 365.2425 天折算。"
        "最大回撤用收盘净值并包含初始本金，夏普用日收益、零无风险利率及 252 日折算。"
        "资金利用率为每日收盘 ETF 市值占净资产的平均值。现金不足和可卖份额不足统计实际被拒委托，"
        "原策略会抑制同一侧重复提交同原因的拒单。成交次数和手续费包含建仓。网格订单成交率使用有成交的网格委托"
        "除以全部提交的网格委托（含拒绝），部分成交比例使用期末只成交部分的委托除以有过成交的委托。",
        "## 二、主实验",
        "表 1、表 2 为 5 分钟半年、万分之 1.5、无最低佣金、基准撮合。金额单位为元。",
        "### 表 1 固定每格 2,000 份",
        base_table(fixed, False),
        "### 表 2 每格份额同比缩放",
        base_table(scaled, True),
        "### 表 3 小本金手续费敏感性",
    ]
    fees = [(0, 0), (1, 0), (1.5, 0), (2, 0), (1.5, .1), (1.5, 1), (1.5, 5)]
    by_fee = small.set_index(["initial_cash", "strategy", "bps", "minimum"]).cumulative_return
    sections += [
        table(["本金", "方式", "零手续费", "万 1", "万 1.5", "万 2", "最低 0.1 元", "最低 1 元", "最低 5 元"],
              ((number(c), METHOD[s], *(pct(by_fee.loc[(c, s, b, m)]) for b, m in fees))
               for c in (5000, 10000) for s in ("fixed", "scaled"))),
        "最低佣金三档均使用万分之 1.5 的费率。以上为模拟收费情景，与实际券商收费标准无关。",
        "### 表 4 大本金流动性敏感性",
        "5 分钟半年，万分之 1.5，无最低佣金。基准由既有 1% 参与率乘以 0.65，"
        "实际可撮合上限为该根 K 线成交量的 0.65%。独立情景用 0.1%、0.5%、1% 和 5% 替换有效上限，"
        "保留基准价格规则。限额按 100 份向下取整，最高每根 K 线成交一笔。部分成交后，未成交部分在委托有效期内"
        "继续占用资金或可卖份额。过期或撤单解除冻结，并由原策略管理剩余网格份额。"
        "附加 1 或 3 个价位时，限价委托要求价格额外穿透，成交价如有开盘改善空间则向不利方向移动，"
        "并限制在 K 线价格范围与限价内。该测试会改变成交次数和后续网格路径。",
        liquidity_table(large[large.dataset.eq("half_5m") & large.adverse_ticks.eq(0)]),
        "以下为 5 分钟半年、实验 B、1% 成交量上限下的额外价位压力测试。",
        table(["本金", "0 价位收益率", "1 价位收益率", "3 价位收益率"],
              ((number(c), *(pct(stress.loc[(c, t), "cumulative_return"]) for t in (0, 1, 3)))
               for c in (1000000, 5000000, 10000000))),
        "K 线仅记录时段内的价量，无法准确还原盘口深度、排队顺序、逐笔成交路径或真实市场冲击。"
        "大本金结果是给定容量假设下的模拟区间，不能解释为实盘可实现收益。完整结果含六个窗口、两种份额方式和各价格压力档。",
        "### 表 5 本金与 K 线周期对照",
    ]
    panel = grid.pivot(index=["initial_cash", "strategy"], columns="dataset", values="cumulative_return")
    cols = ("half_5m", "half_15m", "half_30m", "half_60m", "year_30m", "year_60m")
    sections += [
        table(["本金", "方式", "5分钟半年", "15分钟半年", "30分钟半年", "60分钟半年", "30分钟一年", "60分钟一年"],
              ((number(c), METHOD[s], *(pct(row[k]) for k in cols)) for (c, s), row in panel.iterrows())),
        "### 表 6 各本金档位在同期限内的最佳主实验",
        "以同一期限内的累计收益比较实验 A、B 和可用周期。费用和撮合固定为主情景。半年与一年分别排名。",
        table(["期间", "初始本金", "方式", "K线周期", "期间净盈利", "累计收益率", "年化收益率", "最大回撤"],
              (("半年" if r.window == "half" else "一年", number(r.initial_cash), METHOD[r.strategy],
                f"{r.minutes} 分钟", money(r.net_profit), pct(r.cumulative_return),
                pct(r.annualized_return), pct(r.max_drawdown)) for r in best.itertuples())),
        "以下按同期限汇总全部网格敏感性情景的样本内最高值。费率以万分比计，最低佣金以元计。",
        table(["期间", "初始本金", "方式", "分钟", "费率", "最低佣金", "量上限", "额外价位",
               "净盈利", "累计收益率", "年化收益率", "最大回撤"],
              (("半年" if r.window == "half" else "一年", number(r.initial_cash), METHOD[r.strategy],
                r.minutes, r.bps, r.minimum, "基准" if pd.isna(r.volume_cap) else pct(r.volume_cap),
                r.adverse_ticks, money(r.net_profit), pct(r.cumulative_return), pct(r.annualized_return),
                pct(r.max_drawdown)) for r in best_any.itertuples())),
    ]
    bench = base[base.dataset.eq("half_5m") & base.strategy.isin(METHOD.keys() - {"fixed", "scaled"})]
    bench = bench.pivot(index="initial_cash", columns="strategy", values="cumulative_return")
    sections += [
        "### 表 7 同期限市场对照",
        "5 分钟半年，费率与主实验相同。全仓持有以本金为建仓预算，保留整手取整、限价保护和建仓余款。"
        "完整基准结果覆盖六个期间和全部七档手续费。",
        table(["本金", "全仓持有", "20% 持有", "现金"],
              ((number(c), pct(r.hold_100), pct(r.hold_20), pct(r.cash)) for c, r in bench.iterrows())),
        "### 表 8 主实验的资金约束",
        table(["本金", "方式", "实际底仓", "平均资金利用率", "最低现金", "现金不足", "可卖份额不足"],
              ((number(r.initial_cash), METHOD[r.strategy], pct(r.realized_seed_weight),
                pct(r.average_capital_utilization), money(r.minimum_cash), r.cash_shortage_count,
                r.sellable_shortage_count) for r in primary.itertuples())),
        "## 三、结果解读",
        f"5,000 元在 5 分钟半年固定份额情景的净盈利为 {money(fixed_lookup.at[5000, 'net_profit'])} 元，"
        f"同比缩放为 {money(scaled_lookup.at[5000, 'net_profit'])} 元。固定份额下，现金和可卖份额"
        "都曾低于整格委托要求。同比缩放下，整手取整改变了实际起始底仓和后续仓位。",
        f"同为实验 B，5,000 元在零手续费下收益 {pct(by_fee.loc[(5000, 'scaled', 0, 0)])}，"
        f"最低 1 元时为 {pct(by_fee.loc[(5000, 'scaled', 1.5, 1)])}，"
        f"最低 5 元时为 {pct(by_fee.loc[(5000, 'scaled', 1.5, 5)])}。"
        "最低佣金按实际成交委托收取，相同绝对费用占小额交易的比例更高。",
        f"固定每格 2,000 份时，5 分钟半年收益率在 10 万元为 {pct(fixed_lookup.at[100000, 'cumulative_return'])}，"
        f"至 1,000 万元为 {pct(fixed_lookup.at[10000000, 'cumulative_return'])}。"
        "本金增大时，固定网格份额占本金的比例快速下降。同比缩放的收益率接近，但实际成交受到整手、"
        "可用资金、可卖持仓及成交量上限的共同约束。",
        f"1,000 万元同比缩放在 5 分钟半年基准撮合的净盈利为 {money(scaled_lookup.at[10000000, 'net_profit'])} 元。"
        f"0.1% 上限下净盈利为 {money(tight.at[10000000, 'net_profit'])} 元，"
        f"份额成交率为 {pct(tight.at[10000000, 'quantity_fill_rate'])}，"
        f"部分成交比例为 {pct(tight.at[10000000, 'partial_fill_ratio'])}。"
        "成交率以订单计数时，部分成交也计入分子。以份额计量可观察到数量约束。"
        "账户路径随成交顺序变化，因此收益随流动性上限变化可以呈非单调。",
        f"5 分钟半年以网格账户比较，资金利用率最高的是 {number(usage.initial_cash)} 元"
        f"的实验 {METHOD[usage.strategy]}，平均利用率 {pct(usage.average_capital_utilization)}。",
        f"六个窗口的基准网格账户中，最高值为 {pct(all_usage.average_capital_utilization)}，"
        f"出现在 {number(all_usage.initial_cash)} 元、{METHOD[all_usage.strategy]}、"
        f"{all_usage.minutes} 分钟{'半年' if all_usage.window == 'half' else '一年'}。",
        "最大回撤随实际仓位和成交路径变化。固定份额放大本金后，网格对总资产的影响变小。"
        "同比缩放的回撤仍受仓位和成交量约束，未呈现稳定的随本金增加而改善的关系。",
        "## 四、独立审计与复现",
        f"{len(audit):,} 个账户全部通过。独立账本逐事件复算现金、可卖份额、费率、冻结、分红与最终净资产，"
        "并检查下单时序、重复成交、K 线价格边界、最小单位及成交量约束。"
        f"10 万元两种方式在六个窗口均与历史结果一致，{len(recorded)} 项历史比对最大绝对差 "
        f"{recorded.absolute_error.max():.3g} 元或对应指标单位。",
        "从项目根目录运行",
        "```powershell\nuv run --locked --python 3.11 python -m etfquant.execution.phase7_capital_scaling\n"
        "uv run --locked --python 3.11 python -m etfquant.execution.phase7_report\n```",
        "所有结果存于 `results/phase7_capital_scaling/`。"
        "`summary.csv` 用 `experiment_id` 连接日账本、月收益、订单、成交与订单事件。"
        "`order_events.csv.gz` 提供逐事件的资金及持仓冻结值，`baseline_reproduction.csv` 提供历史复现明细。"
        "`manifest.json` 记录参数、来源及产物的 SHA-256。",
        "本实验用于历史敏感性研究。历史收益与样本内最佳本金均无法保证未来盈利。",
    ]
    REPORT.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate()
