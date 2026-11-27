"""Render Phase 2 findings from the minute-data audit and experiment outputs."""
import json
from pathlib import Path

import pandas as pd

from etfquant.execution.algorithms import NAME
from etfquant.strategies import NAMES

ROOT = Path("results/phase2")
REPORT = Path("docs/reports/PHASE_2_EXECUTION_MODELS_REPORT.md")


def read(name):
    return pd.read_csv(ROOT / f"{name}.csv", dtype={"strategy": str, "algorithm": str, "code": str})


def js(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


def pct(value):
    return f"{value:.2%}" if pd.notna(value) else "—"


def number(value):
    return f"{value:,.2f}" if pd.notna(value) else "—"


def table(frame, percentage=(), decimals=()):
    shown = frame.copy()
    for c in percentage:
        shown[c] = shown[c].map(pct)
    for c in decimals:
        shown[c] = shown[c].map(number)
    return shown.to_markdown(index=False, disable_numparse=True)


def main():
    manifest, quality, example = js("manifest"), js("minute_quality"), js("representative_case")
    if manifest["minute_snapshot"] != quality:
        raise ValueError("Experiment was not run on the current minute tape")
    primary, modes, standard = read("matrix"), read("all_matching_modes"), read("standard_orders")
    audit, coverage = read("independent_audit"), read("minute_coverage")
    signals_per_model = primary.groupby("strategy").signal_dates.first().to_dict()
    cost = primary.groupby("algorithm").mean(numeric_only=True)
    selection = {
        "cumulative": "平均累计", "volatility": "年化波动", "max_drawdown": "最大回撤",
        "order_fill_rate": "子单有成交", "parent_notional_fill": "母单完成",
        "execution_cost": "执行成本 元", "implementation_shortfall": "执行缺口 元",
        "opportunity_cost": "未成交机会成本 元", "average_daily_tracking_gap": "日均仓位偏差",
    }
    algorithm = cost[list(selection)].rename(columns=selection).rename(index=NAME).rename_axis(
        "算法").reset_index()
    perf = table(algorithm, percentage=[selection[c] for c in (
        "cumulative", "volatility", "max_drawdown", "order_fill_rate", "parent_notional_fill",
        "average_daily_tracking_gap")], decimals=[selection[c] for c in (
        "execution_cost", "implementation_shortfall", "opportunity_cost")])
    matrix = primary.pivot(index="strategy", columns="algorithm", values="cumulative")
    matrix.rename(index=NAMES, columns=NAME, inplace=True)
    matrix = table(matrix.rename_axis("策略").reset_index(), percentage=list(NAME.values()))

    scenarios = modes.groupby(["algorithm", "mode"])[["parent_notional_fill", "execution_cost"]].mean()
    liquidity = scenarios.parent_notional_fill.unstack().reindex(columns=["optimistic", "base", "conservative"])
    liquidity.rename(index=NAME, inplace=True)
    scenarios_table = table(liquidity.rename_axis("算法").reset_index(), percentage=liquidity.columns)
    standard = standard[standard.variant.eq("default")].groupby("algorithm").mean(numeric_only=True)
    bench = standard[["parent_notional_fill", "filled_slippage", "opportunity_cost", "commission",
                      "implementation_shortfall", "parent_wait_minutes"]].rename(columns={
        "parent_notional_fill": "完成率", "filled_slippage": "已成交价格差 元",
        "opportunity_cost": "机会成本 元", "commission": "佣金 元",
        "implementation_shortfall": "执行缺口 元", "parent_wait_minutes": "等待 分钟",
    }).rename(index=NAME).rename_axis("算法").reset_index()
    benchmarks = table(bench, percentage=["完成率"], decimals=list(bench)[2:])

    immediate = primary[primary.algorithm.eq("00")].set_index("strategy")
    diffs = pd.DataFrame({
        "策略": immediate.index.map(NAMES),
        "日线累计": immediate.daily_reference_return,
        "分钟 Immediate": immediate.cumulative,
        "累计收益差": immediate.cumulative - immediate.daily_reference_return,
        "日线成本 元": immediate.daily_reference_cost,
        "分钟成本 元": immediate.execution_cost,
    })
    diff_table = table(diffs, percentage=list(diffs)[1:4], decimals=list(diffs)[4:])
    events = read("representative_events")
    orders = read("representative_orders").set_index("order_id")
    actual = read("representative_fills").set_index(["order_id", "at"]).price
    event_rows = []
    for row in events[events.status.isin(["submitted", "partial", "filled", "cancelled", "expired", "rejected"])].itertuples():
        order = orders.loc[row.order_id]
        event_rows.append({"时刻": str(row.at)[11:19], "订单": row.order_id, "状态": row.status,
                           "限价": f"{order.limit:.3f}", "委托份额": int(order.qty),
                           "累计成交": int(row.filled), "剩余": int(row.remaining),
                           "成交价": f"{actual.at[(row.order_id, row.at)]:.3f}"
                           if (row.order_id, row.at) in actual else "—"})
    example_table = table(pd.DataFrame(event_rows))
    missing = read("unavailable")
    missing_message = "全部完成，无缺失组合。" if missing.empty else table(missing)
    complete = coverage.full_sessions.eq(quality["expected_sessions"]).sum()
    benchmark_n = len(read("standard_orders").query("variant == 'default'"))
    volume_ok = quality["matched_daily_close_volume"]
    mismatch = quality["price_mismatches_gt_one_tick"]
    amount_count = quality["bars"] - quality["null_amount_bars"]
    exact_vwap = primary.vwap_exact_fill_share.fillna(0).max()
    text = f"""# Phase 2：中国 ETF 盘中执行与模拟撮合

样本覆盖 **{quality['from']} 至 {quality['to']}**。主实验在 Phase 1 的 C 组中重复同一月频信号，独立运行九种策略与七种执行算法。每个账户初始净资产 100,000 元。全部价格来自供应商实际返回的行情。

## 1. 数据与核验

取得 **{quality['codes']} 只 ETF、{quality['bars']:,} 根 5 分钟 K 线、{quality['expected_sessions']} 个交易日**。{complete} 只 ETF 每个交易日都有 48 根，主实验 C 组所有候选均在其中。25 只同时拥有 48 根的日期有 {quality['all_25_full_sessions']} 个，最长连续段为 **{quality['all_25_longest_full_start']} 至 {quality['all_25_longest_full_end']}**，共 {quality['all_25_longest_full_run']} 个交易日。

159941、513100、513500 个别日期只有 36 根。{quality['delayed_open_patterns']} 个标的日呈现 10:35 开始、15:00 结束且收盘和成交量与日线一致的晚开盘型式。已抽查基金公告，出现开盘停牌至 10:30 的记录。完整停复牌公告表尚未逐日匹配。保留实际可见窗口，缺失时段没有填补。 [广发 159941 停牌公告](https://static.cninfo.com.cn/finalpage/2026-09-29/1225584619.PDF) · [国泰 513100 停牌公告](https://st.gtfund.com/GSGG/2026/11/23/848690550703.PDF) · [博时 513500 停牌公告](https://notice.10jqka.com.cn/api/pdf/90d514e16be751cd.pdf)

北京时间 bar 以区间结束标记，正常时段为 09:35–11:30、13:05–15:00，上午、下午各 24 根。时间戳唯一，成交量由手换算为份。聚合收盘和成交量通过 {volume_ok:,} 个标的日检查，成交量最大差为 {quality['raw_volume_max_difference_shares']:g} 份。日线对照中 {quality['matched_daily_ohlcv']:,} 个标的日的完整 OHLCV 在阈值内。价差超过一厘的开、高、低、收分别有 {mismatch['open']}、{mismatch['high']}、{mismatch['low']}、{mismatch['close']} 个标的日。开盘差异发生在跨境标的，盘中极值也有跨源差异。研究保留原值，限价结果应结合撮合敏感性阅读。零量 K 线 {quality['zero_volume_bars']} 根，其间拒绝模拟成交。

分钟主接口没有已验证的成交额字段。晚近五日可用分时累计成交额差分补得 **{amount_count:,} 根**，仅在对应成交量和价格范围通过核验时接受。其余 {quality['null_amount_bars']:,} 根成交额留空。窗口市场 VWAP 优先用真实金额除以成交量，不满足时按 `(高 + 低 + 收)/3` 加权估计。主实验各账户的真实金额 VWAP 成交金额占比最高为 {pct(exact_vwap)}，因此主表中的 VWAP 偏差应按估算口径阅读。

| 来源 | 实测结论 |
| --- | --- |
| AKShare `fund_etf_hist_min_em` | 先调用 510300、5 分钟、未复权，东方财富底层连接报 TLS EOF，未取得返回区间 |
| 东方财富直连 | 主接口及多个行情域名探测失败，未判断服务端实际历史上限 |
| 新浪财经 | 多个公开分钟域名探测出现 TLS EOF 或 404，未取得样本 |
| 腾讯财经 | `mkline` 以不含游标的分钟时间戳向前分页，每次请求 640 根。无游标发起大页探测时只返回 320 根。取得 {quality['raw_files']} 页，无代码下载失败 |
| Tushare | 官方文档提供分钟行情，需要权限，本环境无令牌 |
| 其他 | Yahoo 510300 60d/5m 返回 3,961 个时间戳，未用于混合回放。雪球返回 HTTP 400，通达信探测未返回有效数据帧，BaoStock 登录收包超时 |

[AKShare 基金接口](https://akshare.akfamily.xyz/data/fund/fund_public.html) · [腾讯 5 分钟响应示例](https://ifzq.gtimg.cn/appstock/app/kline/mkline?param=sh510300,m5,202611280000,640) · [Tushare 分钟数据](https://tushare.pro/document/2?doc_id=234) · [覆盖表](../../results/phase2/minute_coverage.csv) · [逐日核验](../../results/phase2/minute_audit_by_session.csv)

## 2. OMS 与撮合

- 日线策略按上一交易日已知历史生成目标权重。逐策略核对了冻结目标与同区间 Phase 1 引擎的目标权重。买入持有只触发 {signals_per_model['00']} 次，其余按月各触发 {signals_per_model['01']} 次（含样本首日建仓）。各账户以除权调整后的昨收和自身净资产换算母单，账户因之前成交而形成不同母单数量。
- OMS 记录创建、提交、等待、部分成交、全部成交、撤单、拒单和过期事件。买单按保护限价与预计佣金冻结资金，卖单冻结 T+0/T+1 下可卖份额。撤单和过期释放余额。同一子单的多次成交只按累计金额应用一次最低佣金。SQLite 检查点保存现金、持仓、订单、事件和已处理 bar 时点。
- 所有算法先按已完成的行情提交委托，再处理新收到的 bar。委托提交时间需要不晚于可参与 bar 的起点。订单实际成交时刻未知，统一在 bar 结束记录。主动订单模拟下一可用开盘点加 Phase 1 的 5 bp 滑点，在 bar 区间、交易价格限制与保护限价内撮合。开在不利涨跌停一侧时保守拒绝。
- 触及限价只允许在乐观假设参与，且减少分配给委托的成交量。基准要求穿越至少一厘，保守要求至少两厘。乐观、基准、保守分别使用当根实际成交量的 1%、0.65%、0.30% 作账户容量，基准与乐观允许有利跳空按开盘价成交，保守使用可观察范围内的不利价格。每根 bar 的容量由该账户的全部同标的订单共享，单账户之间互不影响。
- 主执行窗口为开盘后第一小时 12 根。立即执行每根重新尝试余额。固定限价使用母单参考价偏移 8 bp，每 3 根撤挂。TWAP 使用等时计划，VWAP 用过去最多 10 个完整交易日的日内成交量分布，历史不足到零时退回 TWAP。POV 只根据已结束 bar 的累计成交量释放份额。Almgren–Chriss 用离散风险厌恶轨迹，`κ=0.16` 为情景参数，未校准真实冲击。Adaptive Limit 依据已实现波动、剩余时间和余量重挂，最后一根使用主动限价。Adaptive Limit 是本项目设计的变体。 [Almgren–Chriss 原论文](https://doi.org/10.21314/JOR.2001.041)

日线执行使用上一交易日以前的成交量作为容量。分钟撮合在已知真实成交量后确认模型可成交量，算法下单时看不到当根高低价和成交量。5 分钟 OHLCV 缺少队列、价位成交量和成交先后，三种假设是模拟情景，不能直接解释为真实成交概率。

## 3. 63 组主实验

{missing_message}

### 各策略累计净收益

{matrix}

### 七种执行算法汇总

以下按九个策略账户等权平均。子单有成交率以提交次数为分母，母单完成率按参考价格加权。执行成本为佣金加相对成交 bar 开盘价的有符号价格差，负值表示价格改善超过佣金。执行缺口为已成交相对母单参考价的价格差、佣金和执行窗口结束时未成交的机会成本三者之和。终端仓位偏差按资产和现金权重差的 L1 距离除以二。

{perf}

全量表保留年化收益、波动、回撤、夏普、Sortino、Calmar、信息比率、换手、回撤持续期、成交价与等待、子单完全或部分成交率、撤单率、拒单率、过期率和子单到达价滑点。超额收益与信息比率使用同区间同策略的日线执行作为参照。 [63 组指标](../../results/phase2/matrix.csv) · [月度与年度收益](../../results/phase2/period_returns.csv)

### 撮合敏感性

{scenarios_table}

固定限价基准撮合下平均执行成本为 {number(cost.at['01','execution_cost'])} 元，但只完成 {pct(cost.at['01','parent_notional_fill'])} 的母单名义金额。平均未成交机会成本为 {number(cost.at['01','opportunity_cost'])} 元，日均仓位偏差为 {pct(cost.at['01','average_daily_tracking_gap'])}。在保守撮合下，Adaptive Limit 的完成率降到 {pct(liquidity.at[NAME['06'],'conservative'])}，价格改善和完成度均受开盘及队列假设影响。

买入持有只有一个母单，以它评估执行优劣的证据有限。标准订单实验在各月首个样本交易日，对 510300、511010、518880 分别执行约 25,000 元的买入与独立卖出母单。卖出账户按前收参考价初始化已有份额，剩余资产为现金，初始净值同为 100,000 元。数量、方向及时间由历法和事前名义金额固定。默认参数 {benchmark_n} 组，含参数替换共 {manifest['standard_runs']} 组。以下是默认参数下的母单均值。

{benchmarks}

固定限价在标准订单中改善已成交价格 {number(-standard.at['01','filled_slippage'])} 元，但未成交机会成本达 {number(standard.at['01','opportunity_cost'])} 元。两者接近，完成率只有 {pct(standard.at['01','parent_notional_fill'])}。拆分策略在小额账户受最低佣金约束明显。参数对照覆盖挂单偏移、撤挂时间、执行窗口、VWAP 历史长度、参与率和风险厌恶强度，详见[标准订单结果](../../results/phase2/standard_orders.csv)与[敏感性表](../../results/phase2/standard_sensitivity.csv)。

## 4. 优先研究方向

Immediate 适合作为到账率与低复杂度的控制组。Adaptive Limit 在标准订单中维持较高完成率，平均执行缺口为 {number(standard.at['06','implementation_shortfall'])} 元，低于 Immediate 的 {number(standard.at['00','implementation_shortfall'])} 元。它依赖保守情景下的排队和跳空处理，对盘口回放优先级最高。POV 在组合实验中完成率接近 100%，值得检验较大母单和较低流动性场景。其标准订单平均执行缺口高于 Immediate，本区间尚不足以概括优劣。TWAP、VWAP 和 Almgren–Chriss 应先用更大的母单或减少过小子单，检验最低佣金的影响。固定限价的主要研究问题是如何在价格改善和未成交之间控制偏差。

## 5. 与 Phase 1 日线执行对照

对照使用**同一时间区间和同一套策略**，通过 Phase 1 现有引擎重新运行。2022–2025 年原始样本外成果仍独立保留。分钟测试的开盘前定量、保护限价与第一小时完成条件，以及日线引擎开盘定量、全日重试的差别都可能影响结果。下表将两种主动执行放在同一窗口比较。

{diff_table}

## 6. 代表性交易日

选择 **{example['date']}、{example['code']}、{NAMES[example['strategy']]} / {NAME[example['algorithm']]}** 展示同时含撤单和成交的工作流。共提交 {example['orders']} 笔子单，撤单 {example['cancelled']} 笔，成交 {example['fills']} 笔、合计 {example['filled_shares']:,.0f} 份。图中的成交点为模拟成交。

{example_table}

![委托限价与真实五分钟K线](../../results/phase2/figures/limit_and_candles.png)

![委托、成交与撤单时间轴](../../results/phase2/figures/order_timeline.png)

![资金和持仓变化](../../results/phase2/figures/cash_and_holdings.png)

[九种策略净值](../../results/phase2/figures/strategy_nav.png) · [63 组收益矩阵](../../results/phase2/figures/result_matrix.png) · [成本热力图](../../results/phase2/figures/execution_cost_heatmap.png) · [成交率与收益散点](../../results/phase2/figures/fill_vs_return.png) · [目标与实际仓位偏差](../../results/phase2/figures/target_weight_gap.png)

## 7. 审计与实时模拟接入

独立审计逐笔核验基准撮合的 {int(audit.orders_checked.sum()):,} 笔子单、{int(audit.fills_checked.sum()):,} 笔成交和 {int(audit.events_checked.sum()):,} 条状态记录。检查订单先后、价格与容量、重复和超额成交、撤单后状态、费用、资金和 T+1。逐日用独立账本复算现金、份额和净值，最大差 **{audit.max_nav_error_cny.max():.2e} 元**。另用测试验证同根 K 线不可前视、成交量约束、无成交触价、撤单、部分成交最低费及检查点恢复。 [审计明细](../../results/phase2/independent_audit.csv) · [运行清单](../../results/phase2/manifest.json)

后续实时模拟需要有权限的未复权行情源、权威交易日历、停复牌和除权事件，以及完成 bar 推送。适配器按北京时间对齐，多标的同一时点合批，向现有 `Matcher.on_bars` 送入已结束的 K 线。以 `Book.new/submit/finish` 接收纸面订单，使用相同的资金及持仓账本。上线前需验证消息确认、去重、迟到补发、断线后历史接续，以及重启时策略计划的恢复。当前检查点覆盖 OMS 与账本，算法级未完成母单计划需由实时调度器独立持久化。现阶段使用历史回放，无证券账户连接。

[项目运行入口](../../README.md)
"""
    REPORT.write_text(text, encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
