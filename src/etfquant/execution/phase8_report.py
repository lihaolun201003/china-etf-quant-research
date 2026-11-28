"""Generate the Phase 8 report from the audited exports."""
import json
from pathlib import Path

import pandas as pd

from .phase7_report import money, number, pct, table
from .phase8_monthly_contribution import FEES, GRID, HOLD, MONTHLY, OUT


REPORT = Path("docs/reports/PHASE_8_MONTHLY_CONTRIBUTION_REPORT.md")
METHODS = {"fixed": "A 固定", "contributed": "B 本金", "equity": "C 净资产",
           "cash": "现金", "etf_dca": "普通 ETF 定投", "hold_20": "20% ETF 配置"}
WINDOWS = {"half_5m": "5 分钟半年", "half_15m": "15 分钟半年", "half_30m": "30 分钟半年",
           "half_60m": "60 分钟半年", "year_30m": "30 分钟一年", "year_60m": "60 分钟一年"}


def growth(frame):
    return table(["每月追加", "累计投入本金", "最终资产", "实际净盈利", "TWR", "XIRR", "最大回撤"],
                 ((number(r.monthly_contribution), number(r.total_principal), money(r.final_asset),
                   money(r.net_profit), pct(r.twr), pct(r.xirr), pct(r.max_drawdown))
                  for r in frame.itertuples()))


def generate():
    data = pd.read_csv(OUT / "summary.csv")
    audit = pd.read_csv(OUT / "audit.csv")
    months = pd.read_csv(OUT / "monthly_accounts.csv")
    reference = pd.read_csv(OUT / "baseline_reproduction.csv")
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    if (len(data) != 540 or len(audit) != len(data) or not data.experiment_id.is_unique
            or not audit.experiment_id.is_unique or set(data.experiment_id) != set(audit.experiment_id)
            or not audit.passed.all() or audit.errors.any()
            or len(reference) != 48 or not reference.absolute_error.le(1e-6).all()):
        raise ValueError("The report requires complete audited exports")
    base = data.query("bps == 1.5 and minimum == 0")
    grid = base[base.strategy.isin(GRID)]
    at30 = grid[grid.minutes.eq(30)]
    equity = at30[at30.strategy.eq("equity")]
    half, year = (equity[equity.window.eq(w)] for w in ("half", "year"))
    fees = data[data.minutes.eq(30) & data.strategy.isin(GRID)].set_index(
        ["dataset", "strategy", "monthly_contribution", "bps", "minimum"]).net_profit
    base_rows = base.set_index(["dataset", "monthly_contribution", "strategy"])
    yearly = year.set_index("monthly_contribution")

    sections = [
        "# Phase 8 小本金网格交易与每月定投",
        f"复用 510050 的六个 Phase 7 行情窗口。半年为 2026-05-28 至 2026-11-27，共 125 个交易日。"
        f"一年为 2025-11-28 至 2026-11-27，共 242 个交易日。"
        f"全部 {manifest['accounts']} 个账户、{manifest['fills']:,} 笔成交、"
        f"{manifest['added_flows']:,} 条追加资金记录均经独立审计。",
        "## 一、成交和收益口径",
        "初始本金 5,000 元，初始底仓目标 20%，原始成交价记账。网格间距 0.01 元，初始每格 100 份，"
        "基准撮合和 T+1 沿用旧引擎。每个账户独立连续运行。追加资金从建仓的下个自然月开始，"
        "在每月首个交易日 09:29 入账。半年追加 6 次，一年追加 12 次，零追加方案没有充值。",
        "A 固定每格 100 份。B 用累计投入本金向下取整计算份额。C 使用上一交易日已知收盘价乘持仓份额，"
        "加上开盘前已到账的现金，再以 5,000 元为一档计算每格 100 份。零追加账户也在同一月度检查点估值。"
        "C 计算结果为零时暂停网格报价，到下一次月度检查方可恢复。建仓数量和锚点不随追加重置。",
        "订单按原规则日终到期。调整份额时，旧订单的成交进入持仓、现金和网格配对账本，"
        "已到期的委托不会复活，新网格委托按新份额报单。历史数据、ETF 分红和撮合均复用此前口径。",
        "普通 ETF 定投初始与每次追加时用累计可用购买预算买入。20% 配置按每笔本金的 20% 增加购买预算。"
        "两种持有对照沿用 100 份整手、保护限价和相同手续费，在资金入账的交易日撮合，未用购买预算"
        "结转到下次买入日。现金对照无利息。持有对照中的分红作为现金入账。",
        "实际净盈利为最终资产减累计投入本金。净盈利比例以累计投入本金为分母。"
        "TWR 按每日现金流发生在开盘前计算，用前收净资产加当日追加作为当日收益的分母，再链式连乘。"
        "最大回撤由 TWR 单位净值计算，初始单位净值为 1。XIRR 按实际自然日和 365 天折现，"
        "使用初始投入、每次追加和期末资产。资金利用率为日末 ETF 市值占净资产的平均值。",
        "## 二、实验结果",
        "表 1、表 2 使用有完整半年和一年数据的 30 分钟周期，采用方式 C 展示资金增长。"
        "方式 C 是一年样本中的领先方式，属于样本内比较。均采用万分之 1.5、无最低佣金。金额单位为元。",
        "### 表 1 半年资金增长",
        growth(half),
        "### 表 2 一年资金增长",
        growth(year),
        "### 表 3 交易份额调整方式",
        "30 分钟，括号内为时间加权收益率。",
        table(["期间", "每月追加", "固定 100 份", "累计本金调整", "净资产调整"],
              ((WINDOWS[label], number(c), *(f"{money(r.net_profit)}（{pct(r.twr)}）" for r in
                [base_rows.loc[(label, c, kind)] for kind in GRID]))
               for label in ("half_30m", "year_30m") for c in MONTHLY)),
        "### 表 4 网格与普通 ETF 定投",
        "30 分钟，网格使用方式 C。",
        table(["期间", "每月追加", "普通定投盈利", "网格盈利", "网格超额盈利"],
              ((WINDOWS[r.dataset], number(r.monthly_contribution),
                money(r.net_profit - r.excess_profit_vs_etf_dca), money(r.net_profit),
                money(r.excess_profit_vs_etf_dca)) for r in equity.itertuples())),
        "### 表 5 手续费敏感性",
        "30 分钟，最低佣金情景的费率均为万分之 1.5。以下为模拟收费。",
        table(["期间", "份额方式", "每月追加", "零手续费", "无最低", "最低 0.1 元", "最低 1 元", "最低 5 元"],
              ((WINDOWS[label], METHODS[kind], number(c),
                *(money(fees.loc[(label, kind, c, bps, minimum)]) for bps, minimum in FEES))
               for label in ("half_30m", "year_30m") for kind in GRID for c in MONTHLY)),
        "### 表 6 逐月资金增长",
        "30 分钟一年，方式 C。首行把初始 5,000 元计入累计本金。新增本金列记录建仓后的追加，"
        "当月投资盈利等于本月资产变化减去本月追加。",
    ]
    for capital in (1000, 2000):
        eid = yearly.at[capital, "experiment_id"]
        sections += [
            f"#### 每月追加 {number(capital)} 元",
            table(["月份", "新增本金", "累计本金", "月末资产", "当月投资盈利", "累计投资盈利", "每格份额"],
                  ((r.month, number(r.new_principal), number(r.total_principal), money(r.end_asset),
                    money(r.investment_pnl), money(r.cumulative_investment_pnl), number(r.grid_qty))
                   for r in months[months.experiment_id.eq(eid)].itertuples())),
        ]
    sections += [
        "### 表 7 六个窗口和全部方式",
        "基准费率。投入本金相同的账户可用净盈利直接比较，TWR 用于衡量剔除充值后的投资表现。",
        table(["窗口", "每月追加", "策略", "累计本金", "期末资产", "净盈利", "TWR", "XIRR", "最大回撤", "期末每格"],
              ((WINDOWS[r.dataset], number(r.monthly_contribution), METHODS[r.strategy], number(r.total_principal),
                money(r.final_asset), money(r.net_profit), pct(r.twr), pct(r.xirr), pct(r.max_drawdown),
                number(r.end_grid_qty) if r.strategy in GRID else "—") for r in base.itertuples())),
        "## 三、结论",
        f"30 分钟一年，方式 C 的 1,000 元月追加账户期末为 {money(yearly.at[1000, 'final_asset'])} 元，"
        f"其中投入 {number(yearly.at[1000, 'total_principal'])} 元、盈利 {money(yearly.at[1000, 'net_profit'])} 元。"
        f"2,000 元月追加账户期末为 {money(yearly.at[2000, 'final_asset'])} 元，"
        f"其中投入 {number(yearly.at[2000, 'total_principal'])} 元、盈利 {money(yearly.at[2000, 'net_profit'])} 元。",
        "一年两个周期、三个追加档位，方式 C 的净盈利与 TWR 均居首。30 分钟半年，B 和 C 在两个"
        "有追加档位的结果相同。固定 100 份的一年实验中，1,000 元与 2,000 元档的成交路径和净盈利相同，"
        "更多追加资金留在现金中。动态仓位提高了一年样本的净盈利，也增加了两个追加账户的回撤。",
        f"基准费率下，{int((grid.excess_profit_vs_etf_dca > 0).sum())} 组网格的净盈利、"
        f"{int((grid.excess_twr_vs_etf_dca > 0).sum())} 组网格的 TWR 高于同窗口、同追加的普通 ETF 定投。"
        "该样本中普通定投承受了更高的 ETF 敞口，结果受市场路径影响。",
        f"最低佣金仍影响小额、频繁交易。30 分钟一年，方式 C 在每月追加 1,000 元时，"
        f"最低 1 元后的净盈利为 {money(fees.loc[('year_30m', 'equity', 1000, 1.5, 1)])} 元。"
        f"每月追加 2,000 元时为 {money(fees.loc[('year_30m', 'equity', 2000, 1.5, 1)])} 元。"
        "两档追加在最低 5 元时均转亏。相同费率场景下，扩大单笔份额能摊薄固定佣金，影响仍取决于单笔成交金额。",
        "## 四、审计与复现",
        "既有独立账本审计逐事件复算成交、佣金、现金、可售份额、分红与日末净资产。新增审计使用每月首个交易日"
        "核对充值与份额调整，并按单位净值发放新增份额，独立复算 TWR 和回撤。XIRR 通过独立折现净现值校验。",
        f"全部 {len(audit)} 个账户通过。与 Phase 7 的 5,000 元无追加基准核对 48 项，"
        f"最大绝对差 {reference.absolute_error.max():.3g} 元或对应指标单位。",
        "从项目根目录复跑",
        "```powershell\nuv run --locked --python 3.11 python -m etfquant.execution.phase8_monthly_contribution\n"
        "uv run --locked --python 3.11 python -m etfquant.execution.phase8_report\n```",
        "数据存于 `results/phase8_monthly_contribution/`。用 `experiment_id` 连接汇总、日账本、"
        "月度资金、充值、份额调整、订单、成交和审计。清单记录覆盖、输入快照和产物 SHA-256。",
        "历史回放只反映该样本和基准撮合条件。定投带来的资产增加包含自己的追加本金，历史投资收益无法保证未来表现。",
    ]
    REPORT.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate()
