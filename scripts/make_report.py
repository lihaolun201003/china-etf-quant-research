"""Render the Chinese research report from the verified experiment artifacts."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path("docs/reports")
RESULTS = Path("results")
TABLES = RESULTS / "tables"
LABELS = {
    "00": "买入持有", "01": "等权", "02": "双均线", "03": "Faber",
    "04": "双动量", "05": "Markowitz 最小方差", "06": "风险平价",
    "07": "Black–Litterman", "08": "HRP", "cash": "零息现金",
    "inverse_vol": "逆波动率", "momentum_top3": "双动量 Top-3",
    "max_sharpe": "Markowitz 最大夏普", "bl_prior": "Black–Litterman 无观点",
    "etf300": "510300 买入持有", "stock_bond": "60/40 股债 ETF",
    "index300_price": "沪深300价格指数", "indexall_price": "中证全指价格指数",
}
CLASSIC = list(LABELS)[:9]


def read(name):
    return pd.read_csv(TABLES / f"{name}.csv", dtype={"model": str}, keep_default_na=True)


def table(data):
    return data.to_markdown(index=False, disable_numparse=True)


def pct(x):
    return f"{x:.2%}" if pd.notna(x) else "—"


def num(x):
    return f"{x:.2f}" if pd.notna(x) else "—"


def performance(frame):
    return table(pd.DataFrame({
        "模型": frame.model.map(LABELS), "累计": frame.cumulative.map(pct),
        "年化": frame.cagr.map(pct), "年化波动": frame.volatility.map(pct),
        "最大回撤": frame.max_drawdown.map(pct), "夏普": frame.sharpe.map(num),
        "超额": frame.excess_return.map(pct), "成交笔数": frame.trades,
        "成本（元）": frame.cost.map(num),
    }))


def sharpe_matrix(frame, key, order, models=CLASSIC):
    data = frame.pivot(index=key, columns="model", values="sharpe")
    data = data.reindex(index=order, columns=models).apply(lambda c: c.map(num)).rename(columns=LABELS)
    return table(data.rename_axis("场景").reset_index())


def write():
    quality = json.loads(Path("data/metadata/quality.json").read_text(encoding="utf-8"))
    manifest = json.loads((RESULTS / "experiment_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((RESULTS / "ledger_audit.json").read_text(encoding="utf-8"))
    assert manifest["quality"] == quality, "Rerun the experiment after rebuilding data"
    primary = read("primary_summary")
    core = primary[primary.model.isin(CLASSIC)]
    by_model = primary.set_index("model")
    tests = read("experiment_summary")
    wf = read("walk_forward")
    annual = read("annual_returns").set_index("date")
    annual.index = annual.index.str[:4]
    inference = read("multiple_comparisons").set_index("model")
    report_date = quality["research_last"]
    archive = next(x for x in quality["archive_coverage"] if x["kind"] == "ETF")
    profiles = quality.get("profile_coverage", {})
    research_audit = pd.read_csv("data/metadata/research_audit.csv", dtype={"code": str})
    action_total = int(research_audit.actions.sum())
    differences = int(research_audit.independent_close_disagreements.sum())
    gaps = int(research_audit.sessions_missing.sum())
    empty_volume = int(research_audit.zero_volume.sum())
    best = LABELS[core.loc[core.sharpe.idxmax(), "model"]]
    high_return = LABELS[core.loc[core.cumulative.idxmax(), "model"]]
    oos_sharpe = sharpe_matrix(tests[tests.family.eq("split")], "variant",
                              ["research", "validation", "forward"])
    all_pools = pd.concat([core.assign(variant="C"), tests[tests.family.eq("pool")]])
    pools = sharpe_matrix(all_pools, "variant", list("ABCDE"))
    frequencies = pd.concat([core.assign(variant="M"), tests[tests.family.eq("frequency")]])
    cost = pd.concat([core.assign(variant="1x"), tests[tests.family.eq("cost")]])
    wf["year"] = wf.first_session.str[:4]
    wf_table = (wf.pivot(index="model", columns="year", values="cagr")
                .reindex(["01", "02", "03", "04", "05", "06", "07", "08"])
                .rename(index=LABELS).apply(lambda x: x.map(pct)).rename_axis("模型").reset_index())
    parameter_grid = tests[tests.family.eq("parameters")]
    param_lines = []
    for code, group in parameter_grid.groupby("model"):
        span = pd.concat([group.sharpe, pd.Series([by_model.at[code, "sharpe"]])])
        param_lines.append({"模型": LABELS[code], "基准夏普": num(by_model.at[code, "sharpe"]),
                            "最低": num(span.min()), "最高": num(span.max()), "备选数": len(group)})
    inference_display = pd.DataFrame({
        "模型": inference.index.map(LABELS),
        "平均日主动收益 (bp)": inference.mean_active_daily.mul(10_000).map(num),
        "95% 区间 (bp)": [f"[{x:.2f}, {y:.2f}]" for x, y in zip(
            inference.ci_low_daily * 10_000, inference.ci_high_daily * 10_000)],
        "校正后 p": inference.p_max_adjusted.map(lambda x: f"{x:.3f}"),
    })
    bond = {}
    for model in ("05", "06", "08"):
        weights = pd.read_csv(TABLES / f"{model}_weights.csv")
        bond[model] = weights[["511010", "511260"]].sum(axis=1).mean()
    gross = by_model.at["04", "cumulative"]
    ledger_trades = sum(entry["trades_checked"] for entry in audit)
    ledger_max = max(entry["max_nav_residual_cny"] for entry in audit)
    paper = tests[tests.family.eq("split") & tests.variant.eq("forward")].set_index("model")
    wf_positive = wf.groupby("model").cagr.apply(lambda x: int(x.gt(0).sum()))
    annual_display = annual[["01", "04", "05", "06", "08"]].rename(columns=LABELS)
    annual_display = annual_display.apply(lambda x: x.map(pct)).rename_axis("年度").reset_index()
    data_only = ", ".join(quality["missing_fields"])
    first, last = list(core.iloc[0][["first_session", "last_session"]])
    text = f"""# 中国 ETF 经典模型统一对照研究

数据截至 **{report_date}**。主实验使用 C 组、月频、10 万元模拟本金。测试实际交易日为 **{first} 至 {last}**，窗口开始统一从现金起步。

## 1. 数据覆盖与质量

| 数据 | 覆盖 |
| --- | --- |
| 原始历史归档 | {quality['archive_files']:,} 个文件，{quality['archive_nonempty_codes']:,} 个代码有清洗后行情，{quality['archive_rows']:,} 行 |
| 归档内分类为 ETF | {archive['codes']:,} 只，{archive['rows']:,} 行，{str(archive['first'])[:10]} 至 {str(archive['last'])[:10]} |
| 交易研究样本 | {quality['research_codes']} 只代表 ETF，{quality['research_rows']:,} 行，{quality['research_first']} 至 {report_date} |
| 净值与溢价 | {profiles.get('nav_codes', 0)} 只、{profiles.get('nav_rows', 0):,} 条单位净值，{profiles.get('matched_premium_rows', 0):,} 条可匹配收盘的估算溢价 |
| 基金规模 | {profiles.get('aum_codes', 0)} 只、{profiles.get('aum_rows', 0):,} 条季度规模 |
| 官方披露补全 | {profiles.get('verified_listing_codes', 0)} 只核验了上市日，{profiles.get('verified_fee_codes', 0)} 只有已核验的费率公告 |
| 指数 | 沪深300和中证全指两条价格指数覆盖完整主测试期 |

归档有 {quality['archive_rejections']['error_file']} 个 OUTMESSAGE 文件和 {quality['archive_rejections']['rejected']:,} 条被排除的异常记录。归档有 {quality['archive_subtick_close']:,} 条收盘价的精度小于一厘，来源未交代复权定义。归档分类通过基金名称目录与证券代码核验，可疑代码保留候选标签，LOF 等其他基金单列。归档和成交研究使用独立价格口径。

成交研究采用新浪未复权行情，并以腾讯补缺。字段开盘、最高、最低、收盘、成交量和计算的收益指数完整度为 100%，成交额为 {quality['research_completeness']['amount']:.2%}。审计记录 {gaps} 个标的内交易日缺口、{empty_volume} 条零量行情、{action_total} 个已应用除权事件及 {differences} 个重叠日跨源收盘价差大于约一厘。2024-09-30 与 2024-10-08 四条超过 18% 的记录来自创业板和科创板样本，处于 20% 档位。无行情或零量日由交易模型拒绝成交。

未完整取得的字段包括 {data_only}。净值与规模的实际发布时间缺失，相关字段仅用于浏览。E 组在已验证候选中按历史流动性筛选，阵容会变化。退出产品、全量历史登记与基金历史跟踪标的尚缺完整覆盖，因而仍有样本选择与幸存者偏差。

详见[来源与许可证](../methodology/sources.md)、[质量 JSON](../../data/metadata/quality.json)和[逐基金审计](../../data/metadata/research_audit.csv)。

## 2. 样本外结果

{performance(core)}

{best} 的夏普最高，{high_return} 的累计收益最高（{pct(gross)}）。观察累计收益时需同时看回撤、换手、持仓集中度及年度分布。全模型的 Sortino、Calmar、信息比率、换手和回撤持续期见[主表](../../results/tables/primary_summary.csv)。

### 对照和市场基准

{performance(primary[~primary.model.isin(CLASSIC)])}

超额相对同期 ETF 等权计算。价格指数采用首日开盘点位归一化，股息口径与 ETF 组合有差异。风险平价和逆波动率具有不同的风险结果。Black–Litterman 的观点模型与无观点版本分别列示。

![样本外净值](../../results/figures/nav.png)

![样本外回撤](../../results/figures/drawdown.png)

![年度收益](../../results/figures/annual_returns.png)

![月度收益](../../results/figures/monthly_returns.png)

[收益与风险散点图](../../results/figures/return_risk.png) · [HRP 聚类树](../../results/figures/hrp_tree.png) · [均值方差有效前沿](../../results/figures/efficient_frontier.png)

## 3. 稳健性

### 市场阶段和分段

{table(annual_display)}

以下是冻结规格在 2010–2018 年研究段、2019–2021 年验证段和 2026 年前向保留段的夏普。前向段以现有行情回放，结果仍受期间较短与样本构造的限制。研究早期合格品种少，有些策略的实质持有期显著短于指标计算窗口。

{oos_sharpe}

### 五个投资池的夏普

{pools}

A、B 排除了组合中直接配置的黄金和债券；部分趋势模型仍按统一规则通过国债 ETF 使用防御额度。E 列的范围是有可用跟踪映射的已验证样本。C 组最小方差和 HRP 的强势结果对投资池构成敏感。

### 频率与成本

{sharpe_matrix(frequencies, 'variant', ['D', 'W', 'M'])}

{sharpe_matrix(cost, 'variant', ['0x', '1x', '2x'])}

成本倍数同时作用于佣金、最低佣金和滑点。日频与周频列使用与主实验相同的估计窗口和资产约束。Faber 仍以完整月末信号为输入，因此增加再平衡频率也检验重复使用同一月度信号的执行影响。

### 参数敏感性与 Walk-Forward

{table(pd.DataFrame(param_lines))}

每年仅以此前三个完整自然年选择候选参数，再重置资金回放下一年。下表为滚动测试的年化收益。选中参数可在[滚动测试](../../results/tables/walk_forward.csv)查询，各候选的先前区间成绩见[训练表](../../results/tables/walk_forward_training.csv)。

{table(wf_table)}

### 多重策略比较

{table(inference_display)}

以同步循环 20 日区块和 1,999 次抽样保留策略间相关性，检验 02–08 的平均日主动收益。最小的校正后 p 值为 {inference.p_max_adjusted.min():.3f}。在这里，主动收益证据不足以支持稳定超额。区间为逐策略区间，校正 p 值覆盖这七个主规格，探索过的参数、频率和投资池尚有额外的选择偏差。

## 4. 继续研究的模型

- **最小方差与 HRP。** 两者在各有四个年度的滚动测试中分别录得 {wf_positive['05']} 年及 {wf_positive['08']} 年正年化，C 组最大回撤分别为 {pct(by_model.at['05', 'max_drawdown'])} 和 {pct(by_model.at['08', 'max_drawdown'])}。主测试平均国债 ETF 权重分别为 {pct(bond['05'])} 和 {pct(bond['08'])}。优先做剔除债券、债券权重上限与久期冲击的对照，以分辨资产暴露和配置方法的贡献。
- **双动量。** C 组累计收益为 {pct(gross)}，最大回撤为 {pct(by_model.at['04','max_drawdown'])}，2026 年保留段回放累计 {pct(paper.at['04','cumulative'])}。值得比较市场阶段、单资产集中度和 Top-3 参数的影响。滚动参数选择与多重比较结果不足以确认长期有效。
- **风险平价。** 与逆波动率存在风险贡献和回撤差异。主实验平均国债配置为 {pct(bond['06'])}，表现随池构成改变。用风险贡献、有效持仓数和防御资产权重协同解读。

## 5. 审计及复现

主实验九类模型的成交、份额分红、现金及逐日净值由独立脚本复算。检查了 {ledger_trades:,} 笔成交，最大净值差为 {ledger_max:.2e} 元。测试覆盖下一期开盘、截断未来数据、首见交易与流动性排序、停牌、限价拒单、交易量容量、最低佣金、T+1 库存、拆并分红，以及各优化方法基本性质。`max_weight` 约束目标权重。实际开盘盘口、分红派付日、历史退市清算、完整交易规则变更仍有覆盖缺口。

[实验清单与输入哈希](../../results/experiment_manifest.json) · [账本验证](../../results/ledger_audit.json) · [全部固定对照](../../results/tables/experiment_summary.csv) · [日收益](../../results/tables/daily_returns.csv) · [成交目录](../../results/trades/) · [口径说明](../methodology/model_and_execution.md) · [运行入口](../../README.md)
"""
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "PHASE_1_CLASSICAL_MODELS_REPORT.md").write_text(text, encoding="utf-8")
    print(ROOT / "PHASE_1_CLASSICAL_MODELS_REPORT.md")


if __name__ == "__main__":
    write()
