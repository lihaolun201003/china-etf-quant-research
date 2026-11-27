"""Write Phase 2B report from the saved task, training, audit and test artifacts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from etfquant.execution.paired import NAMES

ROOT = Path("results/phase2b")
DEST = Path("docs/reports/PHASE_2B_EXECUTION_COMPARISON.md")
QLIB = "https://github.com/microsoft/qlib/blob/54355232463878d2eebb91fe0ee5fa7fa1f5976c"
VNPY = "https://github.com/vnpy/vnpy_algotrading/blob/bee959dc464749f7cce66e766249ccdbb2d4869a"


def data(name):
    return pd.read_csv(ROOT / (name + ".csv"), dtype={"model": str, "code": str}, low_memory=False)


def metadata(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


def pct(x):
    return f"{x:.2%}" if pd.notna(x) else "—"


def num(x):
    return f"{x:,.2f}" if pd.notna(x) else "—"


def table(frame, rates=(), decimals=()):
    copied = frame.copy()
    for f in rates:
        copied[f] = copied[f].map(pct)
    for f in decimals:
        copied[f] = copied[f].map(num)
    return copied.to_markdown(index=False, disable_numparse=True)


def names(frame, index="model"):
    return frame.rename(index=NAMES).rename_axis(index).reset_index()


def main():
    s, tested, tasks = data("summary"), data("test_results"), data("tasks")
    base = s[s["mode"].eq("base")].set_index("model")
    ppo = metadata("ppo_selected")
    manifest = metadata("manifest")
    variations = data("parameter_validation")
    audit = data("independent_audit")
    ci = data("paired_vs_immediate").set_index("model")
    ppo_steps = data("ppo_validation_checkpoints").groupby("candidate").timesteps.max().sum()
    test = tested[tested["mode"].eq("base")]
    displayed = names(base[["mean_completion", "child_fill_rate", "mean_execution_cost",
                           "mean_shortfall_cny", "mean_is_bps", "mean_score_bps"]], "模型").rename(columns={
        "mean_completion": "母单完成率", "child_fill_rate": "子单成交率",
        "mean_execution_cost": "执行成本 元", "mean_shortfall_cny": "执行缺口 元",
        "mean_is_bps": "执行缺口 bp", "mean_score_bps": "完成度调整得分 bp",
    })
    metrics = table(displayed, rates=list(displayed)[1:3], decimals=list(displayed)[3:])
    other = names(base[["mean_commission", "mean_arrival_slippage", "mean_opportunity_cost",
                       "mean_wait_minutes", "mean_children", "cancelled", "rejected",
                       "p95_cost", "max_cost", "p99_is_bps"]], "模型").rename(columns={
        "mean_commission": "佣金 元", "mean_arrival_slippage": "滑点 元",
        "mean_opportunity_cost": "机会成本 元", "mean_wait_minutes": "成交等待 分",
        "mean_children": "平均子单", "cancelled": "总撤单",
        "rejected": "总拒单", "p95_cost": "执行成本 P95 元", "max_cost": "最大执行成本 元",
        "p99_is_bps": "执行缺口 P99 bp",
    })
    detail = table(other, decimals=[x for x in other if x not in {"模型", "总撤单", "总拒单"}])
    variation = table(variations.assign(model=variations.model.map(NAMES)).drop(columns="validation_tasks"),
                      rates=["mean_completion"], decimals=["mean_score_bps", "mean_is_bps"])
    modes = s.pivot(index="model", columns="mode", values="mean_completion").reindex(
        columns=["optimistic", "base", "conservative"])
    scenario = table(names(modes, "模型"), rates=modes.columns)
    split_stats = data("ppo_split_summary")
    split_table = table(split_stats[["split", "tasks", "mean_completion", "mean_execution_cost",
                                     "mean_is_bps", "mean_score_bps"]],
                        rates=["mean_completion"], decimals=["mean_execution_cost", "mean_is_bps", "mean_score_bps"])
    prev = base.loc["00"]
    best = base.drop("00").mean_score_bps.idxmin()
    best_row = base.loc[best]
    comparison = ci.loc[best]
    ppo_choice = base.loc["05"]
    sizes = tasks.groupby("split").agg(tasks=("task_id", "size"), sessions=("date", "nunique"),
                                      start=("date", "min"), end=("date", "max"), codes=("code", "nunique"))
    task_tab = table(sizes.rename_axis("时间分区").reset_index())
    chosen = manifest["classics"]
    liq = data("by_condition")
    buckets = liq[liq.dimension.eq("liquidity_bucket") & liq["mode"].eq("base")]
    lowest = next(b for b in ("low", "mid", "high") if b in set(buckets.value))
    bottom = buckets[buckets.value.eq(lowest)]
    bucket_label = {"low": "低档", "mid": "中档", "high": "高档"}[lowest]
    low_best = bottom.loc[bottom.model.eq(best)].iloc[0]
    low_ref = bottom.loc[bottom.model.eq("00")].iloc[0]
    pairs = (test[test.model.eq("05")].merge(test[test.model.eq("00")], on="task_id", suffixes=("_p", "_i")))
    same = np.isclose(pairs.filled_p, pairs.filled_i) & np.isclose(pairs.is_bps_p, pairs.is_bps_i)
    actions = data("ppo_test_actions").query("mode == 'base'")
    all_q = actions.loc[actions.action.eq(5), "count"].sum() / actions["count"].sum()
    ex = metadata("examples")
    illustrations = []
    for key in ex:
        row = tasks.loc[tasks.task_id.eq(key)].iloc[0]
        side = "买入" if row.side == 1 else "卖出"
        illustrations.append(
            f"![{row.code} {row.date} {side} {row.minutes} 分钟]"
            f"(../../results/phase2b/figures/case_{key}.png)")
    cases = "\n\n".join(illustrations)
    excluded = data("excluded_tasks").groupby(["code", "reason"]).size()
    rejected_codes = "、".join(dict.fromkeys(excluded.index.get_level_values("code")))
    text = f"""# Phase 2B 五种交易执行模型对照

直接回放 Phase 2 的 **25 只 ETF、147,720 根真实 5 分钟 K 线**。各模型对同一母单使用独立的 100,000 元账户。五种模型和 Immediate 控制组六种方法都已完成，PPO 使用实际训练并在验证集上选出的检查点。

## 1. 母单、行情和时间边界

{task_tab}

每个时间分区预排 1,000 个任务。按 ETF、买卖方向、1 万／2.5 万／5 万／9 万元、15／30／60／120／240 分钟窗口分层。固定随机种子将各层分配到交易日和可用起点。只按提交时已结束的最后有成交分钟收盘或除权昨收换算整手数量。窗口用交易分钟计，午休不计入。完整交易日从 09:30 开始。{rejected_codes} 的 1 万元不足一手，按统一规则共排除 {manifest['excluded_tasks']} 个任务，没有为它们抬高目标金额或更换日期。卖出账户先按参考价记入隔夜可卖份额，其余资本为现金。

训练结束于 8 月 31 日，9 月用于选参，10–11 月只做最终比较。10 月 1 日至实际首个测试交易日的休市区间无任务。过去交易日的可见历史可为测试日 VWAP 提供曲线，冻结后的参数和网络权重没有更新。这半年价格曾在 Phase 2 研究中观察过，因此属于**历史内部留出**。

所有任务复用 Phase 2 的 OMS、涨跌停规则、事件时钟和撮合。主动委托采用同样的保护限价、100 份手数、3 bp 佣金、每子单最低 5 元及 5 bp 滑点。资金冻结、限价、撤挂、部分成交和过期走原有流程。主实验六种模型都只决定主动子单数量，因此未启用主动撤挂变体。缺失时段只推进时钟，停牌、零量和无可成交容量均不能产生模拟成交。

## 2. 源码核对与实现

- **TWAP** 复用 Phase 2 的等时目标。vn.py 的 `TwapAlgo` 按定时器将总量按间隔均分、按最小交易单位取整，更新前撤单。本实验采用 5 分钟事件与统一订单寿命。 [vn.py TWAP 源码]({VNPY}/vnpy_algotrading/algos/twap_algo.py)
- **VWAP** 复用历史日内量分布，将过去分布截取到对应窗口后归一化。选用最近 **{chosen['02']['vwap_days']}** 个完整交易日。当天历史不足时退回 TWAP。市场 VWAP 用实测金额及成交量计算，仅当各有量 bar 均有金额时标为真实。HLC3 成交量加权估计和不可用值独立保存。测试集有 {int(prev.exact_vwap_tasks)} 个真实金额窗口、{int(prev.proxy_vwap_tasks)} 个估算窗口，其余无成交量基准。
- **POV** 以已经结束的 K 线观察量释放累计任务，参数为 **{chosen['03']['pov_rate']:.2%}**。该参数决定委托量，同一 K 线的实际模拟成交仍受统一撮合容量限制。
- **Almgren–Chriss** 复用 Phase 2 的离散双曲正弦轨迹。剩余份额为 \( Q\sinh(\kappa(N-k))/\sinh(\kappa N) \)，\(\kappa=0\) 时回到等时分配。验证选中 **κ={chosen['04']['ac_kappa']:g}**。κ 为风险与冲击权衡的情景参数，成交仍按统一滑点，未对真实市场冲击做估计。 [原始论文](https://doi.org/10.21314/JOR.2001.041)
- **PPO** 核对了 Qlib 的官方 PPO 配置、`PPOPolicy` 包装、`FullHistoryStateInterpreter`、离散动作、奖励和数据载入。原例使用 Tianshou、按 tick 装载的原生特征/订单目录、30 分钟决策，并在动作解释器末步强制尝试余量。其简化与回测模拟器各有成交规则，直接替换会使 PPO 与传统算法使用不同账本。这里保留离散下单规模和仅可见行情状态的设计，使用 **{ppo['trainer']}** 的裁剪 PPO 核心，把输入接到 Phase 2 OMS 的 Gymnasium 适配器。模型观察剩余份额、时间、已发生的价格和成交量、事前流动性与资金余量。动作是剩余时间平均子单的 0、0.5、1、2、4 倍，或申请全部剩余份额。末步没有专属强制成交。 [Qlib 训练配置]({QLIB}/examples/rl_order_execution/exp_configs/train_ppo.yml) · [状态与动作]({QLIB}/qlib/rl/order_execution/interpreter.py) · [PPO 源码]({QLIB}/qlib/rl/order_execution/policy.py) · [奖励]({QLIB}/qlib/rl/order_execution/reward.py) · [模拟器]({QLIB}/qlib/rl/order_execution/simulator_simple.py) · [SB3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)

## 3. 训练与选参

两组 PPO 共运行 **{ppo_steps:,}** 次交互。选中候选 {ppo['candidate']}、种子 {ppo['seed']}、第 **{ppo['timesteps']:,}** 步。验证选择只用了事先固定的 {ppo['validation_tasks']} 个 9 月母单，完成度调整后得分为 {num(ppo['validation_score_bps'])} bp。报告下表另以全部任务评估同一检查点。训练中的逐笔奖励用真实模拟成交的方向性价格差和费用计算，终端对不利的未成交机会成本和未完成比例罚分。

{split_table}

TWAP 与 Immediate 无需选参。其余传统模型仅在 9 月验证集比较候选。所有最终结果使用冻结参数，撮合敏感性沿用同一个 PPO 检查点。

{variation}

[训练轨迹](../../results/phase2b/ppo_training_episodes.csv) · [验证检查点](../../results/phase2b/ppo_validation_checkpoints.csv) · [模型权重](../../results/phase2b/ppo_trained.zip)

![PPO 训练奖励和验证选择](../../results/phase2b/figures/ppo_training_rewards.png)

![PPO 时间分区对比](../../results/phase2b/figures/ppo_split_comparison.png)

## 4. 测试结果

同一批 **{manifest['valid_counts']['test']}** 个母单在六种执行方法、三种撮合假设下共跑完 **{manifest['test_runs']:,}** 次。无模型或有效任务运行缺失。母单完成率是逐任务份额比例的平均值。子单成交率分母是所有已提交子单。价格与等待的逐任务明细及按名义金额加权的完成率见原始结果。等待使用自提交至模拟成交的实际时钟时间，跨午休时包含休市时长。跨 ETF 均价宜按 ETF 分开解读。

{metrics}

{detail}

执行成本为佣金加相对成交 K 线开盘价的方向性价格差。滑点以各子单提交时最新可见价格为参考。执行缺口为相对母单到达价的已成交差额、佣金，以及未成交份额截至窗口最后有价时的机会成本。比较时还使用完成度调整得分，计入非负的未成交机会成本，并对未完成比例乘 120 bp 加罚。这样，故意闲置仓位不能用有利的未成交价格变动抵免费用。分 ETF、金额、方向、执行窗口、日内起点、事前流动性和撮合模式的指标见条件表。流动性使用前一交易日前 20 日的成交额中位数，5,000 万／5 亿元为固定档界。

### 结果解读

- 五种模型中，**{NAMES[best]}** 的平均完成度调整得分最低，为 **{num(best_row.mean_score_bps)} bp**。Immediate 控制组得分为 **{num(prev.mean_score_bps)} bp**。前者相对控制组按同日任务配对、交易日区块自助区间为 [{num(comparison.low_95)}, {num(comparison.high_95)}] bp。事前流动性最低的有样本档位是{bucket_label}，两者完成率分别为 {pct(low_best.mean_completion)} 和 {pct(low_ref.mean_completion)}。配对区间包含零时，这段历史不足以支持稳定优于控制组。
- PPO 完成率 **{pct(ppo_choice.mean_completion)}**，平均执行成本 **{num(ppo_choice.mean_execution_cost)} 元**。基准撮合下，{pct(same.mean())} 的母单与 Immediate 取得相同完成份额及近似相同执行缺口，主动决策中 {pct(all_q)} 的动作申请全部剩余份额。本次训练学到的策略基本复现了主动基准，尚未带来额外的执行改善。
- TWAP、VWAP 和 Almgren–Chriss 的拆单对照必须同时考虑每子单最低佣金、份额舍入及到期余量。POV 需要等到首根成交量公开，短窗口容易因缺少可用步骤未完成。成交容量较低或停牌后复牌的场景应看同一任务的三档结果。

{scenario}

[逐任务指标](../../results/phase2b/test_results.csv) · [按条件细分](../../results/phase2b/by_condition.csv) · [极端执行缺口](../../results/phase2b/worst_shortfalls.csv) · [配对比较](../../results/phase2b/paired_vs_immediate.csv)

![执行缺口](../../results/phase2b/figures/shortfall_comparison.png)

![成交率](../../results/phase2b/figures/completion_comparison.png)

![不同订单金额](../../results/phase2b/figures/cost_by_order_size.png)

![不同执行窗口](../../results/phase2b/figures/cost_completion_by_window.png)

![执行成本分布](../../results/phase2b/figures/execution_cost_distribution.png)

![三种撮合假设](../../results/phase2b/figures/matching_assumptions.png)

## 5. 同一母单的回放轨迹

示例由 ETF、买卖方向、50,000 元和窗口长度事先选定。每张图同时显示真实 K 线、五种模型及 Immediate 的模拟成交和累计执行进度。相同 bar 内的点横向错开以便查看，均按该 bar 收盘时刻记录。

{cases}

[逐笔订单](../../results/phase2b/orders.csv.gz) · [事件账本](../../results/phase2b/events.csv.gz) · [成交账本](../../results/phase2b/fills.csv.gz) · [示例轨迹](../../results/phase2b/example_paths.csv)

## 6. 核验与局限

独立审计检查了 {int(audit.tasks_audited.sum()):,} 次任务、{int(audit.orders.sum()):,} 笔子单、{int(audit.fills.sum()):,} 笔成交与 {int(audit.events.sum()):,} 条状态记录。检查订单时序、重复成交、过量、限价与涨跌停、T+1、资金余额、费用和成交后账本。最大现金复算差为 {audit.max_cash_error.max():.2e} 元。策略只有在提交订单后才读取对应 bar，PPO 环境拒绝训练集之外的任务，测试验证了未来 bar 的价格和成交量无法改变第一笔订单。 [独立审计](../../results/phase2b/independent_audit.csv)

5 分钟 K 线无法恢复盘口排队、主动成交的真实滑点和市场冲击。真实金额覆盖有限，估算 VWAP 与真实 VWAP 单列。卖出任务使用研究设定的隔夜持仓。交易任务有限且同一交易日相关，参数结论受此约束。Almgren–Chriss 的 κ 没有真实参数校准，PPO 没有使用 Qlib 官方示例的训练权重。数据与策略任务属于历史内部留出。 [复现入口](../../README.md)
"""
    DEST.write_text(text, encoding="utf-8")
    print(DEST)


if __name__ == "__main__":
    main()
