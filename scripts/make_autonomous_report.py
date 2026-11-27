"""Render the Chinese Phase 3 report from the frozen experiment artifacts."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT=Path("results/phase3")
DEST=Path("docs/reports/PHASE_3_AUTONOMOUS_TRADING_REPORT.md")
NAMES={"ma":"双均线","rsi":"RSI","bands":"布林带","macd":"MACD","ppo":"PPO",
       "etf":"沪深300 ETF 持有","equal":"合格 ETF 等权","dual":"原双动量",
       "minvar":"原最小方差","hrp":"原 HRP","cash":"现金"}


def read(name):
    return pd.read_csv(OUT/name,low_memory=False)


def pct(x):
    return f"{x:.2%}" if pd.notna(x) else "—"


def num(x):
    return f"{x:,.2f}" if pd.notna(x) else "—"


def tab(df):
    return df.to_markdown(index=False,disable_numparse=True)


def leaderboard(frame):
    return tab(pd.DataFrame({"模型":frame.model.map(NAMES),"初始本金":frame.initial_cash.map(num),
      "最终资产":frame.final_nav.map(num),"净盈利":frame.profit.map(num),"累计收益率":frame.cumulative.map(pct),
      "最大回撤":frame.max_drawdown.map(pct),"夏普比率":frame.sharpe.map(num),
      "交易次数":frame.trades,"总手续费":frame.commission.map(num)}))


def main():
    a,b=read("leaderboard_A.csv"),read("leaderboard_B.csv")
    summary=read("summary.csv")
    freeze=json.loads((OUT/"freeze.json").read_text(encoding="utf-8"))
    pre=pd.read_csv(OUT/"technical_validation.csv")
    audit=read("audit.csv")
    check=pd.read_csv(OUT/"ppo_validation.csv")
    holdout=summary[summary.experiment.eq("B")]
    bas=summary[summary.scenario.eq("base") & ~summary.model.isin(a.model)]
    old=read("daily_baselines.csv")
    comp=bas.merge(old[["experiment","model","final_nav"]],on=["experiment","model"],
                  how="left",suffixes=("_5min","_daily"))
    controls=tab(pd.DataFrame({"实验":comp.experiment,"基准":comp.model.map(NAMES),
                               "同口径五分钟末值":comp.final_nav_5min.map(num),
                               "原日线执行末值":comp.final_nav_daily.map(num),
                               "五分钟累计收益":comp.cumulative.map(pct)}))
    compare=read("excess.csv")
    exc=compare[compare.experiment.eq("B")].pivot(index="model",columns="benchmark",values="excess")
    exc=exc.rename(index=NAMES,columns=NAMES).apply(lambda c:c.map(pct))
    exc=tab(exc.rename_axis("策略").reset_index())
    sens=holdout[holdout.model.isin(b.model)].pivot(index="scenario",columns="model",values="cumulative")
    sens=tab(sens.rename(columns=NAMES).apply(lambda c:c.map(pct)).rename_axis("情景").reset_index())
    capped=holdout[holdout.scenario.eq("cap25")].set_index("model")
    cap=tab(pd.DataFrame({"模型":b.model.map(NAMES), "主实验峰值单券权重":b.max_single_weight.map(pct),
                         "单券目标25%后峰值权重":b.model.map(capped.max_single_weight).map(pct),
                         "主实验平均日末现金权重":b.average_cash_weight.map(pct),
                         "单券目标25%后累计收益":b.model.map(capped.cumulative).map(pct)}))
    fee=tab(pd.DataFrame({"模型":b.model.map(NAMES),"佣金":b.commission.map(num),"滑点":b.slippage.map(num),
                         "总成本":b.trading_cost.map(num),"同一成交加回成本后盈亏":b.pre_cost_same_fills.map(num)}))
    selected=pre[pre.block.eq("final_validation")&pre.selected].copy()
    calibrated=tab(pd.DataFrame({"模型":selected.model.map(NAMES),"冻结参数":selected.params,
                                "验证期末值":selected.nav.map(num),"验证期回撤":selected.drawdown.map(pct)}))
    ppo=read("ppo_splits.csv")
    ppo_s=tab(pd.DataFrame({"区间":ppo.experiment,"期末":ppo.final_nav.map(num),"累计":ppo.cumulative.map(pct),
                            "回撤":ppo.max_drawdown.map(pct),"成交笔数":ppo.trades}))
    regime=read("regimes.csv")
    table_regime=regime[regime.experiment.eq("B")&regime.model.isin(b.model)].pivot(
        index="model",columns="regime",values="mean")
    table_regime=tab(table_regime.rename(index=NAMES).apply(lambda c:c.map(pct)).rename_axis("模型").reset_index())
    examples=json.loads((OUT/"figure_examples.json").read_text(encoding="utf-8"))
    cases="\n\n".join(f"![{r['experiment']} {NAMES[r['model']]} {r['code']} {r['day']}]"
           f"(../../results/phase3/figures/real_candles_{r['model']}.png)" for r in examples)
    action=read("action_distribution.csv")
    raw=action[action.experiment.eq("B")&action.action.str.startswith("action_")].sort_values("count",ascending=False)
    dominant=raw.iloc[0]
    aid=int(dominant.action.split("_")[-1])
    names_codes=sorted(pd.read_csv("configs/universe.csv",dtype={"code":str}).code)
    act=("保留原目标" if aid==0 else "清仓目标" if aid==1 else
         names_codes[(aid-2)//5]+"目标权重"+str(((aid-2)%5)*25)+"%")
    p=b[b.model.eq("ppo")].iloc[0]
    best_a,best_b=a.iloc[0],b.iloc[0]
    profile={r.model:r.cumulative for r in bas[bas.experiment.eq("B")].itertuples(index=False)}
    beats=[NAMES[k] for k in b[b.cumulative>profile["etf"]+1e-10].model]
    beat_cash=[NAMES[k] for k in b[b.cumulative>1e-10].model]
    old_b=old[old.experiment.eq("B")].sort_values("final_nav",ascending=False).iloc[0]
    monthly=bas[bas.experiment.eq("B") & bas.model.isin(["equal","dual","minvar","hrp"])].sort_values(
        "final_nav",ascending=False).iloc[0]
    weights=json.loads(Path("models/phase3/frozen_manifest.json").read_text(encoding="utf-8"))
    for rec in [*weights["main"],*weights["walk"].values()]:
        assert sha256(Path(f"models/phase3/{rec['key']}.zip").read_bytes()).hexdigest()==rec["sha256"]
    active = b[b.trades.gt(0)].iloc[0] if b.trades.gt(0).any() else None
    active_sentence = (
        f"实际交易的模型中，{NAMES[active.model]} 亏损最少，为 {num(active.profit)} 元。"
        f"同一组成交加回已计费用后盈亏为 {num(active.pre_cost_same_fills)} 元，"
        f"实际扣除佣金和模拟滑点 {num(active.trading_cost)} 元。"
        if active is not None else "测试期间没有模型成交。"
    )
    text=f"""# Phase 3 中国 ETF 五分钟自主量化比赛

## 半年探索榜 A

**{a["first"].iloc[0]} 至 {a["last"].iloc[0]}**，{a.sessions.iloc[0]} 个交易日。回放前 100,000 元，连续估值，期末持仓按最后可见收盘价计价。

{leaderboard(a)}

## 冻结后留出比赛榜 B

**{b["first"].iloc[0]} 至 {b["last"].iloc[0]}**，{b.sessions.iloc[0]} 个交易日。各模型独立以新账户的 100,000 元启动，10 月前的成交与盈亏没有带入。结果属于历史内部留出。

{leaderboard(b)}

## 1. 结果解读

- 半年探索中，{NAMES[best_a.model]} 在五个模型中期末资产最高，为 **{num(best_a.final_nav)} 元**，净盈亏 **{num(best_a.profit)} 元**。留出中，{NAMES[best_b.model]} 第一，期末 **{num(best_b.final_nav)} 元**，净盈亏 **{num(best_b.profit)} 元**。留出有正收益的模型为 **{"、".join(beat_cash) if beat_cash else "无"}**。
- 留出跑赢沪深300 ETF 持有的模型为 **{"、".join(beats) if beats else "无"}**。现金收益为 0，比较现金和月频组合后，才可判断相对收益的含义。
- 留出 PPO 发出了 {int(raw["count"].sum())} 个自主动作，最常见动作为 **{act}**，占 {pct(dominant["count"]/raw["count"].sum())}。实际成交 {int(p.trades)} 笔，日末平均现金权重 {pct(p.average_cash_weight)}。训练后的低风险仓位是该检查点的实验结果。风险敞口为零时，0 收益与现金基准持平，夏普因收益序列无波动而留空。
- 留出原日线执行对照中，期末最高的是 **{NAMES[old_b.model]} {num(old_b.final_nav)} 元**。使用相同分钟执行的月频基准中，最高的是 **{NAMES[monthly.model]} {num(monthly.final_nav)} 元**。两组排名同时保留，以检验分钟信号和改变执行频率产生的差异。

## 2. 共同数据、执行和账户

使用本地 Phase 2 的 25 只 ETF、147,720 根未复权五分钟 K 线，校验输入 SHA-256。现金和持仓只在比赛开始初始化。信号使用除权累积因子连续化后的价格样本，现金与份额使用真实报价和分红拆并账本。无成交时用最近可得价格或除权昨收做估值，保留暂停交易的空时段。

每个决策时刻只能读取已结束的 K 线。第一根订单可参考上一交易日收盘，行情下一根的开高低收和成交量在提交后才交给撮合器。资金和份额冻结、成交量容量、涨跌停、T+0/T+1、撤单和过期复用 Phase 2。默认佣金 3 bp、每张子单最低 5 元、模拟主动滑点 5 bp，100 份为一手。目标使用提交前估值换算份额，允许留现金。目标调整后，未完成份额可按规则延续到下一根或下一交易日。已完成目标的持有动作不会按价格漂移自动补仓。成交量、盘口和订单价格滑点为已声明的 K 线近似。

最大回撤按全部分钟估值，包含初始本金。夏普和年化收益使用日收益与 252 交易日，零息现金。盈亏交易比例以已卖出逐笔成交为分母，FIFO 计入买卖佣金和已分配现金分红。平均持仓时间按卖出的份额加权，使用真实时钟时间，包括闭市间隔。期末仍持有的头寸按市值列账。换手和累计成本定义见 Phase 1 口径与 CSV 字段。[方法说明](../methodology/model_and_execution.md) · [完整指标](../../results/phase3/summary.csv)

## 3. 信号、训练与冻结

双均线按短长均线相对强度筛选，低于退出带卖出。RSI 使用 Wilder 型平滑和短期反弹确认，离开超卖区间后择机进入。布林带同时比较回归和突破。MACD 使用 DIF、DEA 和柱状强度确认趋势。新仓按评分排序，每个模型的持仓槽位和信号确认参数随候选固定。持仓有约 2.5% 的成本止损检查。新仓之间有六个 bar 的冷却。传统模型只在验证集选最终参数。

{calibrated}

探索 A 在最初两个自然月使用预设技术参数，PPO 在形成第一个历史训练折前持有现金。7、8、9 月对传统参数做此前十个交易日的前推选择，对 PPO 使用此前训练加五日验证。每个当月检查点的验证截止日期早于启用日。10 月之后沿用只经 9 月验证的最终规格。正式比赛不回填此前生成的订单，也不把训练期收益带入 10 月。

新 PPO 使用 {weights["sb3"]} 版 Stable-Baselines3。状态含完成后的 K 线实体和区间、尾部收益与成交量、技术指标、市场宽度和方向、各 ETF 仓位/可卖份额/持仓成本、现金、净值及最近 48 步的回撤。127 个离散动作包括持有、现金以及任选一个 ETF 将目标设为 0%、25%、50%、75% 或 100%，其余持仓保留在可用预算内。训练和冻结回放每 3 个 bar 允许一个新 PPO 决策，其余步继续真实 5 分钟撮合。训练奖励为扣费后账户对数净值变化，以 bp 表示，再扣按成交金额归一化的换手罚分。参考 FinRL 的多资产状态与账户式奖励及 Qlib 的数据和训练分层。本阶段独立训练的权重与 Phase 2B 的订单完成模型不同。 [FinRL](https://github.com/AI4Finance-Foundation/FinRL) · [Qlib](https://github.com/microsoft/qlib) · [SB3 PPO](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/ppo.html)

全部训练记录共 **{int(check.steps.sum()):,}** 个环境步骤。最终检查点为 **{weights['chosen']['key']}**，9 月验证末值 **{num(weights['chosen']['val_nav'])} 元**。同一罚分的另一随机种子单独作为诊断。测试之前已确定最终权重，回放校验检查点散列及训练步数。训练小回合从训练集取连续会话独立采样，正式 A/B 账户不存在小回合重置。

{ppo_s}

[技术参数轨迹](../../results/phase3/technical_validation.csv) · [PPO 训练日志](../../results/phase3/ppo_training.csv) · [PPO 验证](../../results/phase3/ppo_validation.csv) · [冻结权重与散列](../../models/phase3/frozen_manifest.json)

## 4. 市场对照组、成本与稳健性

{controls}

等权控制在符合历史上市年龄、成交和流动性门槛的 ETF 中月频重配。原双动量、最小方差、HRP 直接复用 Phase 1 月频模型和 E 组历史筛选。为保持旧引擎原始行为，右侧日线等权对照继续使用 E 组的去重及最多二十个指数限制，与分钟前述等权的合资格数可能不同。沪深300 ETF 持有与现金用于简单对照。

### 留出相对基准超额

{exc}

### 留出交易成本与单券集中度

{active_sentence}

{fee}

“加回成本”是在既有成交上分解盈亏。零成本反事实另从头回放，因此资金、下单和期末仓位可以随成本变化而不同。仓位场景限制的是下单目标，实际权重会随价格漂移。

{cap}

### 配置、撮合、费用、滑点及种子

{sens}

固定限价在目标创建时以事前参考价偏移，限价子单到期后允许重挂。动态限价随已完成 bar、剩余交易和尝试次数改变，第四次尝试可按 Phase 2 使用主动限价。乐观、基准和保守模式调用同一撮合器，变化项是已有假设配置。费用和滑点分别替换，不向单个模型额外开特例。替代投资池沿用国内宽基、黄金和国债的 C 组资格。市场状态按上一交易日已可见的 48 根市场平均收益分组，+/-0.3% 为分界，下表是测试日均收益。场景只检验冻结模型的敏感性。

{table_regime}

## 5. 可视化及逐笔记录

![半年净值与基准](../../results/phase3/figures/cumulative_A.png)

![留出净值与基准](../../results/phase3/figures/cumulative_B.png)

![半年资产与盈亏](../../results/phase3/figures/assets_and_profit_A.png)

![留出资产与盈亏](../../results/phase3/figures/assets_and_profit_B.png)

[最大回撤与风险收益](../../results/phase3/figures/drawdown_and_risk_B.png) · [每日收益](../../results/phase3/figures/daily_returns_B.png) · [半年月收益](../../results/phase3/figures/monthly_heatmap_A.png) · [留出月收益](../../results/phase3/figures/monthly_heatmap_B.png) · [费用](../../results/phase3/figures/trading_cost_B.png) · [ETF 权重](../../results/phase3/figures/etf_weights_B.png) · [现金及 ETF 市值](../../results/phase3/figures/cash_and_etf_assets_B.png)

{cases}

![PPO 真实训练奖励](../../results/phase3/figures/ppo_rewards.png)

![PPO 动作与时间分区表现](../../results/phase3/figures/ppo_actions_and_splits.png)

[订单](../../results/phase3/orders.csv.gz) · [成交](../../results/phase3/fills.csv.gz) · [决策](../../results/phase3/decisions.csv.gz) · [事件](../../results/phase3/events.csv.gz) · [持仓](../../results/phase3/positions.csv.gz) · [每日资产](../../results/phase3/daily.csv)

## 6. 独立验证与限制

独立审计对 **{len(audit)}** 个主实验与稳健性账户复算了 **{int(audit.fills.sum()):,}** 笔成交，检查状态转换、订单与行情时点、容量、T+1、订单费用、余额、份额与连续资产。最大日末净值复算差为 **{audit.maximum_nav_residual.max():.2e} 元**。测试覆写未来 K 线，确认首单参数不变，并验证 T+1 跨日、拆并分红和训练边界。正式回放单账户的起资没有盘中、跨日、月度重置。 [审计结果](../../results/phase3/audit.csv)

留出只有 {b.sessions.iloc[0]} 个交易日，且这段数据曾用于阶段性研究。年化和风险指标对市场状态敏感。K 线无法还原盘口队列、真实冲击与成交先后，主动和限价结果均依赖成交近似。少数 ETF 有晚开盘或停牌，期间只能按已知价格估值。训练覆盖单一历史区间，验证选择偏好短期终值，在不同种子、费用和个股集中度下不必稳定。研究没有连接真实账户。 [复现入口](../../README.md)
"""
    DEST.write_text(text,encoding="utf-8")
    print(DEST)


if __name__=="__main__":
    main()
