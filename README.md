# 中国 ETF 量化投资研究系统

用一套逐日交易和记账引擎，对中国场内 ETF 的九类经典策略做可复现的历史研究。仓库提供回测程序、2022–2025 年样本外实验结果、图表和交易审计。行情和数据库可用命令行在本地生成。

## 快速开始

从项目根目录运行。使用 Python 3.11，Windows 已验证。

```sh
uv sync --locked --extra test --python 3.11
uv run pytest -q
```

没有 uv 时，可使用 Python 3.11 虚拟环境并执行 `python -m pip install -e ".[test]"`。激活后使用下文命令时去掉 `uv run`。

## Phase 9 上证50 ETF 单标的多策略实验

[Phase 9 报告](docs/reports/PHASE_9_SINGLE_ETF_STRATEGIES_REPORT.md) · [按区间排名](results/phase9_single_etf_strategies/strategy_ranking.csv) · [样本外测试](results/phase9_single_etf_strategies/out_of_sample_results.csv) · [结果目录](results/phase9_single_etf_strategies/)

只回放 510050，对比固定网格、ATR 和百分比网格、海龟突破、再平衡、日线趋势、趋势过滤、状态切换及持有对照。沿用 Phase 7/8 的本地分钟行情与 DuckDB 原价日线快照，分别评估分钟留出区间、日线滚动样本外、费用压力和月度追加。

```powershell
uv run --locked --python 3.11 python -m etfquant.execution.phase9 --workers 12
uv run --locked --python 3.11 python -m etfquant.execution.phase9_report
```

## Phase 3 五分钟自主量化比赛

[Phase 3 完整报告](docs/reports/PHASE_3_AUTONOMOUS_TRADING_REPORT.md) · [半年探索榜](results/phase3/leaderboard_A.csv) · [留出比赛榜](results/phase3/leaderboard_B.csv) · [图表](results/phase3/figures/) · [PPO 权重](models/phase3/)

阶段复用已有分钟快照与日线库。每个正式账户从 100,000 元连续回放，不在盘中、跨日或跨月充值。新 PPO 模型按下一阶段净值变化训练，Phase 2B 的订单执行模型独立保留。

```sh
uv run --locked --with-requirements requirements-phase2b.txt python -m etfquant.autonomous.competition all
uv run --locked python scripts/make_autonomous_report.py
```

用 `evaluate` 可从已训练的冻结检查点重跑比赛和敏感性实验，用 `figures` 可单独重画图表。实验时间、仓位与训练设置见 [Phase 3 配置](configs/phase3.toml)。

## Phase 2B 独立母单对照

[Phase 2B 报告](docs/reports/PHASE_2B_EXECUTION_COMPARISON.md) · [模型汇总](results/phase2b/summary.csv) · [图表](results/phase2b/figures/)

Phase 2B 直接读取已有的 Phase 2 分钟快照和日线库。下列命令训练 PPO、在验证集选参、回放测试母单并输出图表。用 `evaluate` 可复用已保存的训练权重。

```sh
uv run --locked --with-requirements requirements-phase2b.txt python -m etfquant.execution.phase2b all
uv run --locked python scripts/make_execution_comparison_report.py
```

日期、订单和训练配置见 [Phase 2B 配置](configs/execution_2b.toml)。分钟数据保存在本地，不随仓库分发。

## Phase 2 五分钟执行研究

[Phase 2 研究报告](docs/reports/PHASE_2_EXECUTION_MODELS_REPORT.md)和[63 组实验结果](results/phase2/matrix.csv)可直接查看。图表、订单账本及数据质量核验见 [Phase 2 结果目录](results/phase2/)。

从项目根目录运行。Phase 2 使用 Phase 1 日线数据库生成信号。若本地尚无日线数据库，先执行本页下方的 `etf-research update`。

```sh
uv run python -m etfquant.execution.cli all
uv run python scripts/make_execution_report.py
```

`all` 获取分钟数据、校验、回放并绘图。复用已缓存的快照时可分别执行 `build`、`experiment` 和 `figures`。研究日期、撮合假设和算法参数见 [Phase 2 配置](configs/execution.toml)。供应商行情与本地 SQLite 账本快照存于 `data/minute/`。实验结果输出到 `results/phase2/`。

## 数据与实验

```sh
uv run etf-research build --end 2026-11-27
uv run etf-research experiment --workers 4
uv run python scripts/audit_results.py
uv run python scripts/make_report.py
uv run pytest -q
```

有 `data/raw` 时，`build` 会离线重建。净值、季度规模及少量核验披露可分别查询 `fund_nav`、`fund_aum`、`verified_listings` 和 `fund_fees`。首次获取数据或按指定截止日更新时，使用 `update`。它会复用已缓存的历史时间片，重新取得新的尾部时间片、因子和基金概况，并重建数据库。终止日期应放在当前已知交易日历内。供应商可能补录历史数据，需保留本地快照才能逐字节复用同一数据版本。

```sh
uv run etf-research update --end 2026-11-27 --akshare
uv run etf-research query "SELECT code, min(date), max(date), count(*) FROM bars GROUP BY code ORDER BY code"
uv run etf-research query "SELECT date, close, return_index FROM bars WHERE code='510300' ORDER BY date DESC LIMIT 10"
```

| 路径 | 内容 |
| --- | --- |
| [研究报告](docs/reports/PHASE_1_CLASSICAL_MODELS_REPORT.md) | 实际覆盖、样本外结果、稳健性和研究局限 |
| [模型与执行口径](docs/methodology/model_and_execution.md) | 策略、交易仿真、收益与时点定义 |
| [数据与开源来源](docs/methodology/sources.md) | 归档出处、接口验证、供应商和许可 |
| [实验配置](configs/experiment.toml) | 资金、成本、时间切分、流动性和统计种子 |
| [ETF 研究元数据](configs/universe.csv) | 代表性样本、跟踪指数和规则生效日 |
| [质量统计](data/metadata/quality.json) | 字段完整度、数据范围和来源 |
| [样本外主表](results/tables/primary_summary.csv) | 九类经典模型及基准指标 |
| [实验清单](results/experiment_manifest.json) | 配置、输入版本与 Parquet 校验值 |
| [交易核对](results/ledger_audit.json) | 逐日复算和成交约束检查 |

`archive_bars` 是全归档浏览层，`bars` 是清洗验证后用于成交研究的代表性样本。E 组在已验证子集内动态选基。历史退市与时点元数据的覆盖情况见报告。

加入策略时实现 `Signal(Context) -> pd.Series`，返回基金代码到目标权重的映射。注册模型后沿用 `Engine.run` 与现有指标计算。未来模型可在独立训练流程中构建信号，并通过同一接口回放。
