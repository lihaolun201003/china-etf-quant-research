# ETF 分红、利润转股与极值账户实验

研究对象为 510050 华夏上证50ETF 和 510300 华泰柏瑞沪深300ETF。主实验各用 10 万元独立回放，月度追加作为同现金流对照。三类账户是一个模拟组合内的资金池。

- [结果与对照](REPORT.md)
- [13 项研究结论](CONCLUSION.md)
- [成交、策略与统计规格](SPEC.md)
- [数据审计与分红来源](DATA_AUDIT.md)
- [验证结果与复核方法](VALIDATION.md)
- [极值模型与评价口径](extrema_method.md)
- [权证与 ETF 期权](options_research.md)
- [输入和产物清单](MANIFEST.json)

## 复现

从仓库根目录运行。使用 Python 3.11、根目录锁文件和本地行情快照，快照校验与恢复步骤见数据审计。日线、分钟原始网格、期权情景分别运行。

```powershell
uv sync --locked --extra test --python 3.11
uv run --locked --python 3.11 python -m phase2_dividend_accumulation_extrema.data_audit
uv run --locked --python 3.11 python -m phase2_dividend_accumulation_extrema.run --workers 8
uv run --locked --python 3.11 python -m phase2_dividend_accumulation_extrema.minute
uv run --locked --python 3.11 python -m phase2_dividend_accumulation_extrema.options
uv run --locked --python 3.11 python -m phase2_dividend_accumulation_extrema.rankings
uv run --locked --python 3.11 python -m phase2_dividend_accumulation_extrema.audit
uv run --locked --python 3.11 python -m pytest -q
uv run --locked --python 3.11 python -m phase2_dividend_accumulation_extrema.report
```

## 结果表

| 文件 | 内容 |
| --- | --- |
| [strategy_results.csv](strategy_results.csv) | 同区间日线实验、费用及本金，每行一个组合 |
| [dividend_history.csv](dividend_history.csv) · [dividend_annual.csv](dividend_annual.csv) | 公告日期、权益登记、除息、到账、事件价及年度分红率 |
| [dividend_strategy_results.csv](dividend_strategy_results.csv) | A0–A5 六种分红处理，含共同及上市以来区间 |
| [profit_reinvestment_results.csv](profit_reinvestment_results.csv) · [profit_ratio_stability.csv](profit_ratio_stability.csv) | 利润分配、初始配置、频率与固定/复利网格 |
| [extrema_detection_results.csv](extrema_detection_results.csv) | 各模型按时段、事后标签半窗及容差拆分 |
| [account_allocation_results.csv](account_allocation_results.csv) | 集中、分批、退出、账户配置与资金路线 |
| [capital_comparison.csv](capital_comparison.csv) · [monthly_investment_results.csv](monthly_investment_results.csv) | 本金、月度现金流、TWR 与 XIRR |
| [selection_train_validation.csv](selection_train_validation.csv) · [parameter_freeze.csv](parameter_freeze.csv) · [walk_forward_results.csv](walk_forward_results.csv) | 逐折训练、验证、冻结及两标的样本外 |
| [leaderboards.csv](leaderboards.csv) · [parameter_ranges.csv](parameter_ranges.csv) · [parameter_stability.csv](parameter_stability.csv) | 八种排名、参数分布及跨折表现 |
| [cost_sensitivity.csv](cost_sensitivity.csv) · [daily_matching_sensitivity.csv](daily_matching_sensitivity.csv) · [minute_benchmark_results.csv](minute_benchmark_results.csv) | 佣金、价位冲击、成交假设与分钟对照 |
| [start_date_results.csv](start_date_results.csv) · [market_regime_results.csv](market_regime_results.csv) · [annual_target_frequency.csv](annual_target_frequency.csv) | 起始日、市场环境及 15% 目标次数 |
| [daily_account_ledger.csv](daily_account_ledger.csv) · [independent_audit.csv](independent_audit.csv) | 代表策略逐日账本和独立复算 |
| [fill_journal.csv.gz](fill_journal.csv.gz) · [transfer_journal.csv.gz](transfer_journal.csv.gz) · [event_journal.csv.gz](event_journal.csv.gz) | 模拟成交、内部转移、权益及资金记录 |
| [compounding_scenarios.csv](compounding_scenarios.csv) · [options_theoretical_scenarios.csv](options_theoretical_scenarios.csv) | 固定收益率复利及定价模型情景 |

结果中的收益率为小数，金额以人民币元计，ETF 份额为整数。原始行情快照保存在本地忽略目录。
