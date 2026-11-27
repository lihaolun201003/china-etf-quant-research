# 来源、许可证与质量验证

## 行情和档案

- 原始归档采用 YuxuanXiu 的固定提交 `1befd61ca0df43f95a7d7f9b8f873db92fb0e3ee`，本地校验保存 SHA-256。仓库 README 声明采用 CC BY 4.0。项目保留来源署名。本地清洗统一日期列和字段名，识别 OUTMESSAGE 错误文件并隔离无效行情。归档没有可验证的复权定义。大量价格精度小于 0.001 元，与 README 中的三位小数描述不符。归档成交额仅在与独立未复权行情量价范围相容时用于回填。 [归档提交](https://github.com/YuxuanXiu/China-ETF-LOF-Daily-Market-Data/tree/1befd61ca0df43f95a7d7f9b8f873db92fb0e3ee) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- 研究行情主要来自新浪未复权 K 线。其余由腾讯未复权 K 线补齐，腾讯手数乘 100 后入库。腾讯也提供两条价格指数。新浪的后复权因子文件用来提取累计现金分红差和累计份额因子变化。对两源重叠收盘逐日比较，差异计入审计。开盘集合竞价盘口没有来源。 [新浪接口在 AKShare 中的实现](https://github.com/akfamily/akshare/blob/main/akshare/fund/fund_etf_sina.py) · [腾讯原始日线示例](https://web.ifzq.gtimg.cn/appstock/app/kline/kline?param=sh510300,day,2025-11-18,2026-11-27,750)
- AKShare 采用 MIT，使用其新浪 K 线解码器，并保留东方财富未复权历史接口作为腾讯行情抓取失败时的可选回退。直连东方财富 K 线曾发生 TLS 或超时，故主回放使用已经交叉检查的新浪和腾讯原始响应；增量保留供应商及日期窗口记录。第三方行情的再分发许可在本次调研中未确认，项目保存本地研究缓存。 [AKShare](https://github.com/akfamily/akshare) · [东方财富 ETF 接口实现](https://github.com/akfamily/akshare/blob/main/akshare/fund/fund_etf_em.py)
- 东方财富基金名称目录用于离线归类，基金概况提供单位净值及以亿元为单位的近期季度规模。时间字段为观测日期，披露时间保留空值。估算溢价只由同日场内收盘和可匹配单位净值计算，货币基金因计价口径差异未计算。基金概况字段不进入任何策略。 [基金概况示例](https://fund.eastmoney.com/510300.html)
- `a-share-data` 的主数据定位是股票快照，未发现可替代本项目的中国 ETF 逐产品复权及分红全量输入。GitHub 元数据未识别标准许可。CNEquity 采用 Apache-2.0，提供 A 股数据湖、时点字段与溯源结构，未用其数据替换已取得的基金日线和企业行为来源。 [a-share-data](https://github.com/noblechang/a-share-data) · [CNEquity](https://github.com/rootSunc/CNEquity)
- 规则参考上交所 ETF 交易常见问题、上交所跨境 ETF 回转交易通知，及深交所现行交易概览与 2020 年调升涨跌幅标的名单。上证交易日历由 `exchange-calendars` 提供并与入库日期交叉验证。 [上交所 ETF 交易问答](https://etf.sse.com.cn/fund/quertion/) · [上交所跨境规则变更](https://english.sse.com.cn/news/newsrelease/c/4947611.shtml) · [深交所交易概览](https://www.szse.cn/English/services/trading/tradOverview/) · [2020 年深交所基金名单](https://docs.static.szse.cn/www/aboutus/trends/news/W020200821764606607644.pdf)

- 样本中可取得的正式上市日与费率来源保存在 [已核验上市日](../../configs/verified_listings.csv) 与 [已核验费率](../../configs/verified_fees.csv)。518880 的上市日 T+0 依据基金管理人公告。费率列按披露日期保存，不回填未确认的历史期间。 [518880 回转交易](https://www.huaan.com.cn/news/2013-07-29/175178_1.shtml) · [510300 费率公告](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-11-24/510300_20261124_2XJH.pdf)

## 模型和架构参考

- 阅读原始模型定义及其输入口径。模型实现使用 NumPy、Pandas、SciPy 优化和聚类、scikit-learn Ledoit–Wolf。 [Faber 论文](https://mebfaber.com/wp-content/uploads/2016/05/SSRN-id962461.pdf) · [Antonacci 论文](https://doi.org/10.2139/SSRN.2042750) · [Markowitz 论文](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.1952.tb01525.x) · [Black–Litterman 论文](https://people.duke.edu/~charvey/Teaching/BA453_2006/Black_Litterman_Global_Portfolio_Optimization_1992.pdf) · [López de Prado 论文](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2708678) · [风险平价论文](https://ssrn.com/abstract=1271972)
- PyPortfolioOpt 的均值方差、Black–Litterman 和 HRP 模块采用 MIT。Riskfolio-Lib 提供更广泛的组合优化工具，采用 BSD-3-Clause。两者在本项目中作为方法参考。SciPy 与 scikit-learn 直接满足本研究的约束与估计需求，使账本和策略接口可独立验证。 [PyPortfolioOpt](https://github.com/PyPortfolio/PyPortfolioOpt) · [Riskfolio-Lib](https://github.com/dcajasn/Riskfolio-Lib)
- VectorBT 的事件记录与向量化矩阵、Qlib 的数据集与策略解耦、cn-ETF-backtest 的 ETF 轮动流程均作架构参考。VectorBT 仓库当前为 Apache 2.0 加 Commons Clause，Qlib 为 MIT，cn-ETF-backtest 未识别标准许可证。该项目的逐日交易引擎自行实现，以保存每个开盘批次的份额、现金和成交原因。 [VectorBT 许可](https://github.com/polakowo/vectorbt/blob/master/LICENSE.md) · [Qlib](https://github.com/microsoft/qlib) · [cn-ETF-backtest](https://github.com/ChaoyLin/cn-ETF-backtest)
