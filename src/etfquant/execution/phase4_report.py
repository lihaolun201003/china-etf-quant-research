"""Check serialized Phase 4 artifacts and generate the Markdown research report."""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .phase4_grid import OUT


REPORT = Path("docs/reports/PHASE_4_GRID_TRADING_REPORT.md")
LABELS = {"A": "上证50 ETF", "B": "沪深300 ETF", "C": "双 ETF 各半"}


def require(condition, description):
    if not condition:
        raise ValueError(description)


def verify_exports(manifest, base, fees, matching, benchmarks):
    benchmark_count = len(benchmarks)
    require(len(base) == 300 and base.groupby("portfolio").size().eq(100).all(), "Base matrix coverage")
    for data, groups in ((fees, 7), (matching, 3)):
        require(len(data) == 300 * groups and data.groupby("scenario").size().eq(300).all()
                and data.groupby("parameter_id").size().eq(groups).all()
                and not data.experiment_id.duplicated().any(), "Scenario matrix coverage")
    all_cases = pd.concat([fees, matching[matching["mode"].ne("base")], benchmarks])
    ranking = pd.read_csv(OUT / "ranking.csv")
    require(set(ranking.experiment_id) == set(base.experiment_id) and ranking.final_asset.is_monotonic_decreasing,
            "Rank file coverage or order")
    audit = pd.read_csv(OUT / "audit.csv").query("sleeve == 'portfolio'").set_index("experiment_id")
    joined = all_cases.join(audit, on="experiment_id")
    require(len(audit) == len(all_cases) == manifest["audit_portfolio_count"] and audit.passed.all()
            and audit.errors.eq(0).all() and len(benchmarks) == manifest["benchmark_count"]
            and benchmark_count >= 19, "Audit coverage")
    for left, right in (("final_asset", "audited_final_asset"), ("end_cash", "audited_cash"),
                        ("end_shares", "audited_shares"), ("commission", "audited_fee"),
                        ("grid_pair_count", "audited_grid_pairs"), ("grid_pair_profit", "audited_grid_profit"),
                        ("fill_count", "fills")):
        require(np.allclose(joined[left], joined[right], atol=1e-6, rtol=0), f"Audit/summary mismatch: {left}")
    require(np.allclose(joined.final_asset, joined.end_cash + joined.end_etf_market_value, atol=1e-6, rtol=0)
            and np.allclose(joined.net_profit, joined.realized_pnl + joined.unrealized_pnl + joined.dividend_income,
                            atol=1e-6, rtol=0), "Asset or P&L reconciliation")
    month = pd.read_csv(OUT / "monthly_returns.csv")
    comp = month.assign(factor=1 + month.period_return).groupby("experiment_id").factor.agg(["count", "prod"])
    require(len(comp) == len(all_cases) and comp["count"].eq(7).all() and np.allclose(
        comp["prod"].reindex(all_cases.experiment_id) - 1, all_cases.cumulative_return, atol=1e-10, rtol=0),
        "Monthly compounding")
    with duckdb.connect() as db:
        db.execute("SET threads=4")
        for name, filename in (("daily", "daily_accounts.csv"), ("fills", "fills.csv.gz"),
                               ("orders", "orders.csv.gz")):
            path = (OUT / filename).as_posix()
            db.execute(f"CREATE TABLE {name} AS SELECT * FROM read_csv_auto('{path}')")
        require(db.execute("SELECT count(*) FROM daily").fetchone()[0] == len(all_cases) * manifest["data"]["sessions"],
                "Daily row count")
        counts = db.execute("""SELECT (SELECT count(*) FROM orders),
             (SELECT count(*) FROM fills), (SELECT count(*) FROM daily)""").fetchone()
        require(counts[:2] == (int(audit.orders.sum()), int(audit.fills.sum())), "Order/fill export row counts")
        invalid = db.execute("""
            SELECT COUNT(*) FROM fills f LEFT JOIN orders o USING (experiment_id, sleeve, order_id)
            WHERE o.order_id IS NULL OR o.code != f.code OR o.side != f.side
               OR o.submitted_at > f.bar_start OR o.signal_at > o.submitted_at OR f.at > o.expires_at
               OR f.at != f.bar_start + INTERVAL '5 minutes' OR f.side * (f.price - o.limit) > 1e-7
               OR f.qty <= 0 OR f.qty % 100 != 0 OR f.cash_after < -1e-7
        """).fetchone()[0]
        require(invalid == 0, "Serialized fill eligibility")
        duplicates = db.execute("""
            SELECT count(*) FROM (
                SELECT experiment_id, sleeve, order_id, bar_start
                FROM fills GROUP BY ALL HAVING count(*) > 1
                UNION ALL
                SELECT experiment_id, sleeve, order_id, NULL
                FROM orders GROUP BY ALL HAVING count(*) > 1
            )
        """).fetchone()[0]
        require(duplicates == 0, "Exported fill or order key duplicates")
        # Reconstruct every daily account from serialized fills without consulting the OMS.
        bad_slots = db.execute("""
            WITH change AS (
                SELECT experiment_id, CAST("at" AS DATE) AS trade_date,
                       SUM(-side * qty * price - commission) AS cash_change,
                       SUM(CASE WHEN sleeve=510050 THEN side * qty ELSE 0 END) AS a_change,
                       SUM(CASE WHEN sleeve=510300 THEN side * qty ELSE 0 END) AS b_change
                FROM fills GROUP BY ALL
            ), observed AS (
                SELECT d.*, 100000 + SUM(COALESCE(c.cash_change, 0)) OVER seq AS cash_ledger,
                       SUM(COALESCE(c.a_change, 0)) OVER seq AS a_ledger,
                       SUM(COALESCE(c.b_change, 0)) OVER seq AS b_ledger
                FROM daily d LEFT JOIN change c ON d.experiment_id=c.experiment_id AND d.date=c.trade_date
                WINDOW seq AS (PARTITION BY d.experiment_id ORDER BY d.date ROWS UNBOUNDED PRECEDING)
            )
            SELECT COUNT(*) FROM observed
            WHERE ABS(cash - cash_ledger) > 1e-6 OR COALESCE("510050_shares", 0) != a_ledger
               OR COALESCE("510300_shares", 0) != b_ledger OR ABS(cash+etf_market_value-asset) > 1e-6
        """).fetchone()[0]
        require(bad_slots == 0, "Serialized daily cash, inventory or NAV")
    return dict(orders=counts[0], fills=counts[1], daily=counts[2], audited=len(audit),
                max_error=float(audit.max_nav_error.max()))


def money(n):
    return f"{n:,.2f}"


def pct(n):
    return f"{n:.2%}"


def params(row):
    return f"{row.spacing:.2f} / {row.qty:,} / {row.weight:.0%}"


def render(base, fees, matching, benchmarks, counts):
    direct = benchmarks[benchmarks.kind.eq("direct_hold") & benchmarks.scenario.eq("base-0-0")].set_index("portfolio")
    base = base.sort_values(["final_asset", "parameter_id"], ascending=[False, True])
    best = base.groupby("portfolio", sort=True).head(1).set_index("portfolio").sort_index()
    top, bottom = base.iloc[0], base.iloc[-1]
    fee_best = fees[fees.parameter_id.isin(best.parameter_id)]
    differences = base.grid_pair_profit + base.unrealized_pnl
    offset = base.grid_pair_profit.gt(0) & base.unrealized_pnl.lt(0) & differences.le(0)
    doc = [
        "# Phase 4 ETF 机械网格交易实验",
        "",
        f"2026-05-28 至 2026-11-27。零手续费、基准撮合的 300 组中，10 万元最高变为 **{money(top.final_asset)} 元**，"
        f"最低为 **{money(bottom.final_asset)} 元**。金额单位为人民币元，收益率为账户累计收益率。",
        "",
    ]

    def table(title, columns, rows):
        doc.extend([f"## {title}", "", "| " + " | ".join(columns) + " |",
                    "| " + " | ".join("---" for _ in columns) + " |"])
        doc.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
        doc.append("")

    for i, (code, name) in enumerate(LABELS.items(), 1):
        table(f"表{i} {name}收益最高的 10 组",
              ["网格间距", "每格份额", "底仓比例", "最终资产", "净盈利", "网格利润", "持仓浮盈亏", "最大回撤", "成交次数"],
              [(f"{r.spacing:.2f}", r.qty, f"{r.weight:.0%}", money(r.final_asset), money(r.net_profit),
                money(r.grid_pair_profit), money(r.unrealized_pnl), pct(r.max_drawdown), r.fill_count)
               for r in base[base.portfolio.eq(code)].head(10).itertuples()])
    table("表4 三种投资组合最佳结果", ["投资组合", "初始本金", "最终资产", "净盈利", "累计收益率", "最大回撤"],
          [(LABELS[c], money(r.initial_cash), money(r.final_asset), money(r.net_profit),
            pct(r.cumulative_return), pct(r.max_drawdown)) for c, r in best.iterrows()])
    table("表5 直接持有与网格交易对照", ["ETF", "直接持有收益", "最佳网格收益", "超额收益"],
          [(LABELS[c], pct(direct.loc[c].cumulative_return), pct(r.cumulative_return),
            f"{100*r.excess_vs_direct_hold:+.2f} 个百分点") for c, r in best.iterrows()])
    table("同底仓对照及现金", ["组合", "最佳参数同底仓持有收益", "最佳网格相对同底仓超额"],
          [(LABELS[c], pct(r.same_weight_hold_return), f"{100*r.excess_vs_same_weight_hold:+.2f} 个百分点")
           for c, r in best.iterrows()] + [("全程现金", "0.00%", "—")])
    for minimum in (0, 5):
        pivot = fee_best[fee_best.minimum.eq(minimum)].pivot(index="portfolio", columns="bps", values="cumulative_return")
        table(f"表6 手续费对照（{'每笔最低 5 元' if minimum else '无最低佣金'}）",
              ["ETF", "网格参数（间距 / 份额 / 底仓）", "零手续费收益", "万1收益", "万1.5收益", "万2收益"],
              [(LABELS[c], params(r), pct(r.cumulative_return), *(pct(pivot.at[c, bps]) for bps in (1., 1.5, 2.)))
               for c, r in best.iterrows()])
    profitable = int(base.net_profit.gt(1e-6).sum())
    losing = int(base.net_profit.lt(-1e-6).sum())
    table("表7 整体实验统计", ["指标", "结果"], [
        ("总实验数量", len(base)), ("盈利实验数量", profitable), ("亏损实验数量", losing),
        ("持平实验数量", len(base) - profitable - losing), ("盈利实验占比", pct(profitable / len(base))),
        ("平均收益率", pct(base.cumulative_return.mean())), ("中位数收益率", pct(base.cumulative_return.median())),
        ("最高收益率", pct(top.cumulative_return)), ("最低收益率", pct(bottom.cumulative_return)),
        ("平均最大回撤", pct(base.max_drawdown.mean())),
        ("现金耗尽实验数量（任一子账户无法支付下一格）", int(base.cash_shortage_count.gt(0).sum())),
        ("现金余额实际为零（任一子账户）", int(base.cash_zero.sum())),
        ("底仓卖光实验数量（任一子账户）", int(base.sold_out.sum())),
        ("全部 ETF 份额为零实验数量", int(base.etf_positions_all_zero.sum())),
    ])
    table("撮合敏感性（固定基准最优参数）", ["ETF", "乐观", "基准", "保守"],
          [(LABELS[c], *(pct(matching.loc[matching.parameter_id.eq(r.parameter_id) & matching["mode"].eq(mode),
                                         "cumulative_return"].iloc[0])
                        for mode in ("optimistic", "base", "conservative"))) for c, r in best.iterrows()])
    paid = fees[fees.bps.gt(0)]
    table("各手续费情景的全部 300 组", ["费率（万分之）", "最低佣金", "盈利组数", "平均收益率"],
          [(bps, minimum, int(part.net_profit.gt(1e-6).sum()), pct(part.cumulative_return.mean()))
           for (minimum, bps), part in paid.groupby(["minimum", "bps"])])
    fixed_paid = fee_best[fee_best.bps.gt(0)]
    worst_paid = fixed_paid.cumulative_return.min()
    doc.extend([
        "## 结论", "",
        f"1. 最多 {money(top.final_asset)} 元。组合为 {LABELS[top.portfolio]}，参数为 {params(top)}。",
        f"2. 最少 {money(bottom.final_asset)} 元。组合为 {LABELS[bottom.portfolio]}，参数为 {params(bottom)}。",
        f"3. 按最高期末资产比较，{'沪深300 ETF' if best.loc['B'].final_asset > best.loc['A'].final_asset else '上证50 ETF'}表现更好。"
        f"上证50和沪深300的 100 组平均收益率分别为 {pct(base[base.portfolio.eq('A')].cumulative_return.mean())}"
        f" 和 {pct(base[base.portfolio.eq('B')].cumulative_return.mean())}。",
        f"4. 历史最高收益参数为 {params(top)}，依次是元、份、底仓比例。",
        f"5. 三组零手续费最优参数固定后，18 个付费情景有 {int(fixed_paid.net_profit.gt(1e-6).sum())} 个盈利，"
        f"最低收益率为 {pct(worst_paid)}。全参数盈利情况见手续费表。",
        f"6. 三个最佳网格中，{int(best.excess_vs_direct_hold.gt(0).sum())} 个跑赢各自的直接持有。"
        f"全部 300 组中有 {int(base.excess_vs_direct_hold.gt(0).sum())} 组跑赢直接持有。"
        f"与相同底仓持有相比，{int(best.excess_vs_same_weight_hold.gt(0).sum())} 个最佳网格取得正超额。",
        f"7. {int(offset.sum())} 组的正网格利润被期末持仓浮亏完全抵消，"
        f"按账户净盈利统计，{int((base.grid_pair_profit.gt(0) & base.net_profit.lt(-1e-6)).sum())} 组网格配对利润为正但账户整体亏损。"
        f"最优组的期末浮盈亏为 {money(top.unrealized_pnl)} 元。",
        f"8. {counts['audited']:,} 个账户全部通过独立审计。"
        f"导出复核覆盖 {counts['orders']:,} 条订单、{counts['fills']:,} 笔成交及 {counts['daily']:,} 条日账户记录。",
        "",
        "## 数据与核算口径", "",
        "- 复用本地腾讯未复权五分钟快照和 DuckDB。两只 ETF 各 6,000 根，覆盖 125 个交易日，"
        "无缺失、重复或零量 K 线。日收盘价和日成交量全部对齐。五分钟聚合 OHLC 与日线在 27 个 ETF 交易日有超过一个最小报价单位的差异，"
        "以五分钟快照原价撮合。对应日历、源文件与数据库哈希见 manifest。",
        "- 数据库在区间内无生效分红、份额变动或整日停牌。510050 于 11 月 25 日公告的分红于 12 月 1 日登记、12 月 2 日除息、"
        "12 月 7 日发放，区间内现金与持仓均未受该事件影响。[上交所收益分配公告](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-11-25/510050_20261125_6HA6.pdf)",
        "- 底仓用前一交易日收盘或上一根已结束 K 线收盘价加 10 基点保护价挂单。按限价、100 份单位和佣金可负担数量"
        "提交，使用可观察开盘价成交。成交均价按最小报价单位取整作为初始锚点。后续只按成交的网格限价移动锚点。",
        "- 双 ETF 各用独立的 5 万元子账户。挂单和五分钟回放按时间顺序推进，网格完整成交后新委托最早从下一根 K 线参与。"
        "同一根 K 线内两侧都满足当前成交假设与单手成交量时，跳过该 ETF 的本根 K 线。",
        "- 同一 ETF、同一网格价格边上的买卖成交按数量配对，可覆盖跨日部分成交。完整配对次数取每条边累计配对数量除以"
        "每格份额的整数部分。配对利润按实际成交价和分摊佣金计算。账户收益按已实现盈亏、期末未实现盈亏及分红复算，"
        "其中已实现和未实现盈亏按含交易费的先进先出库存核算。配对利润用于归因展示。",
        "- 成交次数包括底仓和部分成交。最低佣金按实际提交的订单累计收取，同一订单分笔成交时补记差额。"
        "跨日重挂生成新订单。最大回撤和夏普使用日收盘净值，年化按 252 个交易日，夏普无风险利率为 0。",
        "- 现金耗尽按因可用现金不足而无法挂出下一格买单统计。双 ETF 的现金不足和底仓卖光均按至少一只子账户发生统计。",
        "- 六种费率情景与三种零费撮合情景均按原 300 组参数运行。敏感性表含零费基准记录作为比较基线。",
        "- 结果反映同一历史窗口内的参数搜索，历史排名仅描述该窗口。",
        "",
        "## 复现", "",
        "```powershell", '$env:PYTHONPATH="src"', ".venv/Scripts/python.exe -m etfquant.execution.phase4_run --workers 8",
        ".venv/Scripts/python.exe -m etfquant.execution.phase4_report", "```", "",
    ])
    return "\n".join(doc)


def main():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    base, fees, matching, benchmarks = [
        pd.read_csv(OUT / f"{f}.csv") for f in ("summary", "fee_sensitivity", "matching_sensitivity", "benchmarks")]
    counts = verify_exports(manifest, base, fees, matching, benchmarks)
    REPORT.write_text(render(base, fees, matching, benchmarks, counts), encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
