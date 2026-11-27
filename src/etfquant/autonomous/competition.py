"""Freeze models, replay the competition and export complete research ledgers."""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import Result
from ..metrics import summarize
from .arena import Arena
from .audit import audit
from .market import BASELINES, MODELS, OUT, MarketClock, config
from .policies import Benchmark, CANDIDATES, Decision, NetworkPolicy, Technical

OUTPUT = Path(OUT)
SENSITIVITY = {
    "cap25": {"cap": .25}, "fixed_limit": {"style": "fixed_limit"},
    "dynamic_limit": {"style": "dynamic_limit"}, "optimistic": {"matching": "optimistic"},
    "conservative": {"matching": "conservative"}, "half_fees": {"fee": .5},
    "double_fees": {"fee": 2.}, "zero_slippage": {"slip": 0.},
    "double_slippage": {"slip": 2.}, "domestic_cross_assets": {"pool": "C"},
    "zero_cost": {"fee": 0., "slip": 0.},
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run(market, interval, cfg, model, choose, trace=False, **settings):
    baseline = market.inputs.daily.execution
    fee = settings.pop("fee", 1.)
    slip = settings.pop("slip", 1.)
    costs = replace(baseline, commission_bps=baseline.commission_bps*fee,
                    minimum_commission=baseline.minimum_commission*fee,
                    slippage_bps=baseline.slippage_bps*slip)
    options = {"cap": cfg["policy"]["main_cap"], "band": cfg["policy"]["rebalance_band"], **settings}
    account = Arena(market, interval, model=model, execution=costs, trace=trace, **options)
    while account.i < account.stop:
        d = choose(account)
        account.step(d.target, d.action, d.reason, d.refresh)
    return account


def technical(market, cfg, model, params):
    return Technical(market, model, params, cfg["policy"]["technical_cooldown"])


def choose_trials(market, interval, cfg, block, trials):
    picked = {}
    for model, candidates in CANDIDATES.items():
        rows = []
        for p in candidates:
            result = run(market, interval, cfg, model, technical(market,cfg,model,p).choose)
            rows.append({"model": model, "block": block, "params": json.dumps(p), "nav": result.nav,
                         "drawdown": result.lowest, "start": str(market.dates[interval[0]//48].date()),
                         "end": str(market.dates[interval[1]//48-1].date())})
        best = max(rows, key=lambda r: (r["nav"],r["drawdown"]))
        picked[model] = json.loads(best["params"])
        trials.extend({**row,"selected":row is best} for row in rows)
    return picked


def freeze(market, cfg, learn):
    trials = []
    val = market.interval(cfg["splits"]["validation"])
    selected = choose_trials(market, val, cfg, "final_validation", trials)
    walks = {}
    for month in cfg["policy"]["walk_months"]:
        cutoff = int(np.flatnonzero(market.dates.to_period("M") == month)[0]) * 48
        first = max(0, cutoff - 10*48)
        walks[month] = choose_trials(market, (first,cutoff), cfg, month, trials)
    pd.DataFrame(trials).to_csv(OUTPUT/"technical_validation.csv", index=False)
    record = {"technical": selected, "walk": walks, "ppo": learn["chosen"],
              "ppo_walk": learn["walk"], "config": cfg}
    (OUTPUT/"freeze.json").write_text(json.dumps(record,ensure_ascii=False,indent=2), encoding="utf-8")
    return record


def schedule(market, cfg, frozen, model, experiment, predictors, variant=None):
    if model in BASELINES:
        return Benchmark(model).choose
    if experiment == "B":
        if model == "ppo":
            key = (variant or frozen["ppo"])["key"]
            return NetworkPolicy(predictors[key], cfg["policy"]["ppo_decision_stride"]).choose
        return technical(market,cfg,model,frozen["technical"][model]).choose
    period_now, policy = None, None
    def decide(env):
        nonlocal period_now, policy
        period = str(env.day.date.to_period("M"))
        if period != period_now:
            period_now = period
            before_test = env.day.date < pd.Timestamp(cfg["splits"]["test"][0])
            if model == "ppo":
                candidate = frozen["ppo_walk"].get(period) if before_test else frozen["ppo"]
                if candidate:
                    assert pd.Timestamp(candidate["val_last"]) < env.day.date
                policy = (NetworkPolicy(predictors[candidate["key"]], cfg["policy"]["ppo_decision_stride"])
                          if candidate else None)
            else:
                if not before_test:
                    params = frozen["technical"][model]
                else:
                    params = frozen["walk"].get(period, {}).get(model, CANDIDATES[model][0])
                policy = technical(market,cfg,model,params)
                policy.active = env.target > 0
        return policy.choose(env) if policy else Decision(reason="insufficient_prior_training_keep_cash")
    return decide


def tabulate(account, experiment, scenario, model):
    initial = account.book.execution.initial_cash
    fills = account.book.fills
    daily = pd.DataFrame(account.daily).set_index("date")
    trades = pd.DataFrame([{"date": f["at"].normalize(), "gross": f["qty"]*f["price"],
                            "commission":f["commission"],
                            "slippage": f["side"]*f["qty"]*(f["price"]-f["bar_open"])}
                           for f in fills], columns=["date","gross","commission","slippage"])
    blank = pd.DataFrame(index=daily.index)
    result = Result(daily.nav,trades,blank,blank,blank,daily.cash,blank,initial)
    metrics = summarize(result)
    sales = account.sold
    days = len(daily)
    holding = (sum(s["holding_minutes"]*s["qty"] for s in sales) / sum(s["qty"] for s in sales)
               if sales else np.nan)
    cumulative_cost = float((trades.commission+trades.slippage).sum())
    daily_ret = daily.nav.pct_change()
    daily_ret.iloc[0] = daily.nav.iloc[0]/initial-1.
    gaps = daily.index.strftime("%Y-%m")
    monthly = (daily_ret+1).groupby(gaps).prod()-1.
    row = {"experiment":experiment,"scenario":scenario,"model":model,
           "name":(MODELS|BASELINES)[model], "first":str(daily.index[0].date()),"last":str(daily.index[-1].date()),
           "initial_cash":initial,"final_nav":account.nav,"profit":account.nav-initial,
           **metrics,"max_drawdown":account.lowest,
           "calmar":metrics["cagr"]/-account.lowest if account.lowest < 0 else np.nan,
           "winning_sell_rate": float(np.mean([s["realized_pnl"]>0 for s in sales])) if sales else np.nan,
           "buy_count":sum(f["side"]==1 for f in fills),"sell_count":len(sales),
           "commission":float(trades.commission.sum()),"slippage":float(trades.slippage.sum()),
           "trading_cost":cumulative_cost,"pre_cost_same_fills":account.nav-initial+cumulative_cost,
           "average_holding_minutes":holding,"average_cash_weight":(daily.cash/daily.nav).mean(),
           "max_single_weight":account.max_exposure,"sessions":days}
    return row, daily.reset_index().assign(daily_return=daily_ret.to_numpy()), monthly


def export(rows, name, compressed=False):
    path = OUTPUT/(name+(".csv.gz" if compressed else ".csv"))
    kwargs = {"compression":{"method":"gzip","mtime":0}} if compressed else {}
    pd.DataFrame(rows).to_csv(path,index=False,**kwargs)


def evaluate(market,cfg,learn):
    from .rl import load
    import torch
    torch.set_num_threads(1)
    if learn["tape_sha256"] != cfg["data"]["tape_sha256"]:
        raise ValueError("PPO checkpoint was not trained on this tape")
    predictors = {r["key"]:load(r) for r in [*learn["main"],*learn["walk"].values()]}
    frozen = freeze(market,cfg,learn)
    test = market.interval(cfg["splits"]["test"])
    for record in learn["main"]:
        assert pd.Timestamp(record["train_last"]) < pd.Timestamp(record["val_first"])
        assert pd.Timestamp(record["val_last"]) < market.dates[test[0]//48]
    spans = {"A":(0,len(market.ends)), "B":test}
    summary, audits, daily, month, actions_count, regimes, daily_refs = [],[],[],[],[],[],[]
    logs = defaultdict(list)

    def save(account, exp, label, model, mode="base", details=False):
        key = {"experiment":exp,"scenario":label,"model":model}
        row, nav, monthly = tabulate(account,exp,label,model)
        summary.append(row)
        audits.append({**key,**audit(account,mode)})
        if not details:
            return
        daily.extend(nav.assign(**key).to_dict("records"))
        month.extend({**key,"month":stamp,"return":value} for stamp,value in monthly.items())
        for typ, rows in {"positions":account.positions, "decisions":account.decisions,
                          "orders":[o.record() for o in account.book.orders.values()],
                          "events":account.book.events,"fills":account.book.fills,"corporate":account.book.actions,
                          "realized_sells":account.sold}.items():
            logs[typ].extend({**key,**r} for r in rows)
        if model == "ppo":
            actions_count.extend({**key,"action":action,"count":count} for action,count in account.action_counts.items())
        for offset,r in enumerate(nav.itertuples(index=False)):
            idx = (account.start//48+offset)*48-1
            trend = market.market_return[idx] if idx >= 0 else 0.
            state = "up" if trend > .003 else "down" if trend < -.003 else "flat"
            regimes.append({**key,"date":r.date,"regime":state,"daily_return":r.daily_return})

    for exp, span in spans.items():
        for model in [*MODELS,*BASELINES]:
            policy = schedule(market,cfg,frozen,model,exp,predictors)
            account = run(market,span,cfg,model,policy,trace=True)
            save(account,exp,"base",model,details=True)
        # Original allocator with original daily next-open executor on the same dates.
        first,last = market.dates[span[0]//48],market.dates[span[1]//48-1]
        for label,identifier in {"etf":"etf300","equal":"01","dual":"04","minvar":"05","hrp":"08"}.items():
            original = market.inputs.daily.run(identifier,"E",first,last,"M")
            s = summarize(original)
            daily_refs.append({"experiment":exp,"model":label,"final_nav":original.nav.iloc[-1],**s})
        print(f"{exp}: five models and six controls replayed",flush=True)

    for label, settings in SENSITIVITY.items():
        for model in MODELS:
            policy = schedule(market,cfg,frozen,model,"B",predictors)
            account = run(market,test,cfg,model,policy,**settings)
            save(account,"B",label,model,settings.get("matching","base"))
        print(f"Sensitivity {label}: five replayed",flush=True)
    for candidate in learn["main"]:
        alt = schedule(market,cfg,frozen,"ppo","B",predictors,candidate)
        account = run(market,test,cfg,"ppo",alt)
        save(account,"B",candidate["key"],"ppo")

    ppo_split = []
    for split in ("train","validation","test"):
        policy = schedule(market,cfg,frozen,"ppo","B",predictors)
        account = run(market,market.interval(cfg["splits"][split]),cfg,"ppo",policy)
        row,_,_=tabulate(account,split,"split","ppo")
        ppo_split.append(row)

    frame = pd.DataFrame(summary)
    refs = frame[frame.scenario.eq("base") & frame.model.eq("etf")].set_index("experiment").cumulative
    frame["excess_vs_510300"] = frame.cumulative - frame.experiment.map(refs)
    export(frame,"summary")
    for exp in spans:
        rank=frame[frame.experiment.eq(exp)&frame.scenario.eq("base")&frame.model.isin(MODELS)]
        export(rank.sort_values("final_nav",ascending=False),"leaderboard_"+exp)
    base = frame[frame.scenario.eq("base")]
    excess = []
    for exp, group in base.groupby("experiment"):
        for x in group[group.model.isin(MODELS)].itertuples(index=False):
            for y in group[group.model.isin(BASELINES)].itertuples(index=False):
                excess.append(dict(experiment=exp,model=x.model,benchmark=y.model,excess=x.cumulative-y.cumulative))
    for name, values in {"audit":audits,"daily":daily,"monthly":month,"action_distribution":actions_count,
                         "daily_baselines":daily_refs,"excess":excess,"ppo_splits":ppo_split}.items():
        export(values,name)
    grouped = pd.DataFrame(regimes).groupby(["experiment","model","regime"]).daily_return.agg(
        sessions="size",mean="mean",compound=lambda x:(1+x).prod()-1).reset_index()
    export(grouped,"regimes")
    for label, rows in logs.items():
        export(rows,label,compressed=True)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["train","evaluate","figures","all"])
    parser.add_argument("--config",default="configs/phase3.toml")
    args = parser.parse_args()
    cfg = config(args.config)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if args.stage != "figures":
        market = MarketClock.load(cfg)
    if args.stage in {"train","all"}:
        from .rl import training
        training(market,cfg)
    if args.stage in {"evaluate","all"}:
        from .rl import WEIGHTS
        evaluate(market,cfg,read_json(WEIGHTS/"frozen_manifest.json"))
    if args.stage in {"figures","all"}:
        from .figures import render
        render()


if __name__ == "__main__":
    main()
