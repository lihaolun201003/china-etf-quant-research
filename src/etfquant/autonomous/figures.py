"""Publication-ready static charts for the continuous-account competition."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd

from ..execution.data import PARQUET
from .market import BASELINES, MODELS
from .competition import OUTPUT

FIG=OUTPUT/"figures"
COLORS=dict(zip(MODELS,["#2566a0","#b85240","#118079","#8e5aac","#a77b10"]))
NAMES=MODELS|BASELINES


def read(name, dates=None):
    return pd.read_csv(OUTPUT/name,parse_dates=dates, dtype={"code":str}, low_memory=False)


def save(fig,name):
    fig.savefig(FIG/f"{name}.png",dpi=165,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def render():
    FIG.mkdir(parents=True,exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    daily=read("daily.csv",["date"])
    monthly=read("monthly.csv")
    for label in ("A","B"):
        part=daily[daily.experiment.eq(label)]
        rank=read(f"leaderboard_{label}.csv")
        fig,ax=plt.subplots(figsize=(11,5))
        control_colors=iter(["#555555","#94969a","#bc9b8f","#8ca8a0","#8b8baf","#b5b0a3"])
        for model in NAMES:
            rows=part[part.model.eq(model)]
            is_model=model in MODELS
            ax.plot(rows.date,rows.nav/100000-1,color=COLORS[model] if is_model else next(control_colors),
                    lw=1.8 if is_model else 1.,ls="-" if is_model else "--",label=NAMES[model])
        ax.set(title=f"Experiment {label} | cumulative net return",ylabel="Return since funding")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(ncol=3,fontsize=8)
        save(fig,f"cumulative_{label}")

        fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),sharey=True)
        colors=[COLORS[m] for m in rank.model]
        y=np.arange(len(rank))
        ax=axes[0]
        ax.scatter(rank.final_nav,y,c=colors,s=54)
        ax.axvline(100000,color="#545a60",ls="--",lw=1.)
        for v,j in zip(rank.final_nav,y):
            ax.annotate(f"{v:,.0f}",(v,j),xytext=(5,-12),textcoords="offset points",fontsize=8)
        ax.set(yticks=y,yticklabels=[MODELS[m] for m in rank.model],title="Final account assets",xlabel="CNY")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:,.0f}"))
        ax.margins(x=.12)
        axes[1].barh(y,rank.profit,color=colors)
        axes[1].set(title="Net profit",xlabel="CNY")
        axes[1].tick_params(axis="y",labelleft=False)
        ax.invert_yaxis()
        fig.suptitle(f"Experiment {label} | starting capital CNY 100,000")
        save(fig,f"assets_and_profit_{label}")

        m=monthly[monthly.experiment.eq(label)&monthly.model.isin(MODELS)].pivot(
            index="model",columns="month",values="return").reindex(list(MODELS))
        delta=max(.001,abs(m.to_numpy()).max())
        fig,ax=plt.subplots(figsize=(9,4.5))
        image=ax.imshow(m,cmap="RdBu",vmin=-delta,vmax=delta,aspect="auto")
        for (i,j),p in np.ndenumerate(m.to_numpy()):
            ax.text(j,i,f"{p:.1%}",ha="center",va="center",
                    color="white" if abs(p)>.65*delta else "#23262a")
        ax.set(xticks=range(len(m.columns)),xticklabels=m.columns,
               yticks=range(len(m)),yticklabels=MODELS.values(),title=f"Experiment {label} | monthly returns")
        fig.colorbar(image,ax=ax,format=PercentFormatter(1))
        save(fig,f"monthly_heatmap_{label}")

    b=read("leaderboard_B.csv").set_index("model").reindex(list(MODELS))
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5))
    y=np.arange(len(b))
    axes[0].barh(y,-b.max_drawdown,color=list(COLORS.values()))
    axes[0].set(yticks=y,yticklabels=MODELS.values(),xlabel="Peak-to-trough loss",title="Maximum intraday drawdown")
    axes[0].xaxis.set_major_formatter(PercentFormatter(1))
    for model,r in b.iterrows():
        axes[1].scatter(-r.max_drawdown,r.cumulative,color=COLORS[model],label=MODELS[model],s=60)
    axes[1].set(xlabel="Maximum drawdown",ylabel="Cumulative return",title="Return vs drawdown")
    for axis in [axes[1].xaxis,axes[1].yaxis]:
        axis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(fontsize=8)
    save(fig,"drawdown_and_risk_B")

    test=daily[daily.experiment.eq("B")&daily.model.isin(MODELS)]
    fig,axes=plt.subplots(5,1,figsize=(10,8),sharex=True)
    for ax,(model,rows) in zip(axes,[(m,test[test.model.eq(m)]) for m in MODELS]):
        ax.plot(rows.date,rows.daily_return,color=COLORS[model],lw=1.1)
        ax.axhline(0,color="#535862",lw=.7)
        ax.set_ylabel(MODELS[model],fontsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("Test competition | daily returns")
    save(fig,"daily_returns_B")

    fig,ax=plt.subplots(figsize=(10,4.5))
    ax.bar(y,b.commission,color="#37789d",label="Commission")
    ax.bar(y,b.slippage,bottom=b.commission,color="#c28949",label="Modeled slippage")
    ax.set(xticks=y,xticklabels=MODELS.values(),ylabel="CNY",title="Direct trading costs in the test competition")
    ax.legend()
    save(fig,"trading_cost_B")

    pos=read("positions.csv.gz",["date"])
    pos=pos[pos.experiment.eq("B")&pos.model.isin(MODELS)]
    fig,axes=plt.subplots(5,1,figsize=(10.5,8),sharex=True)
    for model,ax in zip(MODELS,axes):
        w=pos[pos.model.eq(model)].pivot(index="date",columns="code",values="weight")
        names_ex=w.mean().nlargest(5).index
        mix=w[names_ex].copy()
        mix["Other ETFs"]=w.sum(axis=1)-mix.sum(axis=1)
        ax.stackplot(mix.index,mix.to_numpy().T,labels=mix.columns,alpha=.82)
        ax.set(ylim=(0,1),ylabel=MODELS[model])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(ncol=6,loc="upper left",fontsize=6)
    fig.suptitle("Closing ETF weights | white space is cash")
    save(fig,"etf_weights_B")

    fig,axes=plt.subplots(5,1,figsize=(10.5,8.3),sharex=True)
    for model,ax in zip(MODELS,axes):
        rows=test[test.model.eq(model)]
        ax.stackplot(rows.date,rows.cash,rows.holdings,colors=["#aac5d4","#4b8295"],labels=["Cash","ETF assets"])
        ax.set(ylabel=MODELS[model])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v/1000:.0f}k"))
    axes[0].legend(ncol=2,fontsize=8)
    fig.suptitle("Cash and marked ETF assets | test competition")
    save(fig,"cash_and_etf_assets_B")

    fig,ax=plt.subplots(figsize=(10,4.5))
    rewards=read("ppo_training.csv")
    for i,(name,rows) in enumerate(rewards.groupby("model_key")):
        ax.plot(rows.step,rows.reward_bps.rolling(18,min_periods=2).mean(),label=name,lw=1.2)
    ax.set(xlabel="Training environment steps",ylabel="Net log return reward (bp)",
           title="New PPO allocator | smoothed realized training rewards")
    ax.legend(ncol=2,fontsize=8)
    save(fig,"ppo_rewards")

    p=read("ppo_splits.csv").set_index("experiment").loc[["train","validation","test"]]
    act=read("action_distribution.csv")
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.7))
    axes[0].axhline(0,color="#7e838a",lw=.9)
    axes[0].scatter(p.index,p.cumulative,c=["#678bb0","#439482","#a64c76"],s=52,zorder=4)
    for split,row in p.iterrows():
        axes[0].annotate(f"{row.cumulative:.2%}  ·  {row.trades:g} fills",(split,row.cumulative),
                         xytext=(0,12),textcoords="offset points",ha="center",fontsize=8)
    axes[0].margins(x=.22,y=.28)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set(title="Frozen PPO by chronological split",ylabel="Net return")
    act=act[act.experiment.eq("B") & act.action.str.startswith("action_")].copy()
    count=act.set_index("action")["count"]
    levels={"Hold":0,"Cash":0,"ETF → 0%":0,"ETF → 25%":0,"ETF → 50%":0,"ETF → 75%":0,"ETF → 100%":0}
    level_names=list(levels)
    for key,v in count.items():
        aid=int(key.split("_")[-1])
        levels[level_names[aid if aid < 2 else 2+(aid-2)%5]]+=v
    axes[1].bar(levels.keys(),levels.values(),color="#7f67a3")
    axes[1].set(title="Test PPO requested action distribution",ylabel="Decisions")
    axes[1].tick_params(axis="x", labelrotation=34)
    save(fig,"ppo_actions_and_splits")
    example_fills(b)


def example_fills(ranking):
    fills=read("fills.csv.gz",["at"])
    tape=pd.read_parquet(PARQUET)
    cases=[]
    traded=ranking[ranking.trades.gt(0)]
    wanted=list(dict.fromkeys([traded.final_nav.idxmax(),"ppo"])) if len(traded) else ["ppo"]
    for model in wanted:
        label="B"
        trades=fills[fills.experiment.eq(label)&fills.model.eq(model)].copy()
        if trades.empty and model=="ppo":
            label="A"
            trades=fills[fills.experiment.eq(label)&fills.model.eq(model)].copy()
        if trades.empty:
            continue
        trades["date"]=trades["at"].dt.normalize()
        group=trades.groupby(["code","date"]).side.agg(["size","nunique"]).sort_values(
            ["nunique","size"],ascending=False,kind="stable")
        code,day=group.index[0]
        candles=tape[tape.code.eq(code)&tape.date.eq(day)]
        display=trades[trades.code.eq(code)&trades.date.eq(day)]
        fig,ax=plt.subplots(figsize=(11,4.4))
        for r in candles.itertuples():
            color="#168b7d" if r.close>=r.open else "#b54d50"
            ax.vlines(r.end,r.low,r.high,color=color,lw=.9)
            ax.bar(r.end,max(abs(r.close-r.open),.0001),bottom=min(r.close,r.open),color=color,width=3/1440)
        for side,marker,color,name in [(1,"^","#093e9d","Simulated buy"),(-1,"v","#a25509","Simulated sell")]:
            f=display[display.side.eq(side)]
            ax.scatter(f["at"],f.price,marker=marker,color=color,edgecolor="white",s=68,zorder=4,label=name)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set(title=f"Experiment {label} | {MODELS[model]} | {code} | {day:%Y-%m-%d}",ylabel="CNY")
        ax.legend()
        save(fig,"real_candles_"+model)
        cases.append({"experiment":label,"model":model,"code":code,"day":str(day.date()),"fills":len(display)})
    (OUTPUT/"figure_examples.json").write_text(json.dumps(cases,indent=2),encoding="utf-8")
