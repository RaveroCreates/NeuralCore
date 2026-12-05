"""V9's four rotating cash sleeves, next-open fills and close-triggered stop."""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


CAPITAL = 10_000.
SLIP = .0005


def fee(value, sell=False):
    if value <= 0:
        return 0.
    brokerage = min(max(min(20.,.001*value),5.),.025*value)
    depository = (20. if value >= 100 else 3.5) if sell else 0.
    return 1.18*(brokerage+.0000327*value+depository)+value*(.001 if sell else .00115)


def shares(budget, price):
    if not np.isfinite(price) or price<=0:
        return 0
    q = math.floor(budget/price)
    while q and q*price+fee(q*price)>budget:
        q -= 1
    return q


@dataclass
class Position:
    symbol: str
    signal: pd.Timestamp
    entry: pd.Timestamp
    day: int
    quantity: int
    raw: float
    adjusted: float
    cost: float
    peak: float
    last: float
    stopped: bool = False


def metrics(curve, trades):
    equity=curve.equity
    net=equity.iloc[-1]-CAPITAL
    peak=equity.cummax().clip(lower=CAPITAL)
    return dict(net_rupees=net,return_pct=100*net/CAPITAL,max_drawdown_pct=100*(1-equity/peak).max(),
                trades=len(trades),turnover=curve.traded.sum()/equity.mean(),
                mean_exposure=(1-curve.cash/equity).mean())


def replay(prices, signals, sessions, slip=SLIP, fixed=None, omit=None, liquidate=True):
    cash=[CAPITAL/4]*4
    positions=[None]*4
    picks={}
    for date, group in signals[(signals.market60>0)&(signals.breadth>.5)].groupby("date"):
        picks[date]=group.sort_values(["score","symbol"],ascending=[False,True]).head(8)
    ledger,curve=[],[]
    pending=None
    for i,date in enumerate(sessions):
        traded=0.
        bars=prices.get(date,{})
        def sell(slot,ratio,reason):
            nonlocal traded
            p=positions[slot]
            gross=p.quantity*p.raw*ratio*(1-slip)
            proceeds=gross-fee(gross,True)
            cash[slot]+=proceeds
            traded+=gross
            ledger.append(dict(signal=p.signal,entry=p.entry,exit=date,symbol=p.symbol,shares=p.quantity,
                               buy_cost=p.cost,sell_proceeds=proceeds,net_pnl=proceeds-p.cost,reason=reason))
            positions[slot]=None
        for slot,p in enumerate(positions):
            if p and p.stopped and p.symbol in bars:
                ao=bars[p.symbol][1]
                if ao>0 and np.isfinite(ao):
                    sell(slot,ao/p.adjusted,"trailing_next_open")
        if pending:
            slot,symbol,signal,fraction=pending
            if symbol in bars and positions[slot] is None:
                raw,ao,_=bars[symbol]
                q=shares(cash[slot]*fraction,raw*(1+slip))
                if q and np.isfinite(ao) and ao>0:
                    value=q*raw*(1+slip)
                    cost=value+fee(value)
                    cash[slot]-=cost
                    positions[slot]=Position(symbol,signal,date,i,q,raw,ao,cost,ao,ao)
                    traded+=value
            pending=None
        final=liquidate and i==len(sessions)-1
        for slot,p in enumerate(positions):
            if p is None:
                continue
            close=bars.get(p.symbol,(0,0,np.nan))[2]
            age=i-p.day+1
            if close>0 and np.isfinite(close):
                p.last=close
                p.peak=max(p.peak,close)
                if age>=60 or final:
                    sell(slot,close/p.adjusted,"time" if age>=60 else "period_end")
                else:
                    p.stopped |= close<=.88*p.peak
            elif age>=70 or final:
                sell(slot,0,"missing_writeoff")
        value=sum(p.quantity*p.raw*p.last/p.adjusted for p in positions if p)
        curve.append(dict(date=date,cash=sum(cash),equity=sum(cash)+value,traded=traded))
        if i%15==0 and date in picks and not final:
            slot=(i//15)%4
            held={p.symbol for p in positions if p}
            if positions[slot] is None:
                for r in picks[date].itertuples():
                    if r.symbol not in held:
                        if (date,r.symbol)!=omit:
                            pending=slot,r.symbol,date,r.fraction if fixed is None else fixed
                        break
    curve=pd.DataFrame(curve)
    ledger=pd.DataFrame(ledger,columns=["signal","entry","exit","symbol","shares","buy_cost","sell_proceeds","net_pnl","reason"])
    if liquidate and not np.isclose(ledger.net_pnl.sum(),curve.equity.iloc[-1]-CAPITAL):
        raise ValueError("Ledger and equity disagree")
    return metrics(curve,ledger),ledger,curve


def market_bars(prices, first):
    subset=prices[prices.date>=first].copy()
    subset["adjusted_open"]=subset.open*subset.adj_factor_cumulative
    return {day:{r.symbol:(r.open,r.adjusted_open,r.adj_close) for r in group.itertuples()}
            for day,group in subset.groupby("date")}


def passive(etf,sessions,slip=SLIP,liquidate=True):
    df=etf.loc[sessions]
    if df[["open","adj_factor_cumulative","adj_close"]].isna().any().any():
        raise ValueError("Missing NIFTYBEES observation in evaluation period")
    raw=df.open.iloc[0]
    q=shares(CAPITAL,raw*(1+slip))
    value=q*raw*(1+slip)
    cost=value+fee(value)
    cash=CAPITAL-cost
    gross=q*raw*df.adj_close/(raw*df.adj_factor_cumulative.iloc[0])
    curve=pd.DataFrame(dict(date=sessions,cash=cash,equity=(cash+gross).to_numpy(),traded=0.))
    curve.loc[0,"traded"]=value
    ledger=[]
    if liquidate:
        sale=gross.iloc[-1]*(1-slip)
        net=sale-fee(sale,True)
        curve.loc[len(curve)-1,["cash","equity"]]=cash+net
        curve.loc[len(curve)-1,"traded"]+=sale
        ledger=[dict(symbol="NIFTYBEES",entry=sessions[0],exit=sessions[-1],shares=q,net_pnl=net-cost)]
    ledger=pd.DataFrame(ledger)
    return metrics(curve,ledger),ledger,curve
