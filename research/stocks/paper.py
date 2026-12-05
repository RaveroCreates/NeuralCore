"""Record one completed NSE session and report the prospective promotion gate."""
import argparse
from contextlib import closing
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baseline import score
from evaluate import digest
from portfolio import CAPITAL, SLIP, fee, market_bars, passive, replay, shares
from train import Graph, predict, transform


def decision(first,last,v11,v9,benchmark):
    if last < first + pd.DateOffset(months=6) or v11["trades"] < 30:
        return "PENDING"
    return "PASS" if (v11["return_pct"]>max(0,v9["return_pct"],benchmark["return_pct"])
                      and v11["max_drawdown_pct"]<=v9["max_drawdown_pct"]) else "FAIL"


def append(root, bars_path, features_path, calendar_path):
    frozen=root/"frozen"
    manifest=json.loads((frozen/"freeze.json").read_text())
    for name,expected in manifest["files"].items():
        if digest(frozen/name)!=expected:
            raise ValueError(f"Frozen artifact changed: {name}")
    bars=pd.read_parquet(bars_path)
    features=pd.read_parquet(features_path)
    day=pd.Timestamp(bars.date.iloc[0]).normalize()
    if not pd.to_datetime(bars.date).eq(day).all() or not pd.to_datetime(features.date).eq(day).all():
        raise ValueError("Supply exactly one session")
    if bars.symbol.duplicated().any() or features.symbol.duplicated().any() or not set(features.symbol)<=set(bars.symbol):
        raise ValueError("Invalid daily universe")
    if "NIFTYBEES" not in set(bars.symbol) or features.symbol.eq("NIFTYBEES").any() or not features["isin"].str.startswith("INE",na=False).all():
        raise ValueError("Missing benchmark or ineligible candidate")
    calendar=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(calendar_path).date))
    if not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("Invalid trading calendar")
    freeze=pd.Timestamp(manifest["created_utc"]).tz_convert("Asia/Kolkata")
    first_after=max(freeze.tz_localize(None).normalize(),pd.Timestamp(manifest["last_development_date"]))
    future=calendar[calendar>first_after]
    if day not in future or not (future>day).any():
        raise ValueError("Calendar must include the following session")
    now=pd.Timestamp(datetime.now(timezone.utc)).tz_convert("Asia/Kolkata")
    close=day.tz_localize("Asia/Kolkata")+pd.Timedelta(hours=15,minutes=30)
    deadline=future[future>day][0].tz_localize("Asia/Kolkata")+pd.Timedelta(hours=9,minutes=15)
    if not close<=now<deadline:
        raise ValueError("The close has to be recorded before the following open")
    config=json.loads((frozen/"model.json").read_text())
    common=features[["date","symbol","market60","breadth"]].copy()
    if len(features):
        inputs=transform(features,config["schema"],config["centers"],config["scales"])
        if not all(torch.isfinite(x).all() for x in inputs):
            raise ValueError("Nonfinite daily inputs")
        predictions=[]
        for seed in config["seeds"]:
            model=Graph(len(config["schema"][0]),config["candidate"])
            model.load_state_dict(torch.load(frozen/f"seed-{seed}.pt",weights_only=True))
            predictions.append(predict(model,inputs,np.array(config["sigma"])))
        y=np.mean(predictions,axis=0)
        common["v11"]=y[:,2]
        common["fraction"]=np.where(y[:,3:].mean(axis=1)>=.5,.5,1.)
        common["v9"]=score(features,frozen,frozen/"heads.json")
    else:
        common=common.assign(v11=[],fraction=[],v9=[])
    with closing(sqlite3.connect(root/"paper.sqlite")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS sessions(day TEXT PRIMARY KEY, freeze TEXT, recorded TEXT, bars TEXT, scores TEXT)")
        db.execute("BEGIN IMMEDIATE")
        saved=db.execute("SELECT day,freeze,bars,scores FROM sessions ORDER BY day").fetchall()
        freeze_id=digest(frozen/"freeze.json")
        if any(row[1]!=freeze_id for row in saved) or list(pd.to_datetime([r[0] for r in saved]))!=list(future[:len(saved)]) or day!=future[len(saved)]:
            raise ValueError("Expected the next unrecorded session for this freeze")
        bars_json=bars.to_json(orient="records",date_format="iso",double_precision=15)
        scores_json=common.to_json(orient="records",date_format="iso",double_precision=15)
        db.execute("INSERT INTO sessions VALUES(?,?,?,?,?)",(str(day.date()),freeze_id,now.isoformat(),bars_json,scores_json))
        saved.append((str(day.date()),freeze_id,bars_json,scores_json))
        prices=pd.DataFrame([r for _,_,b,_ in saved for r in json.loads(b)])
        preds=pd.DataFrame([r for _,_,_,s in saved for r in json.loads(s)],columns=common.columns)
        for df in (preds,prices):
            df["date"]=pd.to_datetime(df.date)
        days=future[:len(saved)]
        books=market_bars(prices,days[0])
        stats={}
        db.execute("CREATE TABLE IF NOT EXISTS reports(day TEXT PRIMARY KEY, stats TEXT, trades TEXT)")
        ledger={}
        for name in ("v11","v9"):
            stats[name],trades,_=replay(books,preds.assign(score=preds[name]),days,
                                        fixed=1. if name=="v9" else None,liquidate=False)
            ledger[name]=json.loads(trades.to_json(orient="records",date_format="iso",double_precision=15))
        etf=prices[prices.symbol.eq("NIFTYBEES")].set_index("date")
        stats["NIFTYBEES"],_,_=passive(etf,days,liquidate=False)
        # The terminal replay exposes still-open lots without changing the actual account.
        positions={}
        for name in ("v11","v9"):
            _,terminal_trades,_=replay(books,preds.assign(score=preds[name]),days,
                                      fixed=1. if name=="v9" else None,liquidate=True)
            closed={(r["entry"][:10],r["symbol"]) for r in ledger[name]}
            positions[name]=[]
            for t in terminal_trades.itertuples():
                entry=str(t.entry.date())
                if (entry,t.symbol) in closed:
                    continue
                raw,adjusted,_=books[t.entry][t.symbol]
                observed=prices[(prices.symbol==t.symbol)&(prices.date>=t.entry)].sort_values("date")
                mark=t.shares*raw*observed.adj_close.iloc[-1]/adjusted
                positions[name].append(dict(symbol=t.symbol,entry=entry,shares=t.shares,buy_cost=t.buy_cost,net_pnl=mark-t.buy_cost))
        raw=etf.loc[days[0],"open"]
        q=shares(CAPITAL,raw*(1+SLIP))
        value=q*raw*(1+SLIP)
        positions["NIFTYBEES"]=[dict(symbol="NIFTYBEES",entry=str(days[0].date()),shares=q,
                                     buy_cost=value+fee(value),net_pnl=stats["NIFTYBEES"]["net_rupees"])]
        ledger["NIFTYBEES"]=[]
        stats["positions"]=positions
        stats["status"]="PENDING"
        if day>=days[0]+pd.DateOffset(months=6) and stats["v11"]["trades"]>=30:
            terminal={}
            for name in ("v11","v9"):
                terminal[name]=replay(books,preds.assign(score=preds[name]),days,
                                      fixed=1. if name=="v9" else None,liquidate=True)[0]
            terminal["NIFTYBEES"]=passive(etf,days,liquidate=True)[0]
            stats["status"]=decision(days[0],day,terminal["v11"],terminal["v9"],terminal["NIFTYBEES"])
            stats["liquidation"]=terminal
        db.execute("INSERT INTO reports VALUES(?,?,?)",(str(day.date()),json.dumps(stats),json.dumps(ledger)))
        return stats


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","bars","features","calendar"):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    print(json.dumps(append(args.root,args.bars,args.features,args.calendar),indent=2))
