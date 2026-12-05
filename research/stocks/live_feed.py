"""Construct a single close's frozen-model inputs from dated public market files."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from prepare import V9_HASHES, verified_cell


HF = "https://huggingface.co"
DATA = "tejhq/indian-markets"
SECTOR_REPO = "prathmeshgupta/nifty-pit-universe"
ORIGINAL = "0b0f14a89c22cf23195c6a714f6df34ea2264264"


def remote_json(url):
    response = requests.get(url,timeout=(10,45))
    response.raise_for_status()
    return response.json()


def get_file(url,dest,sha=None):
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_suffix(".part")
    with requests.get(url,stream=True,timeout=(15,90)) as response:
        response.raise_for_status()
        with temp.open("wb") as f:
            for block in response.iter_content(1024*1024):
                f.write(block)
    if sha:
        with temp.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=sha:
                raise ValueError("Market file checksum mismatch")
    temp.replace(dest)
    return dest


def market_file(root,revision,rel):
    local=root/"snapshot"/rel
    if revision==ORIGINAL and local.exists():
        return local
    directory=rel.rsplit("/",1)[0]
    files=remote_json(f"{HF}/api/datasets/{DATA}/tree/{revision}/{directory}")
    meta=next((f for f in files if f["path"]==rel),None)
    if meta is None:
        raise FileNotFoundError(rel)
    sha=meta["lfs"]["oid"]
    dest=root/"feed-cache"/f"{sha}.parquet"
    return get_file(f"{HF}/datasets/{DATA}/resolve/{revision}/{rel}",dest,sha)


def read_vintage(root,revision,year):
    if not re.fullmatch(r"[0-9a-f]{40}",revision):
        raise ValueError("Expected immutable dataset revision")
    prices=[]
    delivery=[]
    for y in (year-1,year):
        prices.append(pd.read_parquet(market_file(root,revision,f"prices_adjusted/nse_{y}.parquet")))
        delivery.append(pd.read_parquet(market_file(root,revision,f"delivery/nse/year={y}/nse_{y}.parquet")))
    p=pd.concat(prices,ignore_index=True)
    d=pd.concat(delivery,ignore_index=True)
    for df in (p,d):
        df["date"]=pd.to_datetime(df.date).astype("datetime64[ns]")
    members=pd.read_parquet(market_file(root,revision,"universe/nse_liquid.parquet"))
    members["rebalance_date"]=pd.to_datetime(members.rebalance_date)
    members["valid_to"]=pd.to_datetime(members.valid_to)
    history=pd.read_parquet(market_file(root,revision,"symbol_history/nse.parquet"))
    return p,d,members,history


def ranked_month(prices,history,day):
    """Mirror TejHQ's first-session ranking with its 63-observation turnover window."""
    rebalance=prices.loc[prices.date.dt.to_period("M")==day.to_period("M"),"date"].min()
    p=prices[prices.date<=rebalance][["date","symbol","isin","turnover"]].copy()
    hist=history[pd.to_datetime(history.valid_from)<=rebalance].sort_values(["symbol","valid_from"])
    parent={}
    def root(isin):
        while parent.get(isin,isin)!=isin:
            isin=parent[isin]
        return isin
    prev=hist.groupby("symbol")[["isin","valid_to"]].shift(1)
    gap=(pd.to_datetime(hist.valid_from)-pd.to_datetime(prev.valid_to)).dt.days
    for old,new in zip(prev.loc[gap.le(30),"isin"],hist.loc[gap.le(30),"isin"]):
        parent[root(old)]=root(new)
    p["key"]=p["isin"].fillna("").map(root)
    p["key"]=p.key.where(p.key.ne(""),p.symbol)
    p=p.sort_values(["key","date","turnover"],ascending=[True,True,False]).drop_duplicates(["key","date"])
    p["adv"]=p.groupby("key").turnover.transform(lambda s:s.fillna(0).rolling(63).mean())
    return p[p.date.eq(rebalance)].dropna(subset="adv").sort_values(["adv","key"],ascending=[False,True]).head(200)


def inputs(root,vintage,day,sectors):
    prices,delivery,members,history=vintage
    prices=prices[prices.date<=day]
    sessions=pd.DatetimeIndex(sorted(prices.date.unique()))
    if day!=sessions[-1] or len(sessions)<125:
        raise ValueError("Insufficient dated price history")
    delivery=delivery[delivery.date<=day]
    if delivery.date.max()!=day:
        raise ValueError("Delivery data for the session is pending")
    members=members[(members.rebalance_date<=day)&(members["rank"]<=200)].copy()
    current=members[members.rebalance_date.dt.to_period("M")==day.to_period("M")]
    if current.empty:
        published=members.rebalance_date.max()
        check=ranked_month(prices,history,published)
        expected=members[members.rebalance_date==published].sort_values("rank").symbol.tolist()
        if check.symbol.tolist()!=expected:
            raise ValueError("Turnover reconstruction disagrees with the last published 200 ranks")
        current=ranked_month(prices,history,day)[["date","symbol"]].rename(columns={"date":"rebalance_date"})
        current["rank"]=np.arange(1,len(current)+1)
        members=pd.concat([members,current],ignore_index=True)
    # Use the original feature cells up to their first forward-label operation.
    src=verified_cell(root,"v9",1,V9_HASHES[1])
    src=src[src.index("members.columns="):src.index("def fee(")]
    src=src[:src.index("columns=['date'")]+src[src.index("bars['date']="):]
    src=src.replace("bars.date<='2026-12-04'","bars.date<=day")
    bars=prices[(prices.date>=sessions[-min(len(sessions),220)]) & prices.symbol.isin(members.symbol) &
                prices.series.isin(["EQ","BE","BZ"])].copy()
    ctx=dict(pd=pd,np=np,day=day,members=members.copy(),bars=bars)
    exec(src,ctx)
    cell=verified_cell(root,"v9",3,V9_HASHES[3])
    ctx["delivery"]=delivery[delivery.series.eq("EQ") & delivery.symbol.isin(ctx["symbols"]) &
                             delivery.date.ge(ctx["dates"][0])].copy()
    exec(cell[cell.index("delivery['date']="):cell.index("print('DELIVERY")],ctx)
    frame=ctx["frame"].loc[lambda x:x.date.eq(day)].copy()
    tape=prices[prices.date.eq(day)&prices.series.isin(["EQ","BE","BZ"])&
                prices.open.gt(0)&prices.close.gt(0)&prices.volume.gt(0)&prices.adj_factor_cumulative.gt(0)].copy()
    tape["priority"]=tape.series.map({"EQ":0,"BE":1,"BZ":2})
    tape=tape.sort_values(["symbol","priority","volume"],ascending=[True,True,False]).drop_duplicates("symbol")
    pool=tape[tape.series.eq("EQ")&tape["isin"].str.startswith("INE",na=False)].merge(current[["symbol","rank"]],on="symbol")
    pool=pool.sort_values(["rank","symbol"]).head(100).copy()
    if len(pool)!=100:
        raise ValueError("Daily equity universe is incomplete")
    disclosure=sectors[sectors.shares_held.notna()&sectors.industry.notna()].copy()
    available=pd.to_datetime(disclosure.pit_available_date)+pd.Timedelta(days=1)
    disclosure=disclosure[available.between(day-pd.Timedelta(days=120),day)].sort_values("pit_available_date").drop_duplicates("isin",keep="last")
    pool=pool.merge(disclosure[["isin","industry"]],on="isin",how="left")
    closes=ctx["c"]
    pool["ret20"]=pool.symbol.map(closes.pct_change(20,fill_method=None).iloc[-1])
    mean=closes.tail(50).mean().where(closes.tail(50).count()==50)
    above=(closes.iloc[-1]>mean).astype(float).where(mean.notna()&closes.iloc[-1].notna())
    pool["breadth50"]=pool.symbol.map(above).mean()
    pool["sector20"]=pool.groupby("industry").ret20.transform("mean")
    pool["sector_missing"]=pool.sector20.isna().astype(float)
    pool["sector_relative"]=(pool.ret20-pool.sector20).fillna(0.)
    pool["sector20"]=pool.sector20.fillna(0.)
    frame=frame.merge(pool[["symbol","isin","close","breadth50","sector20","sector_missing","sector_relative"]],on="symbol")
    etf=prices[prices.symbol.eq("NIFTYBEES") & prices.series.eq("EQ")].set_index("date").adj_close.reindex(sessions)
    frame["index20"]=etf.iloc[-1]/etf.iloc[-21]-1
    frame["index60"]=etf.iloc[-1]/etf.iloc[-61]-1
    frame["index_vol20"]=etf.pct_change(fill_method=None).tail(20).std()
    numeric=frame.columns.difference(["symbol","isin","date"])
    frame=frame.astype({col:"float64" for col in numeric})
    return tape,frame
