"""Poll the market publisher and capture each prospective close once."""
import argparse
from contextlib import closing
import json
import os
import sqlite3
import sys
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from evaluate import digest
from live_feed import DATA, HF, SECTOR_REPO, get_file, inputs, read_vintage, remote_json
from paper import append


def save_status(root, state):
    path=root/"paper-status.json"
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state,indent=2),encoding="utf8")
    tmp.replace(path)


def sector_data(root):
    sha=remote_json(f"https://api.github.com/repos/{SECTOR_REPO}/commits/HEAD")["sha"]
    path=get_file(f"https://raw.githubusercontent.com/{SECTOR_REPO}/{sha}/output/pit_nifty_500.parquet",
                  root/"feed-cache"/f"sectors-{sha}.parquet")
    return pd.read_parquet(path),sha


def chain_marks(bars,history,saved):
    """Keep previously recorded marks on the same scale across back-adjusted vintages."""
    if not saved:
        return bars
    old=pd.concat([pd.DataFrame(json.loads(row[0])) for row in saved],ignore_index=True)
    old["date"]=pd.to_datetime(old.date)
    old=old[old.symbol.isin(bars.symbol)].sort_values("date").drop_duplicates("symbol",keep="last")
    prev=old.merge(history[["date","symbol","series","adj_close"]],on=["date","symbol","series"],
                   how="left",suffixes=("_stored","_revised"),validate="one_to_one")
    if not np.isfinite(prev.adj_close_revised).all() or not prev.adj_close_revised.gt(0).all():
        raise ValueError("Prior closing marks could not be reconciled with the new price vintage")
    ratio=(prev.adj_close_stored/prev.adj_close_revised).set_axis(prev.symbol)
    result=bars.copy()
    factor=bars.symbol.map(ratio).fillna(1.)
    result["adj_factor_cumulative"]*=factor
    result["adj_close"]*=factor
    return result


def run(root):
    frozen=root/"frozen"
    manifest=json.loads((frozen/"freeze.json").read_text())
    freeze_id=digest(frozen/"freeze.json")
    for name,checksum in manifest["files"].items():
        if digest(frozen/name)!=checksum:
            raise ValueError(f"Frozen artifact changed: {name}")
    for name in ("train.py","portfolio.py","baseline.py"):
        if digest(Path(__file__).with_name(name))!=manifest["code"][name]:
            raise ValueError(f"Frozen strategy implementation changed: {name}")
    now=pd.Timestamp.now(tz="Asia/Kolkata")
    day0=pd.Timestamp(manifest["created_utc"]).tz_convert(now.tz).tz_localize(None).normalize()
    status=dict(checked_ist=now.isoformat(),freeze_sha256=freeze_id,candidate=manifest["candidate"],
                initial_rupees_per_strategy=manifest["capital"])
    with closing(sqlite3.connect(root/"paper.sqlite")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS experiment(id INTEGER PRIMARY KEY CHECK(id=1), freeze TEXT, armed TEXT)")
        db.execute("INSERT OR IGNORE INTO experiment VALUES(1,?,?)",(freeze_id,now.isoformat()))
        if db.execute("SELECT freeze FROM experiment").fetchone()[0]!=freeze_id:
            raise ValueError("This ledger belongs to a different freeze")
        db.execute("CREATE TABLE IF NOT EXISTS sessions(day TEXT PRIMARY KEY, freeze TEXT, recorded TEXT, bars TEXT, scores TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS reports(day TEXT PRIMARY KEY, stats TEXT, trades TEXT)")
        last=db.execute("SELECT day, stats FROM reports ORDER BY day DESC LIMIT 1").fetchone()
        n=db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    status.update(recorded_sessions=n,last_session=last[0] if last else None,
                  scores=json.loads(last[1]) if last else None)
    if last and status["scores"]["status"]!="PENDING":
        return dict(status,state="FINISHED")
    revision=remote_json(f"{HF}/api/datasets/{DATA}")["sha"]
    status["market_revision"]=revision
    last_status=root/"paper-status.json"
    if last_status.exists():
        previous=json.loads(last_status.read_text())
        if (previous.get("state") in ("AWAITING_CLOSE","RECORDED") and
                previous.get("freeze_sha256")==freeze_id and previous.get("market_revision")==revision and
                previous.get("recorded_sessions")==n and previous.get("latest_price_session") and
                pd.Timestamp(previous["latest_price_session"])<= (pd.Timestamp(last[0]) if last else day0)):
            return dict(status,state="AWAITING_CLOSE",latest_price_session=previous["latest_price_session"])
    year=now.year
    try:
        vintage=read_vintage(root,revision,year)
    except FileNotFoundError:
        if now.month!=1:
            raise
        vintage=read_vintage(root,revision,year-1)
    prices=vintage[0]
    days=pd.DatetimeIndex(sorted(prices.date.unique()))
    status["latest_price_session"]=str(days[-1].date())
    start=pd.Timestamp(last[0]) if last else day0
    new=days[days>start]
    if not len(new):
        return dict(status,state="AWAITING_CLOSE")
    day=new[0]
    # A conservative deadline also protects special weekend opens. Completed
    # sessions come from the exchange tape, which includes special sessions.
    deadline=(day+pd.Timedelta(days=1,hours=9,minutes=15)).tz_localize(now.tz)
    if len(new)>1 or now>=deadline:
        return dict(status,state="MISSED_CAPTURE",missed_session=str(day.date()))
    if now<day.tz_localize(now.tz)+pd.Timedelta(hours=15,minutes=30):
        return dict(status,state="AWAITING_CLOSE")
    if vintage[1].date.max()<day:
        return dict(status,state="AWAITING_DELIVERY")
    sectors,sector_revision=sector_data(root)
    bars,features=inputs(root,vintage,day,sectors)
    with closing(sqlite3.connect(root/"paper.sqlite")) as db, db:
        saved=db.execute("SELECT bars FROM sessions ORDER BY day").fetchall()
    bars=chain_marks(bars,prices,saved)
    columns=["date","symbol","series","open","adj_factor_cumulative","adj_close"]
    with TemporaryDirectory(dir=root) as tmp:
        temp=Path(tmp)
        bars[columns].to_parquet(temp/"bars.parquet",index=False)
        features.to_parquet(temp/"features.parquet",index=False)
        pd.DataFrame({"date":[*days,day+pd.Timedelta(days=1)]}).to_csv(temp/"calendar.csv",index=False)
        receipt=dict(market_revision=revision,sector_revision=sector_revision,features_sha256=digest(temp/"features.parquet"),
                     bars_sha256=digest(temp/"bars.parquet"))
        dest=root/"paper-inputs"/str(day.date())
        dest.mkdir(parents=True,exist_ok=True)
        for name in ("bars.parquet","features.parquet","calendar.csv"):
            (temp/name).replace(dest/name)
        (dest/"source.json").write_text(json.dumps(receipt,indent=2))
        stats=append(root,dest/"bars.parquet",dest/"features.parquet",dest/"calendar.csv")
    return dict(status,state="RECORDED" if stats["status"]=="PENDING" else "FINISHED",recorded_sessions=n+1,
                last_session=str(day.date()),scores=stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    root=p.parse_args().root.resolve()
    try:
        status=run(root)
        save_status(root,status)
        sys.exit(2 if status["state"]=="MISSED_CAPTURE" else 0)
    except Exception:
        save_status(root,dict(state="ERROR",checked_ist=pd.Timestamp.now(tz="Asia/Kolkata").isoformat(),
                              error=traceback.format_exc()))
        raise
