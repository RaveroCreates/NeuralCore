"""Restore private, per-session checkpoints and export an allowlisted website feed."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from urllib.request import urlopen
import zipfile


FREEZE = "0a18d71403d6ebd685b4380aa7e062d5ed6e9f2b2650eae1189fcfb22b2a705f"
STRATEGIES = ("v11", "v9", "NIFTYBEES")
FILL_FIELDS = ("symbol", "entry", "exit", "shares", "buy_cost", "sell_proceeds", "net_pnl", "reason")


def restore(store, work):
    work.mkdir(parents=True, exist_ok=True)
    if (work/"paper.sqlite").exists():
        raise ValueError("Restore into an empty working directory")
    with zipfile.ZipFile(store/"seed.zip") as seed:
        seed.extractall(work)
    if hashlib.sha256((work/"frozen/freeze.json").read_bytes()).hexdigest() != FREEZE:
        raise ValueError("Unexpected paper experiment")
    with sqlite3.connect(work/"paper.sqlite") as db:
        for path in sorted((store/"days").glob("*.json.gz")):
            with gzip.open(path, "rt", encoding="utf8") as f:
                session, report = json.load(f)
            if session[1] != FREEZE or session[0] != report[0] or not path.name.startswith(session[0]+"."):
                raise ValueError("Session checkpoint identity mismatch")
            db.execute("INSERT INTO sessions VALUES(?,?,?,?,?)",session)
            db.execute("INSERT INTO reports VALUES(?,?,?)",report)
    if (store/"cursor.json").exists():
        shutil.copyfile(store/"cursor.json", work/"paper-status.json")


def unchanged(work):
    path=work/"paper-status.json"
    if not path.exists():
        return False
    status=json.loads(path.read_text())
    if status["state"]=="FINISHED":
        return True
    if status["state"] not in ("RECORDED","AWAITING_CLOSE"):
        return False
    with urlopen("https://huggingface.co/api/datasets/tejhq/indian-markets",timeout=30) as response:
        revision=json.load(response)["sha"]
    return status["market_revision"]==revision


def capture(store, work):
    (store/"days").mkdir(exist_ok=True)
    with sqlite3.connect(work/"paper.sqlite") as db:
        for (day,) in db.execute("SELECT day FROM reports ORDER BY day"):
            target=store/"days"/(day+".json.gz")
            if target.exists():
                continue
            session=db.execute("SELECT * FROM sessions WHERE day=?",(day,)).fetchone()
            report=db.execute("SELECT * FROM reports WHERE day=?",(day,)).fetchone()
            target.write_bytes(gzip.compress(json.dumps([session,report]).encode(),mtime=0))
            inputs=work/"paper-inputs"/day
            if inputs.exists():
                shutil.copytree(inputs,store/"inputs"/day)
    shutil.copyfile(work/"paper-status.json",store/"cursor.json")


def publish(work, path, failed=False):
    status_path=work/"paper-status.json"
    status=json.loads(status_path.read_text()) if status_path.exists() else {}
    with sqlite3.connect(work/"paper.sqlite") as db:
        rows=db.execute("SELECT day,stats,trades FROM reports ORDER BY day").fetchall()
    latest=json.loads(rows[-1][1]) if rows else {}
    ledger=json.loads(rows[-1][2]) if rows else {}
    capital=10000
    portfolios={}
    for name in STRATEGIES:
        metric=latest.get(name,{})
        terminal=latest.get("liquidation",{}).get(name)
        portfolios[name]=dict(
            net=metric.get("net_rupees",0),returnPct=metric.get("return_pct",0),
            drawdownPct=metric.get("max_drawdown_pct",0),
            closed=[{k:t[k] for k in FILL_FIELDS if k in t} for t in ledger.get(name,[])],
            open=[{k:t[k] for k in FILL_FIELDS if k in t} for t in latest.get("positions",{}).get(name,[])],
            liquidationNet=terminal["net_rupees"] if terminal else None)
    history=[dict(day=day,**{name:round(json.loads(stats)[name]["net_rupees"],4) for name in STRATEGIES})
             for day,stats,_ in rows]
    feed=dict(version=1,capital=capital,checkedAt=datetime.now(timezone.utc).isoformat(),
              state="ERROR" if failed else status.get("state","ERROR"),
              verdict=latest.get("status","PENDING"),lastClose=rows[-1][0] if rows else None,
              sessions=len(rows),history=history,portfolios=portfolios)
    path.write_text(json.dumps(feed,separators=(",",":"),allow_nan=False),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["restore","probe","capture","publish"])
    p.add_argument("store",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--failed",action="store_true")
    args=p.parse_args()
    if args.command=="restore":
        restore(args.store,args.work)
    elif args.command=="probe":
        print("idle" if unchanged(args.work) else "run")
    elif args.command=="capture":
        capture(args.store,args.work)
    else:
        publish(args.work,args.output,args.failed)
