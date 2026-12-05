"""Compare all rolling predictions on a continuous ledger and freeze one ensemble."""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch
from baseline import score

from panel import CUTOFF, load_panel
from portfolio import SLIP, market_bars, passive, replay
from train import CANDIDATES, FIRST, fit_fold, fold_dates


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def evaluate(root):
    torch.set_num_threads(1)
    dst=root/"development"
    data,stock,prices,etf=load_panel(root)
    sessions=etf.loc[FIRST:CUTOFF].index
    bars=market_bars(prices,FIRST)
    base=pd.read_parquet(root/"replay/baseline.parquet")
    panel=data[["date","symbol","market60","breadth"]]
    base=panel[panel.date>=FIRST].merge(base,on=["date","symbol"],how="left",validate="one_to_one")
    if base.full.isna().any():
        raise ValueError("Missing V9 score in the comparison universe")
    archive=root/"replay/NeuralCore-V9"
    base["score"]=score(data[data.date>=FIRST],archive/"models",archive/"heads.json")
    base["fraction"]=1.
    signals={"V9":base,"V10-downside":base.assign(fraction=1.-.5*base.high_risk)}
    coverage=pd.read_csv(dst/"filing-coverage.csv")
    candidates=[c for c in CANDIDATES if c!="earnings" or coverage.coverage.ge(.8).all()]
    for name in candidates:
        predictions=pd.concat([pd.read_parquet(dst/f"{name}-{s.date()}.parquet") for s,_ in fold_dates()])
        if not predictions[["date","symbol"]].reset_index(drop=True).equals(base[["date","symbol"]].reset_index(drop=True)):
            raise ValueError("Candidates and benchmarks must score the same rows")
        signals[name]=predictions
    rows=[]
    def record(method,scenario,result):
        metrics,ledger,curve=result
        rows.append(dict(strategy=method,scenario=scenario,**metrics))
        ledger.to_csv(dst/f"{method}-{scenario}-trades.csv",index=False)
        curve.to_parquet(dst/f"{method}-{scenario}-daily.parquet",index=False)
    for name,preds in signals.items():
        ordinary=replay(bars,preds,sessions)
        record(name,"base",ordinary)
        record(name,"double-slip",replay(bars,preds,sessions,2*SLIP))
        trades=ordinary[1]
        omit=None
        if len(trades):
            best=trades.loc[trades.net_pnl.idxmax()]
            omit=(best.signal,best.symbol)
        record(name,"omit-best",replay(bars,preds,sessions,omit=omit))
        if name in ("downside","earnings","V10-downside"):
            target=ordinary[0]["mean_exposure"]
            low,high=0.,1.
            controls=[]
            for _ in range(12):
                f=(low+high)/2
                result=replay(bars,preds,sessions,fixed=f)
                err=result[0]["mean_exposure"]-target
                controls.append((abs(err),f,result))
                if err<0:
                    low=f
                else:
                    high=f
            _,fraction,matched=min(controls,key=lambda x:x[0])
            matched[0]["fixed_fraction"]=fraction
            record(name+"-cash-control","base",matched)
    record("NIFTYBEES","base",passive(etf,sessions))
    record("NIFTYBEES","double-slip",passive(etf,sessions,2*SLIP))
    # Buy-and-hold has a single trade. Removing it leaves cash throughout.
    empty=signals["V9"].iloc[:0]
    record("NIFTYBEES","omit-best",replay(bars,empty,sessions))
    results=pd.DataFrame(rows)
    for name in ("V9","NIFTYBEES"):
        reference=results[results.strategy.eq(name)].set_index("scenario").return_pct
        results["excess_pp_"+name]=results.return_pct-results.scenario.map(reference)
    results.to_csv(dst/"comparison.csv",index=False)
    ranking=results[results.strategy.isin(candidates)&results.scenario.eq("base")].sort_values(
        ["net_rupees","max_drawdown_pct"],ascending=[False,True],kind="stable")
    winner=ranking.iloc[0].strategy
    print(results[results.scenario.eq("base")].to_string(index=False),flush=True)
    frozen=root/"frozen"
    if frozen.exists():
        print("Existing freeze retained");return
    with TemporaryDirectory(dir=root) as temp:
        bundle=Path(temp)/"frozen"
        bundle.mkdir()
        _,history=fit_fold(data,stock,winner,CUTOFF+pd.Timedelta(days=1),data.tail(1),bundle)
        for file in (root/"replay/NeuralCore-V9/models").glob("*"):
            shutil.copy2(file,bundle/file.name)
        shutil.copy2(root/"replay/NeuralCore-V9/heads.json",bundle)
        shutil.copy2(dst/"comparison.csv",bundle)
        manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),last_development_date=str(CUTOFF.date()),
                      candidate=winner,selection="Highest continuous after-cost development P&L, then smallest drawdown",
                      capital=10000,seeds=[17,42,101],history=history,
                      files={f.name:digest(f) for f in bundle.iterdir()},
                      code={f.name:digest(f) for f in Path(__file__).parent.glob("*.py")})
        (bundle/"freeze.json").write_text(json.dumps(manifest,indent=2))
        bundle.rename(frozen)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    evaluate(parser.parse_args().root)

