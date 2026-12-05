"""Reproduce Kaggle V10's complete opportunity, sizing and trade ledger."""
import argparse
import ast
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from prepare import V9_HASHES, verified_cell


def verify(root):
    base, original, out = (root/name for name in ("replay","original-v10","verified-v10"))
    out.mkdir(exist_ok=True)
    prices = pd.read_parquet(base/"prices.parquet")
    matrix = prices.pivot(index="date",columns="symbol",values="open").sort_index()
    dates = matrix.index
    features = pd.read_parquet(base/"features.parquet",columns=["date","symbol","i","j","market60","breadth"])
    signals = pd.read_parquet(base/"baseline.parquet").merge(features,on=["date","symbol"],validate="one_to_one")
    # V10 read the V9 forecasts from the exported CSV (8 significant digits).
    forecasts = pd.read_csv(base/"NeuralCore-V9/forecasts.csv.gz",usecols=["date","symbol","full"],parse_dates=["date"])
    signals = signals.drop(columns="full").merge(forecasts,on=["date","symbol"],validate="one_to_one")
    source = verified_cell(root,"v9",6,V9_HASHES[6])
    fn = ast.get_source_segment(source,ast.parse(source).body[0])
    cell = verified_cell(root,"v10",0,"feee1cbaaa205346e5ed8f4451f63e62355de365d284d830fa24e505f0324211")
    v9data = verified_cell(root,"v9",1,V9_HASHES[1])
    ctx = dict(np=np,pd=pd,dates=dates,horizon=60,raw_open=matrix.to_numpy(),signals=signals,
               adj_close=prices.pivot(index="date",columns="symbol",values="adj_close").to_numpy(),
               adj_open=matrix.to_numpy()*prices.pivot(index="date",columns="symbol",values="adj_factor_cumulative").to_numpy(),
               prior=pd.read_csv(base/"NeuralCore-V9/portfolio.csv"),replay_code=fn,work=out,
               events=pd.read_csv(original/"earnings_evidence.csv",parse_dates=["signal"]))
    exec(v9data[v9data.index("def fee("):v9data.index("raw_open=")],ctx)
    exec(cell[cell.index("replay_code=replay_code.replace"):],ctx)
    risk=joblib.load(base/"downside.joblib")
    ctx.update(best=(None,risk["epoch"]),threshold=risk["threshold"],train=range(18889),valid=range(3850))
    exec(verified_cell(root,"v10",3,"a05933dc29efdedbe9513e2fba429313f0132b52da42a08f4ff2284b34ad4b82"),ctx)
    summary={}
    for name,keys in [("trades",["cohort","period","offset","model","signal","symbol"]),
                      ("baseline_opportunities",["cohort","period","offset","signal","symbol"]),
                      ("results",["cohort","period","offset","model"]),("validation",["epoch"])]:
        def table(path):
            df=pd.read_csv(path).set_index(keys,verify_integrity=True).sort_index()
            return df.sort_index(axis=1)
        a=table(original/f"{name}.csv")
        b=table((base if name=="validation" else out)/f"{name}.csv")
        pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-8,rtol=1e-11)
        summary[name]=len(a)
    summary.update(kernel_version=378352221,epoch=risk["epoch"],risk_threshold=risk["threshold"],
                   max_abs_pnl_error=float((pd.read_csv(original/"results.csv").net_pnl-pd.read_csv(out/"results.csv").net_pnl).abs().max()))
    (out/"verification.json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
