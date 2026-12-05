"""Rebuild the recorded V9 and V10 baselines from their versioned Kaggle cells."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


V9_HASHES = [
    "816acf553f439712c85e7488ec80d853fbb3ff609c40a7809437f5c47254cda8",
    "e14986ed1bd4e4957eca4f05143f6f07cdfa0cad7057f3e3f998a8c30e5f6b85",
    "25199ac0884545d8d2e8c0906f2743c9dfcf3db8c936106158041902b988a55b",
    "670d53e54fccdbd612a1c4cdbd33df79e99360db91c42a3f2b127b4d9f00b006",
    "854465e585377126dd44fed226b219d13f96aa0a52f56ddb3e4919b9e14fa1fd",
    "464bad185addbcab3480adca75adb3bea76a1f5cb3c3e887b075bf2b9c361015",
    "3689a5c7dc72aaa889271f84cd424bcba2b5db4c444acc752ccdcca55d2058f6",
]
V10_RISK = "6af94fd01be7cc8b21ed8e3e991120482c30b76cb46c32b0f91efc044a543bc7"


def verified_cell(root, version, number, digest):
    source = (root / f"{version}-{number}.py").read_bytes().decode("utf8")
    if hashlib.sha256(source.encode()).hexdigest() != digest:
        raise ValueError(f"Unexpected {version} source cell {number}")
    return source.replace("\r\n", "\n")


def main(root):
    root = root.resolve()
    work = root / "replay"
    work.mkdir(exist_ok=True)
    cells = [verified_cell(root, "v9", i, h) for i, h in enumerate(V9_HASHES)]
    ctx = {"local_work": work, "snapshot": root / "snapshot"}
    def run(source):
        exec(compile(source, "<versioned research notebook>", "exec"), ctx)
    run(cells[0].replace("work=Path('/kaggle/working')", "work=local_work"))
    data = cells[1]
    start = data.index("def read_frame(")
    end = data.index("members=read_frame", start)
    data = data[:start] + "def read_frame(rel,cols=None): return pd.read_parquet(snapshot/rel,columns=cols)\n" + data[end:]
    data = data.replace("'/kaggle/working/dataset_audit.csv'", "work/'dataset_audit.csv'")
    data = data.replace("del bars,trend,liquidity,risk", """
identity=bars[['date','symbol','isin']].copy()
identity.to_parquet(work/'identity.parquet',index=False)
bars[['date','symbol','open','close','adj_close','adj_factor_cumulative','series']].to_parquet(work/'prices.parquet',index=False)
del bars,trend,liquidity,risk
""")
    run(data)
    run(cells[2])
    run(cells[3])
    run("frame.to_parquet(work/'features.parquet',index=False); (work/'features.json').write_text(json.dumps(list(dict.fromkeys(sum(groups.values(),[])))+ds))")
    # The original notebook wrote the reference tables and trained eight Java heads.
    run(cells[4])
    run(cells[5])
    run(cells[6])
    run("""signals=signals.merge(identity,on=['date','symbol'],validate='one_to_one')
signals['equity_security']=signals['isin'].str.startswith('INE',na=False)
frame=frame.merge(identity,on=['date','symbol'],validate='one_to_one')
frame['equity_security']=frame['isin'].str.startswith('INE',na=False)
""")
    run(verified_cell(root, "v10", 1, V10_RISK))
    signals = ctx["signals"]
    signals[["date", "symbol", "full", "high_risk", "eligible_primary", "equity_security"]].to_parquet(work/"baseline.parquet",index=False)
    equity = signals[signals.eligible_primary & signals.equity_security]
    original = signals[signals.eligible_primary]
    reports = []
    for name, df in [("v9-original", original), ("v9-equities", equity)]:
        for period, lo, hi in [("early","2023-01-01","2025-01-01"),("recent","2025-01-01","2026-12-05")]:
            m,t,_ = ctx["replay"](df,lo,hi,"full")
            t.to_csv(work/f"{name}-{period}.csv",index=False)
            reports.append(dict(strategy=name,period=period,**m))
    pd.DataFrame(reports).to_csv(work/"reconciliation.csv",index=False)
    a,b=[pd.read_csv(work/f"{k}-recent.csv").sort_values(["entry","symbol"]).reset_index(drop=True)
         for k in ("v9-original","v9-equities")]
    delta=a.merge(b,on=["signal","entry","symbol","shares","exit"],how="outer",indicator=True)
    delta[delta._merge!="both"].sort_values("entry").to_csv(work/"differing-trades.csv",index=False)
    print(pd.DataFrame(reports).to_string(index=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)

