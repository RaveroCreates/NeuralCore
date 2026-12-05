"""Exercise the frozen ensemble, ledger clock and accounting in an isolated database."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from live_feed import ORIGINAL, inputs, read_vintage
from panel import load_panel
from paper import append, decision
from run_paper import chain_marks


def check(root):
    vintage=read_vintage(root,ORIGINAL,2026)
    sectors=pd.read_parquet(root/"snapshot/sectors.parquet")
    config=json.loads((root/"frozen/model.json").read_text())
    cols=list(dict.fromkeys(sum(config["schema"],[])))
    ref=load_panel(root)[0]
    nov=pd.Timestamp("2026-11-30")
    _,f=inputs(root,vintage,nov,sectors)
    x=f.set_index("symbol").sort_index()[cols]
    y=ref[ref.date==nov].set_index("symbol").sort_index()[cols]
    assert len(x) and x.index.equals(y.index)
    np.testing.assert_allclose(x.to_numpy(float),y.to_numpy(float),rtol=1e-8,atol=1e-9)
    with TemporaryDirectory(dir=root) as tmp:
        shadow=Path(tmp)
        shutil.copytree(root/"frozen",shadow/"frozen")
        # Only the disposable experiment clock is moved to exercise two real closes.
        file=shadow/"frozen/freeze.json"
        freeze=json.loads(file.read_text())
        freeze.update(created_utc="2026-12-02T15:00:00Z",last_development_date="2026-12-02")
        file.write_text(json.dumps(freeze))
        days=pd.to_datetime(["2026-12-03","2026-12-04","2026-12-07"])
        pd.DataFrame({"date":days}).to_csv(shadow/"calendar.csv",index=False)
        for i,day in enumerate(days[:2]):
            bars,features=inputs(root,vintage,day,sectors)
            if i:
                with closing(sqlite3.connect(shadow/"paper.sqlite")) as db, db:
                    recorded=db.execute("SELECT bars FROM sessions").fetchall()
                anchored=chain_marks(bars,vintage[0],recorded)
                np.testing.assert_allclose(anchored.adj_close.to_numpy(float),bars.adj_close.to_numpy(float))
                bars=anchored
            bars.to_parquet(shadow/"bars.parquet",index=False)
            features.to_parquet(shadow/"features.parquet",index=False)
            paths=[shadow,shadow/"bars.parquet",shadow/"features.parquet",shadow/"calendar.csv"]
            with patch("paper.datetime") as clock:
                clock.now.return_value=datetime(day.year,day.month,day.day,13,tzinfo=timezone.utc)
                result=append(*paths)
                assert result["status"]=="PENDING"
                assert (result["v11"]["turnover"]>0)==bool(i)
                try:
                    append(*paths)
                except ValueError as exc:
                    assert "next unrecorded" in str(exc)
                else:
                    raise AssertionError("Duplicate close accepted")
                clock.now.return_value=datetime(2026,12,8,10,tzinfo=timezone.utc)
                try:
                    append(*paths)
                except ValueError as exc:
                    assert "following open" in str(exc)
                else:
                    raise AssertionError("Late close accepted")
        with closing(sqlite3.connect(shadow/"paper.sqlite")) as db, db:
            assert db.execute("SELECT count(*) FROM reports").fetchone()[0]==2
    a=dict(trades=30,return_pct=4,max_drawdown_pct=1)
    b=dict(trades=35,return_pct=2,max_drawdown_pct=2)
    mature=nov+pd.DateOffset(months=6)
    assert decision(nov,mature,a,b,b)=="PASS"
    assert decision(nov,mature,a,b,dict(b,return_pct=4))=="FAIL"
    assert decision(nov,mature,dict(a,trades=29),b,b)=="PENDING"
    assert decision(nov,mature-pd.Timedelta(days=1),a,b,b)=="PENDING"
    print(f"PASS: {len(x)} historical feature vectors; two-close frozen-model replay, next-open fills, duplicate and late rejection, promotion gates.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    check(p.parse_args().root)
