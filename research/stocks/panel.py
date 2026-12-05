"""Assemble the dated, investable universe and next-open supervised targets."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


CUTOFF = pd.Timestamp("2026-12-04")
MARKET = ["index20", "index60", "index_vol20", "breadth50", "sector20", "sector_missing"]
RISK = ["downside", "gap"]
EARNINGS = ["earnings_yoy", "earnings_missing"]
TARGETS = ["excess5", "excess20", "rank_target", "stop5", "stop20"]


def load_panel(root):
    base = root / "replay"
    stock_cols = json.loads((base / "features.json").read_text()) + ["sector_relative", "sector_missing"]
    candidates = pd.read_parquet(base / "features.parquet")
    prices = pd.read_parquet(base / "prices.parquet").merge(pd.read_parquet(base / "identity.parquet"),
                                                            on=["date","symbol"], validate="one_to_one")
    prices = prices.sort_values(["date", "symbol"])
    days = pd.DatetimeIndex(prices.date.unique()).sort_values()
    constituents = pd.read_parquet(root / "snapshot/universe/nse_liquid.parquet")
    constituents = constituents[constituents["rank"] <= 200].copy()
    # Membership remains effective only inside its published interval.
    constituents["date"] = pd.to_datetime(constituents["rebalance_date"]).astype("datetime64[ns]")
    prices["date"] = pd.to_datetime(prices.date).astype("datetime64[ns]")
    pool = pd.merge_asof(prices, constituents.sort_values("date")[["date","symbol","rank","valid_to"]],
                         by="symbol", on="date", direction="backward")
    pool = pool[(pool.date <= pd.to_datetime(pool.valid_to)) & pool["isin"].str.startswith("INE",na=False)
                & pool.series.eq("EQ")].sort_values(["date","rank","symbol"]).groupby("date").head(100).copy()
    counts = pool.groupby("date").size()
    if (counts.loc["2023":] != 100).any():
        raise ValueError("Incomplete comparison universe on a development session")
    sectors = pd.read_parquet(root/"snapshot/sectors.parquet")
    # Only use observed fund disclosures. Early reconstructed memberships have synthetic weights.
    sectors = sectors[sectors.shares_held.notna() & sectors.industry.notna()].copy()
    sectors["date"] = pd.to_datetime(sectors.pit_available_date).astype("datetime64[ns]") + pd.Timedelta(days=1)
    sectors = sectors.sort_values("date").drop_duplicates(["date","isin"])
    pool = pd.merge_asof(pool.sort_values("date"),sectors[["date","isin","industry"]],
                         by="isin",on="date",direction="backward",tolerance=pd.Timedelta(days=120))
    closes = prices.pivot(index="date",columns="symbol",values="adj_close")
    opens = prices.assign(adjusted=prices.open * prices.adj_factor_cumulative).pivot(index="date",columns="symbol",values="adjusted")
    def lookup(matrix, rows):
        return matrix.to_numpy()[matrix.index.get_indexer(rows.date),matrix.columns.get_indexer(rows.symbol)]
    past20 = closes.pct_change(20,fill_method=None)
    pool["r20_universe"] = lookup(past20,pool)
    avg50 = closes.rolling(50).mean()
    breadth = (closes > avg50).astype(float).where(avg50.notna() & closes.notna())
    pool["above"] = lookup(breadth,pool)
    pool["breadth50"] = pool.groupby("date").above.transform("mean")
    pool["sector20"] = pool.groupby(["date","industry"]).r20_universe.transform("mean")
    pool["sector_missing"] = pool.sector20.isna().astype(float)
    pool["sector20"] = pool.sector20.fillna(0.)
    pool["sector_relative"] = (pool.r20_universe - pool.sector20).where(pool.sector_missing.eq(0),0.)
    d = candidates.merge(pool[["date","symbol","isin","close","sector20","sector_relative","sector_missing","breadth50"]],
                         on=["date","symbol"], validate="one_to_one")
    etf = pd.concat([pd.read_parquet(p,filters=[("symbol","==","NIFTYBEES"),("series","==","EQ")])
                     for p in sorted((root/"snapshot/prices_adjusted").glob("nse_*.parquet"))])
    etf.index = pd.to_datetime(etf.date)
    etf = etf.reindex(days)
    # NIFTYBEES is the tradable index proxy for both context and excess-return targets.
    ec = etf.adj_close
    eo = etf.open * etf.adj_factor_cumulative
    for key, series in [("index20",ec.pct_change(20,fill_method=None)),("index60",ec.pct_change(60,fill_method=None)),
                        ("index_vol20",ec.pct_change(fill_method=None).rolling(20).std())]:
        d[key] = d.date.map(series)
    peak = lookup(opens.shift(-1),d)
    valid = np.isfinite(peak)
    hit = np.zeros(len(d),dtype=bool)
    for h in range(1,21):
        future = lookup(closes.shift(-h),d)
        valid &= np.isfinite(future)
        peak = np.maximum(peak,future)
        hit |= future <= .88*peak
        if h in (5,20):
            d[f"stop{h}"] = np.where(valid,hit,np.nan)
            d[f"excess{h}"] = d[f"return_{h}"] - d.date.map(ec.shift(-h)/eo.shift(-1)-1)
    d["rank_target"] = d.groupby("date").excess20.rank(pct=True)
    d["label_end"] = d.date.map(pd.Series(days,index=days).shift(-20))
    d["earnings_yoy"],d["earnings_missing"] = 0.,1.
    filings = root/"filings.csv"
    if filings.exists():
        f = pd.read_csv(filings)
        f = f[f.verified.eq(1) & np.isfinite(f.earnings_yoy)].copy()
        f["available"] = pd.to_datetime(f.publication_time,utc=True).dt.as_unit("ns")
        d["close_time"] = (pd.to_datetime(d.date).dt.tz_localize("Asia/Kolkata") + pd.Timedelta(hours=15,minutes=30)).dt.tz_convert("UTC").dt.as_unit("ns")
        d = pd.merge_asof(d.drop(columns=EARNINGS).sort_values("close_time"),f.sort_values("available")[["isin","available","earnings_yoy"]],
                          by="isin",left_on="close_time",right_on="available",direction="backward",tolerance=pd.Timedelta(days=180))
        d["earnings_missing"] = d.earnings_yoy.isna().astype(float)
        d["earnings_yoy"] = d.earnings_yoy.fillna(0.)
    if days.max() != CUTOFF:
        raise ValueError("Expected the pinned December 4 snapshot")
    return d.sort_values(["date","symbol"]).dropna(subset=stock_cols+MARKET),stock_cols,prices,etf
