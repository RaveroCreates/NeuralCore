"""Fit the prespecified stock graphs and write out-of-fold predictions."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from panel import CUTOFF, EARNINGS, MARKET, RISK, TARGETS, load_panel


SEEDS = (17, 42, 101)
CANDIDATES = ("stock", "context", "downside", "earnings")
FIRST = pd.Timestamp("2023-06-05")


def block(inputs, wide, narrow):
    return nn.Sequential(nn.Linear(inputs,wide),nn.ReLU(),nn.Linear(wide,narrow),nn.ReLU())


class Graph(nn.Module):
    def __init__(self, width, candidate):
        super().__init__()
        self.stock = block(width,64,32)
        self.context = block(len(MARKET),32,16) if candidate != "stock" else None
        encoded = 48 if self.context is not None else 32
        self.forecast = nn.Linear(encoded,3)
        self.downside = nn.Sequential(block(encoded+len(RISK),32,16),nn.Linear(16,2)) if candidate in ("downside","earnings") else None

    def forward(self, s, m, r):
        x = self.stock(s)
        if self.context is not None:
            x = torch.cat([x,self.context(m)],dim=1)
        risk = self.downside(torch.cat([x,r],dim=1)) if self.downside is not None else None
        return self.forecast(x),risk


def fold_dates():
    start = FIRST
    while start <= CUTOFF:
        end = start + pd.DateOffset(months=6)
        yield start,end
        start = end


def loss(model, inputs, targets):
    y, risk = model(*inputs)
    total = nn.functional.smooth_l1_loss(y[:,:2],targets[:,:2]) + nn.functional.mse_loss(y[:,2],targets[:,2])
    if risk is not None:
        total = total + nn.functional.binary_cross_entropy_with_logits(risk,targets[:,3:])
    return total


def transform(rows, schema, centers, scales):
    return [torch.tensor(np.clip((rows[cols].to_numpy()-center)/scale,-6,6),dtype=torch.float32)
            for cols,center,scale in zip(schema,centers,scales)]


def predict(model, inputs, sigma):
    with torch.no_grad():
        p, r = model(*inputs)
        out = p.numpy().copy()
        out[:,:2] *= sigma
        return np.column_stack([out,torch.sigmoid(r).numpy() if r is not None else np.zeros((len(out),2))])


def fit_fold(data, stock, candidate, start, test, bundle=None):
    cutoff = start - pd.DateOffset(months=6)
    labels = data.dropna(subset=TARGETS+["label_end"])
    train = labels[(labels.label_end < cutoff) & (labels.i % 5 == 0)]
    valid = labels[(labels.date >= cutoff) & (labels.label_end < start)]
    if train.empty or valid.empty or test.empty:
        raise ValueError(f"Empty split at {start}")
    schema = [stock+(EARNINGS if candidate=="earnings" else []),MARKET,RISK]
    centers = [train[c].mean().to_numpy() for c in schema]
    scales = [train[c].std(ddof=0).clip(lower=1e-6).to_numpy() for c in schema]
    inputs,val_inputs,scoring = [transform(rows,schema,centers,scales) for rows in (train,valid,test)]
    sigma = train[TARGETS[:2]].std().clip(lower=1e-6).to_numpy()
    def targets(rows):
        y = rows[TARGETS].to_numpy().copy()
        y[:,:2] /= sigma
        return torch.tensor(y,dtype=torch.float32)
    y,yval = targets(train),targets(valid)
    results,history = [],[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Graph(len(schema[0]),candidate)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
        best,best_ep,best_weights = float("inf"),0,None
        for ep in range(1,201):
            for idx in torch.randperm(len(y)).split(1024):
                optimizer.zero_grad()
                objective = loss(model,[x[idx] for x in inputs],y[idx])
                objective.backward()
                optimizer.step()
            with torch.no_grad():
                value = loss(model,val_inputs,yval).item()
            if value < best:
                best,best_ep,best_weights = value,ep,copy.deepcopy(model.state_dict())
            if ep-best_ep >= 20:
                break
        model.load_state_dict(best_weights)
        results.append(predict(model,scoring,sigma))
        history.append(dict(candidate=candidate,fold=str(start.date()),seed=seed,rows=len(y),
                            inner_rows=len(yval),epochs=ep,best_epoch=best_ep,validation_loss=best))
        if bundle is not None:
            torch.save(best_weights,bundle/f"seed-{seed}.pt")
    if bundle is not None:
        manifest = dict(candidate=candidate,schema=schema,centers=[x.tolist() for x in centers],
                        scales=[x.tolist() for x in scales],sigma=sigma.tolist(),seeds=SEEDS)
        (bundle/"model.json").write_text(json.dumps(manifest))
    pred = test[["date","symbol","market60","breadth"]].copy()
    pred[["excess5","excess20","score","risk5","risk20"]] = np.mean(results,axis=0)
    pred["fraction"] = np.where((pred.risk5+pred.risk20)/2>=.5,.5,1.)
    return pred,history


def develop(root):
    torch.set_num_threads(1)
    dst = root/"development"
    dst.mkdir(exist_ok=True)
    data,stock,_,_ = load_panel(root)
    coverage = []
    for start,end in fold_dates():
        eligible = data[(data.date>=start)&(data.date<end)&(data.market60>0)&(data.breadth>.5)]
        coverage.append(dict(start=str(start.date()),end=str(end.date()),eligible=len(eligible),
                             coverage=1-eligible.earnings_missing.mean()))
    pd.DataFrame(coverage).to_csv(dst/"filing-coverage.csv",index=False)
    for candidate in CANDIDATES:
        if candidate=="earnings" and not all(c["coverage"]>=.8 for c in coverage):
            continue
        for start,end in fold_dates():
            name = f"{candidate}-{start.date()}"
            file = dst/f"{name}.parquet"
            if file.exists() and (dst/f"{name}.json").exists():
                continue
            test = data[(data.date>=start)&(data.date<end)]
            pred,history = fit_fold(data,stock,candidate,start,test)
            pred.to_parquet(file,index=False)
            (dst/f"{name}.json").write_text(json.dumps(history))
            print(name,len(pred),[h["best_epoch"] for h in history],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    develop(parser.parse_args().root)
