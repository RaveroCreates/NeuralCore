"""Apply the archived V9 parameters, then rank within the supplied daily universe."""
import json

import numpy as np

from portfolio import fee, shares


def forward(doc, x):
    for layer, p in zip(doc["layers"],doc["frames"][-1]["params"],strict=True):
        x=x@np.asarray(p["weights"])+p["bias"]
        if layer["activation"]=="leaky_relu":
            x=np.where(x>=0,x,.01*x)
        elif layer["activation"]=="relu":
            x=np.maximum(x,0)
        elif layer["activation"]=="sigmoid":
            x=1/(1+np.exp(-np.clip(x,-700,700)))
        elif layer["activation"]=="softmax":
            x=np.exp(x-x.max(axis=1,keepdims=True))
            x=x/x.sum(axis=1,keepdims=True)
        else:
            raise ValueError(layer["activation"])
    return x


def score(data, models, heads):
    df=data.copy()
    def apply(tag,sc):
        doc=json.loads((models/(tag+".ncrun")).read_text())
        limit=sc.get("clip",6)
        x=np.clip((df[sc["features"]].to_numpy()-sc["center"])/sc["scale"],-limit,limit)
        return doc,forward(doc,x)
    for name in ("trend","liquidity","risk","meta"):
        tag="v8_"+name
        sc=json.loads((models/(tag+"_scaler.json")).read_text())
        doc,p=apply(tag,sc)
        df["p_"+name]=p[:,doc["labels"].index("win")]
    registry=json.loads(heads.read_text())
    px=df.close.to_numpy()
    q=np.array([shares(2500,p*1.0005) for p in px])
    buy=q*px*1.0005
    cost=buy+np.array([fee(v) for v in buy])
    utility=[]
    for h in (5,20,60):
        tag=f"full_{h}"
        _,p=apply(tag,registry[tag])
        sell=q*px*(1+p@registry[tag]["means"])*.9995
        utility.append((sell-np.array([fee(v,True) for v in sell])-cost)/2500/np.sqrt(h))
    df["utility"]=np.max(utility,axis=0)
    ranks=df.groupby("date")[["risk_strength","p_meta","utility"]].rank(pct=True)
    return ranks.to_numpy()@np.array([.7,.15,.15])
