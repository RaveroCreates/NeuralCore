"""Exercise the real framework exporters and execute all notebook code cells against its shipped kit."""
import os, sys, json
from pathlib import Path
os.environ.setdefault("KERAS_BACKEND","torch")
import torch, keras
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"integrations"))
from ncrun import Recorder
output=root/".lab-checks"
output.mkdir(exist_ok=True)
w=[[[1,-.5],[.5,-1]],[[2],[-1]]]
b=[[.5,.5],[.25]]
torch.set_default_dtype(torch.float64)
x=torch.tensor([[2.,-1.]],requires_grad=True)
m=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.ReLU(),torch.nn.Linear(2,1))
with torch.no_grad():
    for op,ww,bb in zip((m[0],m[2]),w,b):
        op.weight.copy_(torch.tensor(ww).T);op.bias.copy_(torch.tensor(bb))
p=m(x);loss=((p-2)**2).mean();loss.backward()
def write_ref(kind,pred,grads):
    (output/(kind+"-reference.json")).write_text(json.dumps({"prediction":float(pred.detach().item()),"delta":[v.detach().tolist() for v in grads]}))
write_ref("torch",p,[m[0].bias.grad,m[2].bias.grad])
def recorder(name):
    return Recorder(name,framework=name,examples=[dict(name="Fixed sample",x=[2,-1],y=[2])],labels=["value"],features=["A","B"])
r=recorder("torch").capture(m)
torch.optim.SGD(m.parameters(),lr=.1).step()
r.capture(m,1,loss=float(loss.item())).save(output/"torch.ncrun")
k=keras.Sequential([keras.Input((2,),dtype="float64"),keras.layers.Dense(2,activation="relu",dtype="float64"),keras.layers.Dense(1,dtype="float64")])
for op,ww,bb in zip(k.layers,w,b):op.set_weights([np.array(ww),np.array(bb)])
p=k(x);loss=((p-2)**2).mean();loss.backward()
write_ref("keras",p,[op.bias.value.grad for op in k.layers])
r=recorder("keras").capture(k)
with torch.no_grad():
    for v in k.trainable_weights:v.value.sub_(.1*v.value.grad)
r.capture(k,1,loss=float(loss.item())).save(output/"keras.ncrun")
for model,kind in [(torch.nn.Sequential(torch.nn.Conv2d(1,1,1)),"torch"),(keras.Sequential([keras.Input((2,2,1)),keras.layers.Conv2D(1,1)]),"keras")]:
    try:recorder(kind).capture(model)
    except ValueError as exc:assert "Unsupported" in str(exc)
    else:raise AssertionError("Unsupported layer accepted")
os.environ.update(NCRUN_INPUT=str(root/"public/downloads"),NCRUN_WORK=str(output/"notebook"))
ns={}
book=json.loads((root/"public/downloads/NeuralCore.ipynb").read_text())
csv=output/"dataset.csv";csv.write_text("a,b,label\n2,-1,A\n1,0,B\n0,2,B\n-2,1,A\n")
for c in book["cells"]:
    if c["cell_type"]=="code":
        exec("".join(c["source"]),ns)
        ns["CSV"]=csv
run=json.loads((output/"notebook/training.ncrun").read_text())
assert len(run["frames"])==21 and run["features"]==["a","b"]
print("Torch, Keras and downloadable notebook round trip completed")

