"""Check for the 15 December 2026 direction review, section 2.1.

Trains the E8 heads (imported unchanged from experiments/e08-ionq-llm-head/run.py) on a
synthetic, linearly separable 768-dimension problem and prints gradient norm at the first
step, then (steps, train accuracy, test accuracy). Needs the `ml` extra. About 4 minutes on 4 CPU threads.

    uv run python docs/reviews/2026-12-15-direction/e8_check.py
"""
import sys, importlib.util, numpy as np, torch
from torch import nn
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('e8',ROOT/'experiments'/'e08-ionq-llm-head'/'run.py'); e8=importlib.util.module_from_spec(spec); spec.loader.exec_module(e8)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(4)
def data(seed,n):
    rng=np.random.default_rng(seed); w=np.random.default_rng(7).normal(size=768)
    y=rng.integers(0,2,size=n); x=(rng.normal(size=(n,768))+np.outer(2*y-1,w/np.linalg.norm(w))*2.5).astype(np.float32)
    return x,y
for seed in (0,):
    xtr,ytr=data(seed,128); xte,yte=data(100+seed,872)
    sc=StandardScaler(); xtr=sc.fit_transform(xtr).astype(np.float32); xte=sc.transform(xte).astype(np.float32)
    print('seed',seed,'LR',(LogisticRegression(C=0.01,max_iter=1000).fit(xtr,ytr).predict(xte)==yte).mean(),flush=True)
    xt=torch.from_numpy(xtr); yt=torch.from_numpy(ytr.astype(np.float32)); xe=torch.from_numpy(xte)
    for name,fn in [('mlp',lambda: e8.MatchedMLPHead(768,10)),('pqc_ent',lambda: e8.QuantumPQCHead(768,10,3,entangle=True)),('pqc_noent',lambda: e8.QuantumPQCHead(768,10,3,entangle=False))]:
        torch.manual_seed(seed); m=fn(); opt=torch.optim.AdamW(m.parameters(),lr=1e-2,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss(); out=[]
        for ep in range(1,151):
            m.train(); opt.zero_grad(); l=lf(m(xt),yt); l.backward()
            if ep==1: g=float(sum((p.grad**2).sum() for p in m.parameters())**0.5)
            opt.step()
            if ep in (40,150):
                m.eval()
                with torch.no_grad(): out.append((ep, round(float(((m(xt)>0).long().numpy()==ytr).mean()),3), round(float(((m(xe)>0).long().numpy()==yte).mean()),3)))
        print(' ',name,'grad0=%.4f'%g,'(steps,train,test):',out,flush=True)
