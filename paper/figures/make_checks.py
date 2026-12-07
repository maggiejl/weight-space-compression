"""Extra non-LLM checks for the paper: Gaussian-input distillation references (random and pruned+LS start),
timings, Fable edit-only W2 vs the least-squares solution, and paired CIs against the scripts rung.

Usage (from the repo root): .venv/bin/python paper/figures/make_checks.py
"""
import sys,time,json,numpy as np
from pathlib import Path
sys.path.insert(0,'.')
from weightedit.teachers import load_teacher,get_data
from weightedit.mlp import forward,softmax,train,init_mlp
from weightedit.references import magnitude_keep,refit,relu_hidden
from weightedit.prompts import parse_student_json
t=load_teacher("h16"); d=get_data(); tr=t.rounded
yt=forward(t.params,d.X_test).argmax(1); yo=forward(t.params,d.X_ood).argmax(1)
sizes=t.meta["student_sizes"]
G=np.random.default_rng(7).normal(size=(20000,12)); TG=softmax(forward(tr,G))
Gs=np.random.default_rng(123).normal(size=(20000,12))
lsinit=refit(tr,magnitude_keep(tr),Gs,forward(tr,Gs))[0]
def score(s): return (forward(s,d.X_test).argmax(1)==yt).mean(),(forward(s,d.X_ood).argmax(1)==yo).mean()
for steps in [3000,20000]:
  for name,mk in [("gauss distill, random init",lambda s:init_mlp(sizes,np.random.default_rng(100+s))),("gauss distill, from prune+LS",lambda s:lsinit)]:
    res=[];t0=time.time()
    for s in range(3):
        st=train(mk(s),G,TG,steps,np.random.default_rng(2000+s),lr=5e-3,batch_size=64)[0]; res.append(score(st))
    r=np.array(res); print(steps,name,"test %.3f (%s) ood %.3f  %.1fs/run"%(r[:,0].mean(),", ".join("%.3f"%x for x in r[:,0]),r[:,1].mean(),(time.time()-t0)/3))
# data distillation timing
T=softmax(forward(tr,d.X_train)); t0=time.time()
train(init_mlp(sizes,np.random.default_rng(0)),d.X_train,T,3000,np.random.default_rng(0),lr=5e-3,batch_size=64)
print("data distill 3000 steps: %.1fs"%(time.time()-t0))
t0=time.time(); refit(tr,magnitude_keep(tr),Gs,forward(tr,Gs)); print("LS refit: %.3fs"%(time.time()-t0))
# Fable W2 vs LS solution for its own kept units
for s in range(3):
    st=parse_student_json(Path(f"results_claude/workspaces/claude-fable-5.2__h16__edit_only__s{s}/student.json").read_text(),sizes)
    W1t=np.array(tr["W1"]); b1t=np.array(tr["b1"]); keep=[]
    for j in range(st["W1"].shape[1]):
        v=np.r_[st["W1"][:,j],st["b1"][j]]; c=[np.dot(v,np.r_[W1t[:,i],b1t[i]])/np.linalg.norm(v)/np.linalg.norm(np.r_[W1t[:,i],b1t[i]]) for i in range(16)]
        keep.append(int(np.argmax(c)))
    ls=refit(tr,keep,Gs,forward(tr,Gs))[0]
    # rescale for possible unit scaling: compare W2 rows scaled by unit norm ratio
    sc=np.array([np.linalg.norm(st["W1"][:,j])/np.linalg.norm(W1t[:,k]) for j,k in enumerate(keep)])
    a=(st["W2"]*sc[:,None]).ravel(); b=ls["W2"].ravel()
    teach=np.array(tr["W2"])[keep].ravel()
    print("fable s%d keep=%s corr(W2,LS)=%.3f corr(teacherW2,LS)=%.3f corr(W2,teacherW2)=%.3f normratio=%.2f"%(s,sorted(keep),np.corrcoef(a,b)[0,1],np.corrcoef(teach,b)[0,1],np.corrcoef(a,teach)[0,1],np.linalg.norm(a)/np.linalg.norm(b)))

from weightedit.analyze import load_rows
rows=[r for r in load_rows(Path("results_claude")) if r["arch"]=="h16" and r["usable"]]
def paired(A,B,n=2000):
    A,B=np.stack(A),np.stack(B); rng=np.random.default_rng(0); out=[]
    for _ in range(n):
        x=rng.integers(0,A.shape[1],A.shape[1])
        out.append(A[rng.integers(0,len(A),len(A))][:,x].mean()-B[rng.integers(0,len(B),len(B))][:,x].mean())
    lo,hi=np.percentile(out,[2.5,97.5]); return f"{A.mean()-B.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
vec=lambda s:forward(s,d.X_test).argmax(1)==yt
warm=[vec(train(lsinit,G,TG,3000,np.random.default_rng(2000+s),lr=5e-3,batch_size=64)[0]) for s in range(3)]
cold=[vec(train(init_mlp(sizes,np.random.default_rng(100+s)),G,TG,3000,np.random.default_rng(2000+s),lr=5e-3,batch_size=64)[0]) for s in range(3)]
cold20=[vec(train(init_mlp(sizes,np.random.default_rng(100+s)),G,TG,20000,np.random.default_rng(2000+s),lr=5e-3,batch_size=64)[0]) for s in range(3)]
sc=[r["_agree"] for r in rows if r["harness"]=="scripts"]
print("warm3000 - scripts pooled", paired(warm,sc))
print("scripts pooled - cold3000", paired(sc,cold)); print("scripts pooled - cold20000", paired(sc,cold20))
print("warm - cold3000", paired(warm,cold))

# --- added after review: budget dependence of the warm start, OOD, and one-shot students vs data-free training
yo_=yo
vecO=lambda s:forward(s,d.X_ood).argmax(1)==yo_
warmS=[train(lsinit,G,TG,3000,np.random.default_rng(2000+s),lr=5e-3,batch_size=64)[0] for s in range(3)]
warm20S=[train(lsinit,G,TG,20000,np.random.default_rng(2000+s),lr=5e-3,batch_size=64)[0] for s in range(3)]
coldS=[train(init_mlp(sizes,np.random.default_rng(100+s)),G,TG,3000,np.random.default_rng(2000+s),lr=5e-3,batch_size=64)[0] for s in range(3)]
cold20S=[train(init_mlp(sizes,np.random.default_rng(100+s)),G,TG,20000,np.random.default_rng(2000+s),lr=5e-3,batch_size=64)[0] for s in range(3)]
V=lambda L:[vec(s) for s in L]
print("warm20k - cold20k", paired(V(warm20S),V(cold20S)))
print("warm3k - cold20k", paired(V(warmS),V(cold20S)))
print("OOD warm3k - cold3k", paired([vecO(s) for s in warmS],[vecO(s) for s in coldS]))
print("OOD warm20k - cold20k", paired([vecO(s) for s in warm20S],[vecO(s) for s in cold20S]))
nt=[r["_agree"] for r in rows if r["harness"]=="scripts_notrain"]
print("notrain pooled - cold3k", paired(nt,V(coldS))); print("notrain pooled - cold20k", paired(nt,V(cold20S)))
fnt=[r["_agree"] for r in rows if r["harness"]=="scripts_notrain" and r["model"]=="claude-fable-5.2"]
print("Fable notrain - cold20k", paired(fnt,V(cold20S)))
fe=[r["_agree"] for r in rows if r["harness"]=="edit_only" and r["model"]=="claude-fable-5.2"]
print("Fable edit - cold3k", paired(fe,V(coldS)))
print("Fable edit-only wall-clock s:", [round(json.load(open(f"results_claude/runs/{r['model']}__h16__edit_only__s{r['seed']}.json"))["seconds"]) for r in rows if r["harness"]=="edit_only" and r["model"]=="claude-fable-5.2"])

# --- how much of the distance from the teacher's output weights to the least-squares solution Fable closed
for s in range(3):
    st = parse_student_json(Path(f"results_claude/workspaces/claude-fable-5.2__h16__edit_only__s{s}/student.json").read_text(), sizes)
    W1t = np.array(tr["W1"]); b1t = np.array(tr["b1"]); keep = []
    for j in range(st["W1"].shape[1]):
        v = np.r_[st["W1"][:, j], st["b1"][j]]
        keep.append(int(np.argmax([np.dot(v, np.r_[W1t[:, i], b1t[i]]) / np.linalg.norm(v) / np.linalg.norm(np.r_[W1t[:, i], b1t[i]]) for i in range(16)])))
    ls = refit(tr, keep, Gs, forward(tr, Gs))[0]
    sc = np.array([np.linalg.norm(st["W1"][:, j]) / np.linalg.norm(W1t[:, k]) for j, k in enumerate(keep)])
    F = np.c_[st["W2"] * sc[:, None]].T; T0 = np.array(tr["W2"])[keep].T; L = ls["W2"].T
    Fb, Tb, Lb = np.array(st["b2"]), np.array(tr["b2"]), np.array(ls["b2"])
    closed = 1 - np.linalg.norm(F - L) / np.linalg.norm(T0 - L)
    closed_all = 1 - np.linalg.norm(np.r_[F.ravel(), Fb] - np.r_[L.ravel(), Lb]) / np.linalg.norm(np.r_[T0.ravel(), Tb] - np.r_[L.ravel(), Lb])
    print(f"fable s{s}: fraction of teacher->LS distance closed: W2 {closed:.2f}, W2+b2 {closed_all:.2f}")
