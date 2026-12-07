"""Sensitivity of the Gaussian-input distillation references to learning rate and seed (16-unit teacher).

Usage (from the repo root): .venv/bin/python paper/figures/make_sweep.py
Prints, for random and pruning+LS starts, test/OOD agreement over 5 seeds per learning rate and budget, and paired
CIs of the pooled no-training-rung students against the random-start setting with the best validation agreement.
"""
import sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from weightedit.teachers import load_teacher, get_data
from weightedit.mlp import forward, softmax, train, init_mlp
from weightedit.references import magnitude_keep, refit
from weightedit.analyze import load_rows

t = load_teacher("h16"); d = get_data(); tr = t.rounded; sizes = t.meta["student_sizes"]
yt = forward(t.params, d.X_test).argmax(1); yv = forward(t.params, d.X_val).argmax(1); yo = forward(t.params, d.X_ood).argmax(1)
G = np.random.default_rng(7).normal(size=(20000, 12)); TG = softmax(forward(tr, G))
Gs = np.random.default_rng(123).normal(size=(20000, 12))
lsinit = refit(tr, magnitude_keep(tr), Gs, forward(tr, Gs))[0]
SEEDS = range(5)
res, val = {}, {}
for lr in [1e-3, 2e-3, 5e-3, 1e-2, 2e-2]:
    for start in ["random", "pruning+LS"]:
        for steps in [3000, 20000]:
            vs, oo, vv = [], [], []
            for s in SEEDS:
                p0 = init_mlp(sizes, np.random.default_rng(100 + s)) if start == "random" else lsinit
                st = train(p0, G, TG, steps, np.random.default_rng(2000 + s), lr=lr, batch_size=64)[0]
                vv.append((forward(st, d.X_val).argmax(1) == yv).mean()); vs.append(forward(st, d.X_test).argmax(1) == yt); oo.append((forward(st, d.X_ood).argmax(1) == yo).mean())
            res[(lr, start, steps)] = vs; val[(lr, start, steps)] = np.mean(vv)
            m = [v.mean() for v in vs]
            print(f"lr={lr:<6} {start:<11} {steps:>5} steps  val {np.mean(vv):.3f}  test {np.mean(m):.3f} (min {min(m):.3f}, max {max(m):.3f})  ood {np.mean(oo):.3f}")

rows = [r for r in load_rows(ROOT / "results_claude") if r["arch"] == "h16" and r["usable"]]
def paired(A, B, n=2000):
    A, B = np.stack(A), np.stack(B); rng = np.random.default_rng(0); out = []
    for _ in range(n):
        x = rng.integers(0, A.shape[1], A.shape[1])
        out.append(A[rng.integers(0, len(A), len(A))][:, x].mean() - B[rng.integers(0, len(B), len(B))][:, x].mean())
    lo, hi = np.percentile(out, [2.5, 97.5]); return f"{A.mean()-B.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
best = max(((k, val[k]) for k in res if k[1] == "random"), key=lambda z: z[1])  # chosen on validation, not test
print("best random-start reference (by validation):", best, "test", np.mean([v.mean() for v in res[best[0]]]))
for h in ["scripts_notrain", "scripts"]:
    A = [r["_agree"] for r in rows if r["harness"] == h]
    print(h, "pooled - best random-start ref:", paired(A, res[best[0]]))
fn = [r["_agree"] for r in rows if r["harness"] == "scripts_notrain" and r["model"] == "claude-fable-5.2"]
print("Fable notrain - best random-start ref:", paired(fn, res[best[0]]))
