"""Experiment 2 figure (16-unit teacher, Claude models x harness tiers), computed from the saved runs.

  exp2_harness.pdf  (a) test agreement for each model and harness, against the references;
                    (b) Fable 5.2 minus each other model, with 95% paired bootstrap intervals

Usage (from the repo root): .venv/bin/python paper/figures/make_exp2.py
Also prints the numbers quoted in the results section.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from weightedit.analyze import load_rows  # noqa: E402
from weightedit.teachers import load_teacher  # noqa: E402

OUT = Path(__file__).resolve().parent
MODELS = ["claude-haiku-5.5", "claude-sonnet-5.5", "claude-opus-5.5", "claude-fable-5.2"]
LABEL = {"claude-haiku-5.5": "Haiku 5.5", "claude-sonnet-5.5": "Sonnet 5.5", "claude-opus-5.5": "Opus 5.5",
         "claude-fable-5.2": "Fable 5.2"}
TIERS = ["edit_only", "scripts_notrain", "scripts", "scripts_data", "everything"]
TRAIN_TIERS = ["scripts", "scripts_data", "everything"]  # tiers where the model may train
TIER_LABEL = ["edit\nonly", "scripts,\nno training", "scripts", "scripts\n+ data", "everything"]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]  # reference palette slots 1, 2, 3, 7
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})

rows = [r for r in load_rows(ROOT / "results_claude") if r["arch"] == "h16" and r["usable"]]


def boot(vecs, n=2000):
    """95% bootstrap CI of the mean agreement, resampling runs and inputs (as in weightedit/analyze.py)."""
    A = np.stack(vecs)
    rng = np.random.default_rng(0)
    m = [A[rng.integers(0, len(A), len(A))][:, rng.integers(0, A.shape[1], A.shape[1])].mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


# per-input OOD agreement (the run files only store the mean)
from weightedit.mlp import forward  # noqa: E402
from weightedit.prompts import parse_student_json  # noqa: E402
from weightedit.teachers import get_data  # noqa: E402

_data, _t = get_data(), load_teacher("h16")
_yo = forward(_t.params, _data.X_ood).argmax(1)
for r in rows:
    st = parse_student_json((ROOT / "results_claude/workspaces" / f"{r['model']}__h16__{r['harness']}__s{r['seed']}"
                             / "student.json").read_text(), _t.meta["student_sizes"])
    r["_agree_ood"] = forward(st, _data.X_ood).argmax(1) == _yo
refs = json.loads((ROOT / "artifacts/teachers/h16/references.json").read_text())
dist = load_teacher("h16").baselines["distillation_ceiling"]
REFS = [("pruning + least-squares refit (no data)", refs["prune_refit_gauss"], "-"),
        ("distillation reference (data)", {"test_agreement": dist["test_agreement_mean"],
                                           "ood_agreement": dist["ood_agreement_mean"]}, (0, (10, 3))),
        ("warm-start distillation (data)", refs["distill_from_pruned"], (0, (3, 2)))]

# (b) Fable's lead over each other model: paired bootstrap that resamples test examples once per draw (shared by
# all model x rung cells) and runs within each cell, as in make_gap.py
V = {(m, h): np.stack([r["_agree"] for r in rows if r["model"] == m and r["harness"] == h]) for m in MODELS for h in TIERS}
_rng, _n_ex, _draws = np.random.default_rng(0), next(iter(V.values())).shape[1], []
for _ in range(2000):
    _x = _rng.integers(0, _n_ex, _n_ex)
    _draws.append({k: v[_rng.integers(0, len(v), len(v))][:, _x].mean() for k, v in V.items()})
GAP = {}
for m in MODELS[:3]:
    for h in TIERS:
        d = [mu[("claude-fable-5.2", h)] - mu[(m, h)] for mu in _draws]
        GAP[(m, h)] = (V[("claude-fable-5.2", h)].mean() - V[(m, h)].mean(), *np.percentile(d, [2.5, 97.5]))

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
ax = axes[0]
handles = []
for lab, ref, ls in REFS:
    handles += [ax.axhline(ref["test_agreement"], color=MUTED, lw=1, ls=ls, zorder=1, label=lab)]
for i, m in enumerate(MODELS):
    xs, ys, es = [], [], []
    for j, h in enumerate(TIERS):
        g = [r for r in rows if r["model"] == m and r["harness"] == h]
        lo, hi = boot([r["_agree"] for r in g])
        mu = np.mean([r["test_agreement"] for r in g])
        xs.append(j + 0.09 * (i - 1.5)); ys.append(mu); es.append((mu - lo, hi - mu))
    ax.errorbar(xs, ys, yerr=np.array(es).T, color=SERIES[i], lw=2, marker="o", ms=4.5, capsize=0, elinewidth=1,
                mec="white", mew=1, label=LABEL[m], zorder=3)
ax.set_ylim(0.3, 1.0)
ax.set_ylabel("test agreement with teacher")
ax.set_title("(a) agreement with the teacher", loc="left", fontsize=8.5, color=INK)
model_h, model_l = ax.get_legend_handles_labels()
ax.legend(model_h[len(REFS):], model_l[len(REFS):], fontsize=6.8, frameon=False, loc="lower right")

ax = axes[1]
ax.axhline(0, color=INK2, lw=1, zorder=1)
for i, m in enumerate(MODELS[:3]):
    g = np.array([GAP[(m, h)] for h in TIERS])
    xs = np.arange(len(TIERS)) + 0.12 * (i - 1)
    ax.errorbar(xs, g[:, 0], yerr=[g[:, 0] - g[:, 1], g[:, 2] - g[:, 0]], color=SERIES[i], lw=2, marker="o", ms=4.5,
                capsize=0, elinewidth=1, mec="white", mew=1, label=f"Fable 5.2 − {LABEL[m]}", zorder=3)
ax.set_ylabel("difference in test agreement")
ax.set_title("(b) Fable 5.2's lead over each other model", loc="left", fontsize=8.5, color=INK)
ax.legend(fontsize=6.8, frameon=False, loc="upper right")

for ax in axes:
    ax.set_xticks(range(len(TIERS)), TIER_LABEL)
    ax.set_xlim(-0.4, len(TIERS) - 0.6)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_xlabel("harness (ladder rung)")
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2)
fig.legend(handles, [lab for lab, _, _ in REFS], loc="lower center", ncol=3, fontsize=6.5, frameon=False,
           handlelength=2.6, title="references in (a) (gray lines)", title_fontsize=6.8, bbox_to_anchor=(0.5, -0.01))
fig.savefig(OUT / "exp2_harness.pdf", bbox_inches="tight")
fig.savefig(OUT / "exp2_harness.png", dpi=200, bbox_inches="tight")

# ---------------------------------------------------------------- numbers for the text
print("model | tier | test | ood | tool calls | output tokens | cost")
for m in MODELS:
    for h in TIERS:
        g = [r for r in rows if r["model"] == m and r["harness"] == h]
        print(LABEL[m], h, f"{np.mean([r['test_agreement'] for r in g]):.3f}", f"{np.mean([r['ood_agreement'] for r in g]):.3f}",
              f"{np.mean([r['n_tool_calls'] for r in g]):.1f}", f"{np.mean([r['completion_tokens'] for r in g]):.0f}",
              f"{np.mean([r['cost_usd'] for r in g]):.2f}")
print("spread across models (max - min of means):")
for h in TIERS:
    ms = [np.mean([r["test_agreement"] for r in rows if r["model"] == m and r["harness"] == h]) for m in MODELS]
    print(h, f"{max(ms) - min(ms):.3f}")

# what the code-tier runs did (from the tool logs)
counts = {"gradient loop": 0, "least squares": 0, "teacher-unit init": 0, "installed packages": 0, "web lookup": 0}
n = 0
for h in TRAIN_TIERS:
    for m in MODELS:
        for s in range(3):
            r = json.loads((ROOT / "results_claude/runs" / f"{m}__h16__{h}__s{s}.json").read_text())
            code = "\n".join(str((c.get("arguments") or {}).get("code") or (c.get("arguments") or {}).get("command") or "")
                             for c in r["tool_log"])
            n += 1
            counts["gradient loop"] += bool(re.search(r"-=|\.step\(\)|optimizer", code))
            counts["adam"] = counts.get("adam", 0) + bool(re.search(r"0\.999|adam", code, re.I))
            counts["least squares"] += bool(re.search(r"lstsq|pinv", code))
            counts["teacher-unit init"] += bool(re.search(r"\[\s*['\"]?W1['\"]?\s*\]\s*\[\s*:\s*,|\bW1\s*\[\s*:\s*,\s*[a-z_]+\s*\]", code))
            counts["installed packages"] += bool(re.search(r"pip3? install", code))
            counts["web lookup"] += bool([l for l in code.splitlines()
                                          if re.search(r"curl |wget |https?://|git clone", l) and "pip" not in l])
print(f"code-tier runs: {n}", counts)

# paired differences against references on the test set
from weightedit.references import greedy_refit, magnitude_keep, refit  # noqa: E402
from weightedit.baselines import DISTILL_BATCH, DISTILL_LR, DISTILL_SEEDS, DISTILL_STEPS  # noqa: E402
from weightedit.mlp import softmax, train  # noqa: E402

tr, yt = _t.rounded, forward(_t.params, _data.X_test).argmax(1)
Gs = np.random.default_rng(123).normal(size=(20000, 12))
keep = magnitude_keep(tr)
vec = lambda s: forward(s, _data.X_test).argmax(1) == yt
R = {"pruning + LS refit (no data)": [vec(refit(tr, keep, Gs, forward(tr, Gs))[0])],
     "greedy + LS refit (data)": [vec(greedy_refit(tr, _data.X_train, forward(tr, _data.X_train)))]}
init = refit(tr, keep, _data.X_train, forward(tr, _data.X_train))[0]
T = softmax(forward(tr, _data.X_train))
R["warm-start distillation (data)"] = [
    vec(train(init, _data.X_train, T, DISTILL_STEPS, np.random.default_rng(2000 + s), lr=DISTILL_LR,
              batch_size=DISTILL_BATCH)[0]) for s in DISTILL_SEEDS]


def paired(A, B, n=2000):
    A, B = np.stack(A), np.stack(B)
    rng = np.random.default_rng(0)
    d = []
    for _ in range(n):
        x = rng.integers(0, A.shape[1], A.shape[1])
        d.append(A[rng.integers(0, len(A), len(A))][:, x].mean() - B[rng.integers(0, len(B), len(B))][:, x].mean())
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f"{A.mean() - B.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


print("paired differences vs references (test set)")
for h in TRAIN_TIERS:
    pool = [r["_agree"] for r in rows if r["harness"] == h]
    print(h, "pooled", " | ".join(f"{k}: {paired(pool, v)}" for k, v in R.items()))
    for m in MODELS:
        A = [r["_agree"] for r in rows if r["harness"] == h and r["model"] == m]
        print(h, LABEL[m], " | ".join(f"{k}: {paired(A, v)}" for k, v in R.items()))
