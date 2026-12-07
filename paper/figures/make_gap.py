"""How much the strongest Claude model leads the others on each rung of the ladder (16-unit teacher, test set).

  exp2_gap.pdf  Fable 5.2 minus each other Claude model, per rung, with 95% paired bootstrap intervals

Usage (from the repo root): .venv/bin/python paper/figures/make_gap.py
Also prints the spread across models per rung with a bootstrap interval, and adjacent-pair differences.
"""
import sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from weightedit.analyze import load_rows

OUT = Path(__file__).resolve().parent
MODELS = ["claude-haiku-5.5", "claude-sonnet-5.5", "claude-opus-5.5", "claude-fable-5.2"]
LABEL = {"claude-haiku-5.5": "Haiku 5.5", "claude-sonnet-5.5": "Sonnet 5.5", "claude-opus-5.5": "Opus 5.5"}
TIERS = ["edit_only", "scripts_notrain", "scripts", "scripts_data", "everything"]
TIER_LABEL = ["edit\nonly", "scripts,\nno training", "scripts", "scripts\n+ data", "everything"]
SERIES = {"claude-haiku-5.5": "#2a78d6", "claude-sonnet-5.5": "#eb6834", "claude-opus-5.5": "#1baf7a"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
rows = [r for r in load_rows(ROOT / "results_claude") if r["arch"] == "h16" and r["usable"]]
V = {(m, h): np.stack([r["_agree"] for r in rows if r["model"] == m and r["harness"] == h]) for m in MODELS for h in TIERS}
N = 2000

def boot(f):
    """Paired bootstrap: resample test examples once per draw (shared by all cells) and runs within each cell."""
    rng = np.random.default_rng(0); out = []
    n_ex = next(iter(V.values())).shape[1]
    for _ in range(N):
        x = rng.integers(0, n_ex, n_ex)
        mean = {k: v[rng.integers(0, len(v), len(v))][:, x].mean() for k, v in V.items()}
        out.append(f(mean))
    return np.percentile(out, [2.5, 97.5])

point = {k: v.mean() for k, v in V.items()}
print("spread across models (max - min of means), 95% CI:")
for h in TIERS:
    f = lambda mu: max(mu[(m, h)] for m in MODELS) - min(mu[(m, h)] for m in MODELS)
    lo, hi = boot(f); print(f"  {h:16s} {f(point):.3f} [{lo:.3f}, {hi:.3f}]")
print("spread among Haiku/Sonnet/Opus only:")
for h in TIERS:
    f = lambda mu: max(mu[(m, h)] for m in MODELS[:3]) - min(mu[(m, h)] for m in MODELS[:3])
    lo, hi = boot(f); print(f"  {h:16s} {f(point):.3f} [{lo:.3f}, {hi:.3f}]")
gap = {}
print("Fable minus each model, 95% paired CI:")
for m in MODELS[:3]:
    for h in TIERS:
        f = lambda mu: mu[("claude-fable-5.2", h)] - mu[(m, h)]
        lo, hi = boot(f); gap[(m, h)] = (f(point), lo, hi)
        print(f"  {LABEL[m]:10s} {h:16s} {f(point):+.3f} [{lo:+.3f}, {hi:+.3f}]")
print("adjacent pairs (higher tier minus lower):")
for h in TIERS:
    s = []
    for a, b in zip(MODELS[1:], MODELS[:-1]):
        f = lambda mu: mu[(a, h)] - mu[(b, h)]
        lo, hi = boot(f); s.append(f"{a.split('-')[1]}-{b.split('-')[1]} {f(point):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"  {h:16s}", " | ".join(s))

fig, ax = plt.subplots(figsize=(4.2, 2.6))
ax.axhline(0, color=MUTED, lw=1, zorder=1)
for i, m in enumerate(MODELS[:3]):
    xs = np.arange(len(TIERS)) + 0.12 * (i - 1)
    g = np.array([gap[(m, h)] for h in TIERS])
    ax.errorbar(xs, g[:, 0], yerr=[g[:, 0] - g[:, 1], g[:, 2] - g[:, 0]], color=SERIES[m], lw=2, marker="o", ms=4.5,
                elinewidth=1, capsize=0, mec="white", mew=1, label=f"Fable 5.2 − {LABEL[m]}", zorder=3)
ax.set_xticks(range(len(TIERS)), TIER_LABEL); ax.set_xlabel("harness (ladder rung)")
ax.set_ylabel("difference in test agreement")
ax.grid(axis="y", color=GRID, lw=0.6); ax.legend(fontsize=6.8, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "exp2_gap.pdf", bbox_inches="tight"); fig.savefig(OUT / "exp2_gap.png", dpi=200, bbox_inches="tight")
