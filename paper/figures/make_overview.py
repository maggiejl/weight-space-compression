"""Draw the method overview figure (paper/figures/overview.pdf and .png).

Usage: ../../.venv/bin/python make_overview.py   (from paper/figures/)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
INK, MUTED, LINE = "#1f2328", "#57606a", "#8c959f"
FILL = {"teacher": "#eef2f7", "llm": "#fdf1e4", "disk": "#eaf4ec", "score": "#f3eefa", "tiers": "#fafbfc"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
fig, ax = plt.subplots(figsize=(10, 3.9))
ax.set_xlim(0, 100)
ax.set_ylim(0, 40)
ax.axis("off")


def box(x, y, w, h, title, body, fill, title_size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=fill, ec=LINE, lw=0.9))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=title_size, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=8, color=MUTED, linespacing=1.45)


def arrow(p, q, label=None, both=False, dashed=False, lx=0, ly=1.3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=10,
                                 color=MUTED, lw=1.0, ls="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, ha="center", va="bottom",
                fontsize=7.5, color=MUTED, style="italic")


Y, H = 19, 15  # main row
box(1, Y, 15, H, "Teacher MLP", "trained on vowel\n1 hidden layer,\nwidth 8 / 16 / 32 / 64", FILL["teacher"])
box(22, Y, 18, H, "Prompt", "teacher weights\n(3 significant figures)\nforward pass\nstudent shapes, tool list", FILL["teacher"])
box(46, Y, 16, H, "LLM agent", "GPT (OpenRouter)\nor Claude (headless\nClaude Code)\n≤ 30 tool calls", FILL["llm"])
box(68, Y, 14, H, "Workspace", "student.json\n(all weights start at 0)\nteacher.json\n(+ train/val data)\nDocker sandbox", FILL["disk"])
box(87.5, Y, 12, H, "Score", "student vs. teacher\nagreement, KL\ntest + OOD inputs", FILL["score"])

arrow((16.4, Y + H / 2), (21.6, Y + H / 2), "round")
arrow((40.4, Y + H / 2), (45.6, Y + H / 2))
arrow((62.4, Y + H / 2), (67.6, Y + H / 2), "tool calls", both=True)
arrow((82.4, Y + H / 2), (87.1, Y + H / 2), "end of\nepisode", ly=0.8)
# the full-precision teacher is what the student is scored against: route the line above the boxes
top = Y + H + 3.2
ax.plot([8.5, 8.5, 93.5], [Y + H + 0.4, top, top], color=LINE, lw=0.9, ls="--")
ax.add_patch(FancyArrowPatch((93.5, top), (93.5, Y + H + 0.4), arrowstyle="-|>", mutation_scale=10,
                             color=LINE, lw=0.9, ls="--", shrinkA=0, shrinkB=0))
ax.text(51, top + 0.6, "full-precision teacher (reference for scoring)", ha="center", va="bottom", fontsize=7.5,
        color=MUTED, style="italic")

# harness tiers: what the agent's tools are
tiers = [
    ("Edit only", "read_weights · set_weights · submit"),
    ("Scripts, no training", "+ run_python (NumPy), training forbidden"),
    ("Scripts", "+ run_python (NumPy), training allowed, no data"),
    ("Scripts + data", "+ run_python + training/validation data"),
    ("Everything", "+ bash (internet, pip) + training/validation data"),
]
tx, ty, tw, th = 25, 0.6, 58, 15.2
ax.add_patch(FancyBboxPatch((tx, ty), tw, th, boxstyle="round,pad=0.25,rounding_size=1.2",
                            fc=FILL["tiers"], ec=LINE, lw=0.9))
ax.text(tx + 1.5, ty + th - 1.8, "Harness ladder (each rung adds one thing)", fontsize=8.5, weight="bold", color=INK,
        va="top")
for i, (name, tools) in enumerate(tiers):
    yy = ty + th - 4.6 - i * 2.3
    ax.text(tx + 1.5, yy, name, fontsize=8, color=INK, va="center")
    ax.text(tx + 17, yy, tools, fontsize=8, color=MUTED, va="center", family="DejaVu Sans Mono")
arrow((54, ty + th + 0.3), (54, Y - 0.3))

fig.tight_layout(pad=0.2)
fig.savefig(OUT / "overview.pdf", bbox_inches="tight")
fig.savefig(OUT / "overview.png", dpi=200, bbox_inches="tight")
print("wrote", OUT / "overview.pdf")
