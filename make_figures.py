"""Build the README figures from finished runs.

    python growth_topo_simple.py 1500
    python simp/top88.py 150 50 0.5 6 2
    python make_figures.py
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
GROW = ROOT / "results" / "random_impact"
SIMP = ROOT / "simp" / "results"
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

BG, FG, MUTED = "#0d1117", "#e6edf3", "#8b949e"
ACCENT, WARM = "#58a6ff", "#f78166"
OCC = LinearSegmentedColormap.from_list("occ", ["#0d1117", "#1f3b63", "#3b82c4", "#9ad0ff", "#ffffff"])
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#30363d", "font.family": "DejaVu Sans", "font.size": 10,
})


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def nx_ny():
    rho = np.load(GROW / "mean.npy")
    snap = plt.imread(GROW / "it0000.png")
    ny, nx = snap.shape[0] // 4, snap.shape[1] // 4
    return rho.reshape(nx, ny).T, nx, ny


def evolution():
    rho, nx, ny = nx_ny()
    cycles = sorted(int(p.stem[2:]) for p in GROW.glob("it*.png"))
    picks = [cycles[i] for i in np.linspace(0, len(cycles) - 1, 5).round().astype(int)]
    fig = plt.figure(figsize=(12, 8.6))
    gs = fig.add_gridspec(3, 5, height_ratios=[1, 0.05, 3.1], hspace=0.25, wspace=0.06)
    for j, c in enumerate(picks):
        ax = fig.add_subplot(gs[0, j]); ax.imshow(plt.imread(GROW / f"it{c:04d}.png")); clean(ax)
        ax.set_title(f"cycle {c}", color=MUTED, fontsize=9)
    ax = fig.add_subplot(gs[2, :])
    im = ax.imshow(rho, cmap=OCC, vmin=0, vmax=1, interpolation="bicubic"); clean(ax)
    ax.set_title("Mean frame  -  fraction of time each cell is solid", loc="left", fontsize=12, color=FG)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED)
    fig.suptitle("Cantilever under random tip impacts", x=0.125, ha="left", fontsize=15, fontweight="bold")
    fig.savefig(DOCS / "evolution.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def timeline():
    h = np.genfromtxt(GROW / "history.csv", delimiter=",", names=True)
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.fill_between(h["cycle"], h["solid_fraction"], color=ACCENT, alpha=0.15, lw=0)
    ax.plot(h["cycle"], h["solid_fraction"], color=ACCENT, lw=1.6, label="solid fraction")
    ax.set_ylim(0, 1.05); ax.set_xlim(h["cycle"][0], h["cycle"][-1])
    ax.set_xlabel("cycle"); ax.set_ylabel("solid fraction", color=ACCENT)
    ax2 = ax.twinx(); hit = h["broken"] > 0
    ax2.vlines(h["cycle"][hit], 0, h["broken"][hit], color=WARM, lw=1.4, alpha=0.9)
    ax2.scatter(h["cycle"][hit], h["broken"][hit], s=10, color=WARM, zorder=3)
    ax2.set_ylabel("cells broken per impact", color=WARM)
    for a in (ax, ax2):
        a.spines["top"].set_visible(False)
    ax.grid(axis="y", color="#21262d", lw=0.8)
    ax.set_title("Damage and repair reach a dynamic balance", loc="left", fontsize=12)
    fig.savefig(DOCS / "timeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def simp():
    f = max(SIMP.glob("mbb_*_ft2.npy"), key=lambda p: p.stat().st_size)
    rho = np.load(f); full = np.hstack([rho[:, ::-1], rho])
    h = np.loadtxt(f.with_suffix(".csv"), delimiter=",")
    fig = plt.figure(figsize=(12, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1], wspace=0.28)
    ax = fig.add_subplot(gs[0]); ax.imshow(full, cmap=OCC, vmin=0, vmax=1, interpolation="bicubic"); clean(ax)
    ax.set_title(f"SIMP, MBB beam ({rho.shape[1] * 2} x {rho.shape[0]}, V = 0.5)", loc="left", fontsize=12)
    ax = fig.add_subplot(gs[1]); ax.plot(h[:, 0], h[:, 1], color=ACCENT, lw=1.6)
    ax.set_xlabel("iteration"); ax.set_ylabel("compliance"); ax.set_yscale("log")
    ax.grid(color="#21262d", lw=0.8); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Convergence", loc="left", fontsize=12)
    fig.savefig(DOCS / "simp_mbb.png", dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    evolution(); timeline(); simp()
    print("figures written to", DOCS)
