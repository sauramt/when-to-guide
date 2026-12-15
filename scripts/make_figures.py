"""
make_figures.py: the figures of the report and of the slides, drawn only from the files in results/.

Usage
    python scripts/make_figures.py [signals gamma ...]        (default: every figure whose inputs exist)
Output: $WTG_OUT/figures/<name>.pdf (report) and .png (slides, README)

Every policy family keeps the same colour and marker in all figures. The colours are the first slots of a palette that
was checked for colour-vision deficiency; because some of them are light, every line also has its own marker and a label.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                            # draw to files, no window
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths                                            # noqa: E402

OUT = paths.OUT / "figures"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"          # text, secondary text, grid, axis lines
# family -> (label, colour, marker)
FAMILY = {
    "cfg": ("constant CFG", "#257de0", "o"),
    "early": ("early window", "#f47230", "s"),
    "middle": ("middle window", "#00b894", "D"),
    "late": ("late window", "#f2a600", "^"),
    "ib": ("IB-CFG", "#6a4ce2", "v"),
}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
    "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 1.6, "lines.markersize": 5.5, "lines.solid_capstyle": "round", "figure.dpi": 150,
    "pdf.fonttype": 42, "axes.titlelocation": "left", "axes.titleweight": "semibold",
})


def save(fig, name):
    """Write a figure as PDF (vector, for LaTeX) and PNG (for slides and the README)."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("figure", OUT / f"{name}.pdf")


def load(name):
    return json.load(open(paths.RESULTS / name, encoding="utf8"))


# ----------------------------------------------------------------------------------------------
# Signals of IB-CFG and Adaptive Guidance along the trajectory (validation prompts)
# ----------------------------------------------------------------------------------------------
def signals():
    """Guidance-gain statistic D, cosine, and distribution of the switch-on step of IB-CFG."""
    r = load("replay.json")
    N = r["steps"]
    x = np.arange(N)
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.1), constrained_layout=True)
    # (a) D on the unguided trajectory: median, and the bands that contain 50 % and 80 % of the prompts
    s = r["signals"]["none"]["D"]
    k = 1e3                                                               # axis in units of 1e-3
    ax[0].fill_between(x, k * np.array(s["q10"]), k * np.array(s["q90"]), color=FAMILY["ib"][1], alpha=0.12, lw=0)
    ax[0].fill_between(x, k * np.array(s["q25"]), k * np.array(s["q75"]), color=FAMILY["ib"][1], alpha=0.22, lw=0)
    ax[0].plot(x, k * np.array(s["q50"]), color=FAMILY["ib"][1])
    for lb in (6, 7):                                                     # thresholds exp(-log beta*)
        ax[0].axhline(k * np.exp(-lb), color=SOFT, lw=1, dashes=(6, 4))
        ax[0].text(N - 0.8, k * np.exp(-lb), f"log β* = {lb}", fontsize=6.5, color=SOFT, ha="right", va="bottom")
    ax[0].axhline(0, color=AXIS, lw=0.8)
    ax[0].set(title="(a) guidance gain D", xlabel="sampling step (0 = pure noise)", ylabel="D (×10⁻³)")
    # (b) cosine between the two predictions, unguided and guided trajectories
    for name, colour, label in (("none", INK, "unguided"), ("cfg", FAMILY["cfg"][1], "constant CFG")):
        c = r["signals"][name]["cos"]
        ax[1].fill_between(x, c["q10"], c["q90"], color=colour, alpha=0.12, lw=0)
        ax[1].plot(x, c["q50"], color=colour, label=label)
    ax[1].legend(loc="lower left")
    ax[1].ticklabel_format(axis="y", useOffset=False)
    ax[1].set(title="(b) cosine of the predictions", xlabel="sampling step", ylabel="cos(ε(y), ε(∅))")
    # (c) switch-on step of IB-CFG for two thresholds; the last bar counts prompts that are never guided
    width = 0.42
    for m, (lb, alpha) in enumerate((("6", 1.0), ("7", 0.45))):
        h = np.array(r["onset"][lb]["hist"]) / r["n_images"]
        pos = np.r_[x, N + 1.5] + (m - 0.5) * width
        ax[2].bar(pos, 100 * h, width * 0.92, color=FAMILY["ib"][1], alpha=alpha, label=f"log β* = {lb}")
    ax[2].set_xticks([0, 5, 10, 15, 20, N + 1.5], ["0", "5", "10", "15", "20", "never"])
    ax[2].legend(loc="upper right")
    ax[2].set(title="(c) switch-on step of IB-CFG", xlabel="sampling step", ylabel="share of prompts (%)")
    save(fig, "signals")


# ----------------------------------------------------------------------------------------------
# Guidance weight of every family (validation prompts, 50 U-Net evaluations per image)
# ----------------------------------------------------------------------------------------------
def gamma():
    """PickScore and CLIP score against the guidance weight; the chosen weight of every family is ringed."""
    r = load("selection.json")
    fams = [f for f in FAMILY if f in r]
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.2), constrained_layout=True)
    for f in fams:
        label, colour, marker = FAMILY[f]
        rows = sorted(r[f]["candidates"], key=lambda c: c["gamma"])
        g = [c["gamma"] for c in rows]
        for a, key in zip(ax, ("pick", "clip")):
            a.plot(g, [c[key] for c in rows], color=colour, marker=marker, mec="white", mew=0.8, label=label)
            best = next(c for c in rows if c["run"] == r[f]["chosen"])
            a.plot(best["gamma"], best[key], marker="o", ms=10.5, mfc="none", mec=INK, mew=0.9, ls="none")
    limit = r[fams[0]]["reference_clip"] - 0.5
    ax[1].axhline(limit, color=SOFT, lw=1, dashes=(6, 4))
    ax[1].text(14, limit, "selection limit", fontsize=6.5, color=SOFT, ha="right", va="bottom")
    for a, name in zip(ax, ("PickScore", "CLIP score")):
        a.set(xlabel="guidance weight γ", ylabel=name, xticks=[5, 7.5, 11, 14])
        a.set_xticklabels(["5", "7.5", "11", "14"])
    ax[0].legend(loc="best")
    save(fig, "gamma")


FIGURES = {"signals": (signals, ["replay.json"]), "gamma": (gamma, ["selection.json"])}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        draw, inputs = FIGURES[name]
        if all((paths.RESULTS / f).exists() for f in inputs):
            draw()
        else:
            print("skipped", name, "(missing", ", ".join(f for f in inputs if not (paths.RESULTS / f).exists()) + ")")
