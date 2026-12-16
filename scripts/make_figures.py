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
from make_tables import Run                                      # noqa: E402  (scripts/ is on the path of the script)
from wtg import data, paths                                      # noqa: E402
from wtg.data import load_block                                  # noqa: E402

OUT = paths.OUT / "figures"
WIDTH = 5.5                                                               # inches: text width of the report (NeurIPS style), so text is printed at its real size
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"          # text, secondary text, grid, axis lines
# family -> (label, colour, marker)
FAMILY = {
    "cfg": ("constant CFG", "#257de0", "o"),
    "cfg_strong": ("constant CFG, weight 11", "#257de0", "o"),            # the weight of the early window; open marker, dashed
    "early": ("early window", "#f47230", "s"),
    "early_p": ("early window, 75 %", "#f47230", "s"),                    # the same family with another length; open marker, dashed
    "middle": ("middle window", "#00b894", "D"),
    "late": ("late window", "#f2a600", "^"),
    "interval": ("published interval", "#ee7fac", "P"),
    "stop": ("shift stop (ours)", "#008a17", "X"),
    "ib": ("IB-CFG", "#6a4ce2", "v"),
    "ib_cheap": ("IB-CFG, reduced cost (ours)", "#6a4ce2", "v"),          # same family, same colour
}
SHORT = {"none": "no guidance", "cfg_strong": "CFG, \u03b3 = 11", "early": "early", "early_p": "early, 75 %", "middle": "middle", "late": "late",
         "interval": "interval"}                                          # for legends with one line; the other names stay as in FAMILY
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 7.5, "axes.titlesize": 8,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 1.5, "lines.markersize": 5, "lines.solid_capstyle": "round", "figure.dpi": 150,
    "pdf.fonttype": 42, "axes.titlelocation": "left", "axes.titleweight": "semibold",
})


def save(fig, name):
    """Write a figure as PDF (vector, for LaTeX) and PNG (for slides and the README)."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("figure", OUT / f"{name}.pdf")


def load(name):
    """A JSON file of the results folder."""
    return json.load(open(paths.RESULTS / name, encoding="utf8"))


# ----------------------------------------------------------------------------------------------
# Signals of IB-CFG and Adaptive Guidance along the trajectory (validation prompts)
# ----------------------------------------------------------------------------------------------
def marker_size(marker):
    """The plus and the cross have less area than the other markers at the same size."""
    return 7 if marker in "PX" else plt.rcParams["lines.markersize"]


def band(a, x, q, colour, scale=1.0, label=None):
    """Median line over the bands that contain 50 % and 80 % of the images."""
    a.fill_between(x, scale * np.array(q["q10"]), scale * np.array(q["q90"]), color=colour, alpha=0.12, lw=0)
    a.fill_between(x, scale * np.array(q["q25"]), scale * np.array(q["q75"]), color=colour, alpha=0.22, lw=0)
    a.plot(x, scale * np.array(q["q50"]), color=colour, label=label)


def panel_gain(a, r, title):
    """D of IB-CFG along the unguided trajectory, with two thresholds exp(-log beta*)."""
    band(a, np.arange(r["steps"]), r["signals"]["none"]["D"], FAMILY["ib"][1], 1e3)
    for lb, dash in ((7, (6, 3)), (10, (1.5, 1.5))):                      # the two thresholds of the report: 7 waits, 10 is the one used for SD3
        a.axhline(1e3 * np.exp(-lb), color=SOFT, lw=1.1, dashes=dash, label=f"log \u03b2* = {lb}")
    a.set_ylim(-3, 11)                                                    # room for the legend above the bands
    a.legend(loc="upper right", handlelength=2.2)
    a.set(title=title, xlabel="sampling step (0 = pure noise)", ylabel="D (\u00d710\u207b\u00b3)")


def panel_onset(a, r, title):
    """Switch-on step for the same thresholds; the last group counts the prompts that are never guided."""
    N, width = r["steps"], 0.42
    for m, (lb, alpha) in enumerate((("7", 1.0), ("10", 0.45))):
        h = np.array(r["onset"][lb]["hist"]) / r["n_images"]
        a.bar(np.r_[np.arange(N), N + 1.5] + (m - 0.5) * width, 100 * h, width * 0.92, color=FAMILY["ib"][1], alpha=alpha, label=f"log \u03b2* = {lb}")
    a.set_xticks([0, 5, 10, 15, 20, N + 1.5], ["0", "5", "10", "15", "20", "never"])
    a.legend(loc="upper center")
    a.set(title=title, xlabel="sampling step", ylabel="share of prompts (%)")


def panel_step_shift(a, r, title, ylabel="|\u0394\u03c3| \u221aG (\u00d710\u207b\u00b3)"):
    """Direct displacement of the image by guidance at every step, on the constantly guided trajectory."""
    band(a, np.arange(r["steps"]), r["displacement"]["cfg"], FAMILY["cfg"][1], 1e3)
    a.set(title=title, xlabel="sampling step", ylabel=ylabel)
    a.set_ylim(0)


def signals():
    """Guidance gain D of IB-CFG, its switch-on step, and the PickScore lost by a late start."""
    r = load("replay.json")
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.95), constrained_layout=True)
    panel_gain(ax[0], r, "(a) guidance gain D")
    panel_onset(ax[1], r, "(b) switch-on step of IB-CFG")
    panel_late_start(ax[2], "(c) loss by switch-on step")
    save(fig, "signals")


def slide_rule():
    """For the slides: the statistic of IB-CFG and the step at which it starts guidance."""
    r = load("replay.json")
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.3), constrained_layout=True)
    panel_gain(ax[0], r, "guidance gain D of 200 images")
    panel_onset(ax[1], r, "step at which guidance starts")
    save(fig, "slide_rule")


def cosine():
    """Cosine between the two predictions: it is highest at the first step, so Adaptive Guidance stops there."""
    r = load("replay.json")
    x = np.arange(r["steps"])
    fig, a = plt.subplots(figsize=(3.0, 2.1), constrained_layout=True)
    for name, colour, label in (("none", SOFT, "unguided"), ("cfg", FAMILY["cfg"][1], "constant CFG")):
        c = r["signals"][name]["cos"]
        a.fill_between(x, c["q10"], c["q90"], color=colour, alpha=0.14, lw=0)
        a.plot(x, c["q50"], color=colour, label=label)
    a.ticklabel_format(axis="y", useOffset=False)
    a.legend(loc="lower left")
    a.set(title="cosine of the two predictions", xlabel="sampling step (0 = pure noise)", ylabel="cosine")
    save(fig, "cosine")


# ----------------------------------------------------------------------------------------------
# Guidance weight of every family (validation prompts, 50 U-Net evaluations per image)
# ----------------------------------------------------------------------------------------------
def gamma():
    """PickScore and CLIP score against the guidance weight; the chosen weight of every family is ringed."""
    r = load("selection.json")
    source = {f: "ib_gamma" if f == "ib" else f for f in FAMILY if f not in ("ib_cheap", "stop", "cfg_strong", "early_p")}      # the IB sweep has its own entry
    fams = [f for f in source if source[f] in r]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.5), constrained_layout=True)
    for f in fams:
        label, colour, marker = FAMILY[f]
        sweep = r[source[f]]
        rows = sorted(sweep["candidates"], key=lambda c: c["gamma"])
        g = [c["gamma"] for c in rows]
        for a, key in zip(ax, ("pick", "clip")):
            a.plot(g, [c[key] for c in rows], color=colour, marker=marker, ms=marker_size(marker), mec="white", mew=0.8, label=label)
            best = next(c for c in rows if c["run"] == sweep["chosen"])
            a.plot(best["gamma"], best[key], marker="o", ms=10.5, mfc="none", mec=INK, mew=0.9, ls="none")
    limit = r[fams[0]]["reference_clip"] - 0.5
    ax[1].axhline(limit, color=SOFT, lw=1, dashes=(6, 4))
    ax[1].annotate("selection\nlimit", (1, limit), xycoords=("axes fraction", "data"), xytext=(3, 0), textcoords="offset points",
                   fontsize=6.5, color=SOFT, ha="left", va="center", annotation_clip=False)
    weights = sorted({c["gamma"] for f in fams for c in r[source[f]]["candidates"]})
    for a, name in zip(ax, ("PickScore", "CLIP score")):
        a.set(xlabel="guidance weight γ", ylabel=name, xticks=weights)
        a.set_xticklabels([f"{g:g}" for g in weights])
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=min(len(fams), 3), columnspacing=1.6)
    save(fig, "gamma")


# ----------------------------------------------------------------------------------------------
# Quality against compute (test prompts)
# ----------------------------------------------------------------------------------------------
def frontier(n=500):
    """Scores against the measured U-Net evaluations per image; one curve per policy over the three budgets."""
    blocks = ("test_small.yaml", "test_main.yaml", "test_steps.yaml")     # test_steps: constant CFG at 26 and 66 evaluations
    specs = [s for b in blocks if (paths.CONFIGS / b).exists() for s in load_block(paths.CONFIGS / b)
             if (paths.RESULTS / s["id"] / "metrics.json").exists() and s.get("scheduler", "ddim") == "ddim"]
    runs = [(s["family"], Run(s, n)) for s in specs]
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.25), constrained_layout=True)
    for a, (key, title) in zip(ax, (("pick", "(a) PickScore"), ("hps", "(b) HPSv2.1"), ("clip", "(c) CLIP score"))):
        for f in ("cfg", "early", "middle", "late", "interval", "stop", "ib_cheap"):
            pts = sorted((r.nfe, float(r.score[key].mean())) for g, r in runs if g == f)
            if not pts:
                continue
            label, colour, marker = FAMILY[f]
            a.plot(*zip(*pts), color=colour, marker=marker, ms=marker_size(marker), mec="white", mew=0.8, label=label, zorder=3 if f != "cfg" else 4)
        for g, r in runs:                                                 # the published method is a single point
            if g == "ib":
                a.plot(r.nfe, r.score[key].mean(), color="white", marker="v", mec=FAMILY["ib"][1], mew=1.3, ls="none",
                       label="IB-CFG (published)", zorder=5)
        a.set(title=title, xlabel="U-Net evaluations per image", xticks=[12, 20, 38, 50, 66])
        a.margins(x=0.08, y=0.1)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, columnspacing=1.4, handlelength=1.8)
    save(fig, "frontier")


def budgets(n=500):
    """Difference of every policy to constant CFG with the same budget, with 95 % intervals. Up is better in all panels."""
    specs = [s for b in ("test_small.yaml", "test_main.yaml", "test_weights.yaml") if (paths.CONFIGS / b).exists() for s in load_block(paths.CONFIGS / b)
             if (paths.RESULTS / s["id"] / "metrics.json").exists() and s.get("scheduler", "ddim") == "ddim" and s["family"] != "none"]
    runs = {(s["family"], s["budget"]): Run(s, n) for s in specs}
    levels = sorted({b for f, b in runs if f == "early"})                 # constant CFG also ran with other costs, for the decomposition
    shown = [f for f in ("cfg_strong", "early_p", "early", "interval", "middle", "late") if sum((f, b) in runs for b in levels) > 1]
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.85), constrained_layout=True)
    for a, (key, title) in zip(ax, (("pick", "(a) \u0394 PickScore"), ("hps", "(b) \u0394 HPSv2.1"), ("kid", "(c) \u0394 KID, axis inverted"))):
        a.axhline(0, color=FAMILY["cfg"][1], lw=1.5, zorder=1, label="constant CFG")
        for k, f in enumerate(shown):
            label, colour, marker = SHORT[f], *FAMILY[f][1:]
            at = [(m + 0.09 * (k - (len(shown) - 1) / 2), runs[f, b].versus(runs["cfg", b])[key]) for m, b in enumerate(levels) if (f, b) in runs]
            x, (y, lo, hi) = [p[0] for p in at], np.array([p[1] for p in at]).T
            open_marker = f in ("cfg_strong", "early_p")                  # variants of a policy with the same colour: another weight, another length
            a.errorbar(x, y, [y - lo, hi - y], color=colour, marker=marker, ms=0.85 * marker_size(marker), mfc="white" if open_marker else colour,
                       mec=colour if open_marker else "white", mew=1.1 if open_marker else 0.7, ls="--" if open_marker else "-", lw=1.1, elinewidth=0.9, label=label)
        a.set(title=title, xlabel="U-Net evaluations per image")
        a.set_xticks(range(len(levels)), [str(b) for b in levels])
        if key == "kid":
            a.invert_yaxis()
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), columnspacing=1.1, handlelength=1.6, handletextpad=0.5)
    save(fig, "budgets")


# ----------------------------------------------------------------------------------------------
# One quantity that explains the scores of all schedules: the guidance shift
# ----------------------------------------------------------------------------------------------
def cloud(a, r, x, y, title, xlabel, ylabel):
    """All runs of the weight sweep: mean score y against x (mean_weight or shift), with the saturating curve fitted to the filled markers."""
    fit = r[f"{x}:{y}"]
    grid = np.linspace(0, max(p[x] for p in r["runs"]) * 1.03, 200)
    a.plot(grid, fit["low"] + fit["gain"] * (1 - np.exp(-grid / fit["scale"])), color=AXIS, lw=2.2, zorder=1)
    for m, p in enumerate(r["runs"]):
        label, colour, marker = {**FAMILY, "none": ("no guidance", SOFT, "o")}.get(p["family"], (p["family"], INK, "."))
        seen = m < r["n_fitted"]                                          # open markers: scored after the curve was fitted
        a.plot(p[x], p[y], ls="none", marker=marker, ms=marker_size(marker), color=colour, mfc=colour if seen else "white",
               mec="white" if seen else colour, mew=0.8 if seen else 1.3, label=label, zorder=3)
    rho = [f"{fit[k]:.3f}" for k in ("spearman_fitted", "spearman")]      # of the runs of the fit, and of all runs
    words = f"rank correlation\nfilled {rho[0]}, all {rho[1]}" if r["n_fitted"] < len(r["runs"]) else f"rank correlation {rho[1]}"
    a.text(0.97, 0.05, words, transform=a.transAxes, ha="right", fontsize=6.5, color=INK, linespacing=1.25)
    a.set(title=title, xlabel=xlabel, ylabel=ylabel)


def family_legend(fig, r, short=False):
    """One filled marker per family of the runs in r, below the panels; short: one line with short names."""
    shown = {p["family"] for p in r["runs"]}
    names = {f: v for f, v in {"none": ("no guidance", SOFT, "o"), **FAMILY}.items() if f in shown}
    keys = [plt.Line2D([], [], ls="none", marker=m, ms=marker_size(m), color=c, mec="white", mew=0.8) for _, c, m in names.values()]
    labels = [SHORT.get(f, v[0]) if short else v[0] for f, v in names.items()]
    fig.legend(keys, labels, loc="outside lower center", ncols=len(keys) if short else 4, columnspacing=1.4, handletextpad=0.2)


def shift(part="val"):
    """Scores of all runs against their mean guidance weight and their guidance shift (scripts/guidance_shift.py), and the shift per step."""
    r = load("guidance_shift.json")[part]
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.95), constrained_layout=True)
    cloud(ax[0], r, "mean_weight", "pick", "(a) by mean weight", "mean of γ − 1 over the steps", "PickScore")
    cloud(ax[1], r, "shift", "pick", "(b) by guidance shift", "guidance shift S", "PickScore")
    panel_step_shift(ax[2], load("replay.json"), "(c) shift per step")
    family_legend(fig, r, short=True)
    save(fig, "shift" if part == "val" else f"shift_{part}")


def slide_shift():
    """For the slides: how far guidance moves the image at every step, and the scores against the mean weight and the total shift."""
    r = load("guidance_shift.json")["val"]
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.35), constrained_layout=True)
    panel_step_shift(ax[0], load("replay.json"), "shift per step", "shift caused by guidance")
    ax[0].set_yticklabels([])                                             # the size of a step relative to the others is what matters here
    cloud(ax[1], r, "mean_weight", "pick", "score by average weight", "mean of γ − 1 over the steps", "PickScore")
    cloud(ax[2], r, "shift", "pick", "score by total shift", "guidance shift S", "PickScore")
    family_legend(fig, r)
    save(fig, "slide_shift")


# ----------------------------------------------------------------------------------------------
# The price of a late switch-on, for the prompts chosen by IB-CFG and for random prompts
# ----------------------------------------------------------------------------------------------
def panel_late_start(a, title="", short=True):
    """PickScore lost against constant CFG by switch-on step: prompts chosen by the rule, and the same steps for random prompts."""
    r = load("adaptivity.json")
    v = r[next(k for k in ("test-7", "val-7-14", *r) if k in r)]          # test prompts once they exist
    a.axhline(0, color=AXIS, lw=0.8)
    for kind, label, colour, off, filled in (("rule", "IB-CFG", FAMILY["ib"][1], -0.1, True),
                                             ("shuffled", "shuffled" if short else "same steps, random prompts", SOFT, 0.1, False)):
        bins = [(m, b) for m, b in enumerate(v.get(kind, [])) if "pick" in b]
        if not bins:
            continue
        x = np.array([m for m, _ in bins]) + off
        y, lo, hi = np.array([b["pick"] for _, b in bins]).T
        a.errorbar(x, y, [y - lo, hi - y], color=colour, marker="v" if filled else "o", mfc=colour if filled else "white", mec=colour if not filled else "white",
                   mew=0.8 if filled else 1.3, lw=1.2, elinewidth=1.2, label=label)
    ranges = [(b["from"], b["to"]) for b in v["rule"]]
    a.set_xticks(range(len(ranges)), ["0" if hi == 0 else f"{lo}\u2013{hi}" if hi < 25 else f"{lo}+" if short else f"{lo}+ or never" for lo, hi in ranges])
    a.set(title=title, xlabel="switch-on step" if short else "step at which guidance is switched on (of 25)",
          ylabel="\u0394 PickScore" if short else "\u0394 PickScore vs constant CFG")
    a.legend(loc="lower left")


def adaptivity():
    """The same panel as a figure of its own, for the slides."""
    fig, a = plt.subplots(figsize=(3.3, 2.3), constrained_layout=True)
    panel_late_start(a, short=False)
    save(fig, "adaptivity")


# ----------------------------------------------------------------------------------------------
# Realism against preference: every policy with several guidance weights at the same compute
# ----------------------------------------------------------------------------------------------
def tradeoff(n=500):
    """KID against PickScore and CLIP score at 50 U-Net evaluations per image; one curve per policy, one point per weight."""
    specs = {s["id"]: s for b in ("test_main.yaml", "test_tradeoff.yaml") if (paths.CONFIGS / b).exists() for s in load_block(paths.CONFIGS / b)
             if s["budget"] == 50 and s["family"] in ("cfg", "default", "early", "middle", "late", "interval")}
    runs = [({"default": "cfg"}.get(s["family"], s["family"]), Run(s, n)) for s in specs.values() if (paths.RESULTS / s["id"] / "metrics.json").exists()]
    runs = [(f, r) for f, r in runs if r.kid is not None]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.45), constrained_layout=True)
    for a, (key, title) in zip(ax, (("pick", "PickScore"), ("clip", "CLIP score"))):
        for f in ("cfg", "early", "interval", "middle", "late"):
            pts = sorted((r.spec["policy"]["gamma"], r.kid, float(r.score[key].mean())) for g, r in runs if g == f)
            if not pts:
                continue
            label, colour, marker = FAMILY[f]
            a.plot([p[1] for p in pts], [p[2] for p in pts], color=colour, marker=marker, ms=marker_size(marker), mec="white", mew=0.8, label=label)
            for w, x, y in pts:
                a.annotate(f"{w:g}", (x, y), (4, -8), textcoords="offset points", fontsize=6, color=SOFT)
        a.set(xlabel="KID (×10⁻³), lower = closer to real photos", ylabel=title)
        a.margins(0.1)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=5, columnspacing=1.4)
    save(fig, "tradeoff")


# ----------------------------------------------------------------------------------------------
# What equal compute means: every U-Net evaluation of one image per policy, from the logs of the test runs
# ----------------------------------------------------------------------------------------------
def schedules(budget=50, families=("cfg", "early", "middle", "late", "interval", "ib", "ib_cheap", "stop")):
    """One row per policy with the same number of cells. Lower cells: prediction with the prompt, at every step. Upper
    cells: prediction without the prompt, dark where it guides the image, outlined where it is computed but not used."""
    specs = {s["family"]: s for s in load_block(paths.CONFIGS / "test_main.yaml") if s["budget"] == budget}
    specs = [specs[f] for f in families if f in specs and (paths.RESULTS / specs[f]["id"] / "gen.npz").exists()]
    if not specs:
        return
    fig, ax = plt.subplots(figsize=(WIDTH, 0.29 * len(specs) + 0.5), constrained_layout=True)
    with_prompt, guide = "#bcd7f7", "#1f5fae"                              # light and dark step of one blue
    for row, spec in enumerate(specs):
        with np.load(paths.RESULTS / spec["id"] / "gen.npz") as g:
            first = g["s"] == 0
            weights, both, nfe = g["weights"][first], ~np.isnan(g["signals"][first][:, :, 4]), g["nfe"][first]
        guided = (weights != 1) & both
        start = np.where(guided.any(1), guided.argmax(1), weights.shape[1])
        # the example image: cost closest to the budget, then switch-on step closest to the median
        b = min(range(len(nfe)), key=lambda k: (abs(nfe[k] - budget), abs(start[k] - np.median(start)), k))
        N, y = weights.shape[1], -row
        for i in range(N):
            x, w = i / N, 1 / N
            ax.add_patch(plt.Rectangle((x + 0.1 * w, y - 0.36), 0.8 * w, 0.32, fc=with_prompt, lw=0))
            if both[b, i]:
                used = guided[b, i]
                ax.add_patch(plt.Rectangle((x + 0.1 * w, y + 0.02), 0.8 * w, 0.32, fc=guide if used else "white",
                                           ec=guide, lw=0 if used else 0.7))
        name = {"ib": "IB-CFG (published)"}.get(spec["family"], FAMILY[spec["family"]][0])
        ax.text(-0.012, y, name, ha="right", va="center", fontsize=7.5)
        ax.text(1.008, y, f"{N} steps, {nfe[b]} evaluations", ha="left", va="center", fontsize=7, color=SOFT)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=with_prompt, lw=0), plt.Rectangle((0, 0), 1, 1, fc=guide, lw=0),
               plt.Rectangle((0, 0), 1, 1, fc="white", ec=guide, lw=0.7)]
    fig.legend(handles, ["with the prompt", "without the prompt, used for guidance", "without the prompt, not used"],
               loc="outside lower center", ncols=3, handlelength=1.1, handleheight=0.9)
    ax.text(0, 0.52, "noise", fontsize=7, color=SOFT, va="bottom")
    ax.text(1, 0.52, "image", fontsize=7, color=SOFT, va="bottom", ha="right")
    ax.annotate("", (0.915, 0.64), (0.085, 0.64), arrowprops={"arrowstyle": "->", "color": SOFT, "lw": 0.8}, annotation_clip=False)
    ax.set(xlim=(0, 1), ylim=(-len(specs) + 0.55, 0.8))
    ax.set_axis_off()
    save(fig, "schedules")


# ----------------------------------------------------------------------------------------------
# What dropping guidance at the end saves, with the number of steps and the weight left as they are
# ----------------------------------------------------------------------------------------------
def saving(n=500):
    """One row per share of guided steps: the evaluations of the 25 steps (left), and the PickScore lost against guiding all of them (right)."""
    specs = [s for s in load_block(paths.CONFIGS / "test_main.yaml") if s["family"] == "cfg" and s["budget"] == 50] + load_block(paths.CONFIGS / "test_saving.yaml")[::-1]
    specs = [s for s in specs if (paths.RESULTS / s["id"] / "metrics.json").exists()]
    if len(specs) < 2:
        return
    runs = [Run(s, n) for s in specs]
    full, with_prompt, guide = runs[0], "#bcd7f7", "#1f5fae"              # the same two blues as in the figure of the budgets
    left = 0                                                              # lowest end of an interval
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 0.36 * len(runs) + 0.62), constrained_layout=True, width_ratios=(3.1, 1), sharey=True)
    for row, r in enumerate(runs):
        with np.load(paths.RESULTS / r.id / "gen.npz") as g:
            guided = g["weights"][0] != 1                                 # the same steps for every image
        N, y = len(guided), -row
        for i, on in enumerate(guided):
            a.add_patch(plt.Rectangle(((i + 0.1) / N, y - 0.36), 0.8 / N, 0.32, fc=with_prompt, lw=0))
            if on:
                a.add_patch(plt.Rectangle(((i + 0.1) / N, y + 0.02), 0.8 / N, 0.32, fc=guide, lw=0))
        a.text(-0.015, y, "all steps guided" if guided.all() else f"first {guided.sum()} of {N} steps", ha="right", va="center", fontsize=7.5)
        less = 100 * (1 - r.nfe / full.nfe)
        a.text(1.015, y + 0.17, f"{r.nfe:.0f} evaluations", ha="left", va="center", fontsize=7.5)
        if less:
            a.text(1.015, y - 0.2, f"{less:.0f} % less", ha="left", va="center", fontsize=7, color=SOFT)
        if r is not full:
            d, lo, hi = r.versus(full)["pick"]
            b.errorbar(d, y, xerr=[[d - lo], [hi - d]], color=FAMILY["early"][1], marker="s", mec="white", mew=0.7, elinewidth=1.2)
            b.annotate(f"{d:+.2f}".replace("-", "\u2212"), (lo, y), (-4, 0), textcoords="offset points", ha="right", va="center", fontsize=7)
            left = min(left, lo)
    b.axvline(0, color=FAMILY["cfg"][1], lw=1.5, zorder=1)                # guiding every step
    a.set(xlim=(0, 1), ylim=(-len(runs) + 0.5, 0.6))
    a.set_axis_off()
    b.set(title="\u0394 PickScore", yticks=[])
    b.grid(axis="y", visible=False)
    b.spines["left"].set_visible(False)
    b.set_xlim(1.6 * left, -0.12 * left)                                  # room for the numbers on the left of the intervals
    save(fig, "saving")


# ----------------------------------------------------------------------------------------------
# Example images, copied from the runs by scripts/export_images.py
# ----------------------------------------------------------------------------------------------
def examples(prompts=(210, 216), families=("cfg", "early", "middle", "late", "interval", "ib_late"), budget=50, name="examples"):
    """One row per prompt, one column per policy at the same budget; same initial noise in every row. The report shows two of
    the four prompts that were chosen by their text before any test image existed (scripts/export_images.py), the figure
    examples_all shows the four. Unguided images: 25 steps."""
    from PIL import Image
    specs = {s["family"]: s for s in load_block(paths.CONFIGS / "test_main.yaml") if s["budget"] == (25 if s["family"] == "none" else budget)}
    specs = {f: specs[f] for f in families if f in specs and (paths.RESULTS / "examples" / specs[f]["id"]).exists()}
    if not specs:
        return
    text = {r["j"]: r["prompt"] for split in data.SPLITS for r in data.load(split)}
    size = WIDTH / len(specs)                                             # inches per image
    fig, ax = plt.subplots(len(prompts), len(specs), figsize=(size * len(specs), (size + 0.16) * len(prompts)), squeeze=False,
                           gridspec_kw={"wspace": 0.03, "hspace": 0.17})
    for m, j in enumerate(prompts):
        for k, (f, s) in enumerate(specs.items()):
            a = ax[m, k]
            a.imshow(Image.open(paths.RESULTS / "examples" / s["id"] / f"{j:05d}.jpg").resize((384, 384), Image.LANCZOS))
            a.set_axis_off()
            if m == 0:                                                    # names of the policies above the prompt of the first row
                name_of = {"none": "no guidance", "ib_late": "IB-CFG"}.get(f, FAMILY.get(f, (f,))[0])
                a.set_title(name_of.replace(", reduced cost (ours)", ", ours"), fontsize=7, loc="center", pad=13)
        ax[m, 0].text(0, 1.02, text[j], transform=ax[m, 0].transAxes, fontsize=6.5, color=SOFT, va="bottom")
    save(fig, name)


def examples_all():
    """All four prompts of the comparison, for the slides and for checking that the report does not show special cases."""
    examples((205, 210, 216, 219), name="examples_all")


def late_examples():
    """The first test prompts that IB-CFG (log beta* = 7) never guides, with constant CFG and the early window for comparison."""
    listed = paths.RESULTS / "examples" / "late.json"
    if listed.exists() and json.load(open(listed)):
        examples(tuple(json.load(open(listed)))[:3], ("none", "ib_late", "cfg", "early"), name="late_examples")


FIGURES = {"signals": (signals, ["replay.json", "adaptivity.json"]), "cosine": (cosine, ["replay.json"]), "gamma": (gamma, ["selection.json"]),
           "shift": (shift, ["guidance_shift.json", "replay.json"]), "adaptivity": (adaptivity, ["adaptivity.json"]),
           "schedules": (schedules, ["test_main.yaml"]), "frontier": (frontier, ["test_main.yaml"]), "budgets": (budgets, ["test_main.yaml"]),
           "tradeoff": (tradeoff, ["test_tradeoff.yaml"]), "saving": (saving, ["test_saving.yaml"]), "examples": (examples, ["test_main.yaml"]), "examples_all": (examples_all, ["test_main.yaml"]),
           "late_examples": (late_examples, ["test_main.yaml"]), "slide_rule": (slide_rule, ["replay.json"]),
           "slide_shift": (slide_shift, ["guidance_shift.json"])}        # name -> (function, inputs)

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        draw, inputs = FIGURES[name]
        missing = [f for f in inputs if not (paths.RESULTS / f).exists() and not (paths.CONFIGS / f).exists()]
        if missing:
            print("skipped", name, "(missing", ", ".join(missing) + ")")
        else:
            draw()
