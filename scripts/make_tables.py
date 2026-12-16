"""
make_tables.py: the tables of the report and every number quoted in its text, written from the files in results/.

Usage
    python scripts/make_tables.py
Input : configs/test_*.yaml (which run belongs to which policy and budget) and, for every run,
        results/<id>/{metrics.json, gen.json, gen.npz, scores.npz, kid.npz}; results/selection.json, timing.json
Output: $WTG_OUT/tables/
    main.tex (the policies with the most prompts), main500.tex (all, first 500 prompts), frontier{12,20,38}.tex, samesteps.tex, saving.tex, dpm{,12}.tex, selection.tex, decomposition.tex    LaTeX tables (booktabs)
    numbers.tex                                       \\num{key} macros for the text, so no number is typed by hand
    results.csv                                       one row per run with all metrics and paired differences
    summary.md                                        the same tables in Markdown, for reading

Every comparison is paired: image j of two policies has the same prompt and the same initial noise. The 95 % intervals
are percentile bootstraps over the prompts; for KID, whose value is not a mean over images, they come from the paired
differences of its per-image contributions (wtg/metrics.py). A difference is called significant when its interval
excludes zero. The reference of every comparison is constant CFG with the same budget and sampler.
"""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths                                            # noqa: E402
from wtg.data import load_block                                  # noqa: E402
from wtg.stats import paired_ci                                  # noqa: E402

OUT = paths.OUT / "tables"
BLOCKS = ("test_main.yaml", "test_steps.yaml", "test_tradeoff.yaml", "test_extended.yaml", "test_dpm.yaml", "test_schedules.yaml", "test_diversity.yaml",
          "test_small.yaml", "test_saving.yaml")
NAMES = {                                                                 # family -> name in the tables, in this order
    "none": "no guidance", "cfg": "constant CFG", "default": r"constant CFG, default $\gamma$", "cfg_strong": "constant CFG, larger weight",
    "linear": "linear schedule", "cosine": "cosine schedule",
    "early_weak": "early window, smaller weight", "early": "early window", "middle": "middle window", "late": "late window", "interval": "published interval",
    "ib": "IB-CFG (published)", "ib_late": r"IB-CFG, $\log\beta^* = 7$", "ib_shuffled": r"IB-CFG, $\log\beta^* = 7$, shuffled",
    "ib_cheap": "IB-CFG, reduced cost (ours)", "early_p": r"early window, 75\,\%", "stop": "shift stop (ours)",
    "first75": r"guidance in the first 75\,\%", "first50": r"guidance in the first 50\,\%", "first25": r"guidance in the first 25\,\%"}
ORDER = list(NAMES)
PER_IMAGE = ("clip", "pick", "hps")                                       # higher is better; KID: lower is better


def read_json(path):
    """Content of a JSON file, or None if it does not exist yet."""
    return json.load(open(path, encoding="utf8")) if path.exists() else None


class Run:
    """The stored results of one run, restricted to the first n prompts and to sample 0."""

    def __init__(self, spec, n=None):
        self.spec, self.id = spec, spec["id"]
        folder = paths.RESULTS / self.id
        with np.load(folder / "scores.npz") as f:
            keep = f["s"] == 0
            order = np.argsort(f["j"][keep], kind="stable")               # every run in the order of the prompt number
            self.j = f["j"][keep][order].astype(int)
            self.score = {k: f[k][keep][order] for k in PER_IMAGE}
        if n is not None:                                                 # frontier figures use the same 500 prompts everywhere
            sel = np.arange(len(self.j)) < n
            self.j, self.score = self.j[sel], {k: v[sel] for k, v in self.score.items()}
        self.n = len(self.j)
        with np.load(folder / "gen.npz") as g:
            self.nfe = float(g["nfe"][(g["s"] == 0) & np.isin(g["j"], self.j)].mean())
        self.metrics, self.gen = read_json(folder / "metrics.json"), read_json(folder / "gen.json")
        self.full = self.n == self.metrics["n"]                           # KID and FID refer to all images of the run ...
        file, key = ("kid.npz", "kid") if self.full else ("kid_first.npz", "kid_first")        # ... or to the first 500
        self.h, self.kid = None, None
        if (folder / file).exists():
            with np.load(folder / file) as f:
                if np.array_equal(f["j"], self.j):
                    self.h = dict(zip(f["j"].tolist(), f["h"].tolist()))  # prompt -> contribution to the KID
                    self.kid = self.metrics.get(key)
        self.fid = self.metrics.get("fid") if self.full else None
        self.lpips = self.metrics.get("lpips")

    def versus(self, ref):
        """Paired differences to a reference run: metric -> (difference, low, high).

        "share" is not a difference: it is the percentage of viewers who, according to PickScore, choose the image of this run and
        not that of the reference. PickScore is trained as the logit of such a choice, so the share of one pair is the
        logistic function of the difference of the two scores.
        """
        common = np.intersect1d(self.j, ref.j)
        a, b = np.searchsorted(self.j, common), np.searchsorted(ref.j, common)
        out = {k: paired_ci(self.score[k][a], ref.score[k][b]) for k in PER_IMAGE}
        share = 100 / (1 + np.exp(ref.score["pick"][b] - self.score["pick"][a]))
        out["share"] = paired_ci(share, np.zeros(len(share)))
        if self.kid is not None and ref.kid is not None and self.n == ref.n:
            d = np.array([self.h[j] - ref.h[j] for j in common])
            half = 1.96 * d.std(ddof=1) / len(d) ** 0.5
            out["kid"] = (self.kid - ref.kid, self.kid - ref.kid - half, self.kid - ref.kid + half)
        f, g = (paths.RESULTS / r.id / "diversity.npz" for r in (self, ref))
        if f.exists() and g.exists():
            with np.load(f) as x, np.load(g) as y:
                if np.array_equal(x["j"], y["j"]):
                    out["lpips"] = paired_ci(x["lpips"], y["lpips"])
        return out


def available(spec):
    """Has this run been generated and scored?"""
    return (paths.RESULTS / spec["id"] / "metrics.json").exists()


def mark(diff, better):
    """Superscript for a significant difference: up if the policy is better than the reference, down if it is worse."""
    if diff is None or diff[1] <= 0 <= diff[2]:
        return ""
    return r"$^{\uparrow}$" if (diff[0] > 0) == (better > 0) else r"$^{\downarrow}$"


def rows_of(specs, ref_family="cfg", n=None):
    """Load the runs of one table, in the fixed order of policies, with their differences to constant CFG."""
    runs = {s["family"]: Run(s, n) for s in sorted(specs, key=lambda s: ORDER.index(s["family"])) if available(s)}
    ref = runs.get(ref_family)
    return [(f, r, r.versus(ref) if ref is not None and f != ref_family else {}) for f, r in runs.items()]


def number(x, digits):
    """A number with a fixed number of digits, or a dash if it is missing."""
    return "--" if x is None else f"{x:.{digits}f}"


def latex(rows, columns, caption_note=""):
    """Booktabs table. columns: list of (header, function(family, run, diff) -> str)."""
    lines = [r"\begin{tabular}{l" + "r" * (len(columns) - 1) + "}", r"\toprule",
             " & ".join(h for h, _ in columns) + r" \\", r"\midrule"]
    lines += [" & ".join(f(*row) for _, f in columns) + r" \\" for row in rows]
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def markdown(rows, columns):
    """The same table in Markdown, for reading in a terminal or on GitHub."""
    clean = lambda s: (s.replace(r"$^{\uparrow}$", " (+)").replace(r"$^{\downarrow}$", " (-)").replace(r"$\gamma$", "gamma")
                       .replace(r"$\downarrow$", "(low)").replace(r"$\uparrow$", "(high)").replace("$", "").replace("\\", ""))
    head = "| " + " | ".join(clean(h) for h, _ in columns) + " |"
    return "\n".join([head, "|" + "---|" * len(columns)] + ["| " + " | ".join(clean(f(*row)) for _, f in columns) + " |" for row in rows])


def columns(*names):
    """Column definitions shared by the result tables."""
    gamma = lambda f, r, d: "1" if f == "none" else f"{r.spec['policy'].get('gamma', 1):g}"
    score = lambda k, digits: lambda f, r, d: number(float(r.score[k].mean()), digits) + mark(d.get(k), +1)
    table = {
        "policy": ("Policy", lambda f, r, d: NAMES[f]), "N": ("$N$", lambda f, r, d: str(r.spec["steps"])),
        "gamma": (r"$\gamma$", gamma), "C": ("$C$", lambda f, r, d: f"{r.nfe:.1f}"),
        "clip": (r"CLIP$\uparrow$", score("clip", 2)), "pick": (r"PickScore$\uparrow$", score("pick", 3)),
        "hps": (r"HPSv2.1$\uparrow$", score("hps", 2)),
        "kid": (r"KID$\downarrow$", lambda f, r, d: number(r.kid, 2) + mark(d.get("kid"), -1)),
        "fid": (r"FID$\downarrow$", lambda f, r, d: number(r.fid, 1)),
        "lpips": (r"LPIPS$\uparrow$", lambda f, r, d: number(r.lpips, 3) + mark(d.get("lpips"), +1)),
    }
    return [table[n] for n in names]


def setting(policy):
    """A setting of an adaptive policy in words, for the table of the validation runs."""
    if policy["policy"] == "window":
        return rf"{policy['pos']} window, $p = {policy['p']:g}$"
    if policy["policy"] == "timestep_window":
        return rf"fixed window ${policy['t_off']:g} < t \le {policy['t_on']:g}$"
    parts = []
    if policy.get("log_beta") is not None:
        parts.append(rf"${policy.get('stat', 'D')}$, $\log\beta^* = {policy['log_beta']:g}$")
    if policy.get("pooled"):
        parts.append("mean of 4 images")
    if policy.get("patience", 1) > 1:
        parts.append(f"{policy['patience']} crossings")
    if policy.get("k", 1) > 1:
        parts.append(f"$k = {policy['k']}$")
    if policy.get("stop"):
        kind, value = policy["stop"]
        parts.append({"time": rf"stop at $t \le {value:g}$", "shift": f"stop at shift ratio {value:g}", "shiftabs": f"stop at shift {value:g}",
                      "norm": f"stop at $G$ ratio {value:g}", "cos": f"stop at cosine {value:g}"}[kind])
    return ", ".join(parts)


def selection_table(sel):
    """Validation results of the adaptive policies: every candidate, with the chosen ones in bold."""
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"Setting & $N$ & $C$ & CLIP & PickScore & $\Delta$ PickScore [95\,\% CI] \\", r"\midrule"]
    for family in ("ib", "ib_cheap", "early_p", "stop"):
        for c in sel.get(family, {}).get("candidates", []):
            steps = read_json(paths.RESULTS / c["run"] / "gen.json")["steps"]
            d, lo, hi = c["pick_diff"]
            cells = [setting(c["policy"]), str(steps), f"{c['nfe']:.1f}", f"{c['clip']:.2f}", f"{c['pick']:.3f}", f"${d:+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$]"]
            if c["run"] == sel[family]["chosen"]:
                cells[0] = r"\textbf{" + cells[0] + "}"
            lines.append(" & ".join(cells) + r" \\")
        if family in sel:
            lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    return "\n".join(lines + [r"\end{tabular}"]) + "\n"


def decomposition(specs, families=("early", "middle", "late"), n=500):
    """Where the difference between a half window and constant CFG at the same compute comes from.

    S(window, Nw) - S(constant, Nc) = [S(constant, Nw) - S(constant, Nc)]  value of the extra steps
                                    + [S(window, Nw) - S(constant, Nw)]    price of guiding only half of the steps
    Nc and Nw are the numbers of steps that the two policies can afford. Both terms are paired differences over the same
    prompts, so they add up exactly. Returns the LaTeX table of PickScore differences (half windows only), a Markdown table that also
    holds the window of 75 % of the steps, and the macros.
    """
    specs = [s for s in specs if available(s)]
    constant = {s["steps"]: Run(s, n) for s in specs if s["family"] == "cfg"}
    rows, macros = [], {}
    tuned = ("early_p",)                                                  # the early window of tuned length, alone (another number of steps)
    groups = [(12, families, ""), (12, tuned, "p"), (20, families, ""), (20, tuned, "p"), (38, families, ""), (50, families, "")]
    for b, group, suffix in groups:
        window = {"early" if s["family"] == "early_p" else s["family"]: Run(s, n) for s in specs if s["budget"] == b and s["family"] in group}
        ref = next((r for r in constant.values() if r.spec["budget"] == b), None)
        Nw = {r.spec["steps"] for r in window.values()}
        if ref is None or len(Nw) != 1 or min(Nw) not in constant:        # a run is still missing
            continue
        same = constant[min(Nw)]
        parts = {"steps": same.versus(ref)} | {f"{f}-price": r.versus(same) for f, r in window.items()} | {f"{f}-net": r.versus(ref) for f, r in window.items()}
        for part, d in parts.items():
            for k, digits in (("pick", 3), ("hps", 2), ("clip", 2)):
                x, lo, hi = d[k]
                macros |= {f"dec-{b}{suffix}-{part}-{k}": f"{x:+.{digits}f}", f"dec-{b}{suffix}-{part}-{k}-ci": f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"}
        cell = lambda part, digits: "--" if part not in parts else f"${parts[part]['pick'][0]:+.{digits}f}$" + mark(parts[part]["pick"], +1)
        line = lambda digits: [str(b), rf"${ref.spec['steps']} \to {same.spec['steps']}$", cell("steps", digits)] + [cell(f"{f}-{p}", digits) for p in ("price", "net") for f in families]
        rows.append((bool(suffix), line(2), line(3)))                     # two digits fit into the report
    head = ["$B$", "$N$", "steps"] + 2 * list(families)
    tex = "\n".join([r"\begin{tabular}{@{}rcr" + "r" * 6 + "@{}}", r"\toprule",
                     r"& & extra & \multicolumn{3}{c}{only half guided} & \multicolumn{3}{c}{sum} \\",
                     r"\cmidrule(lr){4-6}\cmidrule(l){7-9}", " & ".join(head) + r" \\", r"\midrule"]
                    + [" & ".join(r) + r" \\" for longer, r, _ in rows if not longer] + [r"\bottomrule", r"\end{tabular}"]) + "\n"
    clean = lambda s: s.replace(r"$^{\uparrow}$", " (+)").replace(r"$^{\downarrow}$", " (-)").replace(r"\to", "->").replace("$", "")
    heads = ["B", "N", "extra steps"] + [f"half guided: {f}" for f in families] + [f"sum: {f}" for f in families]
    md = "\n".join(["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)] + ["| " + " | ".join(clean(c) for c in r) + (" (window of 75 %) |" if longer else " |") for longer, _, r in rows])
    return (tex, md, macros) if any(not longer for longer, *_ in rows) else (None, None, macros)


def equal_weights(specs, n=500):
    """The policies next to constant CFG with the same guidance weight (configs/test_weights.yaml), per budget and sampler.

    The scores, above all HPSv2.1, depend on the weight, and the early window has a larger one than constant CFG. Two sets of rows:
        weights<B>   the early window and constant CFG with both weights, compared with the tuned constant CFG as in the other tables
        same<B>      every policy that uses the weight of the early window, compared with the constant CFG of that weight
    Returns {name: rows}; the names of the DPM-Solver++ runs end with "dpm".
    """
    path, out = paths.CONFIGS / "test_weights.yaml", {}
    crossed = load_block(path) if path.exists() else []
    for b, sampler in sorted({(s["budget"], s["scheduler"]) for s in crossed}):
        here = lambda s: s["budget"] == b and s.get("scheduler", "ddim") == sampler
        tuned = [s for s in specs if here(s) and s["family"] in ("cfg", "early", "early_p")]
        other = [s for s in crossed if here(s)]
        name = f"{b}{'' if sampler == 'ddim' else sampler}"
        if any(map(available, other)):
            out[f"weights{name}"] = rows_of(tuned + other, n=n)
        windows = [s for s in tuned if s["family"] != "cfg"]
        strong = next((s for s in (*other, *tuned) if s["family"] in ("cfg", "cfg_strong") and available(s)
                       and any(s["policy"]["gamma"] == w["policy"]["gamma"] for w in windows)), None)
        if strong:
            equal = [s for s in specs if here(s) and s["family"] not in ("cfg", "cfg_strong", "default")
                     and s["policy"].get("gamma") == strong["policy"]["gamma"]]
            sizes = [read_json(paths.RESULTS / s["id"] / "metrics.json")["n"] for s in (strong, *equal) if available(s)]
            out[f"same{name}"] = rows_of([strong, *equal], ref_family=strong["family"], n=None if min(sizes) >= 1000 else n)     # all 1,000 prompts, if every run has them
    return out


PAIRS = (("early_p", "early"), ("stop", "early_p"), ("ib_cheap", "ib"), ("early", "ib"), ("early_p", "ib"), ("stop", "ib_cheap"))


def pair_macros(name, rows):
    """Differences between two policies of one table, neither of them constant CFG: pair-<table>-<a>-<b>-<score>, a minus b."""
    runs, m = {f: r for f, r, _ in rows}, {}
    for a, b in PAIRS:
        if a in runs and b in runs:
            d = runs[a].versus(runs[b])
            for k, digits in (("pick", 3), ("hps", 2), ("clip", 2), ("kid", 2)):
                if k in d:
                    x, lo, hi = d[k]
                    m |= {f"pair-{name}-{a}-{b}-{k}": f"{x:+.{digits}f}", f"pair-{name}-{a}-{b}-{k}-ci": f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"}
            m[f"pair-{name}-{a}-{b}-abs"] = f"{abs(d['pick'][0]):.3f}"    # size of the PickScore difference, for "better by ..."
    return m


def replay_macros(r):
    """Numbers of the analysis of the logged signals (scripts/replay.py), for the text."""
    pct = lambda x: f"{100 * x:.0f}"
    m = {"replay-n": str(r["n_images"])}
    for name, table in (("onset", r["onset"]), ("onsetG", r.get("onset_G", {}))):
        for lb, v in table.items():
            m |= {f"{name}-{lb}-median": f"{v['median']:.0f}", f"{name}-{lb}-q25": f"{v['q25']:.0f}", f"{name}-{lb}-q75": f"{v['q75']:.0f}",
                  f"{name}-{lb}-never": f"{100 * v['never']:.1f}".replace(".0", ""), f"{name}-{lb}-atzero": pct(v["at_0"])}
    m |= {f"recross-{lb}": pct(v) for lb, v in r["recross"].items()}
    m |= {f"probe-{lb}-{k}": f"{v['nfe']:.1f}" for lb, row in r["probe"].items() for k, v in row.items()}
    m |= {f"share-{t}-{w}": pct(v) for t, row in r["displacement_share"].items() for w, v in row.items()}
    for k, v in r.get("stop_rules", {}).items():
        m |= {f"{k}-guided": f"{v['guided_mean']:.1f}", f"{k}-std": f"{v['guided_std']:.1f}", f"{k}-nfe": f"{v['nfe']:.1f}", f"{k}-kept": pct(v["shift_kept"])}
    m |= {f"ag-{c}-first": pct(v["only_first_step"]) for c, v in r["ag"].items()}
    c = r["cross"]
    m |= {"cross-sd-min": f"{min(c['sd_over_mean_G']):.1f}", "cross-sd-max": f"{max(c['sd_over_mean_G']):.1f}",
          "cross-share-min": pct(min(c["variance_share"])), "cross-share-max": pct(min(1, max(c["variance_share"])))}
    rho = [v for v in r.get("onset_rank_correlation", {}).values() if v == v]                   # without the undefined ones
    if rho:
        m |= {"rho-min": f"{min(rho):.2f}", "rho-max": f"{max(rho):.2f}"}
    for lb, row in r.get("prompt_or_noise", {}).get("onset_icc", {}).items():
        for k, v in row.items():
            m |= {f"icc{k}-{lb}": f"{v['icc']:.2f}", f"icc{k}-{lb}-ci": f"[{v['low']:.2f}, {v['high']:.2f}]"}
    return m


def adaptivity_macros(r):
    """Numbers of scripts/adaptivity.py: adapt-<part>-<rule|shuffled>-<bin>, totals and the difference rule - shuffled."""
    m = {}
    for part, v in r.items():
        m[f"adapt-{part}-n"], m[f"adapt-{part}-atzero"] = str(v["n"]), f"{100 * v['at_zero']:.0f}"
        for kind in ("rule", "shuffled"):
            for b in v.get(kind, []):
                name = f"adapt-{part}-{kind}-{b['from']}"                 # a range is named after its first step
                m[f"{name}-n"] = str(b["n"])
                if "pick" in b:
                    m |= {name: f"{b['pick'][0]:+.2f}", f"{name}-ci": f"[{b['pick'][1]:+.2f}, {b['pick'][2]:+.2f}]"}
            if f"{kind}_total" in v:
                x, lo, hi = v[f"{kind}_total"]["pick"]
                m |= {f"adapt-{part}-{kind}-all": f"{x:+.3f}", f"adapt-{part}-{kind}-all-ci": f"[{lo:+.3f}, {hi:+.3f}]"}
                if v[f"{kind}_correlation"]["pick"] is not None:
                    m[f"adapt-{part}-{kind}-corr"] = f"{v[f'{kind}_correlation']['pick']:.2f}"
        if "rule_minus_shuffled" in v:
            for k, digits in (("pick", 3), ("hps", 2), ("clip", 2)):
                x, lo, hi = v["rule_minus_shuffled"][k]
                m |= {f"adapt-{part}-diff-{k}": f"{x:+.{digits}f}", f"adapt-{part}-diff-{k}-ci": f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"}
    return m


def distance_macros(name, r, family):
    """Image distances of scripts/compare_images.py: dist-<B50, B20 or N25>-<family>-<cfg or none>; family seed = other seed."""
    return {f"dist-{name}-{family.get(run, 'seed')}-{ref}": f"{v['mean']:.2f}" for run, d in r["distance"].items() for ref, v in d.items() if v}


def shift_macros(r):
    """Numbers of scripts/guidance_shift.py for the text: shift-<part>-<x>-<score>-<value>, x = S or weight."""
    m = {}
    for name, e in r.pop("transfer", {}).items():                         # validation curves applied to the test runs
        group, x, k = name.split(":")                                     # group: all runs, or only the fixed schedules
        key = f"shift-transfer-{group}-{'S' if x == 'shift' else 'weight'}-{k}"
        m |= {f"{key}-rms": f"{e['rms']:.2f}", f"{key}-spread": f"{e['spread']:.2f}", f"{key}-rho": f"{e['spearman']:.3f}", f"{key}-runs": str(e["runs"])}
        m |= {f"{key}-{run.split('_', 2)[-1]}": f"{abs(d):.2f}" for run, d in e.get("others", {}).items()}       # distance of the adaptive policies
    for part, v in r.items():
        m |= {f"shift-{part}-runs": str(len(v["runs"])), f"shift-{part}-fitted": str(v["n_fitted"])}
        for x, name in (("shift", "S"), ("mean_weight", "weight")):
            for k, digits in (("pick", 3), ("hps", 2), ("clip", 2)):
                f, key = v[f"{x}:{k}"], f"shift-{part}-{name}-{k}"
                m |= {f"{key}-rho": f"{f['spearman_fitted']:.3f}", f"{key}-rhoall": f"{f['spearman']:.3f}",
                      f"{key}-sd": f"{f['residual_sd']:.{digits}f}", f"{key}-scale": f"{f['scale']:.2f}"}
                for fam in ("interval", "ib", "middle", "late"):          # blind predictions, per family
                    if f"new_{fam}" in f:
                        e = f[f"new_{fam}"]
                        m |= {f"{key}-{fam}-rms": f"{e['rms_mean_curve']:.2f}", f"{key}-{fam}-rmsimages": f"{e['rms_image_curve']:.2f}"}
                if "new_error_rms" in f:
                    m |= {f"{key}-newrms": f"{f['new_error_rms']:.{digits}f}", f"{key}-newmean": f"{f['new_error_mean']:+.{digits}f}"}
        for p in v["runs"]:                                               # e.g. shift-val-cfg_g7.5, shift-val-ib7_g14-pick-images
            name = f"shift-{part}-{p['run'].split('_', 2)[-1]}"
            m |= {name: f"{p['shift']:.2f}", f"{name}-spread": f"{p['shift_sd']:.2f}"}
            for k, digits in (("pick", 2), ("hps", 1)):
                m |= {f"{name}-{k}": f"{p[k]:.{digits}f}", f"{name}-{k}-mean": f"{p[f'{k}_mean_curve']:.{digits}f}",
                      f"{name}-{k}-images": f"{p[f'{k}_image_curve']:.{digits}f}",
                      f"{name}-{k}-gap": f"{abs(p[k] - p[f'{k}_mean_curve']):.2f}"}           # distance to the curve
    return m


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    specs = [r for b in BLOCKS if (paths.CONFIGS / b).exists() for r in load_block(paths.CONFIGS / b)]
    specs = {(s["id"]): s for s in specs if s.get("samples", [0]) == [0]}.values()      # the extra seeds belong to the same ids
    ddim = [s for s in specs if s.get("scheduler", "ddim") == "ddim"]
    assert all(s["policy"]["p"] == 0.75 for s in specs if s["family"] == "early_p"), "the name of the tuned early window in NAMES is wrong"
    tables, macros, csv_rows = {}, {}, []

    # Main table: the budget of 50 evaluations, and the two references without guidance.
    chosen = {s["id"] for b in BLOCKS if b != "test_tradeoff.yaml" and (paths.CONFIGS / b).exists() for s in load_block(paths.CONFIGS / b)}
    ddim = [s for s in ddim if s["id"] in chosen]                         # other guidance weights belong to the trade-off figure
    saving = [s for s in ddim if s["family"].startswith("first")]         # cheaper at equal steps: a table of its own
    ddim = [s for s in ddim if s not in saving]
    main = [s for s in ddim if s["budget"] == 50]
    none25 = [s for s in main if s["family"] == "none" and s["steps"] == 25]
    main = [s for s in main if s not in none25 and s["family"] != "ib_shuffled"]        # the shuffled control costs less: table samesteps
    def largest(rows):
        """The rows with the most prompts: 1,000 once the extended block is complete, so one table never mixes two sizes."""
        return [x for x in rows if x[1].n == max(r.n for _, r, _ in rows)]

    tables["main"] = (largest(rows_of(main)), columns("policy", "N", "gamma", "C", "clip", "pick", "hps", "kid", "fid", "lpips"))
    tables["main500"] = (rows_of(main, n=500), columns("policy", "N", "gamma", "C", "clip", "pick", "hps", "kid"))
    tables["saving"] = (rows_of(saving + [s for s in main if s["family"] == "cfg"], n=500) if any(map(available, saving)) else [],
                        columns("policy", "N", "gamma", "C", "clip", "pick", "hps", "kid"))
    # Frontier: the smaller budgets, each against constant CFG at the same budget.
    for b in (12, 20, 38):
        tables[f"frontier{b}"] = (largest(rows_of([s for s in ddim if s["budget"] == b])), columns("policy", "N", "gamma", "C", "clip", "pick", "hps", "kid"))
    # The comparison of earlier work: every policy with 25 steps, whatever it costs, against constant CFG with 25 steps.
    tables["samesteps"] = (rows_of([s for s in ddim if s["steps"] == 25 and s["family"] != "default"], n=500),
                           columns("policy", "N", "gamma", "C", "clip", "pick", "hps", "kid"))
    tables["dpm"] = (rows_of([s for s in specs if s.get("scheduler") == "dpm" and s["budget"] == 20]), columns("policy", "N", "gamma", "C", "clip", "pick", "hps", "kid"))

    tables["dpm12"] = (rows_of([s for s in specs if s.get("scheduler") == "dpm" and s["budget"] == 12]), columns("policy", "N", "gamma", "C", "clip", "pick", "hps", "kid"))

    for name, rows in equal_weights([s for s in specs if s["id"] in chosen]).items():
        tables[name] = (rows, columns("policy", "N", "gamma", "C", "clip", "pick", "hps", "kid"))

    for name, (rows, cols) in tables.items():
        if not rows:
            continue
        (OUT / f"{name}.tex").write_text(latex(rows, cols), encoding="utf8", newline="\n")
        macros |= pair_macros(name, rows)
        for f, r, d in rows:
            key = f"{name}-{f}"
            macros |= {f"{key}-N": str(r.spec["steps"]), f"{key}-C": f"{r.nfe:.1f}", f"{key}-n": f"{r.n:,}",
                       f"{key}-gamma": f"{r.spec['policy'].get('gamma', 1):g}"}
            for k, digits in (("clip", 2), ("pick", 3), ("hps", 2)):
                macros[f"{key}-{k}"] = f"{r.score[k].mean():.{digits}f}"
            for k, digits in (("kid", 2), ("fid", 1), ("lpips", 3)):
                if getattr(r, k) is not None:
                    macros[f"{key}-{k}"] = f"{getattr(r, k):.{digits}f}"
            row = {"table": name, "family": f, "run": r.id, "n": r.n, "steps": r.spec["steps"], "nfe": r.nfe,
                   **{k: float(r.score[k].mean()) for k in PER_IMAGE}, "kid": r.kid, "fid": r.fid, "lpips": r.lpips}
            for k, (x, lo, hi) in d.items():
                if k == "share":
                    macros |= {f"{key}-share": f"{x:.0f}", f"{key}-share-ci": f"[{lo:.0f}, {hi:.0f}]"}
                    continue
                digits = {"clip": 2, "pick": 3, "hps": 2, "kid": 2, "lpips": 3}[k]
                macros |= {f"{key}-d{k}": f"{x:+.{digits}f}", f"{key}-d{k}-ci": f"[{lo:+.{digits}f}, {hi:+.{digits}f}]",
                           f"{key}-d{k}-abs": f"{abs(x):.{digits}f}"}         # the size, for "loses ..." and "better by ..."
                row |= {f"d_{k}": x, f"d_{k}_lo": lo, f"d_{k}_hi": hi}
            csv_rows.append(row)

    # Constant CFG and the windows with every tested weight at 50 evaluations: weight-<family>-<gamma>-<score>, e.g. weight-cfg-14-kid,
    # and the difference to constant CFG with the same weight, the comparison of the IB-CFG paper: weight-<family>-<gamma>-d<score>.
    plain = {"cfg_strong": "cfg", "early_weak": "early"}                  # the names of test_weights.yaml for the same policies with another weight
    weighted = {(plain.get(s["family"], s["family"]), s["policy"]["gamma"]): Run(s, 500) for s in specs if s["budget"] == 50 and s.get("scheduler", "ddim") == "ddim"
                and s["family"] != "none" and "gamma" in s["policy"] and available(s)}
    for (f, g), r in weighted.items():
        key = f"weight-{f}-{g:g}"
        macros |= {f"{key}-pick": f"{r.score['pick'].mean():.2f}", f"{key}-hps": f"{r.score['hps'].mean():.2f}", f"{key}-kid": f"{r.kid:.2f}"}
        if f != "cfg" and ("cfg", g) in weighted:
            for k, (x, lo, hi) in r.versus(weighted["cfg", g]).items():
                if k in ("pick", "hps", "clip", "kid"):
                    digits = 3 if k == "pick" else 2
                    macros |= {f"{key}-d{k}": f"{x:+.{digits}f}", f"{key}-d{k}-ci": f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"}

    dec_tex, dec_md, dec_macros = decomposition(ddim)
    if dec_tex:
        (OUT / "decomposition.tex").write_text(dec_tex, encoding="utf8", newline="\n")
        macros |= dec_macros

    replay = read_json(paths.RESULTS / "replay.json")
    if replay:
        macros |= replay_macros(replay)
    adapt = read_json(paths.RESULTS / "adaptivity.json")
    if adapt:
        macros |= adaptivity_macros(adapt)
    for name in ("B50", "B20", "N25"):                                    # distance of the images to constant CFG and to the unguided images
        distance = read_json(paths.RESULTS / f"distance_{name}.json")
        if distance:
            macros |= distance_macros(name, distance, {s["id"]: s["family"] for s in specs})
    timing = read_json(paths.RESULTS / "timing.json")                     # seconds per image: time-<run>-b<batch size>, e.g. time-N25_cfg_g7.5-b1
    for r in (timing or {"runs": []})["runs"]:
        for b in (1, 4):
            macros[f"time-{r['id'].replace('test_', '')}-b{b}"] = f"{r[f'batch{b}']['seconds_per_image']:.2f}"
    blind = read_json(paths.RESULTS / "blind_votes.json")                 # votes of people (scripts/blind_votes.py): blind-<family><budget>-<value>
    if blind:
        macros |= {"blind-people": str(blind["kept"]), "blind-leftout": str(blind["people"] - blind["kept"])}
        for name, v in blind["comparisons"].items():
            key, pct = "blind-" + name.replace(":", ""), lambda x: f"{100 * x:.0f}"
            macros |= {f"{key}-votes": str(v["votes"]), f"{key}-none": pct(v["same"]), f"{key}-balance": f"{v['balance']:+.2f}", f"{key}-balance-ci": f"[{v['low']:+.2f}, {v['high']:+.2f}]"}
            if "share" in v:                                              # among the votes for one of the two images
                macros |= {f"{key}-share": pct(v["share"]), f"{key}-share-ci": "[{}, {}]".format(*map(pct, v["share_interval"])), f"{key}-pick": pct(v["pick_expects"]),
                           f"{key}-hps": pct(v["hps_expects"]), f"{key}-agree": pct(v["pick_agrees"])}
    moved = read_json(paths.RESULTS / "guidance_shift.json")
    if moved:
        macros |= shift_macros(moved)
    sel = read_json(paths.RESULTS / "selection.json")
    if sel:
        (OUT / "selection.tex").write_text(selection_table(sel), encoding="utf8", newline="\n")
        for f, v in sel.items():
            macros |= {f"val-{f}-pick": f"{c['pick']:.3f}" for c in v["candidates"] if c["run"] == v["chosen"]}

    # Numbers for the text: \num{main-early-pick} prints the value; an unknown key is a visible error in the PDF.
    text = ("% Written by scripts/make_tables.py: do not edit.\n"
            "\\newcommand{\\num}[1]{\\ifcsname wtg@#1\\endcsname\\csname wtg@#1\\endcsname\\else\\textbf{??#1??}\\fi}\n")
    minus = lambda v: re.sub(r"-(?=\d)", r"\\ensuremath{-}", v)             # a minus sign and not a hyphen, also outside formulas
    text += "".join(f"\\expandafter\\def\\csname wtg@{k}\\endcsname{{{minus(v)}}}\n" for k, v in sorted(macros.items()))
    (OUT / "numbers.tex").write_text(text, encoding="utf8", newline="\n")
    if csv_rows:
        fields = list(dict.fromkeys(k for r in csv_rows for k in r))
        with open(OUT / "results.csv", "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(csv_rows)
    md = "\n\n".join(f"### {name} (n = {rows[0][1].n} prompts)\n\n{markdown(rows, cols)}" for name, (rows, cols) in tables.items() if rows)
    if dec_md:
        md += f"\n\n### decomposition of the PickScore difference between the half windows and constant CFG (n = 500)\n\n{dec_md}"
    md += ("\n\n(+) / (-): significantly better / worse than constant CFG with the same budget (paired 95 % interval excludes zero); in the tables\n"
           "same<budget> than constant CFG with the same budget and the same guidance weight.\n")
    (OUT / "summary.md").write_text(md, encoding="utf8", newline="\n")
    print(md)
