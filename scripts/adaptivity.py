"""
adaptivity.py: does IB-CFG switch guidance on at the right step for the right prompt?

Three runs with the same prompts, the same initial noise, the same number of steps and the same guidance weight are compared:
    constant   guidance at every step
    rule       IB-CFG: guidance from the first step at which the statistic D of the image passes the threshold
    shuffled   every prompt gets the switch-on step that the rule chose for another prompt (policy given_onset)
The rule and the shuffled control have exactly the same distribution of switch-on steps, so their costs, and the amount of
guidance they give on average, are equal; they differ only in which prompt gets which step.

1. Loss against constant CFG as a function of the switch-on step, for both. If the rule found prompts that can wait, the
   prompts that it starts late would lose less than random prompts started at the same step.
2. Mean difference rule - shuffled over all prompts: the value of the information in D.

Usage
    python scripts/adaptivity.py
Input : results/<id>/{gen.npz, scores.npz} of the runs of family ib, ib_late and their controls in configs/test_main.yaml (and, before
        those exist, of the validation runs)
Output: results/adaptivity.json, read by make_tables.py and make_figures.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths                                            # noqa: E402
from wtg.data import load_block                                  # noqa: E402
from wtg.stats import paired_ci                                  # noqa: E402

SCORES = ("pick", "hps", "clip")
BINS = ((0, 0), (1, 3), (4, 7), (8, 15), (16, 25))                        # switch-on steps for N = 25; 25 = never


def load(run):
    """Scores and switch-on step of sample 0 of every prompt, ordered by the prompt number; never = number of steps."""
    with np.load(paths.RESULTS / run / "scores.npz") as f, np.load(paths.RESULTS / run / "gen.npz") as g:
        a, b = (np.flatnonzero(x["s"] == 0) for x in (f, g))
        a, b = a[np.argsort(f["j"][a], kind="stable")], b[np.argsort(g["j"][b], kind="stable")]
        n = min(len(a), len(b))
        assert np.array_equal(f["j"][a[:n]], g["j"][b[:n]])
        steps = len(g["timesteps"])
        onset = g["onset"][b[:n]] if "onset" in g.files else np.zeros(n, int)      # fixed schedules store no switch-on step
        return {"j": f["j"][a[:n]].astype(int), "onset": np.where(onset < 0, steps, onset), **{k: f[k][a[:n]] for k in SCORES}}


def correlation(a, b):
    """Pearson correlation, None when one of the two does not vary."""
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else None


def by_switch_on(run, constant):
    """Paired difference to constant CFG for the prompts of every range of switch-on steps."""
    out = []
    for low, high in BINS:
        rows = (run["onset"] >= low) & (run["onset"] <= high)
        entry = {"from": low, "to": high, "n": int(rows.sum())}
        if rows.sum() >= 5:                                               # an interval of fewer prompts says nothing
            entry |= {k: paired_ci(run[k][rows], constant[k][rows]) for k in SCORES}
        out.append(entry)
    return out


def compare(rule, constant, shuffled=None):
    """All comparisons of one threshold."""
    rule, constant = load(rule), load(constant)
    n = min(len(rule["j"]), len(constant["j"]))
    rule, constant = ({k: v[:n] for k, v in r.items()} for r in (rule, constant))
    out = {"n": n, "onset_mean": float(rule["onset"].mean()), "at_zero": float((rule["onset"] == 0).mean()),
           "rule": by_switch_on(rule, constant), "rule_total": {k: paired_ci(rule[k], constant[k]) for k in SCORES},
           "rule_correlation": {k: correlation(rule["onset"], rule[k] - constant[k]) for k in SCORES}}
    if shuffled is not None and (paths.RESULTS / shuffled / "scores.npz").exists():
        s = {k: v[:n] for k, v in load(shuffled).items()}
        if np.array_equal(s["j"], rule["j"]):
            out |= {"shuffled": by_switch_on(s, constant), "shuffled_total": {k: paired_ci(s[k], constant[k]) for k in SCORES},
                    "shuffled_correlation": {k: correlation(s["onset"], s[k] - constant[k]) for k in SCORES},
                    "rule_minus_shuffled": {k: paired_ci(rule[k], s[k]) for k in SCORES}}
    return out


def show(name, r):
    """Print the comparison of one threshold."""
    text = lambda d: "   ".join(f"{b['from']}-{b['to']}: {b['pick'][0]:+.2f} (n={b['n']})" for b in d if "pick" in b)
    print(f"\n{name}: {r['n']} prompts, switch-on at step 0 for {100 * r['at_zero']:.0f} %\n  PickScore against constant CFG by switch-on step")
    print(f"    rule     {text(r['rule'])}   all {r['rule_total']['pick'][0]:+.3f}")
    if "shuffled" in r:
        d, lo, hi = r["rule_minus_shuffled"]["pick"]
        print(f"    shuffled {text(r['shuffled'])}   all {r['shuffled_total']['pick'][0]:+.3f}\n  rule - shuffled: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    out = {}
    scored = lambda run: (paths.RESULTS / run / "scores.npz").exists()
    for lb in (6, 7, 8, 10):                                              # validation runs at all weights
        for g in (5, 7.5, 11, 14):
            rule, constant = f"val_N25_ib{lb}_g{g:g}", f"val_N25_cfg_g{g:g}"
            if scored(rule) and scored(constant):
                out[f"val-{lb}-{g:g}"] = compare(rule, constant)
    block = paths.CONFIGS / "test_main.yaml"
    for s in load_block(block) if block.exists() else []:
        if s["family"] in ("ib", "ib_late") and scored(s["id"]):
            constant = f"test_N{s['steps']}_cfg_g{s['policy']['gamma']:g}"
            if scored(constant):
                out[f"test-{s['policy']['log_beta']:g}"] = compare(s["id"], constant, s["id"] + "_shuffled")
    for name, r in out.items():
        show(name, r)
    json.dump(out, open(paths.RESULTS / "adaptivity.json", "w"), indent=1)
