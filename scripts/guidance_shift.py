"""
guidance_shift.py: how much of the quality of a guidance schedule is explained by how far guidance moves the image?

Write the DDIM update for z = x / sqrt(abar): z' = z + (sigma' - sigma) eps_tilde with eps_tilde = eps(0) + gamma (eps(y) - eps(0)).
Compared with the conditional prediction alone, guidance moves z in this step by (gamma - 1)(sigma' - sigma)(eps(y) - eps(0)),
whose root mean square per dimension is (gamma - 1) |sigma' - sigma| sqrt(G) with G = ||eps(y) - eps(0)||^2 / n. The guidance
shift of an image is the sum over its steps:

    S = sum_i (gamma_i - 1) |sigma_{i+1} - sigma_i| sqrt(G_i)          (measured: every run stores gamma_i and G_i)

It is compared with the mean of gamma_i - 1 over the steps, the quantity that stays constant when the weights of two schedules
are normalised to the same area (Wang et al., 2024). For both, a saturating curve S0 + A (1 - exp(-x / c)) is fitted to the
mean scores of the runs. The runs of `new` were scored after the curve had been fitted to the others, so they test it.

A second fit works with single images: the mean over images of f(S_b) has to match the mean score of the run. Because f is
concave, a policy that gives some images a large and others a small shift scores less than one that gives all of them the
mean. The difference between f(mean S) and mean f(S_b) is the part of a gap that comes from unequal shares.

Usage
    python scripts/guidance_shift.py
Input : results/<id>/{gen.npz, gen.json, scores.npz} of the weight sweep on the validation prompts and, if they exist,
        of the test runs with 50 U-Net evaluations per image
Output: results/guidance_shift.json, read by make_tables.py and make_figures.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths                                            # noqa: E402
from wtg.data import load_block                                  # noqa: E402
from wtg.policies import SIGNALS, noise_levels                   # noqa: E402

SCORES = ("pick", "clip", "hps")
FITTED = ("signals.yaml", "val_gamma.yaml")                               # 17 runs: no guidance, constant CFG and the half windows
FIXED = {"cfg", "early", "early_p", "middle", "late", "interval", "linear", "cosine"}       # families with the same guided steps for every image
NEW = ("val_interval_gamma.yaml", "val_gamma_edge.yaml", "val_ib_gamma.yaml", "val_ib_beta.yaml")      # scored afterwards

BOUNDS = ([-np.inf, 0, 1e-3], np.inf)                                     # of low, gain, scale: the curve rises and saturates


def shift(run, n):
    """Guidance shift S and mean of gamma - 1, per image, for the first n prompts of a run (sample 0)."""
    with np.load(paths.RESULTS / run / "gen.npz") as g:
        first = np.flatnonzero(g["s"] == 0)
        rows = first[np.argsort(g["j"][first], kind="stable")][:n]
        t, extra = g["timesteps"], g["weights"][rows] - 1                 # gamma_i - 1, zero where guidance is off
        G = np.nan_to_num(g["signals"][rows][..., SIGNALS.index("G")])    # not logged where only one branch was evaluated
    move = np.abs(np.diff(noise_levels(t)))                               # |sigma_{i+1} - sigma_i|
    return (extra * move * np.sqrt(G)).sum(1), extra.mean(1)


def family(policy):
    """Family of a policy, as named in the figures."""
    return {"cfg": "cfg", "none": "none", "timestep_window": "interval", "ib": "ib"}.get(policy["policy"], policy.get("pos", policy["policy"]))


def row(run, family, n):
    """Mean scores, guidance shift and mean weight of one run."""
    info = json.load(open(paths.RESULTS / run / "gen.json", encoding="utf8"))
    with np.load(paths.RESULTS / run / "scores.npz") as f:
        first = np.flatnonzero(f["s"] == 0)
        rows = first[np.argsort(f["j"][first], kind="stable")][:n]
        means = {k: float(f[k][rows].mean()) for k in SCORES}
    assert len(rows) == n, f"{run}: {len(rows)} of {n} prompts"
    S, area = shift(run, n)
    return {"run": run, "family": family, "gamma": info["policy"].get("gamma", 1.0), "steps": info["steps"],
            "shift": float(S.mean()), "shift_sd": float(S.std()), "mean_weight": float(area.mean()), **means, "images": S}


def curve(x, low, gain, scale):
    """Saturating curve: `low` without guidance, at most `low` + `gain`."""
    return low + gain * (1 - np.exp(-x / scale))


def analyse(rows, new=()):
    """Rank correlations over all runs; curves fitted to `rows` and their errors on these and on the new runs."""
    out = {"runs": [*rows, *new], "n_fitted": len(rows)}
    for x in ("shift", "mean_weight"):
        every = np.array([r[x] for r in (*rows, *new)])
        a, b = (np.array([r[x] for r in part]) for part in (rows, new))
        for k in SCORES:
            y = np.array([r[k] for r in (*rows, *new)])
            fit = {"spearman": float(spearmanr(every, y)[0]), "spearman_fitted": float(spearmanr(a, y[:len(a)])[0])}
            p, _ = curve_fit(curve, a, y[:len(a)], p0=(y[:len(a)].min(), np.ptp(y[:len(a)]), a.max() / 4), bounds=BOUNDS, max_nfev=50_000)
            fit |= {"low": float(p[0]), "gain": float(p[1]), "scale": float(p[2]), "residual_sd": float(np.std(y[:len(a)] - curve(a, *p)))}
            if len(b):
                fit["new_error_mean"] = float(np.mean(y[len(a):] - curve(b, *p)))
                fit["new_error_rms"] = float(np.sqrt(np.mean((y[len(a):] - curve(b, *p)) ** 2)))
            out[f"{x}:{k}"] = fit
            if x == "shift":                                              # the curve at the level of single images
                means = lambda _, *q: np.array([curve(r["images"], *q).mean() for r in rows])
                q, _ = curve_fit(means, a, y[:len(a)], p0=p, bounds=BOUNDS, max_nfev=50_000)
                for r in (*rows, *new):
                    r[f"{k}_mean_curve"] = float(curve(r["shift"], *p))            # all images with the mean shift
                    r[f"{k}_image_curve"] = float(curve(r["images"], *q).mean())   # every image with its own shift
                fit["image_residual_sd"] = float(np.std([r[k] - r[f"{k}_image_curve"] for r in rows]))
                for f in sorted({r["family"] for r in new}):              # errors on the runs that the curve has not seen
                    part = [r for r in new if r["family"] == f]
                    rms = lambda kind: float(np.sqrt(np.mean([(r[k] - r[f"{k}_{kind}"]) ** 2 for r in part])))
                    fit[f"new_{f}"] = {"runs": len(part), "rms_mean_curve": rms("mean_curve"), "rms_image_curve": rms("image_curve")}
    for r in (*rows, *new):
        r.pop("images")                                                   # too long for the JSON file
    return out


def show(name, r):
    """Print the comparison of the two explanations."""
    print(f"\n{name}: {len(r['runs'])} runs ({r['n_fitted']} fitted)")
    for k in SCORES:
        for x, label in (("mean_weight", "mean weight"), ("shift", "guidance shift")):
            f = r[f"{x}:{k}"]
            tail = f"  new runs: mean error {f['new_error_mean']:+.3f}, rms {f['new_error_rms']:.3f}" if "new_error_rms" in f else ""
            print(f"  {k:4s} against {label:14s}: Spearman {f['spearman_fitted']:.3f} (all runs {f['spearman']:.3f})  residual sd {f['residual_sd']:.3f}{tail}")


    for p in r["runs"][r["n_fitted"]:]:
        print(f"  {p['run']:24s} S {p['shift']:.2f} (sd {p['shift_sd']:.2f})  PickScore {p['pick']:.2f}, curve at the mean {p['pick_mean_curve']:.2f}, "
              f"mean over images {p['pick_image_curve']:.2f}   HPSv2.1 {p['hps']:.2f}, {p['hps_mean_curve']:.2f}, {p['hps_image_curve']:.2f}")


def transfer(val, test):
    """Predict the test runs with the curves of the validation prompts. Other prompts have another mean score, so one constant
    per score is estimated from the test runs; the shape of the curve and the order of the runs are not adjusted.

    Two groups of runs: "all", and "fixed", the schedules that guide the same steps in every image. The adaptive policies are
    left out of the second one because a curve of the mean shift cannot describe a policy that gives every image another shift."""
    out = {}
    for group, runs in (("all", test["runs"]), ("fixed", [r for r in test["runs"] if r["family"] in FIXED])):
        for x in ("shift", "mean_weight"):
            for k in SCORES:
                f = val[f"{x}:{k}"]
                predicted = curve(np.array([r[x] for r in runs]), f["low"], f["gain"], f["scale"])
                y = np.array([r[k] for r in runs])
                error = (y - predicted) - np.mean(y - predicted)
                out[f"{group}:{x}:{k}"] = {"runs": len(runs), "offset": float(np.mean(y - predicted)), "rms": float(np.sqrt(np.mean(error ** 2))),
                                           "spread": float(y.std()), "spearman": float(spearmanr(predicted, y)[0])}
                if group == "fixed":                                      # how far the other runs lie from the curve that fits the fixed schedules
                    offset = np.mean(y - predicted)
                    out[f"{group}:{x}:{k}"]["others"] = {r["run"]: float(r[k] - offset - curve(r[x], f["low"], f["gain"], f["scale"]))
                                                         for r in test["runs"] if r["family"] not in FIXED}
    return out


if __name__ == "__main__":
    scored = lambda run: (paths.RESULTS / run / "scores.npz").exists()
    sweep = lambda blocks: [row(s["id"], family(s["policy"]), 100) for s in
                            {s["id"]: s for b in blocks if (paths.CONFIGS / b).exists() for s in load_block(paths.CONFIGS / b)}.values() if scored(s["id"])]
    out = {"val": analyse(sweep(FITTED), sweep(NEW))}
    show("validation prompts", out["val"])

    specs = {s["id"]: s for b in ("test_main.yaml", "test_tradeoff.yaml", "test_schedules.yaml") if (paths.CONFIGS / b).exists()
             for s in load_block(paths.CONFIGS / b)}
    test = [s for s in specs.values() if scored(s["id"]) and (s["budget"] == 50 or s["family"] == "none") and s["family"] != "default"]
    if len(test) >= 8:
        out["test"] = analyse([row(s["id"], s["family"], 500) for s in test])
        show("test prompts, 50 U-Net evaluations per image", out["test"])
        out["transfer"] = transfer(out["val"], out["test"])
        for name, e in out["transfer"].items():
            print(f"  curve of the validation prompts on the test runs, {name:22s} ({e['runs']} runs): rms error {e['rms']:.3f} (spread of the runs {e['spread']:.3f}), "
                  f"rank correlation {e['spearman']:.3f}")
    json.dump(out, open(paths.RESULTS / "guidance_shift.json", "w"), indent=1)
