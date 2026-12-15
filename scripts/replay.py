"""
replay.py: when would an adaptive policy switch guidance on or off? Computed from logged signals, without sampling.

Why this is exact. Before IB-CFG switches guidance on, it samples with the conditional prediction alone (gamma = 1), so
until then its trajectory is the unguided one. The switch-on step for any threshold, probing stride k or number of
consecutive crossings is therefore a function of the signals logged along the unguided trajectory of the same image
(run val_N25_none of configs/signals.yaml). In the same way, the switch-off step of Adaptive Guidance, which guides
from the first step, follows from the trajectory with constant guidance (run val_N25_cfg_g7.5). The stop rules of a
policy that starts late are only approximated by the constant-guidance trajectory; those are tested by sampling.

Usage: python scripts/replay.py        (reads and writes $WTG_OUT/results; prints tables)
Output: results/replay.json            (used by scripts/make_figures.py and make_tables.py)
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths, policies                                  # noqa: E402

LOG_BETAS = [5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10]
COSINES = [0.991, 0.993, 0.999, 0.9995, 0.9998]                  # the first two are the published thresholds


def load(run):
    """Signals (images, steps, 5) and timesteps of a run."""
    with np.load(paths.RESULTS / run / "gen.npz") as g:
        return g["signals"], g["timesteps"], g["j"]


def replay(policy, signals, timesteps):
    """Feed logged signals to a policy. Returns (onset, end, nfe) per image; onset = -1 if guidance never starts."""
    B, N, _ = signals.shape
    policy.start(B, timesteps)
    nfe = np.full(B, N)                                                   # the conditional branch at every step
    for i in range(N):
        rows = np.flatnonzero(policy.needs_uncond(i))
        nfe[rows] += 1
        if len(rows):
            s = signals[rows, i]
            policy.weights(i, rows, {"D": s[:, 0], "cos": s[:, 1], "G": s[:, 2]})
    return policy.onset.copy(), policy.end.copy(), nfe


def describe(onset, N):
    """Summary of a set of switch-on steps; images that are never guided count as N in the quantiles."""
    x = np.where(onset < 0, N, onset)
    return {"never": float((onset < 0).mean()), "at_0": float((onset == 0).mean()), "median": float(np.median(x)),
            "q25": float(np.quantile(x, 0.25)), "q75": float(np.quantile(x, 0.75)), "mean": float(x.mean()),
            "std": float(x.std()), "hist": np.bincount(x, minlength=N + 1).tolist()}


if __name__ == "__main__":
    sig0, t, j = load("val_N25_none")                                     # unguided trajectories
    sig1, _, _ = load("val_N25_cfg_g7.5")                                 # constantly guided trajectories
    B, N, _ = sig0.shape
    out = {"n_images": B, "steps": N, "timesteps": t.tolist()}

    # 1. Switch-on step of IB-CFG per threshold, per image and with the statistic pooled over batches of four images.
    print(f"IB-CFG switch-on step on {B} prompts, N = {N}\nlog b*   never  at 0   q25  med  q75  mean   std | pooled over 4: never  med   std")
    out["onset"], out["onset_pooled"] = {}, {}
    for lb in LOG_BETAS:
        onset, _, _ = replay(policies.AdaptivePolicy(7.5, log_beta=lb), sig0, t)
        pooled = np.concatenate([replay(policies.AdaptivePolicy(7.5, log_beta=lb, pooled=True), sig0[b:b + 4], t)[0]
                                 for b in range(0, B, 4)])
        a, p = describe(onset, N), describe(pooled, N)
        out["onset"][str(lb)], out["onset_pooled"][str(lb)] = a, p
        print(f"{lb:5.1f}  {a['never']:6.1%} {a['at_0']:6.1%} {a['q25']:4.0f} {a['median']:4.0f} {a['q75']:4.0f} {a['mean']:5.1f} "
              f"{a['std']:5.1f} | {p['never']:14.1%} {p['median']:5.0f} {p['std']:5.1f}")

    # 2. Cost of skipping the unconditional branch before the onset, probing every k-th step.
    print("\nU-Net evaluations per image when the unconditional branch is probed every k-th step before the onset (k = 1: published)")
    out["probe"] = {}
    for lb in LOG_BETAS:
        row = {}
        ref, _, _ = replay(policies.AdaptivePolicy(7.5, log_beta=lb), sig0, t)
        for k in (1, 2, 3, 4, 5):
            onset, _, nfe = replay(policies.AdaptivePolicy(7.5, log_beta=lb, k=k), sig0, t)
            late = np.where(onset < 0, N, onset) - np.where(ref < 0, N, ref)                # delay caused by probing
            row[k] = {"nfe": float(nfe.mean()), "delay_mean": float(late.mean()), "missed": float(((onset < 0) & (ref >= 0)).mean())}
        out["probe"][str(lb)] = row
        print(f"log b* = {lb:4.1f}: " + "  ".join(f"k={k}: C={v['nfe']:.1f} (+{v['delay_mean']:.1f} steps)" for k, v in row.items()))

    # 3. Requiring two consecutive crossings (is the first crossing a stable phase boundary?).
    out["patience2"] = {str(lb): describe(replay(policies.AdaptivePolicy(7.5, log_beta=lb, patience=2), sig0, t)[0], N) for lb in LOG_BETAS}
    D = sig0[:, :, 0]
    out["recross"] = {}
    for lb in LOG_BETAS:                                                  # share of images whose D falls back below the threshold
        above = D >= math.exp(-lb)
        first = np.where(above.any(1), above.argmax(1), N)
        out["recross"][str(lb)] = float(np.mean([not above[b, f:].all() for b, f in enumerate(first) if f < N]))
    print("\nshare of images whose D falls below the threshold again after the first crossing:",
          {k: round(v, 2) for k, v in out["recross"].items()})

    # 4. Cached-prediction proxy: between probes, estimate D from the fresh |eps(y)|^2 and the last known |eps(0)|^2.
    print("\ncached |eps(0)|^2 between probes: share of images whose switch-on step is the published one (k = 2, 3, 4)")
    out["cached_proxy"] = {}
    for lb in LOG_BETAS:
        ref, _, _ = replay(policies.AdaptivePolicy(7.5, log_beta=lb), sig0, t)
        row = {}
        for k in (2, 3, 4):
            held = sig0[:, (np.arange(N) // k) * k, 4]                    # |eps(0)|^2 / n of the last probed step
            approx = np.repeat(sig0[:, :, :1], 5, axis=2).copy()
            approx[:, :, 0] = sig0[:, :, 3] - held
            got, _, _ = replay(policies.AdaptivePolicy(7.5, log_beta=lb), approx, t)
            row[k] = float((got == ref).mean())
        out["cached_proxy"][str(lb)] = row
        print(f"log b* = {lb:4.1f}: " + "  ".join(f"k={k}: {v:.0%}" for k, v in row.items()))

    # 5. Adaptive Guidance: guidance from the first step, stopped when the cosine reaches a threshold.
    print("\nAdaptive Guidance on the constantly guided trajectory: number of guided steps")
    out["ag"] = {}
    for c in COSINES:
        _, end, nfe = replay(policies.AdaptivePolicy(7.5, stop=("cos", c)), sig1, t)
        out["ag"][str(c)] = {"guided_mean": float(end.mean()), "guided_median": float(np.median(end)), "nfe": float(nfe.mean()),
                             "only_first_step": float((end == 1).mean())}
        print(f"cos >= {c}: mean {end.mean():.1f}, median {np.median(end):.0f}, stops after the first step in {(end == 1).mean():.0%}")

    # 6. The signals themselves: mean and quantiles over the images at every step, for the figure.
    out["signals"] = {}
    for name, s in (("none", sig0), ("cfg", sig1)):
        out["signals"][name] = {q: {"mean": s[:, :, k].mean(0).tolist(), "q10": np.quantile(s[:, :, k], 0.1, 0).tolist(),
                                    "q25": np.quantile(s[:, :, k], 0.25, 0).tolist(), "q50": np.quantile(s[:, :, k], 0.5, 0).tolist(),
                                    "q75": np.quantile(s[:, :, k], 0.75, 0).tolist(), "q90": np.quantile(s[:, :, k], 0.9, 0).tolist()}
                                for k, q in enumerate(("D", "cos", "G"))}
    lo, hi = sig0[:, :, 1].min(), sig0[:, :, 1].max()
    print(f"\ncosine range, unguided: [{lo:.5f}, {hi:.5f}]; guided: [{sig1[:, :, 1].min():.5f}, {sig1[:, :, 1].max():.5f}]")
    print("share of images with D > 0 at step 0:", round(float((D[:, 0] > 0).mean()), 3))
    out["positive_at_0"] = float((D[:, 0] > 0).mean())
    json.dump(out, open(paths.RESULTS / "replay.json", "w"), indent=1)
