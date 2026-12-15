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
The last part needs configs/signals_seeds.yaml as well (three more seeds per prompt); it is skipped without it.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths, policies                                  # noqa: E402

LOG_BETAS = [5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10]
COSINES = [0.991, 0.993, 0.999, 0.9995, 0.9998, 0.99998]         # the first two are the published thresholds
STOPS = [("norm", r) for r in (0.3, 0.5, 0.7)] + [("shift", r) for r in (0.1, 0.15, 0.2, 0.3, 0.5)]     # stop rules of AdaptivePolicy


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


def displacement(signals, timesteps):
    """Direct effect of guidance on the image at every step, per unit of gamma - 1, shape (images, steps).

    With z = x_t / sqrt(abar_t), a DDIM step is z' = z + (sigma' - sigma) eps. Guidance replaces eps(y) by
    eps(y) + (gamma - 1) (eps(y) - eps(0)), so it moves z by (gamma - 1) |sigma' - sigma| |eps(y) - eps(0)|, or per
    latent dimension |sigma' - sigma| sqrt(G). The change of the later predictions is not included.
    """
    return np.abs(np.diff(policies.noise_levels(timesteps))) * np.sqrt(signals[:, :, 2])


def icc(x):
    """Share of the variance of x, shape (prompts, seeds), that is explained by the prompt: the one-way intraclass
    correlation. 1 = the prompt decides alone, 0 = only the initial noise matters (estimates can be slightly negative)."""
    n, k = x.shape
    between = k * x.mean(1).var(ddof=1)                                   # mean square between prompts
    within = x.var(axis=1, ddof=1).mean()                                 # mean square between seeds of one prompt
    return (between - within) / (between + (k - 1) * within)


def first_crossing(x, threshold):
    """Switch-on step when the statistic x, shape (..., steps), must reach a threshold; N = never."""
    above = x >= threshold
    return np.where(above.any(-1), above.argmax(-1), x.shape[-1])


def prompt_or_noise(N):
    """Is the switch-on step a property of the prompt or of the initial noise? Uses four seeds of 100 prompts.

    For an ideal model, eps(y) = E[noise | x_t, y] and eps(0) = E[noise | x_t], so E|eps(y)|^2 - E|eps(0)|^2 equals
    E|eps(y) - eps(0)|^2: D and G have the same expectation. On a single image, D = G + 2 <eps(0), eps(y) - eps(0)> / n,
    where the last term has mean zero but is much larger than G. The analysis compares the two statistics.
    """
    s0, _, j0 = load("val_N25_none")
    with np.load(paths.RESULTS / "val_N25_none_seeds" / "gen.npz") as g:
        more, j, s = g["signals"], g["j"], g["s"]
    prompts = np.unique(j)
    samples = np.unique(s)
    x = np.stack([s0[np.searchsorted(j0, prompts)]]                       # sample 0 of the same prompts
                 + [more[[np.flatnonzero((j == p) & (s == k))[0] for p in prompts]] for k in samples], axis=1)
    D, G = x[..., 0], x[..., 2]                                           # (prompts, seeds, steps)
    rng = np.random.default_rng(0)
    resample = [rng.integers(0, len(prompts), len(prompts)) for _ in range(2000)]
    out = {"prompts": len(prompts), "seeds": x.shape[1], "onset_icc": {}, "icc_D": [], "icc_G": []}
    for lb in LOG_BETAS:
        row = {}
        for name, stat in (("D", D), ("G", G)):
            onset = first_crossing(stat, math.exp(-lb)).astype(float)
            if onset.std() == 0:
                continue
            boot = [icc(onset[r]) for r in resample]
            row[name] = {"icc": icc(onset), "low": float(np.nanquantile(boot, 0.025)), "high": float(np.nanquantile(boot, 0.975)),
                         "std": float(onset.std())}
        out["onset_icc"][str(lb)] = row
        print(f"log b* = {lb:4.1f}: share of the variance of the switch-on step explained by the prompt: "
              + ", ".join(f"{k} {v['icc']:.2f} [{v['low']:.2f}, {v['high']:.2f}]" for k, v in row.items()))
    for i in range(N):
        out["icc_D"].append(float(icc(D[..., i])))
        out["icc_G"].append(float(icc(G[..., i])))
    print("per step, D:", np.round(out["icc_D"], 2).tolist(), "\n          G:", np.round(out["icc_G"], 2).tolist())
    return out


def rank_correlation(a, b):
    """Spearman correlation of two samples with ties (Pearson correlation of the average ranks)."""
    def ranks(x):
        values, index, count = np.unique(x, return_inverse=True, return_counts=True)
        return (np.cumsum(count) - (count - 1) / 2)[index]
    a, b = ranks(a), ranks(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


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
        # only the first 80 % of the steps: at the last ones D goes to zero for every image
        out["recross"][str(lb)] = float(np.mean([not above[b, f:N * 4 // 5].all() for b, f in enumerate(first) if f < N * 4 // 5 - 1]))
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

    print("\nstop rules on the constantly guided trajectory, guidance from the first step: guided steps and cost")
    out["stop_rules"] = {}
    shift = displacement(sig1, t)
    for kind, r in STOPS:
        _, end, nfe = replay(policies.AdaptivePolicy(7.5, stop=(kind, r)), sig1, t)
        kept = np.array([shift[b, :e].sum() / shift[b].sum() for b, e in enumerate(end)])
        out["stop_rules"][f"{kind}-{r}"] = {"guided_mean": float(end.mean()), "guided_std": float(end.std()), "nfe": float(nfe.mean()),
                                            "q10": float(np.quantile(end, 0.1)), "q50": float(np.median(end)), "q90": float(np.quantile(end, 0.9)),
                                            "shift_kept": float(kept.mean())}
        print(f"{kind:5s} r = {r}: {end.mean():.1f} +- {end.std():.1f} guided steps, C = {nfe.mean():.1f}, {kept.mean():.0%} of the direct shift kept")

    # 6. The signals themselves: mean and quantiles over the images at every step, for the figure.
    out["signals"] = {}
    for name, s in (("none", sig0), ("cfg", sig1)):
        out["signals"][name] = {q: {"mean": s[:, :, k].mean(0).tolist(), "q10": np.quantile(s[:, :, k], 0.1, 0).tolist(),
                                    "q25": np.quantile(s[:, :, k], 0.25, 0).tolist(), "q50": np.quantile(s[:, :, k], 0.5, 0).tolist(),
                                    "q75": np.quantile(s[:, :, k], 0.75, 0).tolist(), "q90": np.quantile(s[:, :, k], 0.9, 0).tolist()}
                                for k, q in enumerate(("D", "cos", "G"))}
    # 7. Where guidance moves the image: direct displacement per step, and the share of it inside each half-length window.
    out["displacement"], out["displacement_share"] = {}, {}
    for name, s in (("none", sig0), ("cfg", sig1)):
        m = displacement(s, t)
        out["displacement"][name] = {q: np.quantile(m, v, 0).tolist() for q, v in (("q10", .1), ("q25", .25), ("q50", .5), ("q75", .75), ("q90", .9))}
        share = {}
        for pos in ("early", "middle", "late"):
            w = policies.window(7.5, pos, 0.5)
            w.start(1, t)
            inside = np.array([bool(w.needs_uncond(i)[0]) for i in range(N)])
            share[pos] = float((m[:, inside].sum(1) / m.sum(1)).mean())
        out["displacement_share"][name] = share
        print(f"share of the direct displacement of guidance inside each half window ({name}):", {k: f"{v:.0%}" for k, v in share.items()})
    # 8. D = G + cross term: how much of the spread of D between images is the zero-mean cross term?
    cross = sig0[:, :, 0] - sig0[:, :, 2]
    out["cross"] = {"sd_over_mean_G": (cross.std(0) / sig0[:, :, 2].mean(0)).tolist(), "variance_share": (cross.var(0) / D.var(0)).tolist()}
    print("\ncross term of D, unguided: standard deviation / mean of G between", np.round(min(out["cross"]["sd_over_mean_G"]), 1), "and",
          np.round(max(out["cross"]["sd_over_mean_G"]), 1), "; share of the variance of D:", np.round(min(out["cross"]["variance_share"]), 2), "to",
          np.round(max(out["cross"]["variance_share"]), 2))
    #    Its mean over the images should be zero for an ideal model; and what would the rule do with G instead of D?
    out["cross"]["mean"] = {name: (s[:, :, 0] - s[:, :, 2]).mean(0).tolist() for name, s in (("none", sig0), ("cfg", sig1))}
    out["cross"]["se"] = {name: ((s[:, :, 0] - s[:, :, 2]).std(0, ddof=1) / np.sqrt(B)).tolist() for name, s in (("none", sig0), ("cfg", sig1))}
    out["cross"]["mean_G"] = {name: s[:, :, 2].mean(0).tolist() for name, s in (("none", sig0), ("cfg", sig1))}
    out["onset_G"], out["onset_rank_correlation"] = {}, {}
    print("\nswitch-on step when G is compared with the threshold, and its rank correlation with the published rule (D)")
    for lb in LOG_BETAS:
        by_d, by_g = first_crossing(D, math.exp(-lb)), first_crossing(sig0[:, :, 2], math.exp(-lb))
        out["onset_G"][str(lb)] = g = describe(np.where(by_g == N, -1, by_g), N)
        out["onset_rank_correlation"][str(lb)] = c = rank_correlation(by_d, by_g)
        print(f"log b* = {lb:4.1f}: median {g['median']:.0f} [{g['q25']:.0f}, {g['q75']:.0f}], never {g['never']:.1%}; correlation {c:+.2f}")
    if (paths.RESULTS / "val_N25_none_seeds" / "gen.npz").exists():
        out["prompt_or_noise"] = prompt_or_noise(N)
    lo, hi = sig0[:, :, 1].min(), sig0[:, :, 1].max()
    print(f"\ncosine range, unguided: [{lo:.5f}, {hi:.5f}]; guided: [{sig1[:, :, 1].min():.5f}, {sig1[:, :, 1].max():.5f}]")
    print("share of images with D > 0 at step 0:", round(float((D[:, 0] > 0).mean()), 3))
    out["positive_at_0"] = float((D[:, 0] > 0).mean())
    json.dump(out, open(paths.RESULTS / "replay.json", "w"), indent=1)
