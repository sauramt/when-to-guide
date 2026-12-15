"""
select_settings.py: choose the parameters of every policy family on the validation prompts.

The rule was fixed before any test image was generated:
    among the settings of a family whose mean CLIP score is at most `clip_margin` points below the reference (constant
    CFG with the default gamma = 7.5), take the one with the highest mean PickScore; equal scores go to the cheaper
    setting, then to the smaller gamma. If no setting reaches the CLIP limit, the one with the highest CLIP is taken.
PickScore models human preference between images of the same prompt; the CLIP limit keeps settings that gain preference
by ignoring the prompt from winning.

Usage
    python scripts/select_settings.py [family ...]       (default: every family of configs/selection.yaml)
Input : configs/selection.yaml (families and their candidate runs) and the scores of those runs
Output: results/selection.json (all candidates and the chosen one, read by the tables and figures)
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths                                            # noqa: E402
from wtg.stats import paired_ci                                  # noqa: E402


def scores(run, n):
    """Mean cost and per-image scores of the first n validation prompts of a run."""
    with np.load(paths.RESULTS / run / "scores.npz") as f:
        keep = (f["j"] < n) & (f["s"] == 0)
        out = {k: f[k][keep] for k in ("j", "clip", "pick", "hps")}
    with np.load(paths.RESULTS / run / "gen.npz") as g:
        keep = (g["j"] < n) & (g["s"] == 0)
        out["nfe"] = float(g["nfe"][keep].mean())
    assert len(out["j"]) == n, f"{run}: {len(out['j'])} of {n} prompts scored"
    return out


def choose(candidates, reference, margin):
    """Apply the rule to a list of dictionaries with clip, pick, nfe, gamma. Returns the index of the winner."""
    ok = [k for k, c in enumerate(candidates) if c["clip"] >= reference["clip"] - margin]
    if not ok:
        return max(range(len(candidates)), key=lambda k: candidates[k]["clip"])
    return max(ok, key=lambda k: (candidates[k]["pick"], -candidates[k]["nfe"], -candidates[k]["gamma"]))


if __name__ == "__main__":
    cfg = yaml.safe_load(open(paths.CONFIGS / "selection.yaml", encoding="utf8"))
    target = paths.RESULTS / "selection.json"
    out = json.load(open(target)) if target.exists() else {}              # families can be decided one after the other
    for family in sys.argv[1:] or list(cfg["families"]):
        spec = cfg["families"][family]
        reference = spec.get("reference", cfg["reference"])                # the small budget has its own reference
        n, ref = spec["n"], scores(reference, spec["n"])
        rows = []
        for run in spec["runs"]:
            s = scores(run, n)
            policy = json.load(open(paths.RESULTS / run / "gen.json"))["policy"]
            d, lo, hi = paired_ci(s["pick"], ref["pick"])          # paired difference to the reference
            rows.append({"run": run, "gamma": policy.get("gamma", 1.0), "nfe": s["nfe"], "clip": float(s["clip"].mean()),
                         "pick": float(s["pick"].mean()), "hps": float(s["hps"].mean()), "pick_diff": [d, lo, hi], "policy": policy})
        best = choose(rows, {"clip": float(ref["clip"].mean())}, cfg["clip_margin"])
        out[family] = {"n": n, "reference": reference, "reference_clip": float(ref["clip"].mean()),
                       "reference_pick": float(ref["pick"].mean()), "candidates": rows, "chosen": rows[best]["run"]}
        print(f"\n{family} (first {n} validation prompts; CLIP limit {ref['clip'].mean() - cfg['clip_margin']:.2f})")
        for k, r in enumerate(rows):
            d, lo, hi = r["pick_diff"]
            print(f"  {'->' if k == best else '  '} {r['run']:34s} C={r['nfe']:5.1f}  CLIP {r['clip']:.2f}  Pick {r['pick']:.3f} "
                  f"({d:+.3f} [{lo:+.3f}, {hi:+.3f}] vs reference)  HPS {r['hps']:.2f}")
    json.dump(out, open(target, "w"), indent=1)
